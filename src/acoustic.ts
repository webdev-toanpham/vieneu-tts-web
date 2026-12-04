// The acoustic decoder (vieneu_acoustic_cached.onnx) run here rather than in ONNX Runtime.
// It is one transformer layer, run 16 times a frame on one token (two for the first), and
// ONNX Runtime spends as much on each run's overhead and its int8 kernels as on the work;
// simd.ts qgemv does the int8 products ~3× faster on one thread.
//
// The same computation as the graph, step for step (layers.ts for the pieces):
//   x = token + position embedding (17 learned slots)
//   h = RMSNorm(x); q, k, v = int8(h) · Wqkv; q, k: RMSNorm per head (96)
//   causal attention over the frame's cache (scores scaled by 1/√96); x += int8(attn) · Wo
//   h = RMSNorm(x); x += int8(silu(int8(h) · Wgate) · (int8(h) · Wup)) · Wdown
//   out = RMSNorm(x)

import { f, floats, int8Linear, int8s, linearScratch, packLinear, rmsNorm, type Int8Weights, type Linear } from './layers';
import { readNodes, readTensors } from './onnx';
import { SimdArena } from './simd';

export { quantize } from './layers';

export class AcousticDecoder {
  private readonly H: number;
  private readonly D: number;
  private readonly slots: number;
  /** Positions filled in the cache (this frame). */
  private length = 0;
  // Scratch, for up to two tokens.
  private readonly x: Float32Array;
  private readonly h: Float32Array;
  private readonly qkv: Float32Array;
  private readonly attn: Float32Array;
  private readonly gu: Float32Array;
  private readonly m: Float32Array;
  private readonly scratch: { q16: Int16Array; acc: Int32Array };
  private readonly keys: Float32Array;
  private readonly values: Float32Array;
  private readonly scores: Float32Array;

  private constructor(
    private readonly arena: SimdArena,
    private readonly pos: Float32Array,
    private readonly norms: { n1: Float32Array; q: Float32Array; k: Float32Array; n2: Float32Array; final: Float32Array },
    private readonly qkvW: Linear,
    private readonly oW: Linear,
    /** gate and up side by side: they read the same input. */
    private readonly guW: Linear,
    private readonly downW: Linear,
    private readonly heads: number,
  ) {
    this.H = oW.n;
    this.D = this.H / heads;
    this.slots = pos.length / this.H;
    const ff = downW.k;
    this.x = new Float32Array(2 * this.H);
    this.h = new Float32Array(2 * this.H);
    this.qkv = new Float32Array(2 * 3 * this.H);
    this.attn = new Float32Array(2 * this.H);
    this.gu = new Float32Array(2 * 2 * ff);
    this.m = new Float32Array(2 * ff);
    this.scratch = linearScratch(2, Math.max(this.H, ff), Math.max(3 * this.H, 2 * ff));
    this.keys = new Float32Array(this.slots * this.H);
    this.values = new Float32Array(this.slots * this.H);
    this.scores = new Float32Array(this.slots);
  }

  /** The decoder of vieneu_acoustic_cached.onnx (its bytes). */
  static load(model: Uint8Array, heads: number): AcousticDecoder {
    const tensors = readTensors(model);
    const nodes = readNodes(model);
    const get = (name: string) => {
      const t = tensors.get(name);
      if (!t) throw new Error(`acoustic: ${name} missing`);
      return t;
    };
    // The int8 MatMuls, by the module their output belongs to.
    const weightOf = (module: string): Int8Weights => {
      const node = nodes.find((n) => n.op === 'MatMulInteger' && n.outputs[0].includes(`/${module}/`));
      if (!node) throw new Error(`acoustic: no ${module} MatMul`);
      const w = get(node.inputs[1]);
      if (int8s(get(node.inputs[3])).some((z) => z !== 0)) throw new Error(`acoustic: ${module} has a zero point`);
      return { w: int8s(w), k: w.dims[0], n: w.dims[1], scale: floats(get(node.inputs[1].replace(/_quantized$/, '_scale'))) };
    };
    const qkv = weightOf('qkv');
    const o = weightOf('o_proj');
    const gate = weightOf('ff_gate');
    const up = weightOf('ff_up');
    const down = weightOf('ff_down');
    const H = o.n;
    // The position embedding: the Constant of [slots, H] that a Gather reads.
    const gathered = new Set(nodes.filter((n) => n.op === 'Gather').map((n) => n.inputs[0]));
    const posName = [...tensors].find(([name, t]) => gathered.has(name) && t.dims.length === 2 && t.dims[1] === H)?.[0];
    if (!posName) throw new Error('acoustic: no position embedding');

    const ff = gate.n;
    const arena = new SimdArena(qkv.k * qkv.n + o.k * o.n + gate.k * 2 * ff + down.k * down.n + 4 * 16, {
      maxK: Math.max(H, ff),
      maxN: Math.max(qkv.n, 2 * ff),
    });
    return new AcousticDecoder(
      arena,
      floats(get(posName)),
      {
        n1: floats(get('c.layers.0.norm1.weight')),
        q: floats(get('c.layers.0.attn.q_norm.weight')),
        k: floats(get('c.layers.0.attn.k_norm.weight')),
        n2: floats(get('c.layers.0.norm2.weight')),
        final: floats(get('c.final_norm.weight')),
      },
      packLinear(arena, [qkv]),
      packLinear(arena, [o]),
      packLinear(arena, [gate, up]),
      packLinear(arena, [down]),
      heads,
    );
  }

  /** A new frame: an empty cache. */
  reset(): void {
    this.length = 0;
  }

  /**
   * The next `rows` tokens of the frame (1 or 2; `tokens`: rows × H) at the next positions:
   * their hidden states (rows × H) into `out`.
   */
  run(tokens: Float32Array, rows: number, out: Float32Array): void {
    const { H, D, heads, x, h, qkv, attn, gu, m, arena, scratch } = this;
    const start = this.length;
    if (rows < 1 || rows > 2 || start + rows > this.slots) throw new Error('acoustic: too many tokens');
    for (let r = 0; r < rows; r++)
      for (let i = 0; i < H; i++) x[r * H + i] = f(tokens[r * H + i] + this.pos[(start + r) * H + i]);

    // Attention
    for (let r = 0; r < rows; r++) rmsNorm(x, r * H, H, this.norms.n1, h, r * H);
    int8Linear(arena, this.qkvW, h, rows, qkv, scratch);
    const s = f(Math.sqrt(f(1 / f(Math.sqrt(D)))));
    for (let r = 0; r < rows; r++) {
      const p = start + r;
      for (let hd = 0; hd < heads; hd++) {
        const q = r * 3 * H + hd * D;
        rmsNorm(qkv, q, D, this.norms.q, qkv, q);
        rmsNorm(qkv, q + H, D, this.norms.k, this.keys, p * H + hd * D);
        for (let d = 0; d < D; d++) {
          qkv[q + d] = f(qkv[q + d] * s);
          this.keys[p * H + hd * D + d] = f(this.keys[p * H + hd * D + d] * s);
          this.values[p * H + hd * D + d] = qkv[q + 2 * H + d];
        }
      }
    }
    for (let r = 0; r < rows; r++) {
      const seen = start + r + 1; // causal: up to this token
      for (let hd = 0; hd < heads; hd++) {
        const q = r * 3 * H + hd * D;
        let max = -Infinity;
        for (let j = 0; j < seen; j++) {
          let dot = 0;
          for (let d = 0; d < D; d++) dot += qkv[q + d] * this.keys[j * H + hd * D + d];
          this.scores[j] = f(dot);
          if (this.scores[j] > max) max = this.scores[j];
        }
        let sum = 0;
        for (let j = 0; j < seen; j++) sum += this.scores[j] = f(Math.exp(this.scores[j] - max));
        for (let d = 0; d < D; d++) {
          let v = 0;
          for (let j = 0; j < seen; j++) v += f(this.scores[j] / sum) * this.values[j * H + hd * D + d];
          attn[r * H + hd * D + d] = f(v);
        }
      }
    }
    int8Linear(arena, this.oW, attn, rows, h, scratch);
    for (let i = 0; i < rows * H; i++) x[i] = f(x[i] + h[i]);

    // MLP
    for (let r = 0; r < rows; r++) rmsNorm(x, r * H, H, this.norms.n2, h, r * H);
    const ff = this.downW.k;
    int8Linear(arena, this.guW, h, rows, gu, scratch);
    for (let r = 0; r < rows; r++)
      for (let j = 0; j < ff; j++) {
        const g = gu[r * 2 * ff + j];
        m[r * ff + j] = f(f(g * f(1 / (1 + Math.exp(-g)))) * gu[r * 2 * ff + ff + j]);
      }
    int8Linear(arena, this.downW, m, rows, h, scratch);
    for (let i = 0; i < rows * H; i++) x[i] = f(x[i] + h[i]);

    for (let r = 0; r < rows; r++) rmsNorm(x, r * H, H, this.norms.final, out, r * H);
    this.length = start + rows;
  }
}
