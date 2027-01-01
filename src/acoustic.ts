// The acoustic decoder (vieneu_acoustic_cached.onnx) run here rather than in ONNX Runtime.
// It is one transformer layer, run 16 times a frame on one token (two for the first), and
// ONNX Runtime spends as much on each run's overhead and its int8 kernels as on the work;
// simd.ts's kernels do the int8 products 3–10× faster on one thread.
//
// The same computation as the graph, step for step (layers.ts for the pieces):
//   x = token + position embedding (17 learned slots)
//   h = RMSNorm(x); q, k, v = int8(h) · Wqkv; q, k: RMSNorm per head (96)
//   causal attention over the frame's cache (scores scaled by 1/√96); x += int8(attn) · Wo
//   h = RMSNorm(x); x += int8(silu(int8(h) · Wgate) · (int8(h) · Wup)) · Wdown
//   out = RMSNorm(x)

import { f, floats, int8Linear, int8s, packLinear, rmsNorm, type Int8Weights, type Linear } from './layers';
import { readNodes, readTensors } from './onnx';
import { SimdArena, int8KernelFor } from './simd';

export { quantize } from './layers';

/** The acoustic decoder's weights: from its ONNX graph (acousticWeights) or from the model pack (pack.ts). */
export interface AcousticWeights {
  qkv: Int8Weights;
  o: Int8Weights;
  gate: Int8Weights;
  up: Int8Weights;
  down: Int8Weights;
  /** The position embedding: 17 slots of H. */
  positions: Float32Array;
  norm1: Float32Array;
  qNorm: Float32Array;
  kNorm: Float32Array;
  norm2: Float32Array;
  finalNorm: Float32Array;
}

/** The weights of vieneu_acoustic_cached.onnx (its bytes); the int8 matrices are views of it. */
export function acousticWeights(model: Uint8Array): AcousticWeights {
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
  const o = weightOf('o_proj');
  // The position embedding: the Constant of [slots, H] that a Gather reads.
  const gathered = new Set(nodes.filter((n) => n.op === 'Gather').map((n) => n.inputs[0]));
  const posName = [...tensors].find(([name, t]) => gathered.has(name) && t.dims.length === 2 && t.dims[1] === o.n)?.[0];
  if (!posName) throw new Error('acoustic: no position embedding');
  return {
    qkv: weightOf('qkv'),
    o,
    gate: weightOf('ff_gate'),
    up: weightOf('ff_up'),
    down: weightOf('ff_down'),
    positions: floats(get(posName)),
    norm1: floats(get('c.layers.0.norm1.weight')),
    qNorm: floats(get('c.layers.0.attn.q_norm.weight')),
    kNorm: floats(get('c.layers.0.attn.k_norm.weight')),
    norm2: floats(get('c.layers.0.norm2.weight')),
    finalNorm: floats(get('c.final_norm.weight')),
  };
}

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
    // In the arena, for its kernels.
    this.x = arena.alloc(2 * this.H);
    this.h = arena.alloc(2 * this.H);
    this.qkv = arena.alloc(2 * 3 * this.H);
    this.attn = arena.alloc(2 * this.H);
    this.gu = arena.alloc(2 * 2 * ff);
    this.m = arena.alloc(2 * ff);
    this.keys = new Float32Array(this.slots * this.H);
    this.values = new Float32Array(this.slots * this.H);
    this.scores = new Float32Array(this.slots);
  }

  /** The decoder of vieneu_acoustic_cached.onnx (its bytes). */
  static load(model: Uint8Array, heads: number): AcousticDecoder {
    return AcousticDecoder.from(acousticWeights(model), heads);
  }

  /** The decoder of `weights`, which it copies (packed for its kernel): they can go after. */
  static from(weights: AcousticWeights, heads: number): AcousticDecoder {
    const { qkv, o, gate, up, down } = weights;
    const H = o.n;
    const ff = gate.n;
    const scales = 2 * (qkv.n + o.n + 2 * ff + down.n); // and the column sums (the byte kernels)
    const scratch = 2 * H + 2 * H + 6 * H + 2 * H + 4 * ff + 2 * ff;
    const arena = new SimdArena(qkv.k * qkv.n + o.k * o.n + gate.k * 2 * ff + down.k * down.n + (scales + scratch) * 4 + 16 * 16, {
      maxK: Math.max(H, ff),
      maxN: Math.max(qkv.n, 2 * ff),
      kernel: int8KernelFor([qkv, o, gate, up, down].map((m) => m.w)),
    });
    return new AcousticDecoder(
      arena,
      weights.positions.slice(),
      { n1: weights.norm1.slice(), q: weights.qNorm.slice(), k: weights.kNorm.slice(), n2: weights.norm2.slice(), final: weights.finalNorm.slice() },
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
    const { H, D, heads, x, h, qkv, attn, gu, m, arena } = this;
    const start = this.length;
    if (rows < 1 || rows > 2 || start + rows > this.slots) throw new Error('acoustic: too many tokens');
    for (let r = 0; r < rows; r++)
      for (let i = 0; i < H; i++) x[r * H + i] = f(tokens[r * H + i] + this.pos[(start + r) * H + i]);

    // Attention
    for (let r = 0; r < rows; r++) rmsNorm(x, r * H, H, this.norms.n1, h, r * H);
    int8Linear(arena, this.qkvW, h, rows, qkv);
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
    int8Linear(arena, this.oW, attn, rows, h);
    for (let i = 0; i < rows * H; i++) x[i] = f(x[i] + h[i]);

    // MLP
    for (let r = 0; r < rows; r++) rmsNorm(x, r * H, H, this.norms.n2, h, r * H);
    const ff = this.downW.k;
    int8Linear(arena, this.guW, h, rows, gu);
    for (let r = 0; r < rows; r++) arena.siluMul(gu.subarray(r * 2 * ff), ff, m.subarray(r * ff));
    int8Linear(arena, this.downW, m, rows, h);
    for (let i = 0; i < rows * H; i++) x[i] = f(x[i] + h[i]);

    for (let r = 0; r < rows; r++) rmsNorm(x, r * H, H, this.norms.final, out, r * H);
    this.length = start + rows;
  }
}
