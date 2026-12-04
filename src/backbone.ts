// The backbone's decode step run here rather than in ONNX Runtime: one token through the 12
// layers, once a frame. ONNX Runtime still reads the prompt (prefill, many tokens at once);
// its key/value cache comes over here, and the steps go on from it. One thread does what
// ONNX Runtime did on two, leaving the other core free (simd.ts qgemv: ~3× ONNX Runtime's
// int8 MatMul per thread), and the cache stays in place rather than being copied out and
// back in at every step.
//
// The same computation as vieneu_decode_step.onnx (Qwen3-style layers; layers.ts for the
// pieces), for each layer:
//   h = RMSNorm(x); q (12 × 64), k, v (4 × 64) = int8(h) · Wq, Wk, Wv
//   q, k: RMSNorm per head, then rotary embedding (rotate-half; the graph's frequencies)
//   attention: query head i reads key/value head i / 3; scores / √64, softmax
//   x += int8(attn) · Wo;  h = RMSNorm(x);  x += int8(silu(int8(h) · Wgate) · (int8(h) · Wup)) · Wdown
// then out = RMSNorm(x).

import { f, floats, int8Linear, int8s, linearScratch, packLinear, rmsNorm, type Int8Weights, type Linear } from './layers';
import { readNodes, readTensors, type OnnxTensor } from './onnx';
import { SimdArena } from './simd';

export interface BackboneShape {
  layers: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  /** Most positions (prompt + frames) the cache holds. */
  maxPositions: number;
}

interface Layer {
  inNorm: Float32Array;
  qNorm: Float32Array;
  kNorm: Float32Array;
  postNorm: Float32Array;
  /** q | k | v */
  qkv: Linear;
  o: Linear;
  /** gate | up */
  gu: Linear;
  down: Linear;
  /** [kvHeads][maxPositions][headDim] */
  keys: Float32Array;
  /** Transposed: [kvHeads][headDim][maxPositions], so that softmax · V is a matvec. */
  values: Float32Array;
}

export class BackboneDecoder {
  /** Positions in the cache. */
  private length = 0;
  private readonly H: number;
  private readonly x: Float32Array;
  private readonly h: Float32Array;
  private readonly qkv: Float32Array;
  private readonly attn: Float32Array;
  private readonly gu: Float32Array;
  private readonly m: Float32Array;
  private readonly q: Float32Array;
  private readonly scores: Float32Array;
  private readonly head: Float32Array;
  private readonly cos: Float32Array;
  private readonly sin: Float32Array;
  private readonly scratch: { q16: Int16Array; acc: Int32Array };
  private readonly cap: number;

  private constructor(
    private readonly arena: SimdArena,
    private readonly shape: BackboneShape,
    private readonly layers: Layer[],
    private readonly finalNorm: Float32Array,
    private readonly invFreq: Float32Array,
  ) {
    const { heads, kvHeads, headDim } = shape;
    this.H = heads * headDim;
    const ff = layers[0].down.k;
    this.cap = shape.maxPositions;
    this.x = new Float32Array(this.H);
    this.h = new Float32Array(this.H);
    this.qkv = new Float32Array((heads + 2 * kvHeads) * headDim);
    this.attn = new Float32Array(this.H);
    this.gu = new Float32Array(2 * ff);
    this.m = new Float32Array(ff);
    this.q = new Float32Array(headDim);
    this.scores = new Float32Array(roundUp16(this.cap));
    this.head = new Float32Array(headDim);
    this.cos = new Float32Array(headDim);
    this.sin = new Float32Array(headDim);
    this.scratch = linearScratch(1, Math.max(this.H, ff), Math.max(this.qkv.length, 2 * ff));
  }

  /**
   * The decoder of the backbone graph `model` (the prefill or the decode graph: the same
   * weights) whose external weights are `data` (vieneu_backbone_shared.data).
   */
  static load(model: Uint8Array, data: Uint8Array, shape: BackboneShape): BackboneDecoder {
    const tensors = readTensors(model);
    const nodes = readNodes(model);
    const bytesOf = (t: OnnxTensor): Uint8Array => {
      if (!t.external) return t.bytes;
      const [, offset, length] = t.external.split(':').map(Number);
      return data.subarray(offset, offset + length);
    };
    const get = (name: string) => {
      const t = tensors.get(name);
      if (!t) throw new Error(`backbone: ${name} missing`);
      return { ...t, bytes: bytesOf(t), external: null };
    };
    const weightOf = (module: string): Int8Weights => {
      const node = nodes.find((n) => n.op === 'MatMulInteger' && n.outputs[0].startsWith(`/${module}/`));
      if (!node) throw new Error(`backbone: no ${module} MatMul`);
      const w = get(node.inputs[1]);
      if (int8s(get(node.inputs[3])).some((z) => z !== 0)) throw new Error(`backbone: ${module} has a zero point`);
      return { w: int8s(w), k: w.dims[0], n: w.dims[1], scale: floats(get(node.inputs[1].replace(/_quantized$/, '_scale'))) };
    };
    const { layers: L, heads, kvHeads, headDim, maxPositions } = shape;
    const weights = Array.from({ length: L }, (_, i) => {
      const sfx = i ? `_${i}` : '';
      return {
        q: weightOf(`q_proj${sfx}`),
        k: weightOf(`k_proj${sfx}`),
        v: weightOf(`v_proj${sfx}`),
        o: weightOf(`o_proj${sfx}`),
        gate: weightOf(`mlp/gate_proj${sfx}`),
        up: weightOf(`mlp/up_proj${sfx}`),
        down: weightOf(`mlp/down_proj${sfx}`),
      };
    });
    const weightBytes = weights.reduce((n, w) => n + Object.values(w).reduce((s, m) => s + m.k * m.n + 16, 0), 0);
    const cacheFloats = 2 * L * kvHeads * maxPositions * headDim;
    const ff = weights[0].gate.n;
    const H = heads * headDim;
    const arena = new SimdArena(weightBytes + cacheFloats * 4 + 2 * L * 16, {
      h: Math.max(roundUp16(maxPositions), headDim),
      maxRows: Math.max(maxPositions, headDim),
      maxK: Math.max(H, ff),
      maxN: Math.max(heads * headDim + 2 * kvHeads * headDim, 2 * ff),
    });
    const layers = weights.map((w, i): Layer => ({
      inNorm: floats(get(`c.layers.${i}.input_layernorm.weight`)),
      qNorm: floats(get(`c.layers.${i}.self_attn.q_norm.weight`)),
      kNorm: floats(get(`c.layers.${i}.self_attn.k_norm.weight`)),
      postNorm: floats(get(`c.layers.${i}.post_attention_layernorm.weight`)),
      qkv: packLinear(arena, [w.q, w.k, w.v]),
      o: packLinear(arena, [w.o]),
      gu: packLinear(arena, [w.gate, w.up]),
      down: packLinear(arena, [w.down]),
      keys: arena.alloc(kvHeads * maxPositions * headDim),
      values: arena.alloc(kvHeads * headDim * maxPositions),
    }));
    // The rotary frequencies: the graph's Constant of [1, 1, headDim / 2].
    const inv = [...tensors.values()].filter((t) => t.dims.join() === `1,1,${headDim / 2}` && t.type === 1);
    if (inv.length !== 1) throw new Error('backbone: rotary frequencies not found');
    return new BackboneDecoder(arena, shape, layers, floats(get('c.norm.weight')), floats(inv[0]));
  }

  /** Positions in the cache: the next step's position. */
  get position(): number {
    return this.length;
  }

  /**
   * Takes over the cache of the prefill: for each layer, its present key and value
   * ([1, kvHeads, length, headDim], as ONNX Runtime returns them).
   */
  start(keys: Float32Array[], values: Float32Array[], length: number): void {
    const { kvHeads, headDim } = this.shape;
    if (length > this.cap) throw new Error('backbone: prompt too long');
    this.layers.forEach((layer, l) => {
      for (let kv = 0; kv < kvHeads; kv++) {
        const src = kv * length * headDim;
        layer.keys.set(keys[l].subarray(src, src + length * headDim), kv * this.cap * headDim);
        for (let p = 0; p < length; p++)
          for (let d = 0; d < headDim; d++) layer.values[(kv * headDim + d) * this.cap + p] = values[l][src + p * headDim + d];
      }
    });
    this.length = length;
  }

  /** Query or key head at `at` in `v`: rotary embedding of the current position, in place. */
  private rotate(v: Float32Array, at: number): void {
    const half = this.shape.headDim / 2;
    const { cos, sin, head } = this;
    for (let d = 0; d < half; d++) {
      head[d] = f(f(v[at + d] * cos[d]) + f(f(-v[at + d + half]) * sin[d]));
      head[d + half] = f(f(v[at + d + half] * cos[d + half]) + f(v[at + d] * sin[d + half]));
    }
    v.set(head, at);
  }

  /** One step: `input` (the next position's embedding, H floats) → its hidden state, into `out`. */
  step(input: Float32Array, out: Float32Array): void {
    const { heads, kvHeads, headDim } = this.shape;
    const { H, x, h, qkv, attn, gu, m, arena, scratch, cap } = this;
    const pos = this.length;
    if (pos >= cap) throw new Error('backbone: cache full');
    const half = headDim / 2;
    for (let d = 0; d < half; d++) {
      const angle = f(pos * this.invFreq[d]);
      this.cos[d] = this.cos[d + half] = f(Math.cos(angle));
      this.sin[d] = this.sin[d + half] = f(Math.sin(angle));
    }
    // softmax(q·Kᵀ / √d): (q·s)·(k·s) in the graph, s = √(1/√d)
    const s = f(Math.sqrt(f(1 / f(Math.sqrt(headDim)))));
    const seen = pos + 1;
    const width = roundUp16(seen);
    x.set(input);
    const kAt = heads * headDim;
    const vAt = kAt + kvHeads * headDim;
    const group = heads / kvHeads;

    for (const layer of this.layers) {
      rmsNorm(x, 0, H, layer.inNorm, h, 0);
      int8Linear(arena, layer.qkv, h, 1, qkv, scratch);
      for (let i = 0; i < heads; i++) {
        rmsNorm(qkv, i * headDim, headDim, layer.qNorm, qkv, i * headDim);
        this.rotate(qkv, i * headDim);
      }
      for (let kv = 0; kv < kvHeads; kv++) {
        const k = kAt + kv * headDim;
        rmsNorm(qkv, k, headDim, layer.kNorm, qkv, k);
        this.rotate(qkv, k);
        layer.keys.set(qkv.subarray(k, k + headDim), (kv * cap + pos) * headDim);
        for (let d = 0; d < headDim; d++) layer.values[(kv * headDim + d) * cap + pos] = qkv[vAt + kv * headDim + d];
      }
      for (let i = 0; i < heads; i++) {
        const kv = Math.floor(i / group);
        for (let d = 0; d < headDim; d++) this.q[d] = f(f(qkv[i * headDim + d] * s) * s);
        const scores = this.scores;
        arena.matvec(layer.keys, kv * cap * headDim, seen, headDim, this.q, 0, scores);
        let max = -Infinity;
        for (let j = 0; j < seen; j++) if (scores[j] > max) max = scores[j];
        let sum = 0;
        for (let j = 0; j < seen; j++) sum += scores[j] = f(Math.exp(scores[j] - max));
        for (let j = 0; j < seen; j++) scores[j] = f(scores[j] / sum);
        scores.fill(0, seen, width);
        arena.matvec(layer.values, kv * headDim * cap, headDim, width, scores, 0, this.head, cap);
        attn.set(this.head, i * headDim);
      }
      int8Linear(arena, layer.o, attn, 1, h, scratch);
      for (let i = 0; i < H; i++) x[i] = f(x[i] + h[i]);

      rmsNorm(x, 0, H, layer.postNorm, h, 0);
      int8Linear(arena, layer.gu, h, 1, gu, scratch);
      const ff = layer.down.k;
      for (let j = 0; j < ff; j++) {
        const g = gu[j];
        m[j] = f(f(g * f(1 / (1 + Math.exp(-g)))) * gu[ff + j]);
      }
      int8Linear(arena, layer.down, m, 1, h, scratch);
      for (let i = 0; i < H; i++) x[i] = f(x[i] + h[i]);
    }
    rmsNorm(x, 0, H, this.finalNorm, out, 0);
    this.length = pos + 1;
  }
}

const roundUp16 = (n: number) => Math.ceil(n / 16) * 16;
