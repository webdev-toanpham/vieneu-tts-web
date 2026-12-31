// The backbone run here rather than in ONNX Runtime: the prompt at once (prefill), then one
// token through the 12 layers once a frame (step), with the key/value cache in place. One
// copy of the int8 weights, packed for the kernels (simd.ts): the steps multiply one row by
// them (qgemv), the prefill many rows at once (qgemm, each weight read once for 4 rows).
//
// The same computation as vieneu_prefill.onnx and vieneu_decode_step.onnx (Qwen3-style
// layers; layers.ts for the pieces), for each layer:
//   h = RMSNorm(x); q (12 × 64), k, v (4 × 64) = int8(h) · Wq, Wk, Wv
//   q, k: RMSNorm per head, then rotary embedding (rotate-half; the graph's frequencies)
//   attention: query head i reads key/value head i / 3; scores / √64 (causal), softmax
//   x += int8(attn) · Wo;  h = RMSNorm(x);  x += int8(silu(int8(h) · Wgate) · (int8(h) · Wup)) · Wdown
// then out = RMSNorm(x). int8(…) quantizes the whole input at once (all of the prompt's rows).

import { f, floats, int8Linear, int8s, packLinear, rmsNorm, type Int8Weights, type Linear } from './layers';
import { readNodes, readTensors, type OnnxTensor } from './onnx';
import { SimdArena, int8KernelFor, type Int8Kernel, type QgemmRunner } from './simd';

export interface BackboneShape {
  layers: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  /** Most positions (prompt + frames) the cache holds. */
  maxPositions: number;
  /**
   * Most prompt rows the prefill reads at once (longer prompts go in pieces, each attending
   * to the ones before): its working memory, ~36 KB a row. 0: no prefill here (start() takes
   * a cache read elsewhere). Default 512.
   */
  prefillRows?: number;
  /** Weights in a shared memory, for the prefill's helper threads (useThreads; pool.ts). */
  shared?: boolean;
}

/** The prefill's working arrays (BackboneDecoder.prefill), for `rows` rows at once. */
interface PrefillScratch {
  rows: number;
  /** The residual stream, then each step's input and output: rows × H. */
  x: Float32Array;
  h: Float32Array;
  attn: Float32Array;
  /** rows × (q | k | v) */
  qkv: Float32Array;
  /** silu(gate) · up: rows × ff */
  m: Float32Array;
  /** gate | up, GU_ROWS rows at a time */
  gu: Float32Array;
  /** The quantized input of an int8 MatMul: rows × max(H, ff) */
  q16: Int16Array;
  /** One head's scores for a block of rows: ATTENTION_ROWS × positions (rounded up to 16). */
  scores: Float32Array;
  /** cos and sin of each row's rotary angles: rows × headDim (the same in every layer). */
  cos: Float32Array;
  sin: Float32Array;
  /** One key/value head's keys (· s), transposed: headDim × positions; its values: positions × headDim. */
  keysT: Float32Array;
  values: Float32Array;
}

/** Rows of gate | up computed at once (rows × 2·ff floats), before silu · up. */
const GU_ROWS = 32;
/**
 * Prompt rows whose attention is computed at once (a multiple of 4): a row sees the positions
 * up to its own, so a block is scored against those up to its last row's, where all the rows
 * at once would be scored against the whole prompt, half of it masked.
 */
const ATTENTION_ROWS = 16;
/** Floats of a PrefillScratch for `rows` rows, plus the arrays' alignment. */
const prefillFloats = (rows: number, H: number, qkv: number, ff: number, cap16: number, headDim: number) =>
  rows * (3 * H + qkv + ff + Math.max(H, ff) / 2) + ATTENTION_ROWS * cap16 + GU_ROWS * 2 * ff + 2 * headDim * cap16 + 10 * 4;

/** A layer's weights as the model has them (the graphs' int8 matrices, their scales, the norms). */
export interface BackboneLayerWeights {
  q: Int8Weights;
  k: Int8Weights;
  v: Int8Weights;
  o: Int8Weights;
  gate: Int8Weights;
  up: Int8Weights;
  down: Int8Weights;
  inNorm: Float32Array;
  qNorm: Float32Array;
  kNorm: Float32Array;
  postNorm: Float32Array;
}

/** The backbone's weights: from its ONNX graph and data (backboneWeights) or from the model pack (pack.ts). */
export interface BackboneWeights {
  layers: BackboneLayerWeights[];
  finalNorm: Float32Array;
  /** The rotary frequencies, headDim / 2 of them. */
  invFreq: Float32Array;
}

/**
 * The weights of the backbone graph `model` (the prefill or the decode graph: the same
 * weights), whose external ones are in `data` (vieneu_backbone_shared.data): the int8
 * matrices are views of `data`, not copies.
 */
export function backboneWeights(model: Uint8Array, data: Uint8Array, layers: number, headDim: number): BackboneWeights {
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
  // The rotary frequencies: the graph's Constant of [1, 1, headDim / 2].
  const inv = [...tensors.values()].filter((t) => t.dims.join() === `1,1,${headDim / 2}` && t.type === 1);
  if (inv.length !== 1) throw new Error('backbone: rotary frequencies not found');
  return {
    layers: Array.from({ length: layers }, (_, i) => {
      const sfx = i ? `_${i}` : '';
      return {
        q: weightOf(`q_proj${sfx}`),
        k: weightOf(`k_proj${sfx}`),
        v: weightOf(`v_proj${sfx}`),
        o: weightOf(`o_proj${sfx}`),
        gate: weightOf(`mlp/gate_proj${sfx}`),
        up: weightOf(`mlp/up_proj${sfx}`),
        down: weightOf(`mlp/down_proj${sfx}`),
        inNorm: floats(get(`c.layers.${i}.input_layernorm.weight`)),
        qNorm: floats(get(`c.layers.${i}.self_attn.q_norm.weight`)),
        kNorm: floats(get(`c.layers.${i}.self_attn.k_norm.weight`)),
        postNorm: floats(get(`c.layers.${i}.post_attention_layernorm.weight`)),
      };
    }),
    finalNorm: floats(get('c.norm.weight')),
    invFreq: floats(inv[0]),
  };
}

const MATRICES = ['q', 'k', 'v', 'o', 'gate', 'up', 'down'] as const;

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
  /** H ones: x + h as the kernel's x + 1 · h. */
  private readonly ones: Float32Array;
  private readonly cos: Float32Array;
  private readonly sin: Float32Array;
  private readonly cap: number;
  private readonly pre: PrefillScratch | null;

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
    // In the arena, for its kernels.
    this.x = arena.alloc(this.H);
    this.h = arena.alloc(this.H);
    this.qkv = arena.alloc((heads + 2 * kvHeads) * headDim);
    this.attn = arena.alloc(this.H);
    this.gu = arena.alloc(2 * ff);
    this.m = arena.alloc(ff);
    this.q = arena.alloc(headDim);
    this.scores = arena.alloc(roundUp16(this.cap));
    this.head = new Float32Array(headDim);
    this.ones = arena.alloc(this.H).fill(1);
    this.cos = new Float32Array(headDim);
    this.sin = new Float32Array(headDim);
    const rows = roundUp4(shape.prefillRows ?? 512);
    const qkvN = (heads + 2 * kvHeads) * headDim;
    const cap16 = roundUp16(this.cap);
    this.pre = rows
      ? {
          rows,
          x: arena.alloc(rows * this.H),
          h: arena.alloc(rows * this.H),
          attn: arena.alloc(rows * this.H),
          qkv: arena.alloc(rows * qkvN),
          m: arena.alloc(rows * ff),
          gu: arena.alloc(GU_ROWS * 2 * ff),
          q16: arena.allocInt16(rows * Math.max(this.H, ff)),
          scores: arena.alloc(ATTENTION_ROWS * cap16),
          cos: new Float32Array(rows * headDim),
          sin: new Float32Array(rows * headDim),
          keysT: arena.alloc(headDim * cap16),
          values: arena.alloc(cap16 * headDim),
        }
      : null;
  }

  /**
   * The decoder of the backbone graph `model` (the prefill or the decode graph: the same
   * weights) whose external weights are `data` (vieneu_backbone_shared.data).
   */
  static load(model: Uint8Array, data: Uint8Array, shape: BackboneShape): BackboneDecoder {
    return BackboneDecoder.from(backboneWeights(model, data, shape.layers, shape.headDim), shape);
  }

  /** The decoder of `weights`, which it copies (packed for its kernel): they can go after. */
  static from(weights: BackboneWeights, shape: BackboneShape): BackboneDecoder {
    const { layers: L, heads, kvHeads, headDim, maxPositions } = shape;
    if (weights.layers.length !== L) throw new Error(`backbone: ${weights.layers.length} layers, expected ${L}`);
    const matrices = weights.layers.flatMap((w) => MATRICES.map((m) => w[m]));
    const weightBytes = matrices.reduce((n, m) => n + m.k * m.n + 16, 0);
    const cacheFloats = 2 * L * kvHeads * maxPositions * headDim;
    const ff = weights.layers[0].gate.n;
    const H = heads * headDim;
    // scales, and the column sums (the byte kernels)
    const scaleFloats = 2 * matrices.reduce((n, m) => n + m.n + 4, 0);
    const scratchFloats = 5 * heads * headDim + (heads + 2 * kvHeads + 1) * headDim + 3 * ff + roundUp16(maxPositions) + 64;
    const qkvN = (heads + 2 * kvHeads) * headDim;
    const preFloats = prefillFloats(roundUp4(shape.prefillRows ?? 512), H, qkvN, ff, roundUp16(maxPositions), headDim);
    const arena = new SimdArena(weightBytes + (cacheFloats + scaleFloats + scratchFloats + preFloats) * 4 + 2 * L * 16 + 16 * 16, {
      h: Math.max(roundUp16(maxPositions), headDim),
      maxRows: Math.max(maxPositions, headDim),
      maxK: Math.max(H, ff),
      maxN: Math.max(heads * headDim + 2 * kvHeads * headDim, 2 * ff),
      shared: shape.shared,
      kernel: int8KernelFor(matrices.map((m) => m.w)),
    });
    const layers = weights.layers.map((w): Layer => ({
      inNorm: w.inNorm.slice(),
      qNorm: w.qNorm.slice(),
      kNorm: w.kNorm.slice(),
      postNorm: w.postNorm.slice(),
      qkv: packLinear(arena, [w.q, w.k, w.v]),
      o: packLinear(arena, [w.o]),
      gu: packLinear(arena, [w.gate, w.up]),
      down: packLinear(arena, [w.down]),
      keys: arena.alloc(kvHeads * maxPositions * headDim),
      values: arena.alloc(kvHeads * headDim * maxPositions),
    }));
    return new BackboneDecoder(arena, shape, layers, weights.finalNorm.slice(), weights.invFreq.slice());
  }

  /** Its int8 kernel (a pool's helpers must run the same). */
  get kernel(): Int8Kernel {
    return this.arena.kernel;
  }

  /** The memory of the weights and the cache (shared if loaded so: a pool's helpers work on it). */
  get memory(): WebAssembly.Memory {
    return this.arena.memory;
  }

  /** The prefill's int8 products on several threads (a pool over `memory`), or on this one (null). */
  useThreads(runner: QgemmRunner | null): void {
    this.arena.useThreads(runner);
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

  /**
   * The cache's first `length` positions, as start() takes them: for each layer, keys and
   * values [kvHeads][length][headDim] (each array its own buffer, to hand over).
   */
  exportCache(length = this.length): { keys: Float32Array[]; values: Float32Array[] } {
    const { kvHeads, headDim } = this.shape;
    const cap = this.cap;
    const keys: Float32Array[] = [];
    const values: Float32Array[] = [];
    for (const layer of this.layers) {
      const k = new Float32Array(kvHeads * length * headDim);
      const v = new Float32Array(kvHeads * length * headDim);
      for (let kv = 0; kv < kvHeads; kv++) {
        k.set(layer.keys.subarray(kv * cap * headDim, (kv * cap + length) * headDim), kv * length * headDim);
        for (let d = 0; d < headDim; d++) {
          const src = (kv * headDim + d) * cap;
          for (let p = 0; p < length; p++) v[(kv * length + p) * headDim + d] = layer.values[src + p];
        }
      }
      keys.push(k);
      values.push(v);
    }
    return { keys, values };
  }

  /** cos and sin of position `pos`'s rotary angles, as the graphs compute them. */
  private angles(pos: number): void {
    const half = this.shape.headDim / 2;
    for (let d = 0; d < half; d++) {
      const angle = f(pos * this.invFreq[d]);
      this.cos[d] = this.cos[d + half] = f(Math.cos(angle));
      this.sin[d] = this.sin[d + half] = f(Math.sin(angle));
    }
  }

  /**
   * Reads a prompt: `length` rows of embeddings (length × H floats) from position 0, into the
   * cache; returns the hidden state of its last position (H floats, a new array), from where
   * step() goes on. As vieneu_prefill.onnx, when the prompt fits `prefillRows`.
   */
  prefill(embeds: Float32Array, length: number): Float32Array {
    const steps = this.prefillSteps(embeds, length);
    for (;;) {
      const r = steps.next();
      if (r.done) return r.value;
    }
  }

  /** prefill(), a layer at a time: the caller can do something else in between (yields). */
  *prefillSteps(embeds: Float32Array, length: number): Generator<void, Float32Array> {
    const pre = this.pre;
    if (!pre) throw new Error('backbone: no prefill here (prefillRows: 0)');
    if (length < 1 || length > this.cap) throw new Error('backbone: prompt too long');
    if (embeds.length < length * this.H) throw new Error('backbone: embeddings too short');
    this.length = 0;
    for (let start = 0; start < length; start += pre.rows) {
      const rows = Math.min(pre.rows, length - start);
      yield* this.prefillPiece(pre, embeds, start, rows, start + rows === length);
    }
    const out = new Float32Array(this.H);
    rmsNorm(pre.x, ((length - 1) % pre.rows) * this.H, this.H, this.finalNorm, out, 0);
    return out;
  }

  /**
   * Prompt rows [start, start + T) through the layers, attending to the positions before too.
   * `last`: the prompt ends here, and the last row's state is read after (x's last row); else
   * only the cache is.
   */
  private *prefillPiece(pre: PrefillScratch, embeds: Float32Array, start: number, T: number, last: boolean): Generator<void> {
    const { heads, kvHeads, headDim } = this.shape;
    const { H, arena, cap } = this;
    const T4 = roundUp4(T);
    const seen = start + T; // positions attended to
    const width = roundUp16(seen);
    const qkvN = (heads + 2 * kvHeads) * headDim;
    const kAt = heads * headDim;
    const vAt = kAt + kvHeads * headDim;
    const group = heads / kvHeads;
    const ff = this.layers[0].down.k;
    const s = f(Math.sqrt(f(1 / f(Math.sqrt(headDim)))));
    const { x, h, attn, qkv, m, gu, q16, scores, keysT, values, cos, sin } = pre;
    x.set(embeds.subarray(start * H, seen * H));
    x.fill(0, T * H, T4 * H); // padding rows: zero, and kept out of the quantization
    // Each row's rotary angles: its position's, the same in every layer.
    for (let t = 0; t < T; t++) {
      this.angles(start + t);
      cos.set(this.cos, t * headDim);
      sin.set(this.sin, t * headDim);
    }
    const rmsRows = (src: Float32Array, w: Float32Array, dst: Float32Array) => {
      for (let t = 0; t < T; t++) rmsNorm(src, t * H, H, w, dst, t * H);
    };
    /** int8(src) (T rows of k) · L into dst, all rows quantized together. */
    const linear = (src: Float32Array, L: Linear, dst: Float32Array, ldo = L.n) => {
      arena.qgemm(q16, T4, L, arena.quantRows(src, T, L.k, T4, q16), dst, ldo);
    };
    /** dst += src, rows [from, T) (each sum rounded to a float, as x + 1 · h). */
    const add = (dst: Float32Array, src: Float32Array, from = 0) => arena.scaleAdd(dst.subarray(from * H), src.subarray(from * H), this.ones, T - from, H);
    const lastLayer = this.layers[this.layers.length - 1];

    for (const layer of this.layers) {
      rmsRows(x, layer.inNorm, h);
      linear(h, layer.qkv, qkv);
      // q, k: norm and rotary per head; k and v into the cache; q · s (the graph scales q and k)
      for (let t = 0; t < T; t++) {
        const pos = start + t;
        const row = t * qkvN;
        for (let i = 0; i < heads; i++) {
          const at = row + i * headDim;
          rmsNorm(qkv, at, headDim, layer.qNorm, qkv, at);
          this.rotate(qkv, at, cos, sin, t * headDim);
          for (let d = 0; d < headDim; d++) qkv[at + d] = f(qkv[at + d] * s);
        }
        for (let kv = 0; kv < kvHeads; kv++) {
          const k = row + kAt + kv * headDim;
          rmsNorm(qkv, k, headDim, layer.kNorm, qkv, k);
          this.rotate(qkv, k, cos, sin, t * headDim);
          layer.keys.set(qkv.subarray(k, k + headDim), (kv * cap + pos) * headDim);
          const v = row + vAt + kv * headDim;
          for (let d = 0; d < headDim; d++) layer.values[(kv * headDim + d) * cap + pos] = qkv[v + d];
        }
      }
      // Nothing reads the last layer's output but the prompt's last row: where the prompt goes on, its cache is all.
      if (layer === lastLayer && !last) break;
      // attention, a key/value head at a time: its keys (· s) transposed and its values as rows
      for (let kv = 0; kv < kvHeads; kv++) {
        const keys = layer.keys.subarray(kv * cap * headDim);
        for (let p = 0; p < seen; p++) for (let d = 0; d < headDim; d++) keysT[d * width + p] = f(keys[p * headDim + d] * s);
        const vals = layer.values.subarray(kv * headDim * cap);
        for (let d = 0; d < headDim; d++) for (let p = 0; p < seen; p++) values[p * headDim + d] = vals[d * cap + p];
        values.fill(0, seen * headDim, width * headDim);
        // A block of rows at a time, against the positions up to its last row's: the rest is
        // masked for all of them (causal). The same floats as with every position, bit for bit:
        // the softmax adds each position on the lane it has from position 0.
        for (let i = kv * group; i < (kv + 1) * group; i++)
          for (let t0 = 0; t0 < T4; t0 += ATTENTION_ROWS) {
            const n = Math.min(ATTENTION_ROWS, T4 - t0);
            const cols = Math.min(width, roundUp16(start + t0 + n));
            arena.sgemm(n, headDim, cols, qkv.subarray(t0 * qkvN + i * headDim), qkvN, keysT, width, scores, cols);
            for (let r = 0; r < n; r++) scores.fill(-Infinity, r * cols + Math.min(start + t0 + r + 1, cols), (r + 1) * cols);
            arena.softmax(scores, n, cols, cols);
            arena.sgemm(n, cols, headDim, scores, cols, values, headDim, attn.subarray(t0 * H + i * headDim), H);
          }
      }
      linear(attn, layer.o, h);
      add(x, h);

      rmsRows(x, layer.postNorm, h);
      const xq = arena.quantRows(h, T, H, T4, q16);
      for (let r = 0; r < T4; r += GU_ROWS) {
        const n = Math.min(GU_ROWS, T4 - r);
        arena.qgemm(q16, n, layer.gu, xq, gu, layer.gu.n, r);
        for (let t = 0; t < n; t++) arena.siluMul(gu.subarray(t * 2 * ff), ff, m.subarray((r + t) * ff));
      }
      if (layer === lastLayer) {
        // Only the prompt's last row is read: its 4 rows of the product (all the rows quantized together, as ever).
        const from = T4 - 4;
        arena.qgemm(q16, 4, layer.down, arena.quantRows(m, T, layer.down.k, T4, q16), h.subarray(from * H), H, from);
        add(x, h, from);
      } else {
        linear(m, layer.down, h);
        add(x, h);
      }
      yield;
    }
    this.length = seen;
  }

  /** Query or key head at `at` in `v`: rotary embedding of a position (its angles' `cos`, `sin` at `co`), in place. */
  private rotate(v: Float32Array, at: number, cos: Float32Array, sin: Float32Array, co: number): void {
    const half = this.shape.headDim / 2;
    const { head } = this;
    for (let d = 0; d < half; d++) {
      head[d] = f(f(v[at + d] * cos[co + d]) + f(f(-v[at + d + half]) * sin[co + d]));
      head[d + half] = f(f(v[at + d + half] * cos[co + d + half]) + f(v[at + d] * sin[co + d + half]));
    }
    v.set(head, at);
  }

  /** One step: `input` (the next position's embedding, H floats) → its hidden state, into `out`. */
  step(input: Float32Array, out: Float32Array): void {
    const { heads, kvHeads, headDim } = this.shape;
    const { H, x, h, qkv, attn, gu, m, arena, cap, cos, sin, ones } = this;
    const pos = this.length;
    if (pos >= cap) throw new Error('backbone: cache full');
    this.angles(pos);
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
      int8Linear(arena, layer.qkv, h, 1, qkv);
      for (let i = 0; i < heads; i++) {
        rmsNorm(qkv, i * headDim, headDim, layer.qNorm, qkv, i * headDim);
        this.rotate(qkv, i * headDim, cos, sin, 0);
      }
      for (let kv = 0; kv < kvHeads; kv++) {
        const k = kAt + kv * headDim;
        rmsNorm(qkv, k, headDim, layer.kNorm, qkv, k);
        this.rotate(qkv, k, cos, sin, 0);
        layer.keys.set(qkv.subarray(k, k + headDim), (kv * cap + pos) * headDim);
        for (let d = 0; d < headDim; d++) layer.values[(kv * headDim + d) * cap + pos] = qkv[vAt + kv * headDim + d];
      }
      for (let i = 0; i < heads; i++) {
        const kv = Math.floor(i / group);
        for (let d = 0; d < headDim; d++) this.q[d] = f(f(qkv[i * headDim + d] * s) * s);
        const scores = this.scores;
        arena.matvec(layer.keys, kv * cap * headDim, seen, headDim, this.q, 0, scores);
        scores.fill(-Infinity, seen, width);
        arena.softmax(scores, 1, width, width); // the padding (to 16) comes out as ~0
        arena.matvec(layer.values, kv * headDim * cap, headDim, width, scores, 0, attn, cap, i * headDim);
      }
      int8Linear(arena, layer.o, attn, 1, h);
      arena.scaleAdd(x, h, ones, 1, H);

      rmsNorm(x, 0, H, layer.postNorm, h, 0);
      int8Linear(arena, layer.gu, h, 1, gu);
      arena.siluMul(gu, layer.down.k, m);
      int8Linear(arena, layer.down, m, 1, h);
      arena.scaleAdd(x, h, ones, 1, H);
    }
    rmsNorm(x, 0, H, this.finalNorm, out, 0);
    this.length = pos + 1;
  }
}

const roundUp16 = (n: number) => Math.ceil(n / 16) * 16;
const roundUp4 = (n: number) => Math.ceil(n / 4) * 4;
