// The MOSS audio codec's streaming decoder (moss_audio_tokenizer_decode_step.onnx) run here
// rather than in ONNX Runtime. Its fp32 matrix products are about as fast as ONNX Runtime's
// (simd.ts sgemm); what this saves is the rest: attention only over the cache positions
// that hold something (a chunk starts empty, ONNX Runtime attends to the whole window), no
// 25 MB of state copied in and out at every call, and no per-node overhead (~3300 nodes).
// The attention goes a few rows at a time, each block over the keys its rows can see: a
// position sees one window of the cache, where all of a call's positions at once would be
// scored against the window plus the whole call (a fifth more at the last stage, for
// entries that are masked anyway).
//
// The same computation as the graph:
//   codes (K × 16) → Σ over the 16 quantizers of out_proj(codebook[code]) → output_proj: K × 768
//   ×4 (channels to time) → transformer 1 (4 layers, window 500)  → 768
//   ×2 → transformer 2 (2 layers, window 800)  → 768
//   ×2 → transformer 3 (2 layers, window 1200) → 768
//   ×2 → transformer 4 (4 layers, window 1600) → 240 = 120 stereo samples a position
// Each transformer: input_proj; pre-LayerNorm layers of attention (4 heads × 64, rotary
// embedding on interleaved pairs, causal within its window, over the cache) and a GELU
// feed-forward (1024), each scaled (layer scale) into the residual; output_proj.

import type { CodecSpec } from './codec';
import { readNodes, readTensors, type OnnxTensor } from './onnx';
import { SimdArena } from './simd';

const f = Math.fround;
const HEADS = 4;
const HEAD = 64;
const DIM = HEADS * HEAD;
const FF = 1024;
const LN_EPS = 1e-5;
/** Samples (per channel, 48 kHz) of one frame of codes. */
export const SAMPLES_PER_FRAME = 3840;
/** New positions whose attention is computed at once (a multiple of 4): their scores stay in the cache. */
const ATTENTION_ROWS = 16;

const roundUp = (n: number, m: number) => Math.ceil(n / m) * m;

interface Layer {
  ln1: [Float32Array, Float32Array];
  ln2: [Float32Array, Float32Array];
  scale1: Float32Array;
  scale2: Float32Array;
  inProj: Float32Array; // [DIM][3·DIM]
  outProj: Float32Array; // [DIM][DIM]
  ffn0: Float32Array; // [DIM][FF]
  ffn2: Float32Array; // [FF][DIM]
  /** Keys of the cache, transposed: [HEADS][HEAD][cap] (scaled by √(1/√HEAD), as the graph scales them) */
  keys: Float32Array;
  /** [HEADS][cap][HEAD] */
  values: Float32Array;
}

interface Stage {
  /** Positions a frame of codes becomes here. */
  rate: number;
  inDim: number;
  outDim: number;
  context: number;
  /** Cache columns: the window plus the most new positions in a call, rounded up to 16. */
  cap: number;
  inputProj: Float32Array; // [inDim][DIM]
  outputProj: Float32Array; // [DIM][outDim]
  layers: Layer[];
  /** Positions in the caches, and positions seen so far (the next one's position). */
  used: number;
  offset: number;
  invFreq: Float32Array;
}

/** A layer of one of the codec's transformers, as the model has it. */
export interface CodecLayerWeights {
  norm1Weight: Float32Array;
  norm1Bias: Float32Array;
  norm2Weight: Float32Array;
  norm2Bias: Float32Array;
  scale1: Float32Array;
  scale2: Float32Array;
  inProj: Float32Array; // [DIM][3·DIM]
  outProj: Float32Array; // [DIM][DIM]
  ffn0: Float32Array; // [DIM][FF]
  ffn2: Float32Array; // [FF][DIM]
}

/** One of the codec's four transformers. */
export interface CodecStageWeights {
  /** Positions its layers attend to. */
  context: number;
  inputProj: Float32Array; // [inDim][DIM]
  outputProj: Float32Array; // [DIM][outDim]
  layers: CodecLayerWeights[];
}

/** The codec's weights: from its ONNX graph and data (codecWeights) or from the model pack (pack.ts). */
export interface CodecWeights {
  /** The 16 quantizers: codebook [1024][8], projection [512][8] and its bias [512]. */
  codebooks: Float32Array[];
  quantProj: Float32Array[];
  quantBias: Float32Array[];
  /** [768][512], and its bias. */
  outProj: Float32Array;
  outBias: Float32Array;
  stages: CodecStageWeights[];
}

/**
 * The weights of the codec's graph (`model`) and external data (`data`), copied out of them;
 * `spec` gives the transformers' windows.
 */
export function codecWeights(model: Uint8Array, data: Uint8Array, spec: CodecSpec): CodecWeights {
  const tensors = readTensors(model);
  const nodes = readNodes(model);
  const bytesOf = (t: OnnxTensor): Uint8Array => {
    if (!t.external) return t.bytes;
    const [, offset, length] = t.external.split(':').map(Number);
    return data.subarray(offset, offset + length);
  };
  const get = (name: string) => {
    const t = tensors.get(name);
    if (!t) throw new Error(`codec: ${name} missing`);
    return { dims: t.dims, data: new Float32Array(bytesOf(t).slice().buffer) };
  };

  // The quantizers: one Conv each (8 → 512), then output_proj (512 → 768).
  const convs = nodes.filter((n) => n.op === 'Conv');
  const quant = convs.slice(0, 16);
  const last = convs[16];
  if (convs.length !== 17 || !last) throw new Error('codec: unexpected Convs');
  quant.forEach((n, q) => {
    if (n.inputs[2] !== `model.quantizer.quantizers.${q}.out_proj.bias`) throw new Error('codec: quantizers out of order');
  });

  // The transformers, from the cache description: decoder index → windows of its layers.
  const contexts = new Map<number, number[]>();
  for (const c of spec.attention_caches) {
    const list = contexts.get(c.decoder_index) ?? [];
    list[c.layer_index] = c.context;
    contexts.set(c.decoder_index, list);
  }
  const decoders = [...contexts.keys()].sort((p, q) => p - q);
  // Their MatMuls with weights, in order: input_proj, (in_proj, out_proj, ffn.0, ffn.2) per layer, output_proj.
  const matmuls = nodes.filter((n) => n.op === 'MatMul' && tensors.has(n.inputs[1])).map((n) => get(n.inputs[1]));
  const expected = decoders.reduce((s, d) => s + 2 + 4 * contexts.get(d)!.length, 0);
  if (matmuls.length !== expected) throw new Error(`codec: ${matmuls.length} MatMuls, expected ${expected}`);

  let m = 0;
  const stages = decoders.map((d): CodecStageWeights => {
    const ctx = contexts.get(d)!;
    if (ctx.some((c) => c !== ctx[0])) throw new Error('codec: windows differ within a transformer');
    const inputProj = matmuls[m++];
    const pre = `model.decoder.${d}.transformer.layers`;
    const layers = Array.from({ length: ctx.length }, (_, l): CodecLayerWeights => {
      const [inProj, outProj, ffn0, ffn2] = [matmuls[m++], matmuls[m++], matmuls[m++], matmuls[m++]];
      if (inProj.dims.join() !== `${DIM},${3 * DIM}` || ffn0.dims.join() !== `${DIM},${FF}`) throw new Error('codec: unexpected layer shapes');
      return {
        norm1Weight: get(`${pre}.${l}.norm1.weight`).data,
        norm1Bias: get(`${pre}.${l}.norm1.bias`).data,
        norm2Weight: get(`${pre}.${l}.norm2.weight`).data,
        norm2Bias: get(`${pre}.${l}.norm2.bias`).data,
        scale1: get(`${pre}.${l}.layer_scale_1.scale`).data,
        scale2: get(`${pre}.${l}.layer_scale_2.scale`).data,
        inProj: inProj.data,
        outProj: outProj.data,
        ffn0: ffn0.data,
        ffn2: ffn2.data,
      };
    });
    return { context: ctx[0], inputProj: inputProj.data, outputProj: matmuls[m++].data, layers };
  });
  return {
    codebooks: Array.from({ length: 16 }, (_, q) => get(`model.quantizer.quantizers.${q}.codebook.weight`).data),
    quantProj: quant.map((n) => get(n.inputs[1]).data),
    quantBias: quant.map((n) => get(n.inputs[2]).data),
    outProj: get(last.inputs[1]).data,
    outBias: get(last.inputs[2]).data,
    stages,
  };
}

export class MossDecoder {
  private readonly codebooks: Float32Array[]; // [1024][8] each
  private readonly quantProj: Float32Array[]; // [512][8] each (Conv weights)
  private readonly quantBias: Float32Array[];
  private readonly outProj: Float32Array; // [512][768], transposed Conv weight
  private readonly outBias: Float32Array;
  // Scratch
  private readonly z: Float32Array;
  private readonly x: Float32Array;
  private readonly h: Float32Array;
  private readonly a: Float32Array;
  private readonly qkv: Float32Array;
  private readonly scores: Float32Array;
  private readonly attn: Float32Array;
  private readonly ff: Float32Array;
  private readonly out: Float32Array;
  private readonly cos: Float32Array;
  private readonly sin: Float32Array;

  private constructor(
    private readonly arena: SimdArena,
    private readonly stages: Stage[],
    private readonly maxFrames: number,
    parts: { codebooks: Float32Array[]; quantProj: Float32Array[]; quantBias: Float32Array[]; outProj: Float32Array; outBias: Float32Array },
  ) {
    this.codebooks = parts.codebooks;
    this.quantProj = parts.quantProj;
    this.quantBias = parts.quantBias;
    this.outProj = parts.outProj;
    this.outBias = parts.outBias;
    const maxS = Math.max(...stages.map((s) => s.rate)) * maxFrames;
    const maxCap = Math.max(...stages.map((s) => s.cap));
    const maxIn = Math.max(...stages.map((s) => s.inDim));
    const maxOut = Math.max(...stages.map((s) => s.outDim));
    this.z = arena.alloc(roundUp(maxFrames, 4) * 512);
    this.x = arena.alloc(maxS * maxIn);
    this.h = arena.alloc(maxS * DIM);
    this.a = arena.alloc(maxS * DIM);
    this.qkv = arena.alloc(maxS * 3 * DIM);
    this.scores = arena.alloc(ATTENTION_ROWS * maxCap);
    this.attn = arena.alloc(maxS * DIM);
    this.ff = arena.alloc(maxS * FF);
    this.out = arena.alloc(Math.max(maxS * maxOut, roundUp(maxFrames, 4) * 768));
    this.cos = arena.alloc(maxS * (HEAD / 2));
    this.sin = arena.alloc(maxS * (HEAD / 2));
  }

  /**
   * The decoder of the codec's graph (`model`) and external weights (`data`), for calls of at
   * most `maxFrames` frames.
   */
  static load(model: Uint8Array, data: Uint8Array, spec: CodecSpec, maxFrames: number): MossDecoder {
    return MossDecoder.from(codecWeights(model, data, spec), maxFrames);
  }

  /** The decoder of `weights` (which it copies: they can go after), for calls of at most `maxFrames` frames. */
  static from(weights: CodecWeights, maxFrames: number): MossDecoder {
    if (weights.codebooks.length !== 16 || weights.quantProj.length !== 16 || weights.quantBias.length !== 16) throw new Error('codec: 16 quantizers expected');
    if (weights.outProj.length !== 768 * 512) throw new Error('codec: unexpected output projection');
    // Arena: weights, caches, scratch.
    const plan = weights.stages.map((st, i) => {
      const rate = 4 * 2 ** i;
      for (const l of st.layers)
        if (l.inProj.length !== DIM * 3 * DIM || l.outProj.length !== DIM * DIM || l.ffn0.length !== DIM * FF || l.ffn2.length !== FF * DIM) throw new Error('codec: unexpected layer shapes');
      return { rate, cap: roundUp(st.context + rate * maxFrames, 16) };
    });
    const matrixFloats = weights.stages.reduce(
      (s, st) => s + st.inputProj.length + st.outputProj.length + 8 + st.layers.reduce((n, l) => n + l.inProj.length + l.outProj.length + l.ffn0.length + l.ffn2.length + 16, 0),
      0,
    );
    const weightFloats = matrixFloats + 512 * 768 + 4 + weights.stages.reduce((s, st) => s + st.layers.length * 2 * (DIM + 4), 0);
    const cacheFloats = weights.stages.reduce((s, st, i) => s + st.layers.length * 2 * (HEADS * HEAD * plan[i].cap + 4), 0);
    const maxS = plan[plan.length - 1].rate * maxFrames;
    const maxCap = Math.max(...plan.map((p) => p.cap));
    const scratchFloats = roundUp(maxFrames, 4) * 512 + maxS * (384 + DIM * 2 + 3 * DIM + DIM + FF + 768 + HEAD) + ATTENTION_ROWS * maxCap + roundUp(maxFrames, 4) * 768 + 16 * 12;
    const arena = new SimdArena((weightFloats + cacheFloats + scratchFloats) * 4 + 64);
    const inArena = (src: Float32Array) => {
      const dst = arena.alloc(src.length);
      dst.set(src);
      return dst;
    };

    const outW = weights.outProj; // [768][512][1]
    const outProj = arena.alloc(512 * 768);
    for (let o = 0; o < 768; o++) for (let i = 0; i < 512; i++) outProj[i * 768 + o] = outW[o * 512 + i];

    // Rotary frequencies, as the graph computes them: exp(i · (1/64) · -ln(1e8)), base 1e4.
    const step = f(f(1 / HEAD) * f(-18.42068099975586));
    const stages = weights.stages.map((st, i): Stage => ({
      rate: plan[i].rate,
      inDim: st.inputProj.length / DIM,
      outDim: st.outputProj.length / DIM,
      context: st.context,
      cap: plan[i].cap,
      inputProj: inArena(st.inputProj),
      outputProj: inArena(st.outputProj),
      layers: st.layers.map((l): Layer => ({
        ln1: [l.norm1Weight.slice(), l.norm1Bias.slice()],
        ln2: [l.norm2Weight.slice(), l.norm2Bias.slice()],
        scale1: inArena(l.scale1),
        scale2: inArena(l.scale2),
        inProj: inArena(l.inProj),
        outProj: inArena(l.outProj),
        ffn0: inArena(l.ffn0),
        ffn2: inArena(l.ffn2),
        keys: arena.alloc(HEADS * HEAD * plan[i].cap),
        values: arena.alloc(HEADS * plan[i].cap * HEAD),
      })),
      used: 0,
      offset: 0,
      invFreq: Float32Array.from({ length: HEAD / 2 }, (_, k) => f(Math.exp(f(k * step)))),
    }));
    const copies = (a: Float32Array[]) => a.map((x) => x.slice());
    return new MossDecoder(arena, stages, maxFrames, {
      codebooks: copies(weights.codebooks),
      quantProj: copies(weights.quantProj),
      quantBias: copies(weights.quantBias),
      outProj,
      outBias: weights.outBias.slice(),
    });
  }

  /** A new stream (a chunk's audio): empty caches, positions from 0. */
  reset(): void {
    for (const s of this.stages) s.used = s.offset = 0;
  }

  /** The next `codes` (K × 16, frame by frame) of the stream → K × 3840 samples, mono, 48 kHz. */
  decode(codes: Int32Array): Float32Array {
    const K = codes.length / 16;
    if (!Number.isInteger(K) || K < 1 || K > this.maxFrames) throw new Error(`codec: ${K} frames (1…${this.maxFrames})`);
    const { arena, z, out } = this;
    // Quantizers: Σ_q W_q · codebook_q[code] + b_q, in the graph's order of additions.
    const K4 = roundUp(K, 4);
    z.fill(0, 0, K4 * 512);
    for (let t = 0; t < K; t++)
      for (let q = 0; q < 16; q++) {
        const e = this.codebooks[q].subarray(codes[t * 16 + q] * 8, codes[t * 16 + q] * 8 + 8);
        const W = this.quantProj[q];
        const b = this.quantBias[q];
        for (let o = 0; o < 512; o++) {
          let s = 0;
          for (let i = 0; i < 8; i++) s += W[o * 8 + i] * e[i];
          z[t * 512 + o] = f(z[t * 512 + o] + f(f(s) + b[o]));
        }
      }
    arena.sgemm(K4, 512, 768, z, 512, this.outProj, 768, out, 768);
    for (let t = 0; t < K; t++) for (let o = 0; o < 768; o++) out[t * 768 + o] = f(out[t * 768 + o] + this.outBias[o]);

    // The transformers, each fed by the previous one's output, upsampled.
    let rows = K;
    let width = 768;
    for (const stage of this.stages) {
      const factor = stage.rate / (stage === this.stages[0] ? 1 : this.stages[this.stages.indexOf(stage) - 1].rate);
      const S = rows * factor;
      const inDim = width / factor;
      if (inDim !== stage.inDim) throw new Error('codec: stage sizes');
      // channels to time: x[factor·t + j][c] = out[t][factor·c + j]
      for (let t = 0; t < rows; t++)
        for (let j = 0; j < factor; j++)
          for (let c = 0; c < inDim; c++) this.x[(factor * t + j) * inDim + c] = out[t * width + factor * c + j];
      this.transformer(stage, S);
      rows = S;
      width = stage.outDim;
    }
    // 240 = 120 stereo samples a position → mono
    const mono = new Float32Array(rows * (width / 2));
    for (let i = 0; i < mono.length; i++) mono[i] = (out[2 * i] + out[2 * i + 1]) / 2;
    return mono;
  }

  /** One transformer over S new positions in this.x; its output in this.out. */
  private transformer(stage: Stage, S: number): void {
    const { arena, x, h, a, qkv, scores, attn, ff, out, cos, sin } = this;
    arena.sgemm(S, stage.inDim, DIM, x, stage.inDim, stage.inputProj, DIM, h, DIM);
    // Rotary embedding of the new positions.
    const half = HEAD / 2;
    for (let i = 0; i < S; i++) {
      const pos = stage.offset + i;
      for (let k = 0; k < half; k++) {
        const angle = f(stage.invFreq[k] * pos);
        cos[i * half + k] = f(Math.cos(angle));
        sin[i * half + k] = f(Math.sin(angle));
      }
    }
    const s = f(Math.sqrt(f(1 / f(Math.sqrt(HEAD)))));
    const { used, context, cap } = stage;
    const L = used + S;

    for (const layer of stage.layers) {
      layerNorm(h, S, layer.ln1, a);
      arena.sgemm(S, DIM, 3 * DIM, a, DIM, layer.inProj, 3 * DIM, qkv, 3 * DIM);
      // q and k: each pair (x0, x1) rotated by its position's angle and scaled, (x0·cos − x1·sin)·s
      // and (x0·sin + x1·cos)·s; k and v into the caches at the new positions.
      arena.rotary(qkv, cos, sin, layer.keys, layer.values, S, used, cap, s);
      for (let hd = 0; hd < HEADS; hd++) {
        const keys = layer.keys.subarray(hd * HEAD * cap);
        const values = layer.values.subarray(hd * cap * HEAD);
        // Query i (position offset + i) sees keys used + i - context + 1 … used + i: a block of
        // rows is scored against the keys from its first row's window to its last row's own
        // position. From a multiple of 16: the softmax adds each key on the lane it would have
        // from key 0, and the results are those of all the keys at once, bit for bit.
        for (let i0 = 0; i0 < S; i0 += ATTENTION_ROWS) {
          const n = Math.min(ATTENTION_ROWS, S - i0);
          const from = Math.floor(Math.max(0, used + i0 - context + 1) / 16) * 16;
          const to = used + i0 + n;
          const width = roundUp(to - from, 16);
          arena.sgemm(n, HEAD, width, qkv.subarray(i0 * 3 * DIM + hd * HEAD), 3 * DIM, keys.subarray(from), cap, scores, width);
          for (let r = 0; r < n; r++) {
            const i = i0 + r;
            scores.fill(-Infinity, r * width, r * width + Math.max(0, used + i - context + 1) - from);
            scores.fill(-Infinity, r * width + used + i + 1 - from, (r + 1) * width);
          }
          arena.softmax(scores, n, width, width);
          arena.sgemm(n, to - from, HEAD, scores, width, values.subarray(from * HEAD), HEAD, attn.subarray(i0 * DIM + hd * HEAD), DIM);
        }
      }
      arena.sgemm(S, DIM, DIM, attn, DIM, layer.outProj, DIM, a, DIM);
      arena.scaleAdd(h, a, layer.scale1, S, DIM);
      layerNorm(h, S, layer.ln2, a);
      arena.sgemm(S, DIM, FF, a, DIM, layer.ffn0, FF, ff, FF);
      arena.gelu(ff, S * FF);
      arena.sgemm(S, FF, DIM, ff, FF, layer.ffn2, DIM, a, DIM);
      arena.scaleAdd(h, a, layer.scale2, S, DIM);
    }
    arena.sgemm(S, DIM, stage.outDim, h, DIM, stage.outputProj, stage.outDim, out, stage.outDim);

    // Keep the last `context` positions of the caches.
    const drop = Math.max(0, L - context);
    if (drop)
      for (const layer of stage.layers) {
        for (let r = 0; r < HEADS * HEAD; r++) layer.keys.copyWithin(r * cap, r * cap + drop, r * cap + L);
        for (let hd = 0; hd < HEADS; hd++) layer.values.copyWithin(hd * cap * HEAD, (hd * cap + drop) * HEAD, (hd * cap + L) * HEAD);
      }
    stage.used = L - drop;
    stage.offset += S;
  }
}

/** LayerNorm over DIM of each of `rows` rows of x, into out. */
function layerNorm(x: Float32Array, rows: number, [w, b]: [Float32Array, Float32Array], out: Float32Array): void {
  for (let r = 0; r < rows; r++) {
    const o = r * DIM;
    let mean = 0;
    for (let i = 0; i < DIM; i++) mean += x[o + i];
    mean /= DIM;
    let variance = 0;
    for (let i = 0; i < DIM; i++) variance += (x[o + i] - mean) ** 2;
    const inv = 1 / Math.sqrt(variance / DIM + LN_EPS);
    for (let i = 0; i < DIM; i++) out[o + i] = f(f((x[o + i] - mean) * inv) * w[i] + b[i]);
  }
}
