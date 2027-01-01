// The parts of VieNeu-TTS v3 Turbo that run outside ONNX Runtime, ported from
// vieneu/_v3_turbo_engine/onnx_runtime_lite.py (VieNeu-TTS a379529): the tied embedding
// tables and speaker projection (vieneu_v3_heads.npz), the prompt embeddings, and
// sampling. The backbone, the acoustic decoder and the codec are ONNX graphs (worker.ts).

/** What the port needs from the model's config.json. */
export interface ModelConfig {
  hidden_size: number;
  num_hidden_layers: number;
  n_vq: number;
  audio_vocab_size: number;
  audio_pad_token_id: number;
  audio_ref_slot_token_id: number;
  text_vocab_size: number;
  text_prompt_start_token_id: number;
  text_prompt_end_token_id: number;
  speech_generation_start_token_id: number;
  speech_generation_end_token_id: number;
  default_style_token_id: number;
  local_num_attention_heads: number;
  local_num_hidden_layers: number;
}

/** A preset voice (voices_v3_turbo.json): the x-vector anchor and reference audio codes. */
export interface VoicePreset {
  speaker_emb: number[];
  codes: number[][];
}

// ── vieneu_v3_heads.npz ─────────────────────────────────────────────────────────────

export interface NpyArray {
  data: Float32Array;
  shape: number[];
}

/** The float32 arrays of an uncompressed .npz (numpy.savez), by name without ".npy". */
export function readNpz(buf: ArrayBuffer): Map<string, NpyArray> {
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);
  const text = new TextDecoder();
  // End of central directory: the last 22+ bytes.
  let eocd = buf.byteLength - 22;
  while (eocd >= 0 && view.getUint32(eocd, true) !== 0x06054b50) eocd--;
  if (eocd < 0) throw new Error('npz: not a zip file');
  const count = view.getUint16(eocd + 10, true);
  let at = view.getUint32(eocd + 16, true);
  const out = new Map<string, NpyArray>();
  for (let n = 0; n < count; n++) {
    if (view.getUint32(at, true) !== 0x02014b50) throw new Error('npz: bad central directory');
    const method = view.getUint16(at + 10, true);
    let size = view.getUint32(at + 20, true);
    const nameLen = view.getUint16(at + 28, true);
    const extraLen = view.getUint16(at + 30, true);
    const commentLen = view.getUint16(at + 32, true);
    let local = view.getUint32(at + 42, true);
    const name = text.decode(bytes.subarray(at + 46, at + 46 + nameLen));
    // numpy writes zip64 entries: the real sizes and offset sit in the extra field.
    for (let e = at + 46 + nameLen, end = e + extraLen; e + 4 <= end; ) {
      const id = view.getUint16(e, true);
      const len = view.getUint16(e + 2, true);
      if (id === 0x0001) {
        let f = e + 4;
        if (view.getUint32(at + 24, true) === 0xffffffff) f += 8; // uncompressed size
        if (size === 0xffffffff) {
          size = Number(view.getBigUint64(f, true));
          f += 8;
        }
        if (local === 0xffffffff) local = Number(view.getBigUint64(f, true));
      }
      e += 4 + len;
    }
    at += 46 + nameLen + extraLen + commentLen;
    if (method !== 0) throw new Error(`npz: ${name} is compressed`);
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    out.set(name.replace(/\.npy$/, ''), readNpy(buf, start, size));
  }
  return out;
}

function readNpy(buf: ArrayBuffer, start: number, size: number): NpyArray {
  const view = new DataView(buf, start);
  const major = view.getUint8(6);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const dataAt = (major === 1 ? 10 : 12) + headerLen;
  const header = new TextDecoder().decode(new Uint8Array(buf, start + dataAt - headerLen, headerLen));
  if (!/'descr':\s*'<f4'/.test(header) || /'fortran_order':\s*True/.test(header)) throw new Error(`npy: unsupported ${header}`);
  const shapeText = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? '';
  const shape = shapeText.split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  const offset = start + dataAt;
  const length = (size - dataAt) / 4;
  // A Float32Array view needs a 4-byte aligned offset; otherwise copy.
  const data = offset % 4 === 0 ? new Float32Array(buf, offset, length) : new Float32Array(buf.slice(offset, offset + length * 4));
  return { data, shape };
}

/**
 * Rows of an embedding table, as stored: float32, or int8 with a scale per row (a quarter of
 * the memory, and of the reading for each frame's logits: simd.ts matvec8). The int8 rows'
 * error (~46 dB SNR at the backbone's input) is well under the noise of the backbone's own
 * int8 quantization of its input (~31 dB); the codes' sampling distributions move by 0.3%
 * (median total variation).
 */
export class EmbeddingRows {
  private constructor(
    /** Floats of a row. */
    readonly H: number,
    readonly floats: Float32Array | null,
    readonly int8: Int8Array | null,
    readonly scales: Float32Array | null,
    /** Each int8 row's sum of values, if asked for (simd.ts matvec8 with relaxed SIMD). */
    readonly sums: Int32Array | null = null,
  ) {}

  static float(data: Float32Array, H: number): EmbeddingRows {
    return new EmbeddingRows(H, data, null, null);
  }

  /**
   * `data` (rows of H floats) as int8, each row by its largest magnitude / 127. With
   * `alloc32`, each row's sum of int8 values too (into an array from it).
   */
  static int8(
    data: Float32Array,
    H: number,
    alloc8: (n: number) => Int8Array = (n) => new Int8Array(n),
    alloc: (n: number) => Float32Array = (n) => new Float32Array(n),
    alloc32?: (n: number) => Int32Array,
  ): EmbeddingRows {
    const rows = data.length / H;
    const q = alloc8(data.length);
    const scales = alloc(rows);
    const sums = alloc32?.(rows) ?? null;
    for (let r = 0; r < rows; r++) {
      let max = 0;
      for (let i = r * H; i < (r + 1) * H; i++) max = Math.max(max, Math.abs(data[i]));
      const scale = Math.fround(max / 127) || 1;
      scales[r] = scale;
      let sum = 0;
      for (let i = r * H; i < (r + 1) * H; i++) sum += q[i] = Math.round(data[i] / scale);
      if (sums) sums[r] = sum;
    }
    return new EmbeddingRows(H, null, q, scales, sums);
  }

  /**
   * Rows already quantized as int8() quantizes them (`q`, and each row's `scales`: the model
   * pack holds the audio table this way, pack.ts), copied into arrays from the allocators.
   * With `alloc32`, each row's sum too.
   */
  static quantized(
    q: Int8Array,
    scales: Float32Array,
    H: number,
    alloc8: (n: number) => Int8Array = (n) => new Int8Array(n),
    alloc: (n: number) => Float32Array = (n) => new Float32Array(n),
    alloc32?: (n: number) => Int32Array,
  ): EmbeddingRows {
    const rows = scales.length;
    if (q.length !== rows * H) throw new Error('heads: int8 rows and scales differ in number');
    const int8 = alloc8(q.length);
    int8.set(q);
    const s = alloc(rows);
    s.set(scales);
    const sums = alloc32?.(rows) ?? null;
    if (sums)
      for (let r = 0; r < rows; r++) {
        let sum = 0;
        for (let i = r * H; i < (r + 1) * H; i++) sum += q[i];
        sums[r] = sum;
      }
    return new EmbeddingRows(H, null, int8, s, sums);
  }

  /** out[off…] += row r */
  add(r: number, out: Float32Array, off: number): void {
    const { H } = this;
    if (this.floats) {
      for (let i = 0, b = r * H; i < H; i++) out[off + i] += this.floats[b + i];
      return;
    }
    const q = this.int8!;
    const s = this.scales![r];
    for (let i = 0, b = r * H; i < H; i++) out[off + i] += q[b + i] * s;
  }

  /** out[off…] = row r */
  get(r: number, out: Float32Array, off = 0): void {
    out.fill(0, off, off + this.H);
    this.add(r, out, off);
  }
}

export interface Heads {
  /** (text_vocab, H) */
  textEmb: Float32Array;
  /** (n_vq · audio_vocab) rows of H */
  audioEmb: EmbeddingRows;
  /** Speaker projection: Linear (H × 192) then LayerNorm. */
  xvecW: Float32Array;
  xvecB: Float32Array;
  lnW: Float32Array;
  lnB: Float32Array;
  lnEps: number;
}

/**
 * The heads, each array copied into one from `alloc` (e.g. a SimdArena's), so the npz
 * buffer can be let go; the audio table as int8 if `alloc8` is given (into arrays from it).
 */
export function headsFromNpz(
  arrays: Map<string, NpyArray>,
  alloc: (length: number) => Float32Array = (n) => new Float32Array(n),
  alloc8?: (length: number) => Int8Array,
  alloc32?: (length: number) => Int32Array,
): Heads {
  const get = (name: string) => {
    const a = arrays.get(name);
    if (!a) throw new Error(`heads: ${name} missing`);
    const copy = alloc(a.data.length);
    copy.set(a.data);
    return copy;
  };
  const audio = arrays.get('audio_emb');
  if (!audio) throw new Error('heads: audio_emb missing');
  const H = audio.shape[audio.shape.length - 1];
  return headsOf(get, alloc8 ? EmbeddingRows.int8(audio.data, H, alloc8, alloc, alloc32) : EmbeddingRows.float(get('audio_emb'), H));
}

/** The heads from the audio table and the other arrays, each by its name in vieneu_v3_heads.npz. */
export function headsOf(get: (name: string) => Float32Array, audioEmb: EmbeddingRows): Heads {
  return {
    textEmb: get('text_emb'),
    audioEmb,
    xvecW: get('xvec_w'),
    xvecB: get('xvec_b'),
    lnW: get('xvec_ln_w'),
    lnB: get('xvec_ln_b'),
    lnEps: get('xvec_ln_eps')[0],
  };
}

// ── Prompt ──────────────────────────────────────────────────────────────────────────

/** The voice's anchor, added to every input row: LayerNorm(W · speaker_emb + b). */
export function speakerAnchor(heads: Heads, speakerEmb: ArrayLike<number>): Float32Array {
  const H = heads.xvecB.length;
  const D = speakerEmb.length;
  const v = new Float32Array(H);
  for (let i = 0; i < H; i++) {
    let s = heads.xvecB[i];
    for (let j = 0, o = i * D; j < D; j++) s += heads.xvecW[o + j] * speakerEmb[j];
    v[i] = s;
  }
  let mean = 0;
  for (let i = 0; i < H; i++) mean += v[i];
  mean /= H;
  let variance = 0;
  for (let i = 0; i < H; i++) variance += (v[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(variance / H + heads.lnEps);
  for (let i = 0; i < H; i++) v[i] = (v[i] - mean) * inv * heads.lnW[i] + heads.lnB[i];
  return v;
}

/** Input rows: a text token plus, for audio slots, the sum of its 16 codes' embeddings. */
export class Embedder {
  readonly H: number;

  constructor(
    readonly cfg: ModelConfig,
    readonly heads: Heads,
    readonly anchor: Float32Array,
  ) {
    this.H = cfg.hidden_size;
  }

  /** text_emb[text] + Σ audio_emb[ch][codes[ch]] (padding skipped) + anchor, at out[off]. */
  row(text: number, codes: ArrayLike<number> | null, out: Float32Array, off: number): void {
    const { H } = this;
    const { textEmb, audioEmb } = this.heads;
    const tb = text * H;
    for (let i = 0; i < H; i++) out[off + i] = textEmb[tb + i] + this.anchor[i];
    if (!codes) return;
    const VA = this.cfg.audio_vocab_size;
    for (let ch = 0; ch < this.cfg.n_vq; ch++) {
      const code = codes[ch];
      if (code === this.cfg.audio_pad_token_id) continue;
      audioEmb.add(ch * VA + code, out, off);
    }
  }

  /** The prompt: [style, <start>, phonemes…, <end>] then the voice's reference frames. (T × H) */
  prompt(phonemeIds: number[], refCodes: number[][]): { data: Float32Array; length: number } {
    const c = this.cfg;
    const textIds = [c.default_style_token_id, c.text_prompt_start_token_id, ...phonemeIds, c.text_prompt_end_token_id];
    const length = textIds.length + refCodes.length;
    const data = new Float32Array(length * this.H);
    textIds.forEach((id, r) => this.row(id, null, data, r * this.H));
    refCodes.forEach((codes, r) => this.row(c.audio_ref_slot_token_id, codes, data, (textIds.length + r) * this.H));
    return { data, length };
  }
}

/** out[r] = vec[vo…vo+H) · table[base + r·H …] for `rows` rows: logits against tied embeddings. */
export function matvec(table: Float32Array, base: number, rows: number, H: number, vec: Float32Array, vo: number, out: Float32Array): void {
  for (let r = 0; r < rows; r++) {
    const o = base + r * H;
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    for (let i = 0; i < H; i += 4) {
      s0 += vec[vo + i] * table[o + i];
      s1 += vec[vo + i + 1] * table[o + i + 1];
      s2 += vec[vo + i + 2] * table[o + i + 2];
      s3 += vec[vo + i + 3] * table[o + i + 3];
    }
    out[r] = s0 + s1 + s2 + s3;
  }
}

// ── Sampling (OnnxV3LiteEngine._sample, rep_history.RepetitionHistory) ─────────────

export interface Sampling {
  temperature: number;
  topK: number;
  topP: number;
  repetitionPenalty: number;
  /** Frames a code stays penalized after it was used. */
  repetitionWindow: number;
}

/** The server's defaults. */
export const SAMPLING: Sampling = { temperature: 0.8, topK: 25, topP: 0.95, repetitionPenalty: 1.2, repetitionWindow: 64 };

/** The codes one codebook used in the last `window` frames. */
export class RepetitionWindow {
  readonly seen = new Map<number, number>();
  private readonly order: number[] = [];

  constructor(private readonly window: number) {}

  add(code: number): void {
    this.seen.set(code, (this.seen.get(code) ?? 0) + 1);
    if (this.window <= 0) return;
    this.order.push(code);
    if (this.order.length > this.window) {
      const old = this.order.shift()!;
      const n = this.seen.get(old)!;
      if (n <= 1) this.seen.delete(old);
      else this.seen.set(old, n - 1);
    }
  }
}

/**
 * One code from `logits` (modified in place): repetition penalty on the codes in `history`,
 * then temperature, top-k, top-p.
 */
export function sample(logits: Float32Array, history: RepetitionWindow | null, s: Sampling, random: () => number = Math.random): number {
  if (history && s.repetitionPenalty !== 1) {
    for (const code of history.seen.keys()) {
      const l = logits[code];
      logits[code] = l < 0 ? l * s.repetitionPenalty : l / s.repetitionPenalty;
    }
  }
  if (!(s.temperature > 0)) {
    let best = 0;
    for (let v = 1; v < logits.length; v++) if (logits[v] > logits[best]) best = v;
    return best;
  }
  // The k largest, in descending order (k is small: insertion into a sorted list).
  const k = s.topK > 0 && s.topK < logits.length ? s.topK : logits.length;
  const idx: number[] = [];
  const val: number[] = [];
  for (let v = 0; v < logits.length; v++) {
    const x = logits[v];
    if (idx.length === k && x <= val[k - 1]) continue;
    let p = idx.length < k ? idx.length : k - 1;
    if (idx.length < k) {
      idx.push(v);
      val.push(x);
    }
    while (p > 0 && val[p - 1] < x) {
      val[p] = val[p - 1];
      idx[p] = idx[p - 1];
      p--;
    }
    val[p] = x;
    idx[p] = v;
  }
  const max = val[0] / s.temperature;
  const prob = val.map((x) => Math.exp(x / s.temperature - max));
  const sum = prob.reduce((a, b) => a + b, 0);
  // Nucleus: keep a candidate while the mass before it is under top_p.
  let before = 0;
  let kept = 0;
  for (let i = 0; i < prob.length; i++) {
    const p = prob[i] / sum;
    prob[i] = s.topP < 1 && before >= s.topP ? 0 : p;
    before += p;
    kept += prob[i];
  }
  let r = random() * kept;
  for (let i = 0; i < prob.length; i++) {
    r -= prob[i];
    if (r < 0) return idx[i];
  }
  return idx[0];
}
