// The model pack: what the library downloads rather than the models' own files (files.ts),
// about half their size, made from them by scripts/pack-model.mjs (packer.ts).
//
// The published files are ONNX graphs with their weights, a NumPy archive and sea-g2p's
// dictionary: 272 MB. Much of that is never read, or can be told from the rest:
// - the heads' audio table is float32 and the model reads it as int8 rows (model.ts
//   EmbeddingRows): the pack holds the int8 rows, a quarter of it;
// - the dictionary's offsets and ids follow from its strings, and its Thai and Indonesian
//   tables are not used here (seap.ts);
// - the graphs themselves (2 MB, ~3000 nodes each) are only read for the names of their
//   weights;
// - the codec's float32 weights carry more digits than 16-bit audio can show: the packer
//   rounds them (packer.ts), and their zero bytes pack to nothing.
// What is left is the int8 weights, which only deflate a fifth smaller: they are most of
// the pack.
//
// A part of the pack is a gzip stream (the browser's DecompressionStream inflates it and
// checks its CRC) of:
//   "VNP1", the header's length (uint32), the header (JSON), then each tensor's bytes in turn.
// The header names the part's group (dictionary, heads, backbone, acoustic, codec; a group
// may take several parts, cut between tensors to keep every file under a size any host
// serves), its tensors as [name, type, dims], and what else the group needs (`meta`). int8
// and uint8 tensors are stored as they are, and read in place. float32 and uint32 tensors
// are stored a byte plane at a time (every value's first byte, then every second byte…),
// which deflate packs better: bytes that are zero in every value, the floats' exponents.

import type { AcousticWeights } from './acoustic';
import type { BackboneLayerWeights, BackboneWeights } from './backbone';
import type { Int8Weights } from './layers';
import { EmbeddingRows, headsOf, type Heads, type NpyArray } from './model';
import type { CodecLayerWeights, CodecStageWeights, CodecWeights } from './moss';
import { decodeDictionary, type DictionaryStreams } from './seap';

/** The groups of the pack: what each part's tensors belong to. */
export type PackGroupName = 'dictionary' | 'heads' | 'backbone' | 'acoustic' | 'codec';

type TensorType = 'i8' | 'u8' | 'f32' | 'u32';
type TensorData = Int8Array | Uint8Array | Float32Array | Uint32Array;

/** A tensor to write: its type is its array's. */
export interface PackTensor {
  name: string;
  data: TensorData;
  /** Default: one dimension, the array's length. */
  dims?: number[];
}

interface Header {
  group: PackGroupName;
  meta?: Record<string, unknown>;
  tensors: Array<[name: string, type: TensorType, dims: number[]]>;
}

/**
 * A part of the pack that cannot be had or is not what it should be (missing on its host,
 * not a gzip stream, damaged, of another make): what it holds is then read from the models'
 * own files (worker.ts).
 */
export class BadPart extends Error {}

const MAGIC = [0x56, 0x4e, 0x50, 0x31]; // "VNP1"
const WIDTH: Record<TensorType, number> = { i8: 1, u8: 1, f32: 4, u32: 4 };

const typeOf = (data: TensorData): TensorType => (data instanceof Int8Array ? 'i8' : data instanceof Uint8Array ? 'u8' : data instanceof Float32Array ? 'f32' : 'u32');
const count = (dims: number[]) => dims.reduce((a, b) => a * b, 1);
const bytesOf = (a: ArrayBufferView) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

/** The bytes of 4-byte values, a plane at a time: every first byte, then every second… (into `out`). */
function toPlanes(values: Uint8Array, out: Uint8Array): void {
  const n = values.length / 4;
  for (let p = 0; p < 4; p++) for (let i = 0, at = p * n; i < n; i++) out[at + i] = values[4 * i + p];
}

/** toPlanes undone. */
function fromPlanes(planes: Uint8Array, out: Uint8Array): void {
  const n = planes.length / 4;
  for (let p = 0; p < 4; p++) for (let i = 0, at = p * n; i < n; i++) out[4 * i + p] = planes[at + i];
}

/** The bytes a tensor takes in a part (what the packer deflates to learn its size). */
export function storedBytes(t: PackTensor): Uint8Array {
  const raw = bytesOf(t.data);
  if (WIDTH[typeOf(t.data)] === 1) return raw;
  const out = new Uint8Array(raw.length);
  toPlanes(raw, out);
  return out;
}

/** A part of `group` holding `tensors` (not deflated yet); `meta` goes with a group's first part. */
export function writePart(group: PackGroupName, tensors: PackTensor[], meta?: Record<string, unknown>): Uint8Array {
  const header: Header = { group, ...(meta ? { meta } : {}), tensors: tensors.map((t) => [t.name, typeOf(t.data), t.dims ?? [t.data.length]]) };
  for (const [i, t] of tensors.entries()) if (count(header.tensors[i][2]) !== t.data.length) throw new Error(`pack: ${t.name} has ${t.data.length} values, not its dimensions'`);
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.length + tensors.reduce((n, t) => n + t.data.byteLength, 0));
  out.set(MAGIC);
  new DataView(out.buffer).setUint32(4, json.length, true);
  out.set(json, 8);
  let at = 8 + json.length;
  for (const t of tensors) {
    out.set(storedBytes(t), at);
    at += t.data.byteLength;
  }
  return out;
}

/** The tensors of a group, from its parts (inflated). */
export class PackGroup {
  /** What the group needs besides its tensors (its first part's). */
  readonly meta: Record<string, unknown> = {};
  private readonly tensors = new Map<string, { type: TensorType; dims: number[]; bytes: Uint8Array }>();

  /** `parts`: the group's, in order, each inflated; int8 and uint8 tensors stay where they are in them. */
  constructor(
    readonly name: PackGroupName,
    parts: Uint8Array[],
  ) {
    for (const part of parts) {
      if (part.length < 8 || MAGIC.some((b, i) => part[i] !== b)) throw new BadPart('not a part of the model pack');
      const length = new DataView(part.buffer, part.byteOffset, part.byteLength).getUint32(4, true);
      if (8 + length > part.length) throw new BadPart('part cut short');
      let header: Header;
      try {
        header = JSON.parse(new TextDecoder().decode(part.subarray(8, 8 + length))) as Header;
        const known = (type: unknown) => typeof type === 'string' && Object.prototype.hasOwnProperty.call(WIDTH, type);
        const sizes = (dims: unknown) => Array.isArray(dims) && dims.every((d) => Number.isSafeInteger(d) && d >= 0);
        if (!Array.isArray(header.tensors) || header.tensors.some((t) => !Array.isArray(t) || typeof t[0] !== 'string' || !known(t[1]) || !sizes(t[2]))) throw new Error('tensors');
      } catch {
        throw new BadPart('unreadable header');
      }
      if (header.group !== name) throw new BadPart(`a part of ${String(header.group)}, not of ${name}`);
      Object.assign(this.meta, header.meta);
      let at = 8 + length;
      for (const [tensor, type, dims] of header.tensors) {
        const bytes = count(dims) * WIDTH[type];
        if (!(at + bytes <= part.length)) throw new BadPart('part cut short');
        this.tensors.set(tensor, { type, dims, bytes: part.subarray(at, at + bytes) });
        at += bytes;
      }
      if (at !== part.length) throw new BadPart('part cut short');
    }
  }

  private get(name: string, type: TensorType): Uint8Array {
    const t = this.tensors.get(name);
    if (!t || t.type !== type) throw new BadPart(`no ${type} tensor ${name} in ${this.name}`);
    return t.bytes;
  }

  /** The dimensions of a tensor. */
  dims(name: string): number[] {
    const t = this.tensors.get(name);
    if (!t) throw new BadPart(`no tensor ${name} in ${this.name}`);
    return t.dims;
  }

  /** An int8 tensor, where it is in its part (no copy). */
  i8(name: string): Int8Array {
    const b = this.get(name, 'i8');
    return new Int8Array(b.buffer, b.byteOffset, b.length);
  }

  /** A uint8 tensor, where it is in its part (no copy). */
  u8(name: string): Uint8Array {
    return this.get(name, 'u8');
  }

  /** A float32 tensor: a new array. */
  f32(name: string): Float32Array {
    const planes = this.get(name, 'f32');
    const out = new Float32Array(planes.length / 4);
    fromPlanes(planes, bytesOf(out));
    return out;
  }

  /** A uint32 tensor: a new array. */
  u32(name: string): Uint32Array {
    const planes = this.get(name, 'u32');
    const out = new Uint32Array(planes.length / 4);
    fromPlanes(planes, bytesOf(out));
    return out;
  }
}

// ── Each group's tensors, and back ────────────────────────────────────────────────────

/** An int8 matrix and its column scales, as two tensors. */
const matrixTensors = (name: string, m: Int8Weights): PackTensor[] => [
  { name, data: m.w, dims: [m.k, m.n] },
  { name: `${name}.scale`, data: m.scale },
];

function matrixOf(g: PackGroup, name: string): Int8Weights {
  const [k, n] = g.dims(name);
  return { w: g.i8(name), k, n, scale: g.f32(`${name}.scale`) };
}

const BACKBONE_MATRICES = ['q', 'k', 'v', 'o', 'gate', 'up', 'down'] as const;
const BACKBONE_NORMS = { inNorm: 'in_norm', qNorm: 'q_norm', kNorm: 'k_norm', postNorm: 'post_norm' } as const;
const entries = Object.entries as <K extends string, V>(o: Record<K, V>) => Array<[K, V]>;

export function backboneTensors(w: BackboneWeights): PackTensor[] {
  return [
    { name: 'norm', data: w.finalNorm },
    { name: 'inv_freq', data: w.invFreq },
    ...w.layers.flatMap((layer, i) => [
      ...entries(BACKBONE_NORMS).map(([key, name]) => ({ name: `layers.${i}.${name}`, data: layer[key] })),
      ...BACKBONE_MATRICES.flatMap((m) => matrixTensors(`layers.${i}.${m}`, layer[m])),
    ]),
  ];
}

/** The backbone's weights; its int8 matrices are views of the group's parts. */
export function backboneFromPack(g: PackGroup, layers: number): BackboneWeights {
  return {
    layers: Array.from({ length: layers }, (_, i) => {
      const layer = {} as BackboneLayerWeights;
      for (const m of BACKBONE_MATRICES) layer[m] = matrixOf(g, `layers.${i}.${m}`);
      for (const [key, name] of entries(BACKBONE_NORMS)) layer[key] = g.f32(`layers.${i}.${name}`);
      return layer;
    }),
    finalNorm: g.f32('norm'),
    invFreq: g.f32('inv_freq'),
  };
}

const ACOUSTIC_MATRICES = ['qkv', 'o', 'gate', 'up', 'down'] as const;
const ACOUSTIC_FLOATS = { positions: 'positions', norm1: 'norm1', qNorm: 'q_norm', kNorm: 'k_norm', norm2: 'norm2', finalNorm: 'final_norm' } as const;

export function acousticTensors(w: AcousticWeights): PackTensor[] {
  return [...entries(ACOUSTIC_FLOATS).map(([key, name]) => ({ name, data: w[key] })), ...ACOUSTIC_MATRICES.flatMap((m) => matrixTensors(m, w[m]))];
}

/** The acoustic decoder's weights; its int8 matrices are views of the group's parts. */
export function acousticFromPack(g: PackGroup): AcousticWeights {
  const w = {} as AcousticWeights;
  for (const m of ACOUSTIC_MATRICES) w[m] = matrixOf(g, m);
  for (const [key, name] of entries(ACOUSTIC_FLOATS)) w[key] = g.f32(name);
  return w;
}

const CODEC_LAYER = {
  norm1Weight: 'norm1_weight',
  norm1Bias: 'norm1_bias',
  norm2Weight: 'norm2_weight',
  norm2Bias: 'norm2_bias',
  scale1: 'scale1',
  scale2: 'scale2',
  inProj: 'in_proj',
  outProj: 'out_proj',
  ffn0: 'ffn0',
  ffn2: 'ffn2',
} as const;

/** The codec's tensors, and its `meta`: each transformer's window and layers. */
export function codecTensors(w: CodecWeights): { tensors: PackTensor[]; meta: Record<string, unknown> } {
  const tensors: PackTensor[] = [
    ...w.codebooks.flatMap((codebook, q) => [
      { name: `quantizers.${q}.codebook`, data: codebook },
      { name: `quantizers.${q}.proj`, data: w.quantProj[q] },
      { name: `quantizers.${q}.bias`, data: w.quantBias[q] },
    ]),
    { name: 'out_proj', data: w.outProj },
    { name: 'out_bias', data: w.outBias },
    ...w.stages.flatMap((stage, s) => [
      { name: `stages.${s}.input_proj`, data: stage.inputProj },
      { name: `stages.${s}.output_proj`, data: stage.outputProj },
      ...stage.layers.flatMap((layer, l) => entries(CODEC_LAYER).map(([key, name]) => ({ name: `stages.${s}.layers.${l}.${name}`, data: layer[key] }))),
    ]),
  ];
  return { tensors, meta: { stages: w.stages.map((s) => ({ context: s.context, layers: s.layers.length })) } };
}

export function codecFromPack(g: PackGroup): CodecWeights {
  const stages = g.meta.stages as Array<{ context: number; layers: number }> | undefined;
  if (!Array.isArray(stages)) throw new BadPart('the codec has no stages');
  const quantizers = Array.from({ length: 16 }, (_, q) => q);
  return {
    codebooks: quantizers.map((q) => g.f32(`quantizers.${q}.codebook`)),
    quantProj: quantizers.map((q) => g.f32(`quantizers.${q}.proj`)),
    quantBias: quantizers.map((q) => g.f32(`quantizers.${q}.bias`)),
    outProj: g.f32('out_proj'),
    outBias: g.f32('out_bias'),
    stages: stages.map((stage, s): CodecStageWeights => ({
      context: stage.context,
      inputProj: g.f32(`stages.${s}.input_proj`),
      outputProj: g.f32(`stages.${s}.output_proj`),
      layers: Array.from({ length: stage.layers }, (_, l) => {
        const layer = {} as CodecLayerWeights;
        for (const [key, name] of entries(CODEC_LAYER)) layer[key] = g.f32(`stages.${s}.layers.${l}.${name}`);
        return layer;
      }),
    })),
  };
}

/** The heads' float arrays, by their names in vieneu_v3_heads.npz. */
const HEADS_FLOATS = ['text_emb', 'xvec_w', 'xvec_b', 'xvec_ln_w', 'xvec_ln_b', 'xvec_ln_eps'] as const;

/**
 * The heads' tensors from the arrays of vieneu_v3_heads.npz: the audio table as the int8
 * rows the model reads it as (EmbeddingRows.int8, computed here once rather than at each
 * load), the rest as it is.
 */
export function headsTensors(arrays: Map<string, NpyArray>): PackTensor[] {
  const audio = arrays.get('audio_emb');
  if (!audio) throw new Error('heads: audio_emb missing');
  const H = audio.shape[audio.shape.length - 1];
  const rows = EmbeddingRows.int8(audio.data, H);
  return [
    ...HEADS_FLOATS.map((name) => {
      const a = arrays.get(name);
      if (!a) throw new Error(`heads: ${name} missing`);
      return { name, data: a.data, dims: a.shape.length ? a.shape : [1] };
    }),
    { name: 'audio_emb', data: rows.int8!, dims: [audio.data.length / H, H] },
    { name: 'audio_emb.scale', data: rows.scales! },
  ];
}

/** Bytes of the heads once in a SimdArena (headsFromPack's arrays, each 16-aligned). */
export function headsBytes(g: PackGroup): number {
  const [rows, H] = g.dims('audio_emb');
  return HEADS_FLOATS.reduce((n, name) => n + count(g.dims(name)) * 4 + 16, 0) + rows * H + rows * 8 + 48;
}

/** The heads, each array copied into one from the allocators (a SimdArena's): the parts can go. */
export function headsFromPack(g: PackGroup, alloc: (n: number) => Float32Array, alloc8: (n: number) => Int8Array, alloc32?: (n: number) => Int32Array): Heads {
  const copy = (name: string) => {
    const a = g.f32(name);
    const out = alloc(a.length);
    out.set(a);
    return out;
  };
  const H = g.dims('audio_emb')[1];
  return headsOf(copy, EmbeddingRows.quantized(g.i8('audio_emb'), g.f32('audio_emb.scale'), H, alloc8, alloc, alloc32));
}

export function dictionaryTensors(s: DictionaryStreams): { tensors: PackTensor[]; meta: Record<string, unknown> } {
  return {
    tensors: [
      { name: 'flags', data: s.flags },
      { name: 'word_prefix', data: s.wordPrefix },
      { name: 'word_rest', data: s.wordRest },
      { name: 'phoneme_prefix', data: s.phonemePrefix },
      { name: 'phoneme_rest', data: s.phonemeRest },
      { name: 'seen', data: s.seen },
      { name: 'common_ids', data: s.commonIds },
      { name: 'common_new', data: s.commonNew },
    ],
    meta: { strings: s.strings, poolBytes: s.poolBytes, merged: s.merged, common: s.common },
  };
}

/** sea-g2p's dictionary (a sea_g2p.bin without the languages the library does not read), rebuilt. */
export function dictionaryFromPack(g: PackGroup): Uint8Array {
  const size = (key: string) => {
    const v = g.meta[key];
    if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) throw new BadPart(`the dictionary has no ${key}`);
    return v;
  };
  const streams: DictionaryStreams = {
    strings: size('strings'),
    poolBytes: size('poolBytes'),
    merged: size('merged'),
    common: size('common'),
    flags: g.u8('flags'),
    wordPrefix: g.u8('word_prefix'),
    wordRest: g.u8('word_rest'),
    phonemePrefix: g.u8('phoneme_prefix'),
    phonemeRest: g.u8('phoneme_rest'),
    seen: g.u32('seen'),
    commonIds: g.u32('common_ids'),
    commonNew: g.u8('common_new'),
  };
  try {
    return decodeDictionary(streams);
  } catch (err) {
    throw new BadPart(err instanceof Error ? err.message : String(err));
  }
}

// ── Inflating a part ──────────────────────────────────────────────────────────────────

/** Whether this browser can inflate the pack's parts (Chrome 80, Firefox 113, Safari 16.4 and later). */
export const canInflate = (): boolean => typeof DecompressionStream === 'function';

/** A part's stream that stopped before its end, fine until there: a download that broke, not a bad part. */
export class CutShort extends Error {
  constructor(
    readonly received: number,
    readonly size: number,
  ) {
    super(`part cut short (${received}/${size} bytes)`);
  }
}

/** A gzip stream's first bytes. */
const GZIP = [0x1f, 0x8b];

/**
 * A part inflated: `body` (its gzip stream of `size` bytes, as it downloads or from the
 * cache) into `rawSize` bytes. `onBytes` is told of the stream's bytes as they come (the
 * download's progress). Rejects
 * - with BadPart if the bytes are not that part's: not gzip (a host's page for a missing
 *   file), damaged (gzip's own check), or of another size;
 * - with CutShort if they stop before `size`, and were fine until there;
 * - with the stream's own error if reading it failed (the connection broke).
 */
export async function inflate(body: ReadableStream<Uint8Array>, size: number, rawSize: number, onBytes?: (bytes: number) => void): Promise<Uint8Array> {
  const gunzip = new DecompressionStream('gzip');
  const writer = gunzip.writable.getWriter();
  const reader = gunzip.readable.getReader();
  const source = body.getReader();
  let received = 0;
  /** Why the feeding stopped, if not at the stream's end. */
  let failure: unknown = null;
  const fed = (async () => {
    while (!failure) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await source.read();
      } catch (error) {
        failure = error ?? new Error('pack: the stream broke');
        break;
      }
      if (chunk.done) break;
      const bytes = chunk.value;
      for (let i = 0; i < bytes.length && received + i < GZIP.length; i++) if (bytes[i] !== GZIP[received + i]) failure = new BadPart('not a part of the model pack');
      if (failure) break;
      received += bytes.length;
      onBytes?.(bytes.length);
      // Each write waits for its bytes to be inflated: damaged ones fail it.
      await writer.write(bytes as Uint8Array<ArrayBuffer>).catch(() => (failure = new BadPart('part damaged')));
    }
    if (!failure && received < size) failure = new CutShort(received, size);
    if (failure) {
      await writer.abort(failure).catch(() => undefined);
      await source.cancel().catch(() => undefined);
    } else await writer.close().catch(() => (failure = new BadPart('part damaged')));
  })();

  const out = new Uint8Array(rawSize);
  let at = 0;
  let wrong: BadPart | null = null;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (at + value.length > rawSize) throw new BadPart('part larger than expected');
      out.set(value, at);
      at += value.length;
    }
  } catch (error) {
    // The feeding knows why, unless it is the size.
    wrong = error instanceof BadPart ? error : new BadPart('part damaged');
    await reader.cancel().catch(() => undefined);
  }
  await fed;
  if (failure) throw failure;
  if (wrong) throw wrong;
  if (at !== rawSize || received !== size) throw new BadPart('part of another size');
  return out;
}
