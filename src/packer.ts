// Makes the model pack (pack.ts) from the models' own files (files.ts MODEL_FILES). Run by
// scripts/pack-model.mjs (`npm run pack`), which adds what a browser does not need at run
// time: the files, gzip at its best level, the hashes in the parts' names.
//
// Everything is kept as the library reads it today, bit for bit, but the codec's weights:
// float32 as published, they are rounded to 16 bits of mantissa (of 23), which changes its
// audio by less than 16-bit audio can hold (a signal-to-noise ratio over 95 dB on the preset
// voices' own codes: test/pack.test.ts), and takes a quarter off their size. `codecBits: 23`
// keeps them whole.

import config from './assets/config.json';
import { acousticWeights } from './acoustic';
import { backboneWeights } from './backbone';
import type { CodecSpec } from './codec';
import { readNpz } from './model';
import { codecWeights, type CodecWeights } from './moss';
import { acousticTensors, backboneTensors, codecTensors, dictionaryTensors, headsTensors, storedBytes, writePart, type PackGroupName, type PackTensor } from './pack';
import { decodeDictionary, encodeDictionary, slimDictionary } from './seap';
import type { ModelFileName } from './files';

export { MODEL_FILES } from './files';

/** Bits of mantissa a float32 has. */
const MANTISSA = 23;
/** The codec's tensors with fewer values are kept as they are (biases, norms, layer scales: 0.2% of it). */
const ROUNDED_FROM = 4096;

export interface PackOptions {
  /** Bits of mantissa kept in the codec's float32 weights: 16 by default, 23 for all of them. */
  codecBits?: number;
  /** Most bytes of a part, deflated: 19 MB by default (under the 20 or 25 MB some hosts stop at). */
  partBytes?: number;
  /**
   * The tensors in each part of a group, rather than cut by size: makes the parts of a pack
   * again as they were cut (its manifest has the numbers), whatever gzip is used this time.
   */
  cuts?: Partial<Record<PackGroupName, number[]>>;
  /** gzip of a part. */
  gzip(bytes: Uint8Array): Uint8Array | Promise<Uint8Array>;
}

/** A part of the pack, ready to write. */
export interface PackedPart {
  /** Its group's name, numbered from 1 if the group takes several parts. */
  name: string;
  group: PackGroupName;
  /** The file's bytes (gzip). */
  bytes: Uint8Array;
  /** What they inflate to. */
  raw: Uint8Array;
  /** Tensors in it. */
  tensors: number;
}

/** `a` rounded to `bits` bits of mantissa (a new array, unless that is all of them). */
export function roundMantissa(a: Float32Array, bits: number): Float32Array {
  if (bits >= MANTISSA) return a;
  if (!(bits >= 1)) throw new Error('packer: at least 1 bit of mantissa');
  const out = a.slice();
  const u = new Uint32Array(out.buffer);
  const drop = MANTISSA - bits;
  const half = 2 ** (drop - 1);
  const keep = 2 ** drop;
  for (let i = 0; i < u.length; i++) {
    // A float's bits grow with its magnitude: adding half a step and clearing the bits under
    // the step rounds to the nearest float of that many bits (a carry goes into the exponent,
    // as it should). Infinities and NaN are left alone.
    const magnitude = u[i] & 0x7fffffff;
    if (magnitude >= 0x7f800000) continue;
    const rounded = Math.floor((magnitude + half) / keep) * keep;
    if (rounded < 0x7f800000) u[i] = ((u[i] & 0x80000000) | rounded) >>> 0;
  }
  return out;
}

/** The codec's weights with their large tensors rounded to `bits` bits of mantissa. */
export function roundCodec(w: CodecWeights, bits: number): CodecWeights {
  const r = (a: Float32Array) => (a.length >= ROUNDED_FROM ? roundMantissa(a, bits) : a);
  return {
    codebooks: w.codebooks.map(r),
    quantProj: w.quantProj.map(r),
    quantBias: w.quantBias.map(r),
    outProj: r(w.outProj),
    outBias: r(w.outBias),
    stages: w.stages.map((s) => ({
      context: s.context,
      inputProj: r(s.inputProj),
      outputProj: r(s.outputProj),
      layers: s.layers.map((l) => ({ ...l, inProj: r(l.inProj), outProj: r(l.outProj), ffn0: r(l.ffn0), ffn2: r(l.ffn2) })),
    })),
  };
}

/**
 * A group's tensors as parts, deflated: of at most `partBytes` each (19 MB by default), or
 * cut as `cuts` says.
 */
export async function packGroup(
  group: PackGroupName,
  tensors: PackTensor[],
  meta: Record<string, unknown> | undefined,
  { partBytes: most = 19_000_000, cuts, gzip }: Pick<PackOptions, 'partBytes' | 'cuts' | 'gzip'>,
): Promise<PackedPart[]> {
  const written = async (counts: number[]): Promise<PackedPart[]> => {
    const out: PackedPart[] = [];
    let at = 0;
    for (const [i, n] of counts.entries()) {
      const raw = writePart(group, tensors.slice(at, (at += n)), i === 0 ? meta : undefined);
      out.push({ name: counts.length > 1 ? `${group}${i + 1}` : group, group, bytes: await gzip(raw), raw, tensors: n });
    }
    return out;
  };
  const given = cuts?.[group];
  if (given) {
    if (given.reduce((a, b) => a + b, 0) !== tensors.length) throw new Error(`packer: ${group} has ${tensors.length} tensors, not the ${given.join(' + ')} of its parts`);
    return written(given);
  }
  // Each tensor's size alone tells where to cut, nearly: a part is deflated as one stream.
  const sizes: number[] = [];
  for (const t of tensors) sizes.push((await gzip(storedBytes(t))).length);
  const largest = Math.max(0, ...sizes);
  if (largest > most) throw new Error(`packer: a tensor of ${group} takes ${largest} bytes, over the parts' ${most}`);
  // Parts filled in turn; with a little less room each time, until none comes out too large.
  for (let room = most; room > most / 2; room -= Math.ceil(most / 100)) {
    const counts = [0];
    let filled = 0;
    sizes.forEach((size) => {
      if (filled + size > room && counts[counts.length - 1]) {
        counts.push(0);
        filled = 0;
      }
      counts[counts.length - 1]++;
      filled += size;
    });
    const out = await written(counts);
    if (out.every((p) => p.bytes.length <= most)) return out;
  }
  throw new Error(`packer: ${group} does not fit parts of ${most} bytes`);
}

/**
 * The pack of the models' own files `files` (each by its name in MODEL_FILES), in the order
 * the library loads them.
 */
export async function buildPack(files: Record<ModelFileName, Uint8Array>, options: PackOptions): Promise<PackedPart[]> {
  const { codecBits = 16 } = options;
  const out: PackedPart[] = [];
  const add = async (group: PackGroupName, tensors: PackTensor[], meta?: Record<string, unknown>) => void out.push(...(await packGroup(group, tensors, meta, options)));

  const streams = encodeDictionary(files.dictionary);
  // What the library will rebuild is the published dictionary less its other languages: checked here, once.
  const rebuilt = decodeDictionary(streams);
  const expected = slimDictionary(files.dictionary);
  if (rebuilt.length !== expected.length || rebuilt.some((b, i) => b !== expected[i])) throw new Error('packer: the dictionary does not come back as it was');
  const dictionary = dictionaryTensors(streams);
  await add('dictionary', dictionary.tensors, dictionary.meta);

  const npz = files.heads;
  await add('heads', headsTensors(readNpz(npz.buffer.slice(npz.byteOffset, npz.byteOffset + npz.byteLength) as ArrayBuffer)));

  await add('backbone', backboneTensors(backboneWeights(files.prefill, files.backbone, config.num_hidden_layers, config.head_dim)));
  await add('acoustic', acousticTensors(acousticWeights(files.acoustic)));

  const spec = (JSON.parse(new TextDecoder().decode(files.codecMeta)) as { streaming_decode: CodecSpec }).streaming_decode;
  const codec = codecTensors(roundCodec(codecWeights(files.codec, files.codecData, spec), codecBits));
  await add('codec', codec.tensors, { ...codec.meta, mantissaBits: Math.min(codecBits, MANTISSA) });
  return out;
}
