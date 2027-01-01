import { describe, expect, it } from 'vitest';
import config from '../src/assets/config.json';
import manifest from '../src/assets/pack.json';
import voices from '../src/assets/voices.json';
import { acousticWeights } from '../src/acoustic';
import { backboneWeights } from '../src/backbone';
import type { CodecSpec } from '../src/codec';
import { MODEL_FILES, type ModelFileName } from '../src/files';
import { headsFromNpz, readNpz } from '../src/model';
import { MossDecoder, codecWeights, type CodecWeights } from '../src/moss';
import {
  BadPart,
  CutShort,
  PackGroup,
  acousticFromPack,
  backboneFromPack,
  codecFromPack,
  codecTensors,
  dictionaryFromPack,
  headsFromPack,
  inflate,
  writePart,
  type PackGroupName,
} from '../src/pack';
import { buildPack, packGroup, roundCodec, roundMantissa } from '../src/packer';
import { slimDictionary } from '../src/seap';
import { fs, sameBytes, sha256, testData, zlib } from './data';

const { gunzipSync, gzipSync } = zlib;

/** `a` and `b` hold the same numbers, bit for bit, in the same arrays and fields. */
function sameBits(a: unknown, b: unknown, path = 'it'): void {
  if (ArrayBuffer.isView(a) && ArrayBuffer.isView(b)) {
    expect(a.constructor, path).toBe(b.constructor);
    expect(a.byteLength, path).toBe(b.byteLength);
    expect(sameBytes(a, b), path).toBe(true);
  } else if (Array.isArray(a) && Array.isArray(b)) {
    expect(a.length, path).toBe(b.length);
    a.forEach((x, i) => sameBits(x, b[i], `${path}[${i}]`));
  } else if (a && b && typeof a === 'object' && typeof b === 'object') {
    expect(Object.keys(a).sort(), path).toEqual(Object.keys(b).sort());
    for (const [key, value] of Object.entries(a)) sameBits(value, (b as Record<string, unknown>)[key], `${path}.${key}`);
  } else expect(a, path).toBe(b);
}

describe('a part of the pack', () => {
  // Floats whose bytes are all different, and the ones a careless copy would change.
  const floats = Float32Array.from([1.5, -0, 0, 1e-45, -3.4028234e38, Math.PI, Infinity, NaN, 0.1, -123456.789]);
  new Uint32Array(floats.buffer)[7] = 0x7fc12345; // a NaN with a payload
  const tensors = [
    { name: 'w', data: Int8Array.from([-128, -1, 0, 1, 127, 5]), dims: [2, 3] },
    { name: 'w.scale', data: floats },
    { name: 'bytes', data: Uint8Array.from([0, 255, 31, 139]) },
    { name: 'ids', data: Uint32Array.from([0, 1, 0xffffffff, 0x01020304]) },
    { name: 'empty', data: new Float32Array(0) },
  ];

  it('gives its tensors back, bit for bit', () => {
    const group = new PackGroup('heads', [writePart('heads', tensors, { rows: 2, note: 'tiếng Việt' })]);
    expect(group.meta).toEqual({ rows: 2, note: 'tiếng Việt' });
    sameBits(group.i8('w'), tensors[0].data);
    expect(group.dims('w')).toEqual([2, 3]);
    sameBits(group.f32('w.scale'), floats);
    expect(group.dims('w.scale')).toEqual([floats.length]);
    sameBits(group.u8('bytes'), tensors[2].data);
    sameBits(group.u32('ids'), tensors[3].data);
    expect(group.f32('empty').length).toBe(0);
  });

  it('keeps its int8 and uint8 tensors where they are, and copies the others', () => {
    const part = writePart('acoustic', tensors);
    const group = new PackGroup('acoustic', [part]);
    expect(group.i8('w').buffer).toBe(part.buffer);
    expect(group.u8('bytes').buffer).toBe(part.buffer);
    expect(group.f32('w.scale').buffer).not.toBe(part.buffer);
    expect(group.f32('w.scale').byteOffset).toBe(0);
  });

  it('stores float32 and uint32 a byte plane at a time', () => {
    const part = writePart('codec', [{ name: 'x', data: Uint32Array.from([0x04030201, 0x14131211, 0x24232221]) }]);
    expect([...part.subarray(part.length - 12)]).toEqual([0x01, 0x11, 0x21, 0x02, 0x12, 0x22, 0x03, 0x13, 0x23, 0x04, 0x14, 0x24]);
  });

  it('reads a group cut into several parts, its meta in the first', () => {
    const group = new PackGroup('backbone', [writePart('backbone', tensors.slice(0, 2), { layers: 12 }), writePart('backbone', tensors.slice(2)), writePart('backbone', [])]);
    expect(group.meta).toEqual({ layers: 12 });
    for (const t of tensors.slice(0, 1)) sameBits(group.i8(t.name), t.data);
    sameBits(group.u32('ids'), tensors[3].data);
  });

  it('refuses a tensor whose values do not fill its dimensions', () => {
    expect(() => writePart('heads', [{ name: 'w', data: new Int8Array(5), dims: [2, 3] }])).toThrow(/dimensions/);
  });

  it('tells a part that is not one, or not what was asked, with a BadPart', () => {
    const part = writePart('heads', tensors);
    const bad = (make: () => unknown) => expect(make).toThrow(BadPart);
    bad(() => new PackGroup('codec', [part])); // another group's
    bad(() => new PackGroup('heads', [part.subarray(0, part.length - 1)]));
    bad(() => new PackGroup('heads', [Uint8Array.from([...part, 0])]));
    bad(() => new PackGroup('heads', [part.subarray(0, 6)]));
    bad(() => new PackGroup('heads', [new TextEncoder().encode('<!DOCTYPE html><html><body>Not found</body></html>')]));
    const header = Uint8Array.from(part);
    header[9] = 0x7d; // the JSON no longer parses
    bad(() => new PackGroup('heads', [header]));
    // Headers that parse and describe nothing a part can hold.
    const withHeader = (json: string, bytes = 0) => {
      const header = new TextEncoder().encode(json);
      return Uint8Array.from([0x56, 0x4e, 0x50, 0x31, header.length, 0, 0, 0, ...header, ...new Uint8Array(bytes)]);
    };
    expect(new PackGroup('heads', [withHeader('{"group":"heads","tensors":[["w","i8",[2,3]]]}', 6)]).i8('w').length).toBe(6); // (the helper makes parts)
    bad(() => new PackGroup('heads', [withHeader('{"group":"heads"}')]));
    bad(() => new PackGroup('heads', [withHeader('{"group":"heads","tensors":[["w","i8",[-2,3]]]}')]));
    bad(() => new PackGroup('heads', [withHeader('{"group":"heads","tensors":[["w","i8",[1.5]]]}', 2)]));
    bad(() => new PackGroup('heads', [withHeader('{"group":"heads","tensors":[["w","i8","6"]]}', 6)]));
    bad(() => new PackGroup('heads', [withHeader('{"group":"heads","tensors":[["w","toString",[6]]]}', 6)]));
    bad(() => new PackGroup('heads', [withHeader('{"group":"heads","tensors":[[7,"i8",[6]]]}', 6)]));
    bad(() => new PackGroup('heads', [withHeader('{"group":"heads","tensors":[["w","i8",[6]]]}', 5)])); // fewer bytes than it says
    const group = new PackGroup('heads', [part]);
    bad(() => group.i8('missing'));
    bad(() => group.f32('w')); // int8, not float32
    bad(() => group.dims('missing'));
    bad(() => codecFromPack(group)); // no stages in its meta
    bad(() => dictionaryFromPack(new PackGroup('dictionary', [writePart('dictionary', [])])));
    // Streams that do not fit together: the dictionary's own check.
    const streams = ['flags', 'word_prefix', 'word_rest', 'phoneme_prefix', 'phoneme_rest', 'common_new'].map((name) => ({ name, data: new Uint8Array(3) }));
    const ids = ['seen', 'common_ids'].map((name) => ({ name, data: new Uint32Array(3) }));
    bad(() => dictionaryFromPack(new PackGroup('dictionary', [writePart('dictionary', [...streams, ...ids], { strings: 9, poolBytes: 40, merged: 3, common: 1 })])));
  });
});

describe('packGroup', () => {
  // Tensors that deflate to about half their 100 kB each.
  let seed = 99;
  const noise = (n: number) => Int8Array.from({ length: n }, () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 16) & 15);
  const tensors = Array.from({ length: 9 }, (_, i) => ({ name: `t${i}`, data: noise(100_000 + 1000 * i) }));
  const gzip = (bytes: Uint8Array) => gzipSync(bytes, { level: 6 });
  const read = (parts: Array<{ bytes: Uint8Array }>) => new PackGroup('backbone', parts.map((p) => new Uint8Array(gunzipSync(p.bytes))));

  it('makes one part of a group that fits', async () => {
    const parts = await packGroup('backbone', tensors, { layers: 3 }, { gzip });
    expect(parts.map((p) => [p.name, p.tensors])).toEqual([['backbone', 9]]);
    expect(sameBytes(new Uint8Array(gunzipSync(parts[0].bytes)), parts[0].raw)).toBe(true);
    expect(read(parts).meta).toEqual({ layers: 3 });
  });

  it('cuts a larger group between tensors, into parts of the size asked at most', async () => {
    const one = gzip(new Uint8Array(tensors[8].data.buffer)).length; // the largest
    for (const most of [one * 2.5, one * 4.2, one * 1.05]) {
      const parts = await packGroup('backbone', tensors, { layers: 3 }, { partBytes: Math.round(most), gzip });
      expect(parts.length).toBeGreaterThan(1);
      expect(parts.map((p) => p.name)).toEqual(parts.map((_, i) => `backbone${i + 1}`));
      expect(parts.reduce((n, p) => n + p.tensors, 0)).toBe(tensors.length);
      for (const p of parts) expect(p.bytes.length).toBeLessThanOrEqual(most);
      // As few parts as the size allows, give or take one.
      expect(parts.length).toBeLessThanOrEqual(Math.ceil((one * 9) / most) + 1);
      const group = read(parts);
      expect(group.meta).toEqual({ layers: 3 });
      for (const t of tensors) sameBits(group.i8(t.name), t.data);
    }
  });

  it('cuts where it is told to, whatever the sizes', async () => {
    const parts = await packGroup('backbone', tensors, undefined, { cuts: { backbone: [1, 5, 3] }, gzip });
    expect(parts.map((p) => p.tensors)).toEqual([1, 5, 3]);
    for (const t of tensors) sameBits(read(parts).i8(t.name), t.data);
    await expect(packGroup('backbone', tensors, undefined, { cuts: { backbone: [4, 4] }, gzip })).rejects.toThrow(/9 tensors/);
  });

  it('refuses a tensor larger than a part', async () => {
    await expect(packGroup('backbone', tensors, undefined, { partBytes: 30_000, gzip })).rejects.toThrow(/over the parts/);
  });
});

describe('roundMantissa', () => {
  const bits = (x: number) => new Uint32Array(Float32Array.of(x).buffer)[0];
  const values = Float32Array.from({ length: 20000 }, (_, i) => (Math.sin(i * 12.9898) * 43758.5453) % 1 * 10 ** ((i % 13) - 6));

  it('keeps that many bits, and the nearest float of them', () => {
    for (const n of [8, 12, 16, 22]) {
      const rounded = roundMantissa(values, n);
      expect(rounded).not.toBe(values);
      const low = 2 ** (23 - n) - 1;
      rounded.forEach((r, i) => {
        const v = values[i];
        expect(bits(r) & low).toBe(0);
        expect(Math.sign(r)).toBe(Math.sign(v));
        // Half a step of its last kept bit, at most.
        expect(Math.abs(r - v)).toBeLessThanOrEqual(Math.abs(v) * 2 ** -n * 0.5000001);
      });
      sameBits(roundMantissa(rounded, n), rounded); // rounded once is rounded
    }
  });

  it('carries into the exponent, and leaves alone what has no bits to drop', () => {
    expect(roundMantissa(Float32Array.of(1.9999999), 16)[0]).toBe(2);
    expect(roundMantissa(Float32Array.of(-0.99999994), 8)[0]).toBe(-1);
    expect(roundMantissa(Float32Array.of(1 + 2 ** -16), 16)[0]).toBe(1 + 2 ** -16);
    // A tie goes up (in magnitude), like the bits' own carry.
    expect(roundMantissa(Float32Array.of(1 + 2 ** -17), 16)[0]).toBe(1 + 2 ** -16);
    sameBits(roundMantissa(Float32Array.of(0, -0, Infinity, -Infinity, 3.4028234e38, 0.5, 1e-45), 16), Float32Array.of(0, -0, Infinity, -Infinity, 3.4028234e38, 0.5, 0));
    expect(Number.isNaN(roundMantissa(Float32Array.of(NaN), 16)[0])).toBe(true);
    const all = Float32Array.of(0.1, 0.2);
    expect(roundMantissa(all, 23)).toBe(all);
    expect(() => roundMantissa(all, 0)).toThrow();
  });
});

describe('inflate', () => {
  // Bytes that deflate to about half: a part's stream is long enough to cut and to damage.
  let seed = 12345;
  const raw = Uint8Array.from({ length: 300_000 }, () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 16) & 15);
  const gz = new Uint8Array(gzipSync(raw));
  it('has a stream worth the name', () => expect(gz.length).toBeGreaterThan(100_000));

  /** `bytes` as a stream of chunks of `size`; with `fail`, it breaks after them rather than ending. */
  const stream = (bytes: Uint8Array, size = 7000, fail?: Error) => {
    let at = 0;
    return new ReadableStream<Uint8Array>({
      pull(controller) {
        if (at < bytes.length) controller.enqueue(bytes.slice(at, (at += size)));
        else if (fail) controller.error(fail);
        else controller.close();
      },
    });
  };

  it('inflates a part, telling of its bytes as they come', async () => {
    for (const size of [1, 1000, gz.length]) {
      const seen: number[] = [];
      const out = await inflate(stream(gz, size === 1 ? 4096 : size), gz.length, raw.length, (n) => seen.push(n));
      sameBits(out, raw);
      expect(seen.reduce((a, b) => a + b, 0)).toBe(gz.length);
    }
    // Its first bytes one at a time.
    const first = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of [gz.slice(0, 1), gz.slice(1, 2), gz.slice(2)]) controller.enqueue(chunk);
        controller.close();
      },
    });
    sameBits(await inflate(first, gz.length, raw.length), raw);
  });

  it('tells bytes that are not the part with a BadPart', async () => {
    const page = new TextEncoder().encode('<!DOCTYPE html><title>404</title>'.repeat(50));
    await expect(inflate(stream(page), gz.length, raw.length)).rejects.toThrow(BadPart);
    await expect(inflate(stream(new Uint8Array(0)), 0, 0)).rejects.toThrow(BadPart);
    const damaged = Uint8Array.from(gz);
    damaged[gz.length >> 1] ^= 0x10;
    await expect(inflate(stream(damaged), gz.length, raw.length)).rejects.toThrow(BadPart);
    const crc = Uint8Array.from(gz);
    crc[gz.length - 6] ^= 1; // the data inflates; gzip's check of it fails
    await expect(inflate(stream(crc), gz.length, raw.length)).rejects.toThrow(BadPart);
    await expect(inflate(stream(gz), gz.length, raw.length - 1)).rejects.toThrow(BadPart);
    await expect(inflate(stream(gz), gz.length, raw.length + 1)).rejects.toThrow(BadPart);
    await expect(inflate(stream(gz), gz.length - 10, raw.length)).rejects.toThrow(BadPart); // more bytes than the part has
    // Another file altogether, as large as expected.
    const other = new Uint8Array(gzipSync(raw.subarray(0, 1000)));
    await expect(inflate(stream(other), other.length, raw.length)).rejects.toThrow(BadPart);
  });

  it('tells a stream that stops early, or breaks, from a bad part', async () => {
    const seen: number[] = [];
    const early = await inflate(stream(gz.subarray(0, 20_000)), gz.length, raw.length, (n) => seen.push(n)).catch((err: unknown) => err);
    expect(early).toBeInstanceOf(CutShort);
    expect(early).toMatchObject({ received: 20_000, size: gz.length });
    expect(seen.reduce((a, b) => a + b, 0)).toBe(20_000);
    await expect(inflate(stream(new Uint8Array(0)), gz.length, raw.length)).rejects.toThrow(CutShort);
    const lost = new Error('connection lost');
    await expect(inflate(stream(gz.subarray(0, 20_000), 7000, lost), gz.length, raw.length)).rejects.toBe(lost);
    await expect(inflate(stream(new Uint8Array(0), 7000, lost), gz.length, raw.length)).rejects.toBe(lost);
  });
});

// The models' own files (272 MB, not in the repo): `npm run test-data`.
const paths = Object.fromEntries(Object.entries(MODEL_FILES).map(([name, f]) => [name, testData(`VIENEU_FILE_${name}`, f.url.split('/').pop()!)])) as Record<ModelFileName, string | null>;
const haveAll = Object.values(paths).every(Boolean);

describe.skipIf(!haveAll)('the pack of the published model', async () => {
  if (!haveAll) return; // vitest still runs the body of a skipped describe
  const files = Object.fromEntries(Object.entries(paths).map(([name, path]) => [name, new Uint8Array(fs.readFileSync(path!))])) as Record<ModelFileName, Uint8Array>;
  // Cut where the pack's parts were cut, with gzip at its fastest: what the parts inflate to does not depend on it.
  const cuts: Partial<Record<PackGroupName, number[]>> = {};
  for (const f of Object.values(manifest.files)) (cuts[f.group as PackGroupName] ??= []).push(f.tensors);
  const parts = await buildPack(files, { codecBits: manifest.codecBits, cuts, gzip: (bytes) => gzipSync(bytes, { level: 1 }) });
  const group = (name: PackGroupName) => new PackGroup(name, parts.filter((p) => p.group === name).map((p) => new Uint8Array(gunzipSync(p.bytes))));
  const spec = (JSON.parse(new TextDecoder().decode(files.codecMeta)) as { streaming_decode: CodecSpec }).streaming_decode;
  const codec = codecWeights(files.codec, files.codecData, spec);

  it('is the one the library is built with (src/assets/pack.json)', () => {
    // If this fails, the packer or the sources changed: `npm run pack`, and host the new parts.
    expect(parts.map((p) => [p.name, p.group, p.raw.length, p.tensors, sha256(p.raw)])).toEqual(
      Object.entries(manifest.files).map(([name, f]) => [name, f.group, f.rawSize, f.tensors, f.sha256]),
    );
    for (const f of Object.values(manifest.files)) {
      expect(f.size).toBeLessThanOrEqual(manifest.partBytes);
      expect(f.file).toMatch(new RegExp(`^${f.group}\\d*-[0-9a-f]{10}\\.bin$`));
    }
    const download = Object.values(manifest.files).reduce((n, f) => n + f.size, 0);
    const original = Object.values(MODEL_FILES).reduce((n, f) => n + f.size, 0);
    expect(download).toBeLessThan(original * 0.51);
  });

  it('holds the dictionary without its other languages', () => {
    const rebuilt = dictionaryFromPack(group('dictionary'));
    expect(sameBytes(rebuilt, slimDictionary(files.dictionary))).toBe(true);
  });

  it('holds the heads as the model reads them: the audio table in int8, bit for bit', () => {
    const npz = files.heads;
    const arrays = readNpz(npz.buffer.slice(npz.byteOffset, npz.byteOffset + npz.byteLength) as ArrayBuffer);
    const alloc = (n: number) => new Float32Array(n);
    const alloc8 = (n: number) => new Int8Array(n);
    const alloc32 = (n: number) => new Int32Array(n);
    const expected = headsFromNpz(arrays, alloc, alloc8, alloc32);
    const got = headsFromPack(group('heads'), alloc, alloc8, alloc32);
    expect(got.audioEmb.int8!.length).toBe(config.n_vq * config.audio_vocab_size * config.hidden_size);
    expect(got.audioEmb.sums!.length).toBe(config.n_vq * config.audio_vocab_size);
    sameBits(got, expected);
    // Without the rows' sums (browsers without relaxed SIMD do not ask for them).
    sameBits(headsFromPack(group('heads'), alloc, alloc8), headsFromNpz(arrays, alloc, alloc8));
  });

  it('holds the backbone bit for bit', () => {
    sameBits(backboneFromPack(group('backbone'), config.num_hidden_layers), backboneWeights(files.prefill, files.backbone, config.num_hidden_layers, config.head_dim));
  });

  it('holds the acoustic decoder bit for bit', () => {
    sameBits(acousticFromPack(group('acoustic')), acousticWeights(files.acoustic));
  });

  it('holds the codec whole if asked to', () => {
    const { tensors, meta } = codecTensors(roundCodec(codec, 23));
    sameBits(codecFromPack(new PackGroup('codec', [writePart('codec', tensors, meta)])), codec);
  });

  it('holds the codec rounded to 16 bits of mantissa: its audio is the same to 16 bits', () => {
    const packed = codecFromPack(group('codec'));
    expect(group('codec').meta.mantissaBits).toBe(16);
    // Each weight within half a step of its 16th bit; the small tensors as they were.
    const flat = (w: CodecWeights) => [...w.codebooks, ...w.quantProj, ...w.quantBias, w.outProj, w.outBias, ...w.stages.flatMap((s) => [s.inputProj, s.outputProj, ...s.layers.flatMap((l) => Object.values(l) as Float32Array[])])];
    const before = flat(codec);
    const after = flat(packed);
    expect(after.length).toBe(before.length);
    let rounded = 0;
    after.forEach((a, t) => {
      const b = before[t];
      expect(a.length).toBe(b.length);
      if (b.length < 4096) return sameBits(a, b, `tensor ${t}`);
      rounded += b.length;
      let worst = 0;
      for (let i = 0; i < b.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]) / (Math.abs(b[i]) || 1));
      expect(worst, `tensor ${t}`).toBeLessThanOrEqual(2 ** -17);
    });
    expect(rounded).toBeGreaterThan(11_000_000 * 0.99);

    // The audio of real codes, against the weights as published.
    const presets = voices.presets as Record<string, { codes: number[][] }>;
    const reference = MossDecoder.from(codec, 10);
    const decoder = MossDecoder.from(packed, 10);
    for (const name of ['Mai Anh', 'Thiền Tâm Đức']) {
      const codes = presets[name].codes.slice(0, 60);
      reference.reset();
      decoder.reset();
      let signal = 0;
      let noise = 0;
      let worst = 0;
      for (let at = 0; at < codes.length; at += 10) {
        const frames = Int32Array.from(codes.slice(at, at + 10).flat());
        const ref = reference.decode(frames).slice();
        const got = decoder.decode(frames);
        expect(got.length).toBe(ref.length);
        ref.forEach((r, i) => {
          signal += r * r;
          noise += (r - got[i]) ** 2;
          worst = Math.max(worst, Math.abs(r - got[i]));
        });
      }
      const snr = 10 * Math.log10(signal / noise);
      console.log(`${name}: codec rounded to 16 bits, SNR ${snr.toFixed(1)} dB, max |diff| ${worst.toExponential(1)}`);
      expect(snr).toBeGreaterThan(90);
      expect(worst).toBeLessThan(2 / 32768); // two steps of 16-bit audio at the very most
    }
  }, 120_000);
});
