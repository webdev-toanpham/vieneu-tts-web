import { describe, expect, it } from 'vitest';
import fixture from './fixtures/text.json';
import { decodeDictionary, encodeDictionary, slimDictionary, type DictionaryStreams } from '../src/seap';
import { type G2p, normalizeToChunks, phonemize } from '../src/text';
import { fs, sameBytes, testData } from './data';

const utf8 = new TextEncoder();

/**
 * A dictionary as sea-g2p's writer lays it out (version 2): the header, the strings in the
 * order the tables first use them, their offsets, `merged` and `common`, then the tables of
 * another language (`foreign`: a section of rows like merged's, its strings last in the pool).
 */
function seap(merged: Array<[string, string]>, common: Array<[string, string, string]> = [], foreign: Array<[string, string]> = []): Uint8Array {
  const ids = new Map<string, number>();
  const offsets: number[] = [];
  const pool: number[] = [];
  const id = (s: string) => {
    let i = ids.get(s);
    if (i === undefined) {
      ids.set(s, (i = ids.size));
      offsets.push(pool.length);
      pool.push(...utf8.encode(s), 0);
    }
    return i;
  };
  const tables = [merged.flatMap((row) => row.map(id)), common.flatMap((row) => row.map(id)), foreign.flatMap((row) => row.map(id))];
  const offsetsAt = 48 + pool.length;
  const mergedAt = offsetsAt + 4 * offsets.length;
  const commonAt = mergedAt + 4 * tables[0].length;
  const sectionsAt = commonAt + 4 * tables[1].length;
  const foreignAt = sectionsAt + (foreign.length ? 12 : 0);
  const out = new Uint8Array(foreignAt + 4 * tables[2].length);
  const view = new DataView(out.buffer);
  out.set(utf8.encode('SEAP'));
  [2, offsets.length, merged.length, common.length, offsetsAt, mergedAt, commonAt, foreign.length ? 1 : 0, sectionsAt].forEach((v, i) => view.setUint32(4 + 4 * i, v, true));
  out.set(pool, 48);
  offsets.forEach((v, i) => view.setUint32(offsetsAt + 4 * i, v, true));
  tables[0].forEach((v, i) => view.setUint32(mergedAt + 4 * i, v, true));
  tables[1].forEach((v, i) => view.setUint32(commonAt + 4 * i, v, true));
  if (foreign.length) [5, foreign.length, foreignAt].forEach((v, i) => view.setUint32(sectionsAt + 4 * i, v, true));
  tables[2].forEach((v, i) => view.setUint32(foreignAt + 4 * i, v, true));
  return out;
}

/** The rows of a dictionary's `merged` and `common` tables, as strings: what a lookup would find. */
function rows(file: Uint8Array): { merged: string[][]; common: string[][] } {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  const u32 = (at: number) => view.getUint32(at, true);
  const text = new TextDecoder();
  const string = (i: number) => {
    const start = 48 + u32(u32(20) + 4 * i);
    return text.decode(file.subarray(start, file.indexOf(0, start)));
  };
  const table = (at: number, count: number, width: number) => Array.from({ length: count }, (_, r) => Array.from({ length: width }, (_, c) => string(u32(at + 4 * (r * width + c)))));
  return { merged: table(u32(24), u32(12), 2), common: table(u32(28), u32(16), 3) };
}

const long = 'x'.repeat(300);
const MERGED: Array<[string, string]> = [
  ['a', '<en>ˈeɪ'],
  ['ab', '<en>ˈeɪbˈiː'],
  ['abc', '<en>ˈeɪbˈiːsˈiː'],
  ['abc', 'a6 b e2'], // a word seen before
  ['anh', 'a1 ɲ'], // phonemes that do not start with <en>
  ['ánh', 'a2 ɲ'],
  ['ảnh', 'a1 ɲ'], // phonemes seen before
  ['b', ''], // no phonemes
  ['bb', 'bb'], // its phonemes are the word itself
  ['bc', ''],
  ['bê', '<en>'], // nothing after <en>
  ['bề', '<en'],
  [`${long}1`, `<en>${long}p`], // more in common with the one before than a byte counts
  [`${long}2`, `<en>${long}q`],
  ['đường', 'ɗ ɯə2 ŋ'],
  ['đường phố', 'ɗ ɯə2 ŋ f o5'],
];
const COMMON: Array<[string, string, string]> = [
  ['data', 'ɗ a1 t a1', '<en>dˈeɪɾə'],
  ['a', 'a1', '<en>ˈeɪ'], // all but one seen before
  ['đường', 'ɗ ɯə2 ŋ', 'new'],
];

describe('the dictionary, encoded for the pack', () => {
  it('comes back byte for byte', () => {
    const file = seap(MERGED, COMMON);
    const streams = encodeDictionary(file);
    expect(streams.merged).toBe(MERGED.length);
    expect(streams.common).toBe(COMMON.length);
    const back = decodeDictionary(streams);
    expect(back).toEqual(file);
    expect(back).toEqual(slimDictionary(file));
    expect(rows(back)).toEqual({ merged: MERGED, common: COMMON });
  });

  it('comes back without the other languages', () => {
    const file = seap(MERGED, COMMON, [
      ['สวัสดี', 's a w a t d i'],
      ['apa', 'a p a'],
      ['a', 'seen before, in merged'],
    ]);
    const back = decodeDictionary(encodeDictionary(file));
    expect(back).toEqual(slimDictionary(file));
    expect(back).toEqual(seap(MERGED, COMMON)); // as if they had never been there
    expect(back.length).toBeLessThan(file.length);
    expect(rows(back)).toEqual(rows(file));
  });

  it('takes an empty dictionary, and one without the common table', () => {
    for (const file of [seap([]), seap(MERGED), seap([], COMMON)]) expect(decodeDictionary(encodeDictionary(file))).toEqual(file);
  });

  it('refuses a file that is not laid out as the writer lays it out', () => {
    expect(() => encodeDictionary(new Uint8Array(100))).toThrow(/not a SEAP file/);
    const v1 = seap(MERGED);
    new DataView(v1.buffer).setUint32(4, 1, true);
    expect(() => encodeDictionary(v1)).toThrow(/version 1/);
    // Two strings' ids swapped in the table: no longer numbered in the order of their first use.
    const swapped = seap(MERGED);
    const view = new DataView(swapped.buffer);
    const mergedAt = view.getUint32(24, true);
    view.setUint32(mergedAt + 8, 1, true);
    view.setUint32(mergedAt + 12, 2, true);
    expect(() => encodeDictionary(swapped)).toThrow(/order/);
  });

  it('refuses streams that do not fit together', () => {
    const streams = encodeDictionary(seap(MERGED, COMMON));
    const damaged: Array<Partial<DictionaryStreams>> = [
      { wordRest: streams.wordRest.subarray(0, streams.wordRest.length - 3) },
      { wordRest: Uint8Array.from([...streams.wordRest, 65, 0]) },
      { phonemeRest: streams.phonemeRest.subarray(1) },
      { phonemePrefix: streams.phonemePrefix.subarray(1) },
      { phonemePrefix: Uint8Array.from([...streams.phonemePrefix, 0]) },
      { seen: streams.seen.subarray(1) },
      { seen: streams.seen.map(() => 1e6) },
      { commonNew: streams.commonNew.subarray(0, 4) },
      { commonIds: streams.commonIds.map(() => 99) },
      { flags: streams.flags.subarray(1) },
      { flags: streams.flags.map(() => 0) },
      { wordPrefix: streams.wordPrefix.map(() => 255) },
      { strings: streams.strings + 1 },
      { poolBytes: streams.poolBytes - 1 },
      { poolBytes: streams.poolBytes + 1 },
      { merged: streams.merged - 1 },
      { common: streams.common + 1 },
    ];
    for (const change of damaged) expect(() => decodeDictionary({ ...streams, ...change }), Object.keys(change)[0]).toThrow(/damaged/);
  });
});

// The published dictionary (63 MB, not in the repo): `npm run test-data`, or SEA_G2P_DICT.
const dictPath = testData('SEA_G2P_DICT', 'sea_g2p.bin');

describe.skipIf(!dictPath)('the published dictionary, encoded for the pack', async () => {
  if (!dictPath) return; // vitest still runs the body of a skipped describe
  const file = new Uint8Array(fs.readFileSync(dictPath));
  const streams = encodeDictionary(file);
  const rebuilt = decodeDictionary(streams);

  it('comes back as the file without its other languages, byte for byte', () => {
    const slim = slimDictionary(file);
    expect(rebuilt.length).toBe(slim.length);
    expect(sameBytes(rebuilt, slim)).toBe(true);
    expect(rebuilt.length).toBeLessThan(file.length);
    // What is left of it to download, before deflate.
    const bytes = [streams.flags, streams.wordPrefix, streams.wordRest, streams.phonemePrefix, streams.phonemeRest, streams.seen, streams.commonIds, streams.commonNew];
    expect(bytes.reduce((n, a) => n + a.byteLength, 0)).toBeLessThan(file.length * 0.3);
  });

  // Two copies of sea-g2p, each with its own memory: one reads the published file, the other the rebuilt one.
  const wasmBytes = fs.readFileSync(new URL('../src/g2p/sea_g2p_bg.wasm', import.meta.url));
  const start = async (copy: string, dictionary: Uint8Array) => {
    const wasm = (await import(/* @vite-ignore */ `../src/g2p/sea_g2p.js?${copy}`)) as typeof import('../src/g2p/sea_g2p.js');
    const memory = (wasm.initSync({ module: wasmBytes }) as { memory: WebAssembly.Memory }).memory;
    const sea = new wasm.SeaG2p(dictionary);
    const g2p: G2p = { normalize: (text, punc) => sea.normalize(text, punc), run: (text, punc) => sea.run(text, punc), puncNorm: (text) => wasm.puncNorm(text) };
    return { ...g2p, memory };
  };
  const published = await start('published', file);
  const packed = await start('packed', rebuilt);

  it('is read by a copy of sea-g2p of its own', () => {
    expect(packed.memory).not.toBe(published.memory);
    // Each holds its dictionary: the rebuilt one is the smaller.
    expect(published.memory.buffer.byteLength - packed.memory.buffer.byteLength).toBeGreaterThan((file.length - rebuilt.length) / 2);
  });

  it('reads the fixtures as the Python does', () => {
    for (const t of fixture.texts) {
      const [chunks, gaps] = normalizeToChunks(t.text, packed);
      expect(chunks).toEqual(t.chunks);
      expect(gaps).toEqual(t.gaps);
      expect(chunks.map((c) => phonemize(c, packed))).toEqual(t.phonemes);
    }
  });

  it('reads its own words, and text of other languages, as the published file does', () => {
    // Every 97th word of the dictionary, alone and in a sentence; then what the left-out tables were for.
    const { merged, common } = rows(rebuilt);
    const words = [...merged.filter((_, i) => i % 97 === 0).map((row) => row[0]), ...common.map((row) => row[0])];
    const texts = [
      ...words,
      ...Array.from({ length: Math.floor(words.length / 12) }, (_, i) => words.slice(12 * i, 12 * i + 12).join(' ') + '.'),
      'สวัสดีครับ ผมชื่อสมชาย ยินดีที่ได้รู้จัก',
      'Selamat pagi, apa kabar? Saya sedang belajar bahasa Indonesia.',
      'Hello world, this is a test of the English fallback: unknownwordzzz, GPT-4o, e-mail.',
      'Tôi dùng iPhone 15 Pro Max để xem YouTube và đọc báo VnExpress lúc 7h30.',
    ];
    expect(texts.length).toBeGreaterThan(12_000);
    let different = 0;
    for (const text of texts) {
      for (const punc of [false, true]) {
        if (packed.run(text, punc) !== published.run(text, punc) || packed.normalize(text, punc) !== published.normalize(text, punc)) {
          if (!different++) expect(packed.run(text, punc), text).toBe(published.run(text, punc));
        }
      }
    }
    expect(different).toBe(0);
  }, 120_000);
});
