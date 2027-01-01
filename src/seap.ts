// sea-g2p's dictionary (sea_g2p.bin, the "SEAP" format, version 2) made small to download:
// 63 MB as published, 6.5 MB in the model pack (pack.ts), and 50 MB once rebuilt here.
//
// The file is a pool of NUL-terminated strings, a table of their offsets, and tables of
// string ids sorted by word: `merged` (word → phonemes), `common` (word → Vietnamese and
// English phonemes), and one section per other language (Thai, Indonesian). Its writer
// (sea-g2p scripts/seap.py) numbers the strings in the order the tables first use them, so
// most of it can be told from the strings alone:
// - the offsets are the strings' lengths added up;
// - a table's ids are "the next new string", or now and then one seen before;
// - the words are sorted, so each shares a prefix with the one before, and so do the
//   phonemes of words that begin alike.
// What is kept is the words and the phonemes as (shared prefix length, rest), the few ids
// that point back, and a flag per word; deflate does the rest.
//
// The Thai and Indonesian sections are left out: the Vietnamese pipeline, the only one built
// into the WebAssembly module (scripts/sea-g2p-wasm), never reads them. The dictionary
// rebuilt here is the published one without them: the same strings under the same ids, the
// same `merged` and `common` tables.

const HEADER = 48;
const MAGIC = [0x53, 0x45, 0x41, 0x50]; // "SEAP"
const EN = [0x3c, 0x65, 0x6e, 0x3e]; // "<en>", which starts the phonemes of English words

/** Flags of a `merged` row: its phonemes are a new string (0), a new one after "<en>", or a string seen before; its word is one seen before. */
const NEW_EN = 1;
const SEEN = 2;
const WORD_SEEN = 4;

/** The dictionary as the pack holds it (each array a tensor of its part). */
export interface DictionaryStreams {
  /** Strings, bytes of the string pool, and rows of the two tables, of the dictionary rebuilt. */
  strings: number;
  poolBytes: number;
  merged: number;
  common: number;
  /** For each `merged` row: its flags. */
  flags: Uint8Array;
  /** For each row, the bytes its word shares with the word before (at most 255), then the rest of each, NUL-terminated. */
  wordPrefix: Uint8Array;
  wordRest: Uint8Array;
  /** The same for each new phoneme string (without its "<en>"), against the new one before. */
  phonemePrefix: Uint8Array;
  phonemeRest: Uint8Array;
  /** The ids of the strings seen before, in the order the rows use them (word, then phonemes). */
  seen: Uint32Array;
  /** The `common` table's ids (3 a row), and its new strings, NUL-terminated. */
  commonIds: Uint32Array;
  commonNew: Uint8Array;
}

interface Layout {
  strings: number;
  merged: number;
  common: number;
  offsetsAt: number;
  mergedAt: number;
  commonAt: number;
}

function layoutOf(seap: Uint8Array): Layout {
  const view = new DataView(seap.buffer, seap.byteOffset, seap.byteLength);
  if (seap.length < HEADER || MAGIC.some((b, i) => seap[i] !== b)) throw new Error('dictionary: not a SEAP file');
  if (view.getUint32(4, true) !== 2) throw new Error(`dictionary: SEAP version ${view.getUint32(4, true)}, expected 2`);
  const u32 = (at: number) => view.getUint32(at, true);
  return { strings: u32(8), merged: u32(12), common: u32(16), offsetsAt: u32(20), mergedAt: u32(24), commonAt: u32(28) };
}

/** Ids below this are the strings of `merged` and `common`; the other languages' come after. */
function ownStrings(seap: Uint8Array, at: Layout): number {
  const view = new DataView(seap.buffer, seap.byteOffset, seap.byteLength);
  let most = -1;
  for (let i = 0; i < 2 * at.merged; i++) most = Math.max(most, view.getUint32(at.mergedAt + 4 * i, true));
  for (let i = 0; i < 3 * at.common; i++) most = Math.max(most, view.getUint32(at.commonAt + 4 * i, true));
  return most + 1;
}

function writeHeader(out: Uint8Array, strings: number, poolBytes: number, merged: number, common: number): Layout {
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const offsetsAt = HEADER + poolBytes;
  const mergedAt = offsetsAt + 4 * strings;
  const commonAt = mergedAt + 8 * merged;
  out.set(MAGIC);
  [2, strings, merged, common, offsetsAt, mergedAt, commonAt, 0, commonAt + 12 * common].forEach((v, i) => view.setUint32(4 + 4 * i, v, true));
  return { strings, merged, common, offsetsAt, mergedAt, commonAt };
}

/** Bytes of a dictionary of `strings` strings in a pool of `poolBytes`, with no language sections. */
const sizeOf = (strings: number, poolBytes: number, merged: number, common: number) => HEADER + poolBytes + 4 * strings + 8 * merged + 12 * common;

/**
 * `seap` (a sea_g2p.bin) without its language sections and their strings: what
 * decodeDictionary gives back, cut straight out of the file.
 */
export function slimDictionary(seap: Uint8Array): Uint8Array {
  const at = layoutOf(seap);
  const view = new DataView(seap.buffer, seap.byteOffset, seap.byteLength);
  const strings = ownStrings(seap, at);
  // The pool up to the end of the tables' last string: the other languages' strings come after.
  let poolEnd = strings ? HEADER + view.getUint32(at.offsetsAt + 4 * (strings - 1), true) : HEADER;
  while (strings && seap[poolEnd++] !== 0);
  const poolBytes = poolEnd - HEADER;
  const out = new Uint8Array(sizeOf(strings, poolBytes, at.merged, at.common));
  const to = writeHeader(out, strings, poolBytes, at.merged, at.common);
  out.set(seap.subarray(HEADER, HEADER + poolBytes), HEADER);
  out.set(seap.subarray(at.offsetsAt, at.offsetsAt + 4 * strings), to.offsetsAt);
  out.set(seap.subarray(at.mergedAt, at.mergedAt + 8 * at.merged), to.mergedAt);
  out.set(seap.subarray(at.commonAt, at.commonAt + 12 * at.common), to.commonAt);
  return out;
}

/** Bytes added one at a time. */
class Bytes {
  private data = new Uint8Array(1 << 16);
  length = 0;

  push(b: number): void {
    if (this.length === this.data.length) {
      const grown = new Uint8Array(this.data.length * 2);
      grown.set(this.data);
      this.data = grown;
    }
    this.data[this.length++] = b;
  }

  done(): Uint8Array {
    return this.data.slice(0, this.length);
  }
}

/**
 * The streams of `seap` (a sea_g2p.bin as sea-g2p publishes it). Throws if the file is not
 * laid out the way its writer lays it out (then it cannot be told from its strings).
 */
export function encodeDictionary(seap: Uint8Array): DictionaryStreams {
  const at = layoutOf(seap);
  const view = new DataView(seap.buffer, seap.byteOffset, seap.byteLength);
  const strings = ownStrings(seap, at);
  const offset = (id: number) => view.getUint32(at.offsetsAt + 4 * id, true);
  /** Where string `id` starts and (its NUL) ends in the file. */
  const span = (id: number): [number, number] => {
    const start = HEADER + offset(id);
    let end = start;
    while (seap[end] !== 0) end++;
    return [start, end];
  };
  const shared = (a: number, aEnd: number, b: number, bEnd: number) => {
    const most = Math.min(aEnd - a, bEnd - b, 255);
    let n = 0;
    while (n < most && seap[a + n] === seap[b + n]) n++;
    return n;
  };

  const flags = new Uint8Array(at.merged);
  const wordPrefix = new Uint8Array(at.merged);
  const wordRest = new Bytes();
  const phonemePrefix = new Bytes();
  const phonemeRest = new Bytes();
  const seen: number[] = [];
  const commonIds = new Uint32Array(3 * at.common);
  const commonNew = new Bytes();
  let next = 0; // the next new string's id
  let pool = 0; // and its offset in the pool
  const unordered = () => new Error('dictionary: ids are not in the order of their first use');
  const takeNew = (id: number): [number, number] => {
    if (offset(id) !== pool) throw new Error('dictionary: strings are not stored in the order of their ids');
    const s = span(id);
    pool = s[1] + 1 - HEADER;
    next++;
    return s;
  };
  let word: [number, number] = [0, 0];
  let phonemes: [number, number] = [0, 0];
  for (let row = 0; row < at.merged; row++) {
    const wordId = view.getUint32(at.mergedAt + 8 * row, true);
    const phonemeId = view.getUint32(at.mergedAt + 8 * row + 4, true);
    if (wordId > next) throw unordered();
    if (wordId === next) {
      const s = takeNew(wordId);
      const n = shared(word[0], word[1], s[0], s[1]);
      wordPrefix[row] = n;
      for (let i = s[0] + n; i <= s[1]; i++) wordRest.push(seap[i]);
      word = s;
    } else {
      flags[row] |= WORD_SEEN;
      seen.push(wordId);
      word = span(wordId);
    }
    if (phonemeId === next) {
      const s = takeNew(phonemeId);
      const en = s[1] - s[0] >= 4 && EN.every((b, i) => seap[s[0] + i] === b);
      if (en) {
        flags[row] |= NEW_EN;
        s[0] += 4;
      }
      const n = shared(phonemes[0], phonemes[1], s[0], s[1]);
      phonemePrefix.push(n);
      for (let i = s[0] + n; i <= s[1]; i++) phonemeRest.push(seap[i]);
      phonemes = s;
    } else {
      if (phonemeId > next) throw unordered();
      flags[row] |= SEEN;
      seen.push(phonemeId);
    }
  }
  for (let i = 0; i < 3 * at.common; i++) {
    const id = view.getUint32(at.commonAt + 4 * i, true);
    if (id > next) throw unordered();
    commonIds[i] = id;
    if (id === next) {
      const s = takeNew(id);
      for (let b = s[0]; b <= s[1]; b++) commonNew.push(seap[b]);
    }
  }
  if (next !== strings) throw new Error('dictionary: strings of the tables are not the first of the pool');
  return {
    strings,
    poolBytes: pool,
    merged: at.merged,
    common: at.common,
    flags,
    wordPrefix,
    wordRest: wordRest.done(),
    phonemePrefix: phonemePrefix.done(),
    phonemeRest: phonemeRest.done(),
    seen: Uint32Array.from(seen),
    commonIds,
    commonNew: commonNew.done(),
  };
}

/** The dictionary of the streams `s`: a sea_g2p.bin with no language sections (slimDictionary of the one encoded). */
export function decodeDictionary(s: DictionaryStreams): Uint8Array {
  const { flags, wordPrefix, wordRest, phonemePrefix, phonemeRest, seen, commonIds, commonNew } = s;
  if (flags.length !== s.merged || wordPrefix.length !== s.merged || commonIds.length !== 3 * s.common) throw new Error('dictionary: damaged streams');
  const out = new Uint8Array(sizeOf(s.strings, s.poolBytes, s.merged, s.common));
  const at = writeHeader(out, s.strings, s.poolBytes, s.merged, s.common);
  const put32 = (to: number, v: number) => {
    out[to] = v;
    out[to + 1] = v >>> 8;
    out[to + 2] = v >>> 16;
    out[to + 3] = v >>> 24;
  };
  const offsetsAt = at.offsetsAt;
  /** Where string `id`, written already, starts. */
  const startOf = (id: number) => {
    const o = offsetsAt + 4 * id;
    return HEADER + (out[o] | (out[o + 1] << 8) | (out[o + 2] << 16) | (out[o + 3] << 24)) >>> 0;
  };
  const end = HEADER + s.poolBytes;
  let to = HEADER; // where the next new string goes
  let next = 0; // and its id
  let w = 0; // read positions of the streams
  let p = 0;
  let pn = 0;
  let sn = 0;
  let word = 0; // where the word before starts, and the new phonemes before
  let phonemes = 0;
  const fail = () => new Error('dictionary: damaged streams');
  for (let row = 0, table = at.mergedAt; row < s.merged; row++, table += 8) {
    const f = flags[row];
    if (f & WORD_SEEN) {
      const id = seen[sn++];
      if (!(id < next)) throw fail();
      put32(table, id);
      word = startOf(id);
    } else {
      put32(table, next);
      put32(offsetsAt + 4 * next++, to - HEADER);
      const start = to;
      const n = wordPrefix[row];
      if (to + n >= end) throw fail();
      for (let i = 0; i < n; i++) out[to++] = out[word + i];
      for (let b = wordRest[w++]; b; b = wordRest[w++]) {
        if (to >= end) throw fail();
        out[to++] = b;
      }
      to++; // its NUL
      word = start;
    }
    if (f & SEEN) {
      const id = seen[sn++];
      if (!(id < next)) throw fail();
      put32(table + 4, id);
    } else {
      put32(table + 4, next);
      put32(offsetsAt + 4 * next++, to - HEADER);
      if (f & NEW_EN) {
        if (to + 4 >= end) throw fail();
        out[to++] = EN[0];
        out[to++] = EN[1];
        out[to++] = EN[2];
        out[to++] = EN[3];
      }
      const start = to;
      const n = phonemePrefix[pn++];
      if (to + n >= end) throw fail();
      for (let i = 0; i < n; i++) out[to++] = out[phonemes + i];
      for (let b = phonemeRest[p++]; b; b = phonemeRest[p++]) {
        if (to >= end) throw fail();
        out[to++] = b;
      }
      to++;
      phonemes = start;
    }
  }
  let c = 0;
  for (let i = 0; i < 3 * s.common; i++) {
    const id = commonIds[i];
    if (id > next) throw fail();
    put32(at.commonAt + 4 * i, id);
    if (id < next) continue;
    put32(offsetsAt + 4 * next++, to - HEADER);
    for (let b = commonNew[c++]; b; b = commonNew[c++]) {
      if (to >= end) throw fail();
      out[to++] = b;
    }
    to++;
  }
  if (to !== end || next !== s.strings || w !== wordRest.length || p !== phonemeRest.length || pn !== phonemePrefix.length || sn !== seen.length || c !== commonNew.length) throw fail();
  return out;
}
