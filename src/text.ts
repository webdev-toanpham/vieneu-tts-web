// VieNeu-TTS's text pipeline, ported from vieneu_utils/phonemize_text.py and core_utils.py
// (VieNeu-TTS a379529): what its server does with the text of one request before the model
// runs. Raw text → chunks of ≤ 256 normalized characters, each with the pause that follows
// it → phonemes (sea-g2p) → the cap on audio frames for each chunk.
//
// Kept close to the Python, function for function, so the two can be compared;
// fixtures/text.json holds the Python outputs the tests check against. Lengths and
// indexes are in code points, as Python's are.

import { joinAudio } from './wav';

/** The sea-g2p calls the pipeline needs (the WebAssembly build, or a stand-in in tests). */
export interface G2p {
  /** `Normalizer("vi").normalize(text, punc_norm)` */
  normalize(text: string, puncNorm: boolean): string;
  /** `SEAPipeline("vi").run(text, punc_norm)`: normalize, then phonemize. */
  run(text: string, puncNorm: boolean): string;
  /** `punc_norm(text)`: settle the trailing punctuation. */
  puncNorm(text: string): string;
}

export type Gap = 'para' | 'sentence' | 'minor';

/** Pause (s) after a chunk, by boundary: paragraph, sentence, inside a sentence. */
export const GAP_SILENCE: Record<Gap, number> = { para: 0.7, sentence: 0.5, minor: 0.3 };

const cpLen = (s: string) => {
  let n = 0;
  for (const _ of s) n++;
  return n;
};
const isSpace = (ch: string) => /^\s$/u.test(ch);
const hasLetter = (s: string) => /\p{L}/u.test(s);

// ── Sentences (core_utils.split_into_sentences) ───────────────────────────────────────

const OPEN_TO_CLOSE: Record<string, string> = {
  '(': ')', '[': ']', '{': '}',
  '“': '”', '‘': '’', '«': '»', '‹': '›', '「': '」', '『': '』',
};
const OPENERS = new Set(Object.keys(OPEN_TO_CLOSE));
const CLOSERS = new Set(Object.values(OPEN_TO_CLOSE));
const SYMMETRIC_QUOTE = '"';
const SENT_END_CHARS = new Set('.!?…');
const TRAILING_CLOSE = new Set([...CLOSERS, ...'"\'’”']);

/** Cut at `.!?…` outside brackets and quotes; `balanced` is false when one never closes. */
function scanSentences(text: string, quoteAware: boolean): [string[], boolean] {
  const chars = Array.from(text);
  const sentences: string[] = [];
  const n = chars.length;
  let start = 0;
  let i = 0;
  let depth = 0;
  let inQuote = false;
  while (i < n) {
    const ch = chars[i];
    if (quoteAware && ch === SYMMETRIC_QUOTE) {
      inQuote = !inQuote;
    } else if (quoteAware && OPENERS.has(ch)) {
      depth += 1;
    } else if (quoteAware && CLOSERS.has(ch)) {
      if (depth) depth -= 1;
    } else if (SENT_END_CHARS.has(ch) && depth === 0 && !inQuote) {
      let j = i + 1;
      while (j < n && SENT_END_CHARS.has(chars[j])) j++;
      while (j < n && TRAILING_CLOSE.has(chars[j])) j++;
      // A boundary only before a space or the end: "3.5 triệu" stays whole.
      if (j >= n || isSpace(chars[j])) {
        sentences.push(chars.slice(start, j).join(''));
        start = i = j;
        continue;
      }
      i = j;
      continue;
    }
    i++;
  }
  if (start < n) sentences.push(chars.slice(start).join(''));
  return [sentences.map((s) => s.trim()).filter(Boolean), depth === 0 && !inQuote];
}

export function splitIntoSentences(text: string): string[] {
  if (!text) return [];
  const [sentences, balanced] = scanSentences(text, true);
  return balanced ? sentences : scanSentences(text, false)[0];
}

// ── Packing sentences into chunks (core_utils.pack_sentences_into_chunks) ─────────────

const CONN_WORDS = new Set('và nhưng hoặc song rồi nên vì nếu khi để do bởi'.split(' '));
const CONN_PAIRS = new Set(
  [
    ['sau', 'khi'], ['trước', 'khi'], ['trong', 'khi'], ['mỗi', 'khi'],
    ['đến', 'khi'], ['tới', 'khi'], ['cho', 'nên'], ['cho', 'đến'],
    ['bởi', 'vì'], ['nếu', 'như'], ['tuy', 'nhiên'], ['thế', 'nhưng'],
    ['vì', 'vậy'], ['vì', 'thế'], ['do', 'đó'], ['sau', 'đó'],
  ].map(([a, b]) => `${a} ${b}`),
);
const isPair = (a: string, b: string) => CONN_PAIRS.has(`${a} ${b}`);
const CONN_STRIP = new Set('"\'“”‘’()[]«»…');
const CHUNK_TAIL_SLACK = 15;
const NUMBER_WORDS = new Set(
  ('không một mốt hai ba bốn tư năm lăm sáu bảy tám chín mười mươi trăm nghìn ngàn ' +
    'triệu tỷ tỉ linh lẻ phẩy chấm').split(' '),
);
const RE_MINOR_PUNCT = /(?<=[,;:\-–—])\s+/u;

function connKey(token: string): string {
  const chars = Array.from(token);
  let a = 0;
  let b = chars.length;
  while (a < b && CONN_STRIP.has(chars[a])) a++;
  while (b > a && CONN_STRIP.has(chars[b - 1])) b--;
  return chars.slice(a, b).join('').toLowerCase();
}

const tailSlack = (maxChars: number) => Math.min(CHUNK_TAIL_SLACK, Math.floor(maxChars / 8));

/** Would `addLen` more characters (after one space) still fit: under the cap, or short enough for the slack. */
function fits(curLen: number, addLen: number, maxChars: number): boolean {
  const total = curLen ? curLen + 1 + addLen : addLen;
  const slack = tailSlack(maxChars);
  return total <= maxChars || (addLen <= slack && total <= maxChars + slack);
}

function isNumberWord(token: string): boolean {
  const key = connKey(token);
  return NUMBER_WORDS.has(key) || /^\p{Nd}+$/u.test(key);
}

/** Length of `words.slice(start, end).join(' ')`. */
function spanLen(words: string[], start: number, end: number): number {
  if (end <= start) return 0;
  let n = end - start - 1;
  for (let i = start; i < end; i++) n += cpLen(words[i]);
  return n;
}

/** A word `<en>…</en>` run counts as one token. */
const tokenizeKeepEn = (s: string) => s.match(/<en>[\s\S]*?<\/en>|\S+/giu) ?? [];

/** Where to cut `words` after `start`: closest to `target`, before a connective if possible. */
function balancedCut(words: string[], start: number, target: number, maxChars: number, minLeft: number): number {
  let bestNat: [number, number] | null = null;
  let bestPlain: [number, number] | null = null;
  let endCap = start + 1;
  for (let j = start + 1; j < words.length; j++) {
    const left = spanLen(words, start, j);
    if (left > maxChars) break;
    endCap = j;
    const key = connKey(words[j]);
    const prev = connKey(words[j - 1]);
    const nxt = j + 1 < words.length ? connKey(words[j + 1]) : '';
    const d = Math.abs(left - target);
    const insidePair = isPair(prev, key);
    const natural = (CONN_WORDS.has(key) || isPair(key, nxt)) && !CONN_WORDS.has(prev);
    if (natural && !insidePair && left >= minLeft && (bestNat === null || d < bestNat[0])) bestNat = [d, j];
    const plainOk = !insidePair && !(isNumberWord(words[j - 1]) && isNumberWord(words[j]));
    if (plainOk && (bestPlain === null || d < bestPlain[0])) bestPlain = [d, j];
  }
  if (bestNat !== null) return bestNat[1];
  if (bestPlain !== null) return bestPlain[1];
  let end = endCap;
  while (end > start + 1 && isPair(connKey(words[end - 1]), connKey(words[end]))) end--;
  return end;
}

/** Cut a part with no punctuation left into even pieces of ≤ `maxChars`. */
function splitLongPart(part: string, maxChars: number): string[] {
  const words = tokenizeKeepEn(part);
  const minLeft = Math.floor(maxChars / 3);
  const pieces: string[] = [];
  let start = 0;
  while (start < words.length) {
    const rest = spanLen(words, start, words.length);
    if (rest <= maxChars) {
      pieces.push(words.slice(start).join(' '));
      break;
    }
    let full = start + 1;
    while (full < words.length && spanLen(words, start, full + 1) <= maxChars) full++;
    if (fits(spanLen(words, start, full), spanLen(words, full, words.length), maxChars)) {
      pieces.push(words.slice(start).join(' '));
      break;
    }
    const nPieces = Math.ceil(rest / maxChars);
    const end = balancedCut(words, start, rest / nPieces, maxChars, minLeft);
    pieces.push(words.slice(start, end).join(' '));
    start = end;
  }
  return pieces;
}

export function packSentencesIntoChunks(sentences: string[], maxChars = 256): string[] {
  const finalChunks: string[] = [];
  let buffer = '';
  for (const raw of sentences) {
    const sentence = raw.trim();
    if (!sentence) continue;
    if (cpLen(sentence) > maxChars) {
      if (buffer) {
        finalChunks.push(buffer);
        buffer = '';
      }
      for (const p of sentence.split(RE_MINOR_PUNCT)) {
        const part = p.trim();
        if (!part) continue;
        if (fits(cpLen(buffer), cpLen(part), maxChars)) {
          buffer = buffer ? `${buffer} ${part}` : part;
        } else {
          if (buffer) finalChunks.push(buffer);
          buffer = part;
          if (cpLen(buffer) > maxChars) {
            const pieces = splitLongPart(buffer, maxChars);
            finalChunks.push(...pieces.slice(0, -1));
            buffer = pieces.length ? pieces[pieces.length - 1] : '';
          }
        }
      }
    } else if (buffer && !fits(cpLen(buffer), cpLen(sentence), maxChars)) {
      finalChunks.push(buffer);
      buffer = sentence;
    } else {
      buffer = buffer ? `${buffer} ${sentence}` : sentence;
    }
  }
  if (buffer) finalChunks.push(buffer);
  return finalChunks.map((c) => c.trim()).filter(Boolean);
}

/** The boundary after `chunk`: a sentence end (.!?) or a pause inside a sentence. */
export function classifyGap(chunk: string): Gap {
  const c = chunk.trimEnd();
  return c && '.!?'.includes(c[c.length - 1]) ? 'sentence' : 'minor';
}

// ── Inline cues ([cười] → <|emotion_1|>) ───────────────────────────────────────────

const EMOTION_TAG_TO_K: Record<string, number> = {
  chuckle: 1, 'cười': 1, cuoi: 1,
  sigh: 2, 'thở dài': 2, 'tho dai': 2,
  'clear throat': 3, 'hắng giọng': 3, 'hang giong': 3,
};
const EMOTION_SPLIT_RE = /(\[[^\]]+\]|<\|emotion_\d+\|>)/u;
const EMOTION_TOKEN_RE = /<\|emotion_\d+\|>/gu;
const ATTACHING_PUNCT = new Set('.,!?;:…)]}"\'’”');
const hasCues = (text: string) => text.includes('[') || text.includes('<|emotion_');

/** A `[tag]` / `<|emotion_k|>` part as its `<|emotion_k|>` token, or null for any other bracket. */
function emotionTagToken(tag: string): string | null {
  const t = tag.trim();
  if (t.startsWith('<|')) return t;
  const k = EMOTION_TAG_TO_K[t.slice(1, -1).trim().toLowerCase()];
  return k !== undefined ? `<|emotion_${k}|>` : null;
}

// ── Text → chunks (phonemize_text.normalize_to_chunks_v3_with_gaps) ─────────────────

function normalizeSentenceKeepCues(sentence: string, g2p: G2p): string {
  if (!hasCues(sentence)) return g2p.normalize(sentence, false);
  const parts: string[] = [];
  sentence.split(EMOTION_SPLIT_RE).forEach((part, i) => {
    if (i % 2 === 1) parts.push(emotionTagToken(part) ?? part);
    else if (part.trim()) parts.push(g2p.normalize(part, false));
  });
  return parts.filter(Boolean).join(' ');
}

/** Raw text → paragraphs → normalized sentences (split first: normalization drops the quotes). */
function normalizedSentencesByPara(text: string, g2p: G2p, keepCues: boolean): string[][] {
  const out: string[][] = [];
  for (const para of text.split(/[\r\n]+/u)) {
    if (!para.trim()) continue;
    const sentences = splitIntoSentences(para);
    if (!sentences.length) continue;
    out.push(sentences.map((s) => (keepCues ? normalizeSentenceKeepCues(s, g2p) : g2p.normalize(s, false))));
  }
  return out;
}

const effectiveLen = (chunk: string) => cpLen(chunk.replace(EMOTION_TOKEN_RE, '').trim());

/** Join chunks shorter than `minChars` to a neighbour: a 1–2 word chunk alone makes the model babble. */
export function mergeShortChunks(chunks: string[], gaps: Gap[], minChars: number): [string[], Gap[]] {
  chunks = [...chunks];
  gaps = [...gaps];
  while (chunks.length > 1) {
    const short = chunks.map((c, i) => [effectiveLen(c), i] as const).filter(([len]) => len < minChars);
    if (!short.length) break;
    const i = short.reduce((a, b) => (b[0] < a[0] ? b : a))[1];
    // (prefer not across a paragraph break, then the longer neighbour); a tie goes right
    let side: 'R' | 'L' | null = null;
    let best: [number, number] | null = null;
    const consider = (key: [number, number], s: 'R' | 'L') => {
      if (!best || key[0] > best[0] || (key[0] === best[0] && key[1] > best[1])) {
        best = key;
        side = s;
      }
    };
    if (i < chunks.length - 1) consider([gaps[i] !== 'para' ? 1 : 0, -cpLen(chunks[i + 1])], 'R');
    if (i > 0) consider([gaps[i - 1] !== 'para' ? 1 : 0, -cpLen(chunks[i - 1])], 'L');
    if (side === 'R') {
      chunks[i] = `${chunks[i]} ${chunks.splice(i + 1, 1)[0]}`;
      gaps.splice(i, 1);
    } else {
      chunks[i - 1] = `${chunks[i - 1]} ${chunks.splice(i, 1)[0]}`;
      gaps.splice(i - 1, 1);
    }
  }
  return [chunks, gaps];
}

/** `(chunks, gaps)`: `gaps[i]` is the boundary between `chunks[i]` and `chunks[i + 1]`. */
export function normalizeToChunks(text: string, g2p: G2p, maxChars = 256, minChunkChars = 20): [string[], Gap[]] {
  if (!text) return [[], []];
  let chunks: string[] = [];
  let gaps: Gap[] = [];
  for (const sentences of normalizedSentencesByPara(text, g2p, hasCues(text))) {
    const paraChunks = packSentencesIntoChunks(sentences, maxChars);
    if (!paraChunks.length) continue;
    if (chunks.length) gaps.push('para');
    paraChunks.forEach((ch, j) => {
      if (j > 0) gaps.push('sentence');
      chunks.push(ch);
    });
  }
  chunks = chunks.map((c) => g2p.puncNorm(c));
  gaps = gaps.map((g, i) => (g === 'para' ? g : classifyGap(chunks[i])));
  return mergeShortChunks(chunks, gaps, minChunkChars);
}

// ── Chunk → phonemes (phonemize_text.phonemize_text_with_emotions) ───────────────────

export function phonemize(text: string, g2p: G2p): string {
  if (!hasCues(text)) return g2p.run(text, true);
  let out = '';
  text.split(EMOTION_SPLIT_RE).forEach((part, i) => {
    const token = i % 2 === 1 ? emotionTagToken(part) : null;
    if (token !== null) {
      out = out ? `${out} ${token}` : token;
      return;
    }
    const ph = part && part.trim() ? g2p.run(part, false) : '';
    if (!ph) return;
    if (!out) out = ph;
    else if (ATTACHING_PUNCT.has(ph[0])) out += ph;
    else out += ` ${ph}`;
  });
  return g2p.puncNorm(out);
}

// ── Frame cap (core_utils.max_expected_frames) ───────────────────────────────────────

const MAX_FRAMES_PER_PHONE = 2.0;
const FRAME_CAP_SLACK = 24;
const FRAME_MARKUP_RE = /<\|emotion_\d+\|>|<\/?en>/gu;
const SINGLE_WORD_MAX_FRAMES = 13;
const SYLLABLE_CAP_PER_EXTRA = 5;
const SYLLABLE_CAP_MAX_SYL = 4;
const SINGLE_WORD_MAX_PHONES = 24;
const IPA_VOWELS = new Set('aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ');

/** Estimated syllables in a sea-g2p phoneme string (a Vietnamese word is one). */
export function syllableCount(phonemes: string): number {
  const stripped = (phonemes || '').replace(FRAME_MARKUP_RE, '');
  let total = 0;
  for (const tok of stripped.split(/\s+/u).filter(Boolean)) {
    let groups = 0;
    let inV = false;
    let consonantSeen = true;
    for (const ch of tok) {
      if (IPA_VOWELS.has(ch)) {
        if (!inV && consonantSeen) groups++;
        inV = true;
        consonantSeen = false;
      } else if ('ːˈˌ'.includes(ch) || /^\p{Nd}$/u.test(ch)) {
        if ('ˈˌ'.includes(ch) && groups > 0) {
          inV = false;
          consonantSeen = true;
        } else {
          inV = false;
        }
      } else {
        inV = false;
        consonantSeen = true;
      }
    }
    if (hasLetter(tok)) total += Math.max(1, groups);
  }
  return total;
}

const isCueOnly = (phonemes: string) =>
  (phonemes || '').includes('<|emotion_') && !hasLetter((phonemes || '').replace(FRAME_MARKUP_RE, ''));

/** Most audio frames a chunk with these phonemes can reasonably need (stops a short chunk babbling on). */
export function maxExpectedFrames(phonemes: string): number {
  const effLen = cpLen((phonemes || '').replace(FRAME_MARKUP_RE, ''));
  let cap = FRAME_CAP_SLACK + Math.ceil(MAX_FRAMES_PER_PHONE * effLen);
  if (isCueOnly(phonemes)) return Math.min(cap, SINGLE_WORD_MAX_FRAMES);
  if (!(phonemes || '').includes('<|emotion_')) {
    const syl = Math.max(1, syllableCount(phonemes));
    if (syl <= SYLLABLE_CAP_MAX_SYL && effLen <= SINGLE_WORD_MAX_PHONES * syl) {
      cap = Math.min(cap, SINGLE_WORD_MAX_FRAMES + SYLLABLE_CAP_PER_EXTRA * (syl - 1));
    }
  }
  return cap;
}

// ── Joining chunk audio (core_utils.pause_pad_samples) ───────────────────────────────

/** Silent samples at the start and end of `wav` (10 ms mean |x| windows under -45 dB). */
function edgeSilence(wav: Float32Array, sr: number): [number, number] {
  const n = wav.length;
  const win = Math.max(1, Math.floor(0.01 * sr));
  const nWin = Math.floor(n / win);
  if (nWin === 0) return [n, 0];
  const thresh = 10 ** (-45 / 20);
  let first = -1;
  let last = -1;
  for (let w = 0; w < nWin; w++) {
    let s = 0;
    for (let i = w * win, e = i + win; i < e; i++) s += Math.abs(wav[i]);
    if (s / win > thresh) {
      if (first < 0) first = w;
      last = w;
    }
  }
  if (first < 0) return [n, 0];
  return [first * win, n - (last + 1) * win];
}

/** Zeros to put between two chunks so the audible pause reaches `pauseS` (0 if their own silence is enough). */
export function pausePadSamples(prev: Float32Array, next: Float32Array, sr: number, pauseS: number): number {
  let [leadPrev, tail] = edgeSilence(prev, sr);
  if (leadPrev === prev.length) tail = prev.length;
  const [lead] = edgeSilence(next, sr);
  return Math.max(0, Math.floor(pauseS * sr) - tail - lead);
}

/**
 * Joins chunks with their pauses as the audio comes, piece by piece: what joining whole
 * chunks with pausePadSamples gives, sent on as soon as it is known. A chunk's pieces wait
 * only until its first sound (its leading silence sets the pause before it).
 */
export class ChunkJoiner {
  private prevTail: number | null = null;
  private pause = 0;
  private held: Float32Array[] = [];
  private chunk: Float32Array[] = [];
  private started = false;
  private sent = 0;

  constructor(
    private readonly sr: number,
    private readonly emit: (audio: Float32Array) => void,
  ) {}

  /** Samples sent so far. */
  get length(): number {
    return this.sent;
  }

  /** A chunk begins; `pauseS`: the pause wanted between the previous chunk and this one. */
  startChunk(pauseS: number): void {
    this.pause = pauseS;
    this.held = [];
    this.chunk = [];
    this.started = false;
  }

  push(piece: Float32Array): void {
    if (!piece.length) return;
    this.chunk.push(piece);
    if (this.started) this.send(piece);
    else {
      this.held.push(piece);
      this.tryStart(false);
    }
  }

  endChunk(): void {
    this.tryStart(true);
    if (!this.chunk.length) return; // no audio: as if the chunk were not there
    const wav = joinAudio(this.chunk);
    const [lead, tail] = edgeSilence(wav, this.sr);
    this.prevTail = lead === wav.length ? wav.length : tail;
    this.chunk = [];
  }

  private tryStart(final: boolean): void {
    if (this.started || !this.held.length) return;
    const head = joinAudio(this.held);
    // A complete window with sound fixes the leading silence; else wait for more audio.
    const [lead] = edgeSilence(head, this.sr);
    if (lead === head.length && !final) return;
    if (this.prevTail !== null) {
      const pad = Math.max(0, Math.floor(this.pause * this.sr) - this.prevTail - lead);
      if (pad > 0) this.send(new Float32Array(pad));
    }
    this.send(head);
    this.held = [];
    this.started = true;
  }

  private send(audio: Float32Array): void {
    this.sent += audio.length;
    this.emit(audio);
  }
}
