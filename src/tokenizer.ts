// VieNeu-TTS's phoneme tokenizer (tokenizer.json, Hugging Face `tokenizers`): byte-level
// BPE, GPT-2 style. Only what that file uses is implemented: added (special) tokens split
// out first, NFC, the pre-tokenizer's split regex, bytes as GPT-2's printable characters,
// then the 119 merges by rank. `encode(text)` = `Tokenizer.encode(text, add_special_tokens=False).ids`.

export interface TokenizerJson {
  added_tokens: Array<{ id: number; content: string }>;
  model: { vocab: Record<string, number>; merges: Array<string[] | string>; unk_token: string | null };
}

/** GPT-2's bytes_to_unicode: every byte as a printable character. */
function byteChars(): string[] {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const out: string[] = new Array(256);
  bs.forEach((b, i) => (out[b] = String.fromCodePoint(cs[i])));
  return out;
}

// The pre-tokenizer's pattern; (?i:'s|…) spelled out, as JavaScript has no inline flags.
const SPLIT =
  /'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

export class PhonemeTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly ranks = new Map<string, number>();
  private readonly special: Map<string, number>;
  private readonly specialRe: RegExp | null;
  private readonly unk: number | undefined;
  private readonly bytes = byteChars();
  private readonly encoder = new TextEncoder();
  private readonly cache = new Map<string, number[]>();

  constructor(json: TokenizerJson) {
    this.vocab = new Map(Object.entries(json.model.vocab));
    json.model.merges.forEach((m, i) => this.ranks.set(Array.isArray(m) ? `${m[0]} ${m[1]}` : m, i));
    this.special = new Map(json.added_tokens.map((t) => [t.content, t.id]));
    const escaped = [...this.special.keys()].sort((a, b) => b.length - a.length).map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    this.specialRe = escaped.length ? new RegExp(`(${escaped.join('|')})`, 'u') : null;
    this.unk = json.model.unk_token != null ? this.vocab.get(json.model.unk_token) : undefined;
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    const parts = this.specialRe ? text.split(this.specialRe) : [text];
    parts.forEach((part, i) => {
      if (!part) return;
      if (i % 2 === 1) ids.push(this.special.get(part)!);
      else for (const piece of this.pretokenize(part.normalize('NFC'))) ids.push(...this.bpe(piece));
    });
    return ids;
  }

  /** The split regex keeps matches and whatever lies between them. */
  private *pretokenize(text: string): Generator<string> {
    let at = 0;
    for (const m of text.matchAll(SPLIT)) {
      if (m.index > at) yield text.slice(at, m.index);
      yield m[0];
      at = m.index + m[0].length;
    }
    if (at < text.length) yield text.slice(at);
  }

  private bpe(piece: string): number[] {
    const cached = this.cache.get(piece);
    if (cached) return cached;
    let word = Array.from(this.encoder.encode(piece), (b) => this.bytes[b]);
    while (word.length > 1) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i < word.length - 1; i++) {
        const r = this.ranks.get(`${word[i]} ${word[i + 1]}`);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          best = i;
        }
      }
      if (best < 0) break;
      // merge every occurrence of that pair, left to right
      const [a, b] = [word[best], word[best + 1]];
      const merged: string[] = [];
      for (let i = 0; i < word.length; i++) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
          merged.push(a + b);
          i++;
        } else merged.push(word[i]);
      }
      word = merged;
    }
    const ids: number[] = [];
    for (const sym of word) {
      const id = this.vocab.get(sym);
      if (id !== undefined) ids.push(id);
      else if (this.unk !== undefined) ids.push(this.unk);
    }
    if (this.cache.size < 4096) this.cache.set(piece, ids);
    return ids;
  }
}
