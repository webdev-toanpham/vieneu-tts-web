import { describe, expect, it } from 'vitest';
import fixture from './fixtures/model.json';
import config from '../src/assets/config.json';
import voices from '../src/assets/voices.json';
import tokenizerJson from '../src/assets/tokenizer.json';
import { Embedder, RepetitionWindow, SAMPLING, headsFromNpz, matvec, readNpz, sample, speakerAnchor, type VoicePreset } from '../src/model';
import { PhonemeTokenizer } from '../src/tokenizer';
import { DEFAULT_VOICE } from '../src/voices';
import { fs, testData } from './data';

describe('sample', () => {
  const logits = (...xs: number[]) => Float32Array.from(xs);
  const greedy = { ...SAMPLING, temperature: 0 };

  it('takes the largest logit without temperature', () => {
    expect(sample(logits(0.1, 3, 2, -1), null, greedy)).toBe(1);
  });

  it('penalizes codes used recently, both positive and negative logits', () => {
    const hist = new RepetitionWindow(64);
    hist.add(1);
    const lg = logits(2.9, 3, -1, -1.1);
    expect(sample(lg, hist, { ...greedy, repetitionPenalty: 1.2 })).toBe(0);
    expect(lg[1]).toBeCloseTo(2.5);
    hist.add(2);
    const neg = logits(-1, -2, -0.9);
    sample(neg, hist, greedy);
    expect(neg[2]).toBeCloseTo(-1.08);
  });

  it('forgets a code once it leaves the window', () => {
    const hist = new RepetitionWindow(2);
    hist.add(5);
    hist.add(5);
    hist.add(6);
    expect([...hist.seen]).toEqual([
      [5, 1],
      [6, 1],
    ]);
    hist.add(7);
    expect([...hist.seen.keys()]).toEqual([6, 7]);
  });

  it('draws only among the top k', () => {
    const lg = () => logits(5, 4.9, 4.8, 0, 0, 0, 0, 0);
    const seen = new Set<number>();
    for (let r = 0; r < 1; r += 0.01) seen.add(sample(lg(), null, { ...SAMPLING, topK: 3, topP: 1 }, () => r));
    expect([...seen].sort()).toEqual([0, 1, 2]);
  });

  it('keeps candidates while the mass before them is under top_p', () => {
    // softmax ≈ [0.88, 0.12, ~0]: with top_p 0.5 only the first survives.
    const lg = () => logits(4, 2, -6);
    for (const r of [0, 0.5, 0.999]) expect(sample(lg(), null, { ...SAMPLING, temperature: 1, topP: 0.5 }, () => r)).toBe(0);
    expect(sample(lg(), null, { ...SAMPLING, temperature: 1, topP: 0.95 }, () => 0.99)).toBe(1);
  });

  it('follows the distribution', () => {
    const counts = [0, 0];
    for (let i = 0; i < 1000; i++) counts[sample(logits(Math.log(3), 0), null, { ...SAMPLING, temperature: 1, topP: 1 }, () => (i + 0.5) / 1000)]++;
    expect(counts).toEqual([750, 250]);
  });
});

describe('matvec', () => {
  it('multiplies rows of a table by a vector slice', () => {
    const table = Float32Array.from([1, 2, 3, 4, 0, 0, 0, 1]);
    const vec = Float32Array.from([9, 1, 1, 1, 1]);
    const out = new Float32Array(2);
    matvec(table, 0, 2, 4, vec, 1, out);
    expect([...out]).toEqual([10, 1]);
  });
});

describe('voices', () => {
  it('defaults to the voice VieNeu-TTS defaults to', () => {
    expect(DEFAULT_VOICE).toBe(voices.default_voice);
  });
});

// The heads (52 MB, not in the repo): `npm run test-data` downloads them, or point
// VIENEU_HEADS at a vieneu_v3_heads.npz (same revision as src/files.ts).
const headsPath = testData('VIENEU_HEADS', 'vieneu_v3_heads.npz');

describe.skipIf(!headsPath)('heads and prompt, against the Python', () => {
  if (!headsPath) return; // vitest still runs the body of a skipped describe
  const file = fs.readFileSync(headsPath!);
  const arrays = readNpz(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer);
  const heads = headsFromNpz(arrays);
  const tokenizer = new PhonemeTokenizer(tokenizerJson);
  const presets = voices.presets as Record<string, VoicePreset>;

  it('reads every array of the npz with its shape', () => {
    expect(Object.fromEntries([...arrays].map(([k, v]) => [k, v.shape]))).toEqual(fixture.heads);
    expect(heads.lnEps).toBeGreaterThan(0);
  });

  it.each(fixture.voices)('builds the anchor and prompt of $name', (v) => {
    const anchor = speakerAnchor(heads, presets[v.name].speaker_emb);
    v.anchor.forEach((x, i) => expect(anchor[i]).toBeCloseTo(x, 4));
    const prompt = new Embedder(config, heads, anchor).prompt(tokenizer.encode(v.phonemes), presets[v.name].codes);
    expect(prompt.length).toBe(v.promptLength);
    for (const [row, values] of Object.entries(v.rows as Partial<Record<string, number[]>>)) {
      const at = Number(row) * config.hidden_size;
      values?.forEach((x, i) => expect(prompt.data[at + i]).toBeCloseTo(x, 4));
    }
  });
});
