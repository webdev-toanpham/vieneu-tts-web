import { describe, expect, it } from 'vitest';
import fixture from './fixtures/text.json';
import tokenizerJson from '../src/assets/tokenizer.json';
import {
  ChunkJoiner,
  type G2p,
  type Gap,
  maxExpectedFrames,
  mergeShortChunks,
  normalizeToChunks,
  packSentencesIntoChunks,
  pausePadSamples,
  phonemize,
  splitIntoSentences,
  syllableCount,
} from '../src/text';
import { PhonemeTokenizer } from '../src/tokenizer';
import { joinAudio } from '../src/wav';
import { fs, testData } from './data';

// fixtures/text.json is what VieNeu-TTS's own Python pipeline produces for the same input
// (tools/vieneu-web/make-fixtures.py); the port has to match it exactly.

const tokenizer = new PhonemeTokenizer(tokenizerJson);

describe('VieNeu text pipeline, against the Python', () => {
  it.each(fixture.sentences)('splits sentences: $text', ({ text, sentences }) => {
    expect(splitIntoSentences(text)).toEqual(sentences);
  });

  it.each(fixture.pack.map((p, i) => ({ ...p, i })))('packs sentences into chunks #$i (≤ $maxChars)', (p) => {
    expect(packSentencesIntoChunks(p.sentences, p.maxChars)).toEqual(p.chunks);
  });

  it.each(fixture.merge.map((m, i) => ({ ...m, i })))('merges short chunks #$i', (m) => {
    expect(mergeShortChunks(m.chunks, m.gaps as Gap[], m.minChars)).toEqual(m.out);
  });

  it.each(fixture.phonemeStrings)('counts syllables and frames: "$phonemes"', (p) => {
    expect(syllableCount(p.phonemes)).toBe(p.syllables);
    expect(maxExpectedFrames(p.phonemes)).toBe(p.maxFrames);
  });

  it.each(fixture.phonemeStrings)('tokenizes "$phonemes"', (p) => {
    expect(tokenizer.encode(p.phonemes)).toEqual(p.ids);
  });

  it('tokenizes every phoneme string of the end-to-end texts', () => {
    for (const t of fixture.texts) t.phonemes.forEach((ph, i) => expect(tokenizer.encode(ph)).toEqual(t.ids[i]));
  });
});

describe('pausePadSamples', () => {
  const sr = 1000;
  const tone = (n: number) => Float32Array.from({ length: n }, (_, i) => (i % 2 ? 0.5 : -0.5));
  const join = (...parts: Float32Array[]) => {
    const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
    let at = 0;
    for (const p of parts) out.set(p, (at += p.length) - p.length);
    return out;
  };

  it('pads up to the pause when the chunks have no silence of their own', () => {
    expect(pausePadSamples(tone(500), tone(500), sr, 0.5)).toBe(500);
  });

  it('counts the silence already at the end of one chunk and the start of the next', () => {
    const prev = join(tone(400), new Float32Array(100));
    const next = join(new Float32Array(200), tone(300));
    expect(pausePadSamples(prev, next, sr, 0.5)).toBe(200);
  });

  it('adds nothing when that silence is already long enough', () => {
    expect(pausePadSamples(join(tone(100), new Float32Array(600)), tone(100), sr, 0.5)).toBe(0);
  });
});

// End to end needs the sea-g2p dictionary (63 MB, not in the repo): `npm run test-data`
// downloads it, or point SEA_G2P_DICT at a sea_g2p.bin (v0.9.1).
const dictPath = testData('SEA_G2P_DICT', 'sea_g2p.bin');

describe.skipIf(!dictPath)('VieNeu text pipeline end to end, with sea-g2p (WebAssembly)', async () => {
  if (!dictPath) return; // vitest still runs the body of a skipped describe
  const wasm = await import('../src/g2p/sea_g2p.js');
  wasm.initSync({ module: fs.readFileSync(new URL('../src/g2p/sea_g2p_bg.wasm', import.meta.url)) });
  const sea = new wasm.SeaG2p(fs.readFileSync(dictPath!));
  const g2p: G2p = {
    normalize: (text, punc) => sea.normalize(text, punc),
    run: (text, punc) => sea.run(text, punc),
    puncNorm: (text) => wasm.puncNorm(text),
  };

  it.each(fixture.texts)('$text', (t) => {
    const [chunks, gaps] = normalizeToChunks(t.text, g2p);
    expect(chunks).toEqual(t.chunks);
    expect(gaps).toEqual(t.gaps);
    const phonemes = chunks.map((c) => phonemize(c, g2p));
    expect(phonemes).toEqual(t.phonemes);
    expect(phonemes.map(maxExpectedFrames)).toEqual(t.maxFrames);
    expect(phonemes.map((p) => tokenizer.encode(p))).toEqual(t.ids);
  });
});

describe('ChunkJoiner', () => {
  const SR = 48000;
  // A chunk: `lead` s of near-silence, a tone of `sound` s, `tail` s of silence.
  const chunk = (lead: number, sound: number, tail: number, seed: number) => {
    const out = new Float32Array(Math.round((lead + sound + tail) * SR));
    for (let i = 0; i < out.length; i++) {
      const t = i / SR;
      out[i] = t >= lead && t < lead + sound ? 0.3 * Math.sin(i * 0.05 * (seed + 1)) : 1e-4 * Math.sin(i);
    }
    return out;
  };
  // What the worker did before streaming: whole chunks, joined with pausePadSamples.
  const whole = (wavs: Float32Array[], pauses: number[]) => {
    const parts: Float32Array[] = [];
    let prev: Float32Array | null = null;
    wavs.forEach((wav, i) => {
      if (!wav.length) return;
      if (prev) parts.push(new Float32Array(pausePadSamples(prev, wav, SR, pauses[i])));
      parts.push(wav);
      prev = wav;
    });
    return joinAudio(parts);
  };
  const streamed = (wavs: Float32Array[], pauses: number[], piece: number) => {
    const out: Float32Array[] = [];
    const joiner = new ChunkJoiner(SR, (a) => out.push(a.slice()));
    wavs.forEach((wav, i) => {
      joiner.startChunk(pauses[i]);
      for (let at = 0; at < wav.length; at += piece) joiner.push(wav.subarray(at, at + piece));
      joiner.endChunk();
    });
    return joinAudio(out);
  };

  const cases: Array<[string, Float32Array[], number[]]> = [
    ['silence at the edges', [chunk(0.1, 1, 0.2, 0), chunk(0.05, 0.7, 0.01, 1), chunk(0, 0.5, 0.4, 2)], [0, 0.5, 0.3]],
    ['a lead longer than a piece', [chunk(0, 0.4, 0.1, 0), chunk(1.9, 0.5, 0, 1)], [0, 0.7]],
    ['a silent chunk', [chunk(0, 0.5, 0, 0), chunk(0.6, 0, 0, 1), chunk(0.02, 0.5, 0, 2)], [0, 0.5, 0.5]],
    ['an empty chunk', [chunk(0, 0.5, 0.1, 0), new Float32Array(0), chunk(0.02, 0.5, 0, 2)], [0, 0.3, 0.7]],
    ['pauses already long enough', [chunk(0, 0.5, 0.6, 0), chunk(0.5, 0.5, 0, 1)], [0, 0.3]],
  ];
  it.each(cases)('streams the same audio as joining whole chunks: %s', (_, wavs, pauses) => {
    const expected = whole(wavs, pauses);
    for (const piece of [3840 * 10, 3840, 1000]) expect(streamed(wavs, pauses, piece)).toEqual(expected);
  });

  it('sends a chunk on before it ends, once it has sound', () => {
    const sent: number[] = [];
    const joiner = new ChunkJoiner(SR, (a) => sent.push(a.length));
    joiner.startChunk(0);
    joiner.push(chunk(0.5, 0, 0, 0)); // silence so far: held
    expect(sent).toEqual([]);
    joiner.push(chunk(0, 0.5, 0, 0));
    expect(sent).toEqual([SR]);
    joiner.push(chunk(0, 0.5, 0, 0));
    expect(sent).toEqual([SR, SR / 2]);
  });
});
