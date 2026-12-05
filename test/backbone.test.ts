import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web/wasm';
import { BackboneDecoder } from '../src/backbone';
import { Embedder, headsFromNpz, readNpz, speakerAnchor, type VoicePreset } from '../src/model';
import config from '../src/assets/config.json';
import voices from '../src/assets/voices.json';
import { fs, testData } from './data';

// The backbone's graphs and weights (106 MB, not in the repo): `npm run test-data`, or
// VIENEU_PREFILL, VIENEU_DECODE and VIENEU_BACKBONE.
const prefillPath = testData('VIENEU_PREFILL', 'vieneu_prefill.onnx');
const decodePath = testData('VIENEU_DECODE', 'vieneu_decode_step.onnx');
const weightsPath = testData('VIENEU_BACKBONE', 'vieneu_backbone_shared.data');
// And for a real prompt, the heads: VIENEU_HEADS (model.test.ts).
const headsPath = testData('VIENEU_HEADS', 'vieneu_v3_heads.npz');

describe.skipIf(!prefillPath || !decodePath || !weightsPath)('BackboneDecoder, against ONNX Runtime', () => {
  if (!prefillPath || !decodePath || !weightsPath) return;
  const [L, H] = [12, 768];

  it('goes on from the prefill cache with the decode graph’s steps', async () => {
    const read = (p: string) => new Uint8Array(fs.readFileSync(p));
    const prefillModel = read(prefillPath);
    const data = read(weightsPath);
    ort.env.wasm.numThreads = 1;
    const options = { executionProviders: ['wasm'], externalData: [{ path: 'vieneu_backbone_shared.data', data }] };
    const prefill = await ort.InferenceSession.create(prefillModel, options);
    const decode = await ort.InferenceSession.create(read(decodePath), options);
    const decoder = BackboneDecoder.load(prefillModel, data, { layers: L, heads: 12, kvHeads: 4, headDim: 64, maxPositions: 1024 });

    let seed = 3;
    const rows = (n: number) => Float32Array.from({ length: n * H }, () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5) * 0.4);
    const T = 23;
    const pre = await prefill.run({ inputs_embeds: new ort.Tensor('float32', rows(T), [1, T, H]) });
    const names = prefill.outputNames;
    const present = (o: ort.InferenceSession.OnnxValueMapType, n: readonly string[], i: number) => o[n[1 + i]].data as Float32Array;
    decoder.start(
      Array.from({ length: L }, (_, i) => present(pre, names, i)),
      Array.from({ length: L }, (_, i) => present(pre, names, L + i)),
      T,
    );

    let past = names.slice(1).map((n) => pre[n]);
    let worst = 0;
    let total = 0;
    let count = 0;
    const out = new Float32Array(H);
    for (let step = 0; step < 6; step++) {
      const x = rows(1);
      const feed: Record<string, ort.Tensor> = { inputs_embeds: new ort.Tensor('float32', x, [1, 1, H]), position_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(T + step)]), [1, 1]) };
      for (let i = 0; i < L; i++) {
        feed[`past_k_${i}`] = past[i];
        feed[`past_v_${i}`] = past[L + i];
      }
      const d = await decode.run(feed);
      past = decode.outputNames.slice(1).map((n) => d[n]);
      decoder.step(x, out);
      const ref = d[decode.outputNames[0]].data as Float32Array;
      ref.forEach((r, i) => {
        const diff = Math.abs(r - out[i]);
        worst = Math.max(worst, diff);
        total += diff;
        count++;
      });
    }
    console.log(`backbone vs ORT: mean |diff| ${(total / count).toExponential(1)}, max ${worst.toExponential(1)}`);
    expect(total / count).toBeLessThan(1e-3);
    expect(worst).toBeLessThan(5e-2);
  }, 120_000);

  it('reads a prompt as the prefill graph does (own prefill), in one piece or several', async () => {
    if (!headsPath) return;
    const read = (p: string) => new Uint8Array(fs.readFileSync(p));
    const prefillModel = read(prefillPath);
    const data = read(weightsPath);
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(prefillModel, { executionProviders: ['wasm'], externalData: [{ path: 'vieneu_backbone_shared.data', data }] });
    const shape = { layers: L, heads: 12, kvHeads: 4, headDim: 64, maxPositions: 1024 };
    const whole = BackboneDecoder.load(prefillModel, data, shape);
    const pieces = BackboneDecoder.load(prefillModel, data, { ...shape, prefillRows: 64 });
    // A real prompt: phonemes, then a voice's reference frames.
    const file = fs.readFileSync(headsPath);
    const heads = headsFromNpz(readNpz(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer));
    const preset = (voices.presets as Record<string, VoicePreset>)[voices.default_voice];
    const embedder = new Embedder(config, heads, speakerAnchor(heads, preset.speaker_emb));
    const run = async (x: Float32Array, T: number) => {
      const r = await session.run({ inputs_embeds: new ort.Tensor('float32', x, [1, T, H]) });
      return (i: number) => r[session.outputNames[i]].data as Float32Array;
    };
    const snr = (got: Float32Array, ref: Float32Array) => {
      let n = 0;
      let p = 0;
      for (let i = 0; i < ref.length; i++) {
        n += (got[i] - ref[i]) ** 2;
        p += ref[i] * ref[i];
      }
      return 10 * Math.log10(p / n);
    };
    for (const phonemes of [12, 120]) {
      const ids = Array.from({ length: phonemes }, (_, i) => 43 + ((i * 37) % 90));
      const { data: x, length: T } = embedder.prompt(ids, preset.codes);
      let t0 = performance.now();
      const ref = await run(x, T);
      const ortMs = performance.now() - t0;
      // What a change of one part in a million to the input does to ONNX Runtime's own output:
      // int8 rounding flips, amplified by the layers. Ours should be about as close.
      const nudged = await run(x.map((v, i) => (i % 97 ? v : Math.fround(v * (1 + 1e-6)))), T);
      t0 = performance.now();
      const hidden = whole.prefill(x, T);
      const ownMs = performance.now() - t0;
      const { keys, values } = whole.exportCache();
      const last = (o: (i: number) => Float32Array) => o(0).subarray((T - 1) * H);
      const own = { hidden: snr(hidden, last(ref)), keys: snr(keys[L - 1], ref(L)), values: snr(values[L - 1], ref(2 * L)), pieces: snr(pieces.prefill(x, T), last(ref)) };
      const base = { hidden: snr(last(nudged), last(ref)), keys: snr(nudged(L), ref(L)), values: snr(nudged(2 * L), ref(2 * L)) };
      const fmt = (o: Record<string, number>) => Object.entries(o).map(([k, v]) => `${k} ${v.toFixed(1)}`).join(', ');
      console.log(`prefill T=${T}: ORT ${Math.round(ortMs)} ms, own ${Math.round(ownMs)} ms (1 thread). SNR (dB) own vs ORT: ${fmt(own)}; ORT nudged vs ORT: ${fmt(base)}`);
      expect(whole.position).toBe(T);
      expect(keys[0].length).toBe(4 * T * 64);
      // The first layer, before rounding flips can add up: the same to float rounding.
      expect(snr(keys[0], ref(1))).toBeGreaterThan(100);
      expect(snr(values[0], ref(1 + L))).toBeGreaterThan(100);
      for (const k of ['hidden', 'keys', 'values'] as const) expect(own[k]).toBeGreaterThan(Math.min(30, base[k] - 10));
      expect(own.pieces).toBeGreaterThan(base.hidden - 10);
    }
  }, 300_000);
});
