import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web/wasm';
import { BackboneDecoder } from '../src/backbone';
import { fs, testData } from './data';

// The backbone's graphs and weights (106 MB, not in the repo): `npm run test-data`, or
// VIENEU_PREFILL, VIENEU_DECODE and VIENEU_BACKBONE.
const prefillPath = testData('VIENEU_PREFILL', 'vieneu_prefill.onnx');
const decodePath = testData('VIENEU_DECODE', 'vieneu_decode_step.onnx');
const weightsPath = testData('VIENEU_BACKBONE', 'vieneu_backbone_shared.data');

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
});
