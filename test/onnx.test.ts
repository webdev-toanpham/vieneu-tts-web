import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web/wasm';
import { MERGED_OUTPUT_SUFFIX, mergeBackbone } from '../src/onnx';
import { fs, testData } from './data';

// The backbone's graphs and weights (106 MB, not in the repo): `npm run test-data`
// downloads them, or VIENEU_PREFILL, VIENEU_DECODE and VIENEU_BACKBONE point at copies.
const prefillPath = testData('VIENEU_PREFILL', 'vieneu_prefill.onnx');
const decodePath = testData('VIENEU_DECODE', 'vieneu_decode_step.onnx');
const weightsPath = testData('VIENEU_BACKBONE', 'vieneu_backbone_shared.data');

describe.skipIf(!prefillPath || !decodePath || !weightsPath)('the merged backbone', () => {
  const L = 12;
  const H = 768;

  it('runs the prefill graph with an empty past and the decode graph otherwise, with the same outputs', async () => {
    const read = (p: string) => new Uint8Array(fs.readFileSync(p));
    const prefillModel = read(prefillPath!);
    const decodeModel = read(decodePath!);
    const externalData = [{ path: 'vieneu_backbone_shared.data', data: read(weightsPath!) }];
    ort.env.wasm.numThreads = 1;
    const options = { executionProviders: ['wasm'], externalData };
    const merged = await ort.InferenceSession.create(mergeBackbone(prefillModel, decodeModel), options);
    const prefill = await ort.InferenceSession.create(prefillModel, options);
    const decode = await ort.InferenceSession.create(decodeModel, options);
    expect(merged.outputNames).toEqual(decode.outputNames.map((n) => n + MERGED_OUTPUT_SUFFIX));

    const T = 9;
    const embeds = (n: number, seed: number) => new ort.Tensor('float32', Float32Array.from({ length: n * H }, (_, i) => Math.sin(i * seed) * 0.05), [1, n, H]);
    const position = (p: number) => new ort.Tensor('int64', BigInt64Array.from([BigInt(p)]), [1, 1]);
    const expectSame = (a: ort.InferenceSession.OnnxValueMapType, names: readonly string[], b: ort.InferenceSession.OnnxValueMapType) =>
      names.forEach((n, i) => {
        const x = a[n];
        const y = b[merged.outputNames[i]];
        expect(y.dims).toEqual(x.dims);
        expect(y.data).toEqual(x.data);
      });

    const prompt = embeds(T, 1);
    const noPast = new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 64]);
    const pre = await prefill.run({ inputs_embeds: prompt });
    const preFeed: Record<string, ort.Tensor> = { inputs_embeds: prompt, position_ids: position(0) };
    for (let i = 0; i < L; i++) preFeed[`past_k_${i}`] = preFeed[`past_v_${i}`] = noPast;
    expectSame(pre, prefill.outputNames, await merged.run(preFeed));

    const stepFeed: Record<string, ort.Tensor> = { inputs_embeds: embeds(1, 2), position_ids: position(T) };
    for (let i = 0; i < L; i++) {
      stepFeed[`past_k_${i}`] = pre[prefill.outputNames[1 + i]];
      stepFeed[`past_v_${i}`] = pre[prefill.outputNames[1 + L + i]];
    }
    expectSame(await decode.run(stepFeed), decode.outputNames, await merged.run(stepFeed));
  }, 120_000);
});
