import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web/wasm';
import { AcousticDecoder, quantize } from '../src/acoustic';
import { fs, testData } from './data';

describe('quantize (DynamicQuantizeLinear)', () => {
  it('maps the range, zero included, onto 0..255 and rounds half to even', () => {
    const q = new Int16Array(4);
    const scale = quantize(Float32Array.from([-1, 0, 0.5, 1.55]), 4, q);
    expect(scale).toBeCloseTo(2.55 / 255, 6);
    // zero point round(1 / 0.01) = 100; values minus it
    expect([...q]).toEqual([-100, 0, 50, 155]);
    const half = new Int16Array(3);
    quantize(Float32Array.from([0, 0.5, 1.5]), 3, half); // scale 1.5/255: 0.5 → 85, 1.5 → 255
    expect([...half]).toEqual([0, 85, 255]);
  });
});

// The acoustic decoder's graph (7 MB, not in the repo): `npm run test-data`, or VIENEU_ACOUSTIC.
const modelPath = testData('VIENEU_ACOUSTIC', 'vieneu_acoustic_cached.onnx');

describe.skipIf(!modelPath)('AcousticDecoder, against ONNX Runtime', () => {
  if (!modelPath) return;
  const H = 768;

  it('computes what the graph computes, frame after frame', async () => {
    const model = new Uint8Array(fs.readFileSync(modelPath));
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
    const decoder = AcousticDecoder.load(model, 8);
    let seed = 7;
    const token = (rows: number, amp: number) =>
      Float32Array.from({ length: rows * H }, () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5) * amp);
    const empty = new ort.Tensor('float32', new Float32Array(0), [1, 8, 0, 96]);
    const position = (...p: number[]) => new ort.Tensor('int64', BigInt64Array.from(p.map(BigInt)), [1, p.length]);
    let worst = 0;
    let total = 0;
    let count = 0;
    const compare = (ref: Float32Array, got: Float32Array) =>
      ref.forEach((x, i) => {
        const d = Math.abs(x - got[i]);
        worst = Math.max(worst, d);
        total += d;
        count++;
      });

    for (let frame = 0; frame < 4; frame++) {
      // A frame: the backbone's state with <speech start> (two tokens), then a code at a time.
      const first = token(2, 3);
      let o = await session.run({ token_emb: new ort.Tensor('float32', first, [1, 2, H]), position_ids: position(0, 1), past_k_0: empty, past_v_0: empty });
      const out = new Float32Array(2 * H);
      decoder.reset();
      decoder.run(first, 2, out);
      compare(o.hidden.data as Float32Array, out);
      for (let ch = 1; ch < 16; ch++) {
        const next = token(1, 1);
        const [, k, v] = session.outputNames;
        o = await session.run({ token_emb: new ort.Tensor('float32', next, [1, 1, H]), position_ids: position(ch + 1), past_k_0: o[k], past_v_0: o[v] });
        decoder.run(next, 1, out);
        compare(o.hidden.data as Float32Array, out.subarray(0, H));
      }
    }
    // Float sums in another order; now and then a value quantizes one step apart.
    expect(total / count).toBeLessThan(1e-4);
    expect(worst).toBeLessThan(2e-2);
    console.log(`acoustic vs ORT: mean |diff| ${(total / count).toExponential(1)}, max ${worst.toExponential(1)}`);
  }, 60_000);
});
