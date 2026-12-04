import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web/wasm';
import { LocalPrefill, buffersOf } from '../src/prefill';
import { fs, testData } from './data';

// The backbone's prefill graph and weights (106 MB, not in the repo): `npm run test-data`,
// or VIENEU_PREFILL and VIENEU_BACKBONE.
const prefillPath = testData('VIENEU_PREFILL', 'vieneu_prefill.onnx');
const weightsPath = testData('VIENEU_BACKBONE', 'vieneu_backbone_shared.data');

describe.skipIf(!prefillPath || !weightsPath)('The prefill (in place)', () => {
  if (!prefillPath || !weightsPath) return;
  const [L, H, T] = [12, 768, 17];

  it('reads a prompt as the graph does, into arrays that can be handed over', async () => {
    const read = (p: string) => new Uint8Array(fs.readFileSync(p));
    const graph = read(prefillPath);
    const data = read(weightsPath);
    let seed = 5;
    const embeds = Float32Array.from({ length: T * H }, () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5) * 0.4);

    const prefill = await LocalPrefill.start({ graph: graph.slice().buffer, data: data.slice().buffer, threads: 1 });
    const p = await prefill.run(embeds.slice(), T);

    const session = await ort.InferenceSession.create(graph, { executionProviders: ['wasm'], externalData: [{ path: 'vieneu_backbone_shared.data', data }] });
    const ref = await session.run({ inputs_embeds: new ort.Tensor('float32', embeds, [1, T, H]) });
    const out = (i: number) => ref[session.outputNames[i]].data as Float32Array;

    expect(p.length).toBe(T);
    expect(p.keys).toHaveLength(L);
    expect(p.values).toHaveLength(L);
    expect(p.hidden).toEqual(out(0).slice((T - 1) * H));
    for (let i = 0; i < L; i++) {
      expect(p.keys[i]).toEqual(out(1 + i));
      expect(p.values[i]).toEqual(out(1 + L + i));
    }
    // Each array owns its buffer: all of them can be transferred.
    const buffers = buffersOf(p);
    expect(new Set(buffers).size).toBe(buffers.length);
    for (const a of [p.hidden, ...p.keys, ...p.values]) expect(a.byteLength).toBe(a.buffer.byteLength);
  }, 120_000);
});
