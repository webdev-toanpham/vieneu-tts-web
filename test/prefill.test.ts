import { describe, expect, it } from 'vitest';
import { BackboneDecoder } from '../src/backbone';
import { LocalPrefill, buffersOf } from '../src/prefill';
import { fs, testData } from './data';

// The backbone's graph and weights (106 MB, not in the repo): `npm run test-data`, or
// VIENEU_PREFILL and VIENEU_BACKBONE. (backbone.test.ts compares the prefill with ONNX Runtime.)
const prefillPath = testData('VIENEU_PREFILL', 'vieneu_prefill.onnx');
const weightsPath = testData('VIENEU_BACKBONE', 'vieneu_backbone_shared.data');

describe.skipIf(!prefillPath || !weightsPath)('The prefill in the model’s worker', () => {
  if (!prefillPath || !weightsPath) return;
  const [L, H, T] = [12, 768, 17];
  const shape = { layers: L, heads: 12, kvHeads: 4, headDim: 64, maxPositions: 1024 };

  it('reads a prompt into the backbone’s cache, a layer at a time, as prefill() does', async () => {
    const read = (p: string) => new Uint8Array(fs.readFileSync(p));
    const graph = read(prefillPath);
    const data = read(weightsPath);
    let seed = 5;
    const embeds = Float32Array.from({ length: T * H }, () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5) * 0.4);
    const backbone = BackboneDecoder.load(graph, data, shape);
    let pauses = 0;
    const p = await new LocalPrefill(backbone, async () => void pauses++).run(embeds.slice(), T);
    expect(pauses).toBe(L);
    expect(p.length).toBe(T);
    expect(p.keys).toBeUndefined();
    expect(backbone.position).toBe(T);
    const cache = backbone.exportCache();

    const reference = BackboneDecoder.load(graph, data, shape);
    expect(p.hidden).toEqual(reference.prefill(embeds, T));
    const expected = reference.exportCache();
    for (let i = 0; i < L; i++) {
      expect(cache.keys[i]).toEqual(expected.keys[i]);
      expect(cache.values[i]).toEqual(expected.values[i]);
    }
    // What the prefill's worker hands over: arrays that each own their buffer.
    const buffers = buffersOf({ ...p, ...cache });
    expect(new Set(buffers).size).toBe(1 + 2 * L);
    for (const a of [p.hidden, ...cache.keys, ...cache.values]) expect(a.byteLength).toBe(a.buffer.byteLength);
  }, 120_000);

  it('hands a cache over that start() takes back as it was', () => {
    const read = (p: string) => new Uint8Array(fs.readFileSync(p));
    const graph = read(prefillPath);
    const data = read(weightsPath);
    const a = BackboneDecoder.load(graph, data, shape);
    const b = BackboneDecoder.load(graph, data, { ...shape, prefillRows: 0 });
    const embeds = Float32Array.from({ length: T * H }, (_, i) => Math.sin(i) * 0.2);
    a.prefill(embeds, T);
    const { keys, values } = a.exportCache();
    b.start(keys, values, T);
    const x = Float32Array.from({ length: H }, (_, i) => Math.cos(i) * 0.2);
    const [outA, outB] = [new Float32Array(H), new Float32Array(H)];
    a.step(x, outA);
    b.step(x, outB);
    expect(outB).toEqual(outA);
    expect(() => b.prefill(embeds, T)).toThrow(/no prefill/);
  }, 120_000);
});
