import { describe, expect, it } from 'vitest';
import { matvec } from '../src/model';
import { SimdArena } from '../src/simd';

describe('SimdArena', () => {
  it('multiplies int16 rows by int8 matrices exactly (qgemv)', () => {
    for (const [k, n] of [[4, 16], [768, 2304], [2048, 768], [12, 48]]) {
      const arena = new SimdArena(k * n + 16, { maxK: k, maxN: n });
      const w = Int8Array.from({ length: k * n }, (_, i) => ((i * 2654435761) >>> 24) - 128);
      const x = Int16Array.from({ length: k }, (_, i) => ((i * 40503) % 511) - 255);
      const out = new Int32Array(n);
      arena.qgemv(x, arena.packInt8(w, k, n), k, n, out);
      const expected = Int32Array.from({ length: n }, (_, j) => {
        let s = 0;
        for (let i = 0; i < k; i++) s += x[i] * w[i * n + j];
        return s;
      });
      expect(out).toEqual(expected);
    }
  });

  it('computes what the JS matvec computes', () => {
    const H = 768;
    const rows = 300;
    const arena = new SimdArena(rows * H * 4 + 32, { h: H, maxRows: 1024 });
    const table = arena.alloc(rows * H);
    table.forEach((_, i) => (table[i] = Math.sin(i * 0.37)));
    const vec = Float32Array.from({ length: H + 5 }, (_, i) => Math.cos(i * 0.11));
    const expected = new Float32Array(rows - 7);
    const got = new Float32Array(rows - 7);
    matvec(table, 7 * H, rows - 7, H, vec, 5, expected);
    arena.matvec(table, 7 * H, rows - 7, H, vec, 5, got);
    // Same products, summed in another order.
    got.forEach((x, r) => expect(x).toBeCloseTo(expected[r], 3));
  });

  it('only reads tables of its own memory', () => {
    const arena = new SimdArena(64, { h: 16, maxRows: 4 });
    expect(() => arena.matvec(new Float32Array(64), 0, 4, 16, new Float32Array(16), 0, new Float32Array(4))).toThrow(/arena/);
  });

  it('refuses to allocate past its size', () => {
    const arena = new SimdArena(64, { h: 16, maxRows: 4 });
    arena.alloc(16);
    expect(() => arena.alloc(64)).toThrow(/full/);
  });
});
