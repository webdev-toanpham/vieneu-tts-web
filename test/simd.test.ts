import { describe, expect, it } from 'vitest';
import { matvec } from '../src/model';
import { SimdArena } from '../src/simd';

describe('SimdArena', () => {
  it('computes what the JS matvec computes', () => {
    const H = 768;
    const rows = 300;
    const arena = new SimdArena(rows * H + 8, H, 1024);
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
    const arena = new SimdArena(16, 16, 4);
    expect(() => arena.matvec(new Float32Array(64), 0, 4, 16, new Float32Array(16), 0, new Float32Array(4))).toThrow(/arena/);
  });

  it('refuses to allocate past its size', () => {
    const arena = new SimdArena(16, 16, 4);
    arena.alloc(16);
    expect(() => arena.alloc(64)).toThrow(/full/);
  });
});
