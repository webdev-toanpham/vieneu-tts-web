import { describe, expect, it } from 'vitest';
import { matvec } from '../src/model';
import { RELAXED_SIMD, SimdArena, bestInt8Kernel, int8KernelFor, type Int8Kernel } from '../src/simd';
import { quantize } from '../src/layers';
import { SerialPool, columns } from '../src/pool';

describe('SimdArena', () => {
  it('multiplies int16 rows by int8 matrices exactly (qgemv)', () => {
    for (const [k, n] of [[4, 16], [768, 2304], [2048, 768], [12, 48]]) {
      const arena = new SimdArena(k * n + 16, { maxK: k, maxN: n, kernel: 'dot16' });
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

describe('SimdArena matvec with a stride', () => {
  it('reads rows further apart than their length', () => {
    const arena = new SimdArena(64 * 4 * 100 + 64, { h: 64, maxRows: 64 });
    const table = arena.alloc(64 * 100); // 64 rows of 100 floats, the first 32 of each used
    table.forEach((_, i) => (table[i] = Math.cos(i * 0.21)));
    const v = Float32Array.from({ length: 32 }, (_, i) => Math.sin(i));
    const got = new Float32Array(64);
    arena.matvec(table, 0, 64, 32, v, 0, got, 100);
    got.forEach((x, r) => {
      let s = 0;
      for (let i = 0; i < 32; i++) s += table[r * 100 + i] * v[i];
      expect(x).toBeCloseTo(s, 4);
    });
  });
});

describe('SimdArena fp32 kernels', () => {
  it('multiplies matrices (sgemm), with row strides', () => {
    const [m, k, n] = [12, 37, 48];
    const arena = new SimdArena((m * 40 + k * 64 + m * 64) * 4 + 64);
    const a = arena.alloc(m * 40); // lda 40
    const b = arena.alloc(k * 64); // ldb 64
    const c = arena.alloc(m * 64); // ldc 64
    a.forEach((_, i) => (a[i] = Math.sin(i * 0.3)));
    b.forEach((_, i) => (b[i] = Math.cos(i * 0.17)));
    arena.sgemm(m, k, n, a, 40, b, 64, c, 64);
    for (let r = 0; r < m; r++)
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let i = 0; i < k; i++) s += a[r * 40 + i] * b[i * 64 + j];
        expect(c[r * 64 + j]).toBeCloseTo(s, 4);
      }
  });

  it('takes the softmax of rows', () => {
    const arena = new SimdArena(3 * 24 * 4 + 16);
    const x = arena.alloc(3 * 24);
    const rows = [0, 1, 2].map((r) => Array.from({ length: 20 }, (_, i) => Math.sin(i * 1.3 + r) * 9 - (i === 5 ? Infinity : 0)));
    rows.forEach((row, r) => x.set(row, r * 24));
    arena.softmax(x, 3, 20, 24);
    rows.forEach((row, r) => {
      const max = Math.max(...row);
      const e = row.map((v) => Math.exp(v - max));
      const sum = e.reduce((p, q) => p + q, 0);
      e.forEach((v, i) => expect(x[r * 24 + i]).toBeCloseTo(v / sum, 6));
    });
  });

  it('applies GELU with erf', () => {
    // erf: its Taylor series near 0, erfc's continued fraction further out (both ~1e-12)
    const erf = (z: number) => {
      const a = Math.abs(z);
      if (a < 2.5) {
        let term = z;
        let sum = z;
        for (let n = 1; n < 300; n++) {
          term *= (-z * z) / n;
          sum += term / (2 * n + 1);
        }
        return (2 / Math.sqrt(Math.PI)) * sum;
      }
      let f = 0;
      for (let k = 60; k >= 1; k--) f = k / 2 / (a + f);
      return Math.sign(z) * (1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / (a + f));
    };
    const xs = Float32Array.from({ length: 400 }, (_, i) => (i - 200) / 25); // -8 … 8
    const arena = new SimdArena(400 * 4 + 16);
    const x = arena.alloc(400);
    x.set(xs);
    arena.gelu(x, 400);
    let worst = 0;
    xs.forEach((v, i) => (worst = Math.max(worst, Math.abs(x[i] - 0.5 * v * (1 + erf(v / Math.SQRT2))))));
    expect(worst).toBeLessThan(1e-6);
  });
});

describe('SimdArena kernels of the codec’s layers', () => {
  const f = Math.fround;
  /** Floats of many sizes, either sign: sums and products that round. */
  const wild = (a: Float32Array, seed: number) => a.forEach((_, i) => (a[i] = Math.sin(i * 0.731 + seed) * 10 ** ((i % 7) - 3)));

  it('adds a layer’s scaled output to the residual as the JavaScript loop did, bit for bit (scale_add)', () => {
    const [rows, n] = [7, 256];
    const arena = new SimdArena((2 * rows * n + n) * 4 + 256);
    const [h, a, scale] = [arena.alloc(rows * n), arena.alloc(rows * n), arena.alloc(n)];
    wild(h, 1);
    wild(a, 2);
    wild(scale, 3);
    const want = Float32Array.from(h, (x, i) => f(x + f(scale[i % n] * a[i])));
    arena.scaleAdd(h, a, scale, rows, n);
    expect(h).toEqual(want);
    // with ones: a plain sum (the backbone's residual)
    scale.fill(1);
    const sum = Float32Array.from(h, (x, i) => f(x + a[i]));
    arena.scaleAdd(h, a, scale, rows, n);
    expect(h).toEqual(sum);
  });

  it('rotates q and k and fills the caches as the JavaScript loop did, bit for bit (rotary)', () => {
    const [HEADS, HEAD, DIM, half] = [4, 64, 256, 32];
    const [S, used, cap] = [6, 5, 32];
    const arena = new SimdArena((S * 3 * DIM + 2 * S * half + 2 * HEADS * HEAD * cap) * 4 + 256);
    const [qkv, cos, sin] = [arena.alloc(S * 3 * DIM), arena.alloc(S * half), arena.alloc(S * half)];
    const [keys, values] = [arena.alloc(HEADS * HEAD * cap), arena.alloc(HEADS * cap * HEAD)];
    wild(qkv, 4);
    cos.forEach((_, i) => (cos[i] = f(Math.cos(i * 0.37))));
    sin.forEach((_, i) => (sin[i] = f(Math.sin(i * 0.37))));
    keys.fill(7); // what is there already stays
    values.fill(-7);
    const s = f(Math.sqrt(f(1 / f(Math.sqrt(HEAD)))));
    const want = { qkv: qkv.slice(), keys: keys.slice(), values: values.slice() };
    for (let i = 0; i < S; i++) {
      const row = i * 3 * DIM;
      for (let hd = 0; hd < HEADS; hd++) {
        const [q, k, v] = [row + hd * HEAD, row + DIM + hd * HEAD, row + 2 * DIM + hd * HEAD];
        for (let p = 0; p < half; p++) {
          const [c, sn] = [cos[i * half + p], sin[i * half + p]];
          const [q0, q1, k0, k1] = [qkv[q + 2 * p], qkv[q + 2 * p + 1], qkv[k + 2 * p], qkv[k + 2 * p + 1]];
          want.qkv[q + 2 * p] = f(f(f(q0 * c) - f(q1 * sn)) * s);
          want.qkv[q + 2 * p + 1] = f(f(f(q0 * sn) + f(q1 * c)) * s);
          want.keys[(hd * HEAD + 2 * p) * cap + used + i] = f(f(f(k0 * c) - f(k1 * sn)) * s);
          want.keys[(hd * HEAD + 2 * p + 1) * cap + used + i] = f(f(f(k0 * sn) + f(k1 * c)) * s);
        }
        want.values.set(qkv.subarray(v, v + HEAD), (hd * cap + used + i) * HEAD);
      }
    }
    arena.rotary(qkv, cos, sin, keys, values, S, used, cap, s);
    expect(qkv).toEqual(want.qkv);
    expect(keys).toEqual(want.keys);
    expect(values).toEqual(want.values);
    expect(() => arena.rotary(qkv, cos, sin, keys, values, S, cap - S + 1, cap, s)).toThrow(/sizes/);
  });

  it('reads a vector of the arena and writes results into one where they are (matvec)', () => {
    const [H, rows] = [64, 37];
    const arena = new SimdArena((rows * H + H + 2 * rows + 64) * 4 + 256, { h: H, maxRows: rows });
    const table = arena.alloc(rows * H);
    wild(table, 5);
    const vec = arena.alloc(H + 16);
    wild(vec, 6);
    const copied = new Float32Array(rows);
    arena.matvec(table, 0, rows, H, vec.slice(), 16, copied);
    const out = arena.alloc(rows + 8).fill(3);
    arena.matvec(table, 0, rows, H, vec, 16, out, H, 8);
    expect(out.subarray(8)).toEqual(copied);
    expect(Array.from(out.subarray(0, 8))).toEqual(new Array(8).fill(3));
  });
});

describe('SimdArena qlinear and silu_mul', () => {
  it('quantizes, multiplies and scales as int8LinearJs does, bit for bit', async () => {
    const { packLinear, int8LinearJs } = await import('../src/layers');
    const [k, n, rows] = [768, 2304, 2];
    const arena = new SimdArena(k * n + 2 * n * 4 + (rows * (k + n) * 4) * 2 + 256, { maxK: k, maxN: n, kernel: 'dot16' });
    const w = Int8Array.from({ length: k * n }, (_, i) => ((i * 2654435761) >>> 24) - 128);
    const scale = Float32Array.from({ length: n }, (_, j) => 0.001 + (j % 7) * 0.0003);
    const L = packLinear(arena, [{ k, n, w, scale }]);
    const x = arena.alloc(rows * k);
    x.forEach((_, i) => (x[i] = Math.sin(i * 0.731) * 3 - 0.4));
    const got = arena.alloc(rows * n);
    const want = arena.alloc(rows * n);
    arena.qlinear(x, rows, L, got);
    int8LinearJs(arena, L, x, rows, want);
    expect(got).toEqual(want);
  });

  it('applies silu(gate) · up', () => {
    const n = 64;
    const arena = new SimdArena(n * 3 * 4 + 64);
    const src = arena.alloc(2 * n);
    const dst = arena.alloc(n);
    src.forEach((_, i) => (src[i] = (i < n ? (i - 32) / 3 : Math.cos(i))));
    arena.siluMul(src, n, dst);
    for (let j = 0; j < n; j++) {
      const g = src[j];
      expect(dst[j]).toBeCloseTo((g / (1 + Math.exp(-g))) * src[n + j], 5);
    }
  });
});

describe('SimdArena qgemm and quant16 (the prefill’s int8 MatMuls)', () => {
  it('quantizes as DynamicQuantizeLinear does (layers.ts quantize)', () => {
    for (const count of [8, 768, 17 * 768, 3072 * 5]) {
      const arena = new SimdArena(count * 6 + 64);
      const x = arena.alloc(count);
      x.forEach((_, i) => (x[i] = Math.sin(i * 0.731) * (1 + (i % 7)) + (i % 3 === 0 ? 0.25 : 0)));
      const q = arena.allocInt16(count);
      const expected = new Int16Array(count);
      const scale = arena.quant16(x, count, q);
      expect(scale).toBe(quantize(x, count, expected));
      expect(q).toEqual(expected);
    }
  });

  it('multiplies many rows at once, as qgemv does one row at a time', () => {
    for (const [rows, k, n] of [[4, 4, 16], [8, 768, 1280], [20, 3072, 768], [12, 64, 208]]) {
      const arena = new SimdArena(k * n + (rows * k * 2 + rows * n * 4 + n * 4) * 2 + 1024, { maxK: k, maxN: n, kernel: 'dot16' });
      const w = Int8Array.from({ length: k * n }, (_, i) => ((i * 2654435761) >>> 24) - 128);
      const scale = arena.alloc(n);
      scale.forEach((_, j) => (scale[j] = 0.001 + j * 1e-5));
      const L = { k, n, w: arena.packInt8(w, k, n), scale, sums: null };
      const x = arena.allocInt16(rows * k);
      x.forEach((_, i) => (x[i] = ((i * 40503) % 511) - 255));
      const out = arena.alloc(rows * (n + 8));
      arena.qgemm(x, rows, L, { scale: 0.0123, zp: 0 }, out, n + 8);
      const acc = new Int32Array(n);
      for (let r = 0; r < rows; r++) {
        arena.qgemv(x.subarray(r * k, (r + 1) * k), L.w, k, n, acc);
        const expected = Float32Array.from(acc, (a, j) => Math.fround(Math.fround(a) * Math.fround(Math.fround(0.0123) * scale[j])));
        expect(out.subarray(r * (n + 8), r * (n + 8) + n)).toEqual(expected);
      }
    }
  });
});

/** The byte kernels this machine can run: 'rdot8' only where its dot product is exact (ARM). */
const BYTE_KERNELS: Int8Kernel[] = ['extmul', 'extmul2', ...(RELAXED_SIMD ? (['rdot7'] as const) : []), ...(bestInt8Kernel() === 'rdot8' ? (['rdot8'] as const) : [])];

/** The same int8 product in two arenas, 'dot16' and another kernel: weights, scales and inputs alike. */
function pair(k: number, n: number, rows: number, other: Int8Kernel, shared = false) {
  const make = (kernel: Int8Kernel) => {
    const arena = new SimdArena(k * n + n * 8 + rows * (k * 2 + (k + n) * 4) * 2 + 1024, { maxK: k, maxN: n, kernel, shared });
    const w = Int8Array.from({ length: k * n }, (_, i) => ((i * 2654435761) >>> 24) - 128);
    const scale = arena.alloc(n);
    scale.forEach((_, j) => (scale[j] = 0.001 + (j % 7) * 0.0003));
    const L = { k, n, w: arena.packInt8(w, k, n), scale, sums: arena.columnSums(w, k, n) };
    const x = arena.alloc(rows * k);
    x.forEach((_, i) => (x[i] = Math.sin(i * 0.731) * 3 - 0.4 + (i % 5 === 0 ? 2 : 0)));
    return { arena, L, x, q: arena.allocInt16(rows * k), out: arena.alloc(rows * n) };
  };
  return { plain: make('dot16'), bytes: make(other) };
}

describe('Which int8 kernel runs', () => {
  it('is one this machine has, relaxed SIMD or not', () => {
    expect(['extmul2', 'dot16']).toContain(bestInt8Kernel(false));
    expect(RELAXED_SIMD ? ['rdot7', 'rdot8'] : ['extmul2', 'dot16']).toContain(bestInt8Kernel());
    expect(new SimdArena(64).kernel).toBe(bestInt8Kernel());
  });

  it('is not rdot8 or extmul2 for weights of -128, which their sums may not hold', () => {
    const fine = Int8Array.of(-127, 0, 127);
    for (const [kernel, other] of [['rdot8', 'rdot7'], ['extmul2', 'extmul']] as const) {
      expect(int8KernelFor([fine, fine], kernel)).toBe(kernel);
      expect(int8KernelFor([fine, Int8Array.of(5, -128)], kernel)).toBe(other);
    }
    for (const kernel of ['dot16', 'extmul', 'rdot7'] as const) expect(int8KernelFor([Int8Array.of(-128)], kernel)).toBe(kernel);
  });
});

describe.each(BYTE_KERNELS)('The int8 kernel %s', (kernel) => {
  it('gives the first kernel’s results bit for bit (qlinear: one row or a few)', () => {
    for (const [k, n, rows] of [[768, 2304, 1], [768, 1280, 2], [2048, 768, 3], [3072, 768, 1], [16, 16, 1], [20, 32, 4], [4, 16, 4]]) {
      const { plain, bytes } = pair(k, n, rows, kernel);
      plain.arena.qlinear(plain.x, rows, plain.L, plain.out);
      bytes.arena.qlinear(bytes.x, rows, bytes.L, bytes.out);
      expect(bytes.out).toEqual(plain.out);
    }
  });

  it('gives the first kernel’s results bit for bit (quantRows and qgemm, padding rows included)', () => {
    for (const [k, n, rows] of [[768, 1280, 17], [3072, 768, 8], [768, 6144, 4], [64, 208, 5], [12, 48, 4], [20, 32, 8], [4, 16, 4]]) {
      const padded = Math.ceil(rows / 4) * 4;
      const { plain, bytes } = pair(k, n, padded, kernel);
      const [a, b] = [plain, bytes].map((m) => {
        const quant = m.arena.quantRows(m.x, rows, k, padded, m.q);
        m.arena.qgemm(m.q, padded, m.L, quant, m.out);
        return quant;
      });
      expect(b.scale).toBe(a.scale);
      expect(bytes.out).toEqual(plain.out);
      // padding rows come out as zeros
      expect(bytes.out.subarray(rows * n).every((v) => v === 0)).toBe(true);
    }
  });

  it('is exact at the ends of the int8 range: every weight the lowest or 127, inputs at both ends', () => {
    const [k, n] = [3072, 32];
    const lowest = int8KernelFor([Int8Array.of(-128)], kernel) === kernel ? -128 : -127; // rdot8: ±127
    for (const [weight, low, high] of [[lowest, -1, 0], [lowest, 0, 1], [127, -1, 0], [127, 0, 1], [lowest, -1, 1]]) {
      const arena = new SimdArena(k * n + n * 8 + (k * 2 + (k + n) * 4) * 2 + 1024, { maxK: k, maxN: n, kernel });
      const w = new Int8Array(k * n).fill(weight);
      const scale = arena.alloc(n).fill(1);
      const L = { k, n, w: arena.packInt8(w, k, n), scale, sums: arena.columnSums(w, k, n) };
      // the range [low, high] quantizes to 0 … 255: a row of its ends, mostly the far one
      const x = arena.alloc(k);
      x.forEach((_, i) => (x[i] = i % 97 === 0 ? low : high));
      const out = arena.alloc(n);
      arena.qlinear(x, 1, L, out);
      const q = new Int16Array(k);
      const step = quantize(x, k, q);
      expect(Math.max(...q) - Math.min(...q)).toBeGreaterThanOrEqual(254); // both ends of the uint8 range
      const sum = q.reduce((t, v) => t + v * weight, 0);
      expect(Array.from(out)).toEqual(new Array(n).fill(Math.fround(Math.fround(sum) * step)));
    }
  });
});

describe('qgemm on several threads (pool.ts)', () => {
  it('splits the columns in multiples of 16 that cover them all', () => {
    for (const [n, threads] of [[768, 4], [1280, 3], [6144, 6], [208, 4]]) {
      const parts = Array.from({ length: threads }, (_, i) => columns(n, threads, i));
      expect(parts[0][0]).toBe(0);
      expect(parts[threads - 1][1]).toBe(n);
      parts.forEach(([from, to], i) => {
        expect(from % 16).toBe(0);
        if (i) expect(from).toBe(parts[i - 1][1]);
        expect(to - from).toBeGreaterThan(0);
      });
    }
  });

  it('gives what one thread gives, on a shared memory (every kernel)', () => {
    const [rows, k, n] = [12, 768, 1280];
    for (const m of BYTE_KERNELS.flatMap((kernel, i) => {
      const { plain, bytes } = pair(k, n, rows, kernel, true);
      return i ? [bytes] : [plain, bytes];
    })) {
      expect(m.arena.memory.buffer).toBeInstanceOf(SharedArrayBuffer);
      const quant = m.arena.quantRows(m.x, rows, k, rows, m.q);
      m.arena.qgemm(m.q, rows, m.L, quant, m.out);
      const one = m.out.slice();
      m.out.fill(0);
      m.arena.useThreads(new SerialPool(3, m.arena.memory, m.arena.kernel));
      m.arena.qgemm(m.q, rows, m.L, quant, m.out);
      expect(m.out).toEqual(one);
    }
  });
});

describe('SimdArena matvec8 (logits against an int8 table)', () => {
  it('scores rows as the float matvec scores their dequantized values, to the vector’s 14 bits', async () => {
    const { EmbeddingRows } = await import('../src/model');
    const [H, rows] = [768, 300];
    const arena = new SimdArena(rows * H * 2 + rows * 8 + 1024, { h: H, maxRows: 1024 });
    const data = Float32Array.from({ length: rows * H }, (_, i) => Math.sin(i * 0.37) * (1 + (i % 11)) * 0.01);
    const table = EmbeddingRows.int8(data, H, (n) => arena.allocInt8(n), (n) => arena.alloc(n));
    const dequantized = new Float32Array(rows * H);
    for (let r = 0; r < rows; r++) table.get(r, dequantized, r * H);
    const vec = Float32Array.from({ length: H + 5 }, (_, i) => Math.cos(i * 0.11) * 2);
    const want = new Float32Array(rows - 7);
    const got = new Float32Array(rows - 7);
    matvec(dequantized, 7 * H, rows - 7, H, vec, 5, want);
    arena.matvec8(table, 7, rows - 7, H, vec, 5, got);
    const scale = Math.max(...want.map(Math.abs));
    got.forEach((x, r) => expect(Math.abs(x - want[r])).toBeLessThan(scale * 1e-3));
  });

  it.skipIf(!RELAXED_SIMD)('scores the same by the relaxed dot product, bit for bit (matvec8r)', async () => {
    const { EmbeddingRows } = await import('../src/model');
    const [H, rows] = [768, 300];
    // rows with every int8 value, the ends included
    const data = Float32Array.from({ length: rows * H }, (_, i) => (((i * 2654435761) >>> 24) - 128 + (i % H === 0 ? 0.4 : 0)) * 0.01 * (1 + (Math.floor(i / H) % 5)));
    const vectors = [0, 1, 2].map((seed) => Float32Array.from({ length: H + 5 }, (_, i) => (seed === 2 ? (i % 2 ? -1 : 1) : Math.cos(i * 0.11 + seed) * (i % 9 === 0 ? 2 : 0.3))));
    const scored = (['dot16', 'rdot7'] as const).map((kernel) => {
      const arena = new SimdArena(rows * H * 2 + rows * 16 + 1024, { h: H, maxRows: 1024, kernel });
      const table = EmbeddingRows.int8(data, H, (n) => arena.allocInt8(n), (n) => arena.alloc(n), kernel === 'dot16' ? undefined : (n) => arena.allocInt32(n));
      expect(table.sums === null).toBe(kernel === 'dot16');
      return vectors.map((vec) => {
        const got = new Float32Array(rows - 7);
        arena.matvec8(table, 7, rows - 7, H, vec, 5, got);
        return got;
      });
    });
    expect(scored[1]).toEqual(scored[0]);
    expect(scored[0][0].some((x) => x !== 0)).toBe(true);
  });

  it('keeps each value within half a step of its row’s scale', async () => {
    const { EmbeddingRows } = await import('../src/model');
    const H = 32;
    const data = Float32Array.from({ length: 4 * H }, (_, i) => Math.sin(i) * (i < H ? 0 : 1 + i / 20));
    const t = EmbeddingRows.int8(data, H);
    const row = new Float32Array(H);
    for (let r = 0; r < 4; r++) {
      t.get(r, row);
      const step = t.scales![r];
      row.forEach((v, i) => expect(Math.abs(v - data[r * H + i])).toBeLessThanOrEqual(step / 2 + 1e-7));
    }
  });
});
