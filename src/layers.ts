// What the int8 transformer layers run here (acoustic.ts, backbone.ts) are made of, computed
// as the ONNX graphs compute them, so that the outputs match ONNX Runtime's:
// - DynamicQuantizeLinear: the input of an int8 MatMul to uint8 with one scale and zero
//   point for the whole tensor, rounding half to even;
// - MatMulInteger by int8 weights with one scale per column and no zero point, exact int32
//   sums (simd.ts qgemv), then scaled back to float;
// - RMSNorm, with the float32 rounding of the graph's Pow, ReduceMean, Sqrt and Div.

import type { OnnxTensor } from './onnx';
import type { SimdArena } from './simd';

export const f = Math.fround;
const EPS = f(1e-6);

/** Round half to even, as ONNX Runtime quantizes. */
const roundEven = (x: number): number => {
  const r = Math.round(x);
  return Math.abs(x - Math.trunc(x)) === 0.5 && r % 2 !== 0 ? r - 1 : r;
};

/**
 * DynamicQuantizeLinear of `x` (`count` values): writes the quantized values minus their
 * zero point to `q` and returns the scale.
 */
export function quantize(x: Float32Array, count: number, q: Int16Array): number {
  let min = 0;
  let max = 0;
  for (let i = 0; i < count; i++) {
    if (x[i] < min) min = x[i];
    else if (x[i] > max) max = x[i];
  }
  const scale = max === min ? 1 : f(f(max - min) / 255);
  const zp = roundEven(Math.min(255, Math.max(0, f(0 - f(min / scale)))));
  for (let i = 0; i < count; i++) q[i] = Math.min(255, Math.max(0, roundEven(f(x[i] / scale)) + zp)) - zp;
  return scale;
}

/** RMSNorm of `n` values of `x` at `xo`, times `w`, into `out` at `oo` (may be the same place). */
export function rmsNorm(x: Float32Array, xo: number, n: number, w: Float32Array, out: Float32Array, oo: number): void {
  let sum = 0;
  for (let i = 0; i < n; i++) sum += f(x[xo + i] * x[xo + i]);
  const inv = f(1 / f(Math.sqrt(f(f(f(sum) / n) + EPS))));
  for (let i = 0; i < n; i++) out[oo + i] = f(w[i] * f(x[xo + i] * inv));
}

/** An int8 MatMul: k inputs, n outputs, weights packed for qgemv, one scale per output. */
export interface Linear {
  k: number;
  n: number;
  w: Int8Array;
  scale: Float32Array;
}

/** Weights of a model (an int8 k × n matrix) and their column scales, before packing. */
export interface Int8Weights {
  k: number;
  n: number;
  w: Int8Array;
  scale: Float32Array;
}

/** Matrices that read the same input, side by side (n added up), packed into `arena` with their scales. */
export function packLinear(arena: SimdArena, parts: Int8Weights[]): Linear {
  const k = parts[0].k;
  if (parts.some((p) => p.k !== k)) throw new Error('layers: matrices to join must have the same rows');
  const n = parts.reduce((s, p) => s + p.n, 0);
  let w = parts[0].w;
  const scale = arena.alloc(n);
  if (parts.length > 1) {
    w = new Int8Array(k * n);
    let col = 0;
    for (const p of parts) {
      for (let r = 0; r < k; r++) w.set(p.w.subarray(r * p.n, (r + 1) * p.n), r * n + col);
      col += p.n;
    }
  }
  let col = 0;
  for (const p of parts) {
    scale.set(p.scale, col);
    col += p.n;
  }
  return { k, n, w: arena.packInt8(w, k, n), scale };
}

/**
 * `L` applied to `rows` rows of `input` (quantized together, as one tensor), into `out`:
 * quantize, then qgemv each row, then sum · (scale · column scale). In the arena's qlinear
 * kernel (one call); `int8LinearJs` is the same in JavaScript, for the tests.
 */
export function int8Linear(arena: SimdArena, L: Linear, input: Float32Array, rows: number, out: Float32Array): void {
  arena.qlinear(input, rows, L, out);
}

/** int8Linear step by step in JavaScript (quantize, qgemv, scale): what the kernel must equal. */
export function int8LinearJs(arena: SimdArena, L: Linear, input: Float32Array, rows: number, out: Float32Array): void {
  const q16 = new Int16Array(rows * L.k);
  const acc = new Int32Array(L.n);
  const scale = quantize(input, rows * L.k, q16);
  for (let r = 0; r < rows; r++) {
    arena.qgemv(q16.subarray(r * L.k, (r + 1) * L.k), L.w, L.k, L.n, acc);
    for (let j = 0; j < L.n; j++) out[r * L.n + j] = f(f(acc[j]) * f(scale * L.scale[j]));
  }
}

export const floats = (t: OnnxTensor): Float32Array => new Float32Array(t.bytes.slice().buffer);
export const int8s = (t: OnnxTensor): Int8Array => new Int8Array(t.bytes.buffer, t.bytes.byteOffset, t.bytes.length);
