// Whether a browser can run the model. It needs Web Workers and WebAssembly SIMD (Chrome 91,
// Firefox 89, Safari 16.4 and later), and room for ~400 MB of model. The rest only makes it
// faster or lighter: a cross-origin-isolated page reads the prompts on several threads;
// relaxed SIMD (Chrome) runs the int8 products and the codec ~2× faster; the Cache API keeps
// the download for the next visit.

export type SupportIssue =
  /** No Web Workers or no WebAssembly SIMD. */
  | 'missing-api'
  /** The browser reports under 2 GB of memory (Chrome reports it; Safari and Firefox do not). */
  | 'too-small'
  /**
   * @deprecated No longer returned (since 0.4.0): without cross-origin isolation the model
   * runs, reading its prompts on one thread. Kept so that code comparing with it still compiles.
   */
  | 'not-isolated'
  /** @deprecated No longer returned: phones run the model. Kept for code comparing with it. */
  | 'mobile';

/** A module with one SIMD instruction (i8x16.splat), to validate. */
const SIMD_PROBE = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 8, 1, 6, 0, 65, 0, 253, 15, 11);

/** Whether this browser has WebAssembly SIMD (the kernels need it). */
export function hasWasmSimd(): boolean {
  try {
    return typeof WebAssembly === 'object' && WebAssembly.validate(SIMD_PROBE);
  } catch {
    return false;
  }
}

/** Why this browser cannot run the model, or null if it can. */
export function supportIssue(): SupportIssue | null {
  if (typeof Worker === 'undefined' || !hasWasmSimd()) return 'missing-api';
  const memory = (globalThis.navigator as (Navigator & { deviceMemory?: number }) | undefined)?.deviceMemory;
  if (memory !== undefined && memory < 2) return 'too-small';
  return null;
}

/** True if this browser can run the model (see supportIssue). */
export const isSupported = (): boolean => supportIssue() === null;
