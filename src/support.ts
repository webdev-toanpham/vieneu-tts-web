// Whether a browser can run the model at a usable speed.

export type SupportIssue =
  /** The page is not cross-origin isolated (COOP/COEP headers), so WebAssembly has one thread. */
  | 'not-isolated'
  /** No module workers, SharedArrayBuffer or Cache API. */
  | 'missing-api'
  /** A phone or tablet: in tests they ran out of memory, or read slower than speech. */
  | 'mobile'
  /** Under 4 GB of memory or 4 cores reported. */
  | 'too-small';

/** Why this browser should not run the model, or null if it can. */
export function supportIssue(): SupportIssue | null {
  if (typeof window === 'undefined' || typeof Worker === 'undefined' || typeof SharedArrayBuffer === 'undefined' || typeof caches === 'undefined')
    return 'missing-api';
  if (!window.crossOriginIsolated) return 'not-isolated';
  // Touch as the main pointer.
  if (window.matchMedia?.('(pointer: coarse)').matches) return 'mobile';
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  if ((memory !== undefined && memory < 4) || (navigator.hardwareConcurrency || 0) < 4) return 'too-small';
  return null;
}

/** True on a computer with a cross-origin-isolated page (see supportIssue). */
export const isSupported = (): boolean => supportIssue() === null;
