// Whether a browser can run the model at a usable speed.

export type SupportIssue =
  /** The page is not cross-origin isolated (COOP/COEP headers), so WebAssembly has one thread. */
  | 'not-isolated'
  /** No module workers, SharedArrayBuffer or Cache API. */
  | 'missing-api'
  /**
   * @deprecated No longer returned: phones run the model (an iPhone 13 Pro Max ~2.5× faster
   * than speech). Kept so that code comparing with it still compiles.
   */
  | 'mobile'
  /** Under 4 GB of memory or 4 cores reported (browsers that report memory: Chrome, not Safari). */
  | 'too-small';

/** Why this browser should not run the model, or null if it can. */
export function supportIssue(): SupportIssue | null {
  if (typeof window === 'undefined' || typeof Worker === 'undefined' || typeof SharedArrayBuffer === 'undefined' || typeof caches === 'undefined')
    return 'missing-api';
  if (!window.crossOriginIsolated) return 'not-isolated';
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  if ((memory !== undefined && memory < 4) || (navigator.hardwareConcurrency || 0) < 4) return 'too-small';
  return null;
}

/** True if the page is cross-origin isolated and the device is not too small (see supportIssue). */
export const isSupported = (): boolean => supportIssue() === null;
