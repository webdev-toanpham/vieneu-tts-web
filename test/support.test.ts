import { afterEach, describe, expect, it, vi } from 'vitest';
import { hasWasmSimd, isSupported, supportIssue } from '../src/support';

/** A browser with Web Workers, `cores` and `memory` reported. */
function browser({ cores = 8, memory }: { cores?: number; memory?: number } = {}) {
  vi.stubGlobal('Worker', class {});
  vi.stubGlobal('navigator', { hardwareConcurrency: cores, ...(memory === undefined ? {} : { deviceMemory: memory }) });
}

describe('supportIssue', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('finds WebAssembly SIMD here (Node)', () => {
    expect(hasWasmSimd()).toBe(true);
  });

  it('accepts computers and phones, isolated or not, with few cores or a little memory', () => {
    browser({ cores: 10, memory: 8 });
    expect(supportIssue()).toBeNull();
    browser({ cores: 4 }); // Safari on an iPhone: no memory reported
    expect(supportIssue()).toBeNull();
    browser({ cores: 2, memory: 2 }); // a small Android phone (3 GB reads as 2)
    expect(supportIssue()).toBeNull();
    expect(isSupported()).toBe(true);
  });

  it('turns away devices under 2 GB and browsers without workers or SIMD', () => {
    browser({ memory: 1 });
    expect(supportIssue()).toBe('too-small');
    browser();
    vi.stubGlobal('Worker', undefined);
    expect(supportIssue()).toBe('missing-api');
    browser();
    vi.stubGlobal('WebAssembly', { validate: () => false });
    expect(supportIssue()).toBe('missing-api');
    expect(isSupported()).toBe(false);
  });
});
