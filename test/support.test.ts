import { afterEach, describe, expect, it, vi } from 'vitest';
import { isSupported, supportIssue } from '../src/support';

/** A browser: cross-origin isolated, with the APIs the model needs, `cores` and `memory` reported. */
function browser({ isolated = true, coarse = false, cores = 8, memory }: { isolated?: boolean; coarse?: boolean; cores?: number; memory?: number } = {}) {
  vi.stubGlobal('window', { crossOriginIsolated: isolated, matchMedia: (q: string) => ({ matches: coarse && q === '(pointer: coarse)' }) });
  vi.stubGlobal('Worker', class {});
  vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer ?? class {});
  vi.stubGlobal('caches', {});
  vi.stubGlobal('navigator', { hardwareConcurrency: cores, ...(memory === undefined ? {} : { deviceMemory: memory }) });
}

describe('supportIssue', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('accepts a computer and a phone alike', () => {
    browser({ cores: 10, memory: 8 });
    expect(supportIssue()).toBeNull();
    browser({ coarse: true, cores: 4 }); // Safari on an iPhone: 4 cores, no memory reported
    expect(supportIssue()).toBeNull();
    expect(isSupported()).toBe(true);
  });

  it('turns away small devices, pages without isolation, browsers without the APIs', () => {
    browser({ coarse: true, cores: 8, memory: 2 });
    expect(supportIssue()).toBe('too-small');
    browser({ cores: 2 });
    expect(supportIssue()).toBe('too-small');
    browser({ isolated: false });
    expect(supportIssue()).toBe('not-isolated');
    browser();
    vi.stubGlobal('caches', undefined);
    expect(supportIssue()).toBe('missing-api');
    expect(isSupported()).toBe(false);
  });
});
