import { describe, expect, it } from 'vitest';
import { capSharedMemory } from '../src/wasm-memory';

describe('capSharedMemory', () => {
  const Original = WebAssembly.Memory;

  it('lowers the maximum of shared memories only', () => {
    capSharedMemory(32);
    try {
      const shared = new WebAssembly.Memory({ initial: 1, maximum: 65536, shared: true });
      expect(shared).toBeInstanceOf(WebAssembly.Memory);
      expect(shared.buffer).toBeInstanceOf(SharedArrayBuffer);
      shared.grow(31);
      expect(() => shared.grow(1)).toThrow(RangeError); // 32 pages at most
      const plain = new WebAssembly.Memory({ initial: 1, maximum: 64 });
      plain.grow(63);
      expect(plain.buffer.byteLength).toBe(64 * 65536);
      // Asked for more than the cap from the start: kept.
      expect(new WebAssembly.Memory({ initial: 40, maximum: 65536, shared: true }).buffer.byteLength).toBe(40 * 65536);
    } finally {
      WebAssembly.Memory = Original;
    }
  });

  it('applies once', () => {
    capSharedMemory(32);
    const once = WebAssembly.Memory;
    capSharedMemory(16);
    try {
      expect(WebAssembly.Memory).toBe(once);
    } finally {
      WebAssembly.Memory = Original;
    }
  });
});
