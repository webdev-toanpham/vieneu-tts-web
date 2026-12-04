// ONNX Runtime's threaded build asks for a shared WebAssembly memory of up to 4 GB. A shared
// memory cannot move when it grows, so browsers reserve its maximum (address space) up front.
// iOS Safari refuses the reservation ("RangeError: Out of memory", "no available backend
// found") once the page reloads and the earlier page's memory is not released yet: on an
// iPhone, the model loaded once, then never again until Safari was closed. The model needs
// well under 1 GB, so the worker asks for that at most.

/** 1 GB, in 64 KiB pages: what the model's ONNX Runtime may grow to. */
export const SHARED_MEMORY_MAX_PAGES = 16384;

/**
 * Makes `new WebAssembly.Memory` in this worker ask for at most `pages` for a shared memory
 * (ONNX Runtime creates its own when the first session starts). Other memories are unchanged.
 */
export function capSharedMemory(pages: number = SHARED_MEMORY_MAX_PAGES): void {
  const Memory = WebAssembly.Memory as typeof WebAssembly.Memory & { capped?: true };
  if (Memory.capped) return;
  const Capped = function (descriptor: WebAssembly.MemoryDescriptor) {
    const { shared, initial, maximum } = descriptor;
    const d = shared && maximum !== undefined && maximum > pages ? { ...descriptor, maximum: Math.max(pages, initial) } : descriptor;
    return new Memory(d);
  } as unknown as typeof WebAssembly.Memory & { capped: true };
  Capped.prototype = Memory.prototype;
  Capped.capped = true;
  WebAssembly.Memory = Capped;
}
