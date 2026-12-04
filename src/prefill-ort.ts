// The backbone's prefill graph on ONNX Runtime: the only part of the model still run there
// (prefill.ts). Its batched int8 MatMuls reach about 25 GMAC/s a thread on an M4, as fast as
// a multi-row kernel of ours would (simd.ts: ~30), so it stays.

import * as ort from 'onnxruntime-web/wasm';
import type { PrefillInit, Prefilled } from './prefill';
import { capSharedMemory } from './wasm-memory';

/** An array that owns its buffer, to hand over. */
const owned = (a: Float32Array): Float32Array => (a.byteOffset === 0 && a.byteLength === a.buffer.byteLength ? a : a.slice());

/** The prefill session of `init`: a function reading a prompt (length × H floats). */
export async function openPrefill(init: PrefillInit): Promise<(embeds: Float32Array, length: number) => Promise<Prefilled>> {
  // Before ONNX Runtime makes its memory: 1 GB at most rather than 4 (iOS, see wasm-memory.ts).
  capSharedMemory();
  if (init.wasmPaths) ort.env.wasm.wasmPaths = init.wasmPaths as typeof ort.env.wasm.wasmPaths;
  // Threads need a cross-origin-isolated page.
  const isolated = (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated;
  ort.env.wasm.numThreads = isolated ? Math.max(1, init.threads) : 1;
  // Low memory: no pre-packed copy of the weights, no arena keeping peak allocations.
  const session = await ort.InferenceSession.create(new Uint8Array(init.graph), {
    executionProviders: ['wasm'],
    enableCpuMemArena: false,
    enableMemPattern: false,
    extra: { session: { disable_prepacking: '1' } },
    externalData: [{ path: 'vieneu_backbone_shared.data', data: new Uint8Array(init.data) }],
  });
  const names = session.outputNames; // hidden, present_k_0…, present_v_0…
  const layers = (names.length - 1) / 2;
  return async (embeds, length) => {
    const t = performance.now();
    const H = embeds.length / length;
    const out = await session.run({ inputs_embeds: new ort.Tensor('float32', embeds, [1, length, H]) });
    const data = (i: number) => owned(out[names[i]].data as Float32Array);
    return {
      hidden: (out[names[0]].data as Float32Array).slice((length - 1) * H, length * H),
      keys: Array.from({ length: layers }, (_, i) => data(1 + i)),
      values: Array.from({ length: layers }, (_, i) => data(1 + layers + i)),
      length,
      ms: performance.now() - t,
    };
  };
}
