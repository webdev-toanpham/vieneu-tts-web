/// <reference lib="webworker" />
// The backbone's prefill in a worker of its own (see prefill.ts), started by the model's
// worker: prompt embeddings in, the backbone's state after them out, in the order asked.

import { BackboneDecoder } from './backbone';
import { useRelaxedSimd } from './simd';
import { buffersOf, prefillThreads, type PrefillRequest, type PrefillResponse, type Prefilled } from './prefill';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: PrefillResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

let backbone: BackboneDecoder | null = null;
const isolated = () => !!(globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated;

self.onmessage = (e: MessageEvent<PrefillRequest>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    useRelaxedSimd(msg.relaxed);
    void (async () => {
      const b = BackboneDecoder.load(new Uint8Array(msg.graph), new Uint8Array(msg.data), { ...msg.shape, shared: isolated() && msg.threads > 1 });
      await prefillThreads(b, msg.threads, () => new Worker(new URL('./helper.ts', import.meta.url), { type: 'module' }));
      backbone = b;
    })().then(
      () => post({ type: 'ready' }),
      (err: unknown) => post({ type: 'init-error', message: message(err) }),
    );
    return;
  }
  // One prompt at a time, in order: each runs to its end before the next message.
  const { id, embeds, length } = msg;
  if (!backbone) return post({ type: 'error', id, message: 'prefill: not started' });
  try {
    const t = performance.now();
    const hidden = backbone.prefill(embeds, length);
    const p: Prefilled = { hidden, ...backbone.exportCache(length), length, ms: performance.now() - t };
    post({ type: 'done', id, ...p }, buffersOf(p));
  } catch (err) {
    post({ type: 'error', id, message: message(err) });
  }
};
