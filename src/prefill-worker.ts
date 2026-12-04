/// <reference lib="webworker" />
// The backbone's prefill in a worker of its own (see prefill.ts), started by the model's
// worker: prompt embeddings in, the backbone's state after them out, in the order asked.

import { buffersOf, type PrefillRequest, type PrefillResponse, type Prefilled } from './prefill';
import { openPrefill } from './prefill-ort';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: PrefillResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

let prefill: ((embeds: Float32Array, length: number) => Promise<Prefilled>) | null = null;
/** One prompt at a time, in order. */
let chain: Promise<void> = Promise.resolve();

self.onmessage = (e: MessageEvent<PrefillRequest>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    openPrefill(msg).then(
      (run) => {
        prefill = run;
        post({ type: 'ready' });
      },
      (err: unknown) => post({ type: 'init-error', message: message(err) }),
    );
    return;
  }
  const { id, embeds, length } = msg;
  chain = chain.then(async () => {
    if (!prefill) return post({ type: 'error', id, message: 'prefill: not started' });
    try {
      const p = await prefill(embeds, length);
      post({ type: 'done', id, ...p }, buffersOf(p));
    } catch (err) {
      post({ type: 'error', id, message: message(err) });
    }
  });
};
