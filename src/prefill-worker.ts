/// <reference lib="webworker" />
// The backbone's prefill in a worker of its own (see prefill.ts), started by the model's
// worker: prompt embeddings in, the backbone's state after them out, in the order asked.

import { BackboneDecoder } from './backbone';
import { useInt8Kernel } from './simd';
import { buffersOf, cancelled, prefillThreads, type PrefillRequest, type PrefillResponse, type Prefilled } from './prefill';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: PrefillResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

let backbone: BackboneDecoder | null = null;
const isolated = () => !!(globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated;

/** Lets a message that came meanwhile (a cancel) be handled. */
const channel = new MessageChannel();
const resumes: Array<() => void> = [];
channel.port1.onmessage = () => resumes.shift()?.();
const pause = () =>
  new Promise<void>((resolve) => {
    resumes.push(resolve);
    channel.port2.postMessage(null);
  });

/** Goes up at each cancel: the runs asked before it stop. */
let epoch = 0;
/** One prompt at a time, in the order asked. */
let queue: Promise<void> = Promise.resolve();

self.onmessage = (e: MessageEvent<PrefillRequest>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    useInt8Kernel(msg.kernel);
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
  if (msg.type === 'cancel') {
    epoch++;
    return;
  }
  const asked = epoch;
  queue = queue.then(() => run(msg.id, msg.embeds, msg.length, asked));
};

/** Reads a prompt, a layer at a time: a cancel sent meanwhile stops it there. */
async function run(id: number, embeds: Float32Array, length: number, asked: number): Promise<void> {
  try {
    if (!backbone) throw new Error('prefill: not started');
    const t = performance.now();
    const steps = backbone.prefillSteps(embeds, length);
    for (;;) {
      if (asked !== epoch) throw cancelled();
      const r = steps.next();
      if (r.done) {
        const p: Prefilled = { hidden: r.value, ...backbone.exportCache(length), length, ms: performance.now() - t };
        return post({ type: 'done', id, ...p }, buffersOf(p));
      }
      await pause();
    }
  } catch (err) {
    post({ type: 'error', id, message: message(err) });
  }
}
