// The backbone's prefill: reading a chunk's prompt at once (backbone.ts prefill), in one of
// two places:
// - in a worker of its own (prefill-worker.ts), with its own copy of the backbone's weights
//   (~110 MB): the next chunk's prompt is read while this chunk's frames are generated, and
//   its cache handed over (backbone.ts start);
// - in the model's worker, into the backbone's own cache, between the chunks: one copy of
//   the weights, for devices short of memory (and where a worker cannot start another).

import type { BackboneDecoder, BackboneShape, BackboneWeights } from './backbone';
import { Pool } from './pool';
import type { Int8Kernel } from './simd';
import { transferables } from './transfer';

/**
 * Threads for the prefill's matrix products, `threads` in all (helpers made by `spawn`), if
 * the page is cross-origin isolated (else, or if they will not start, one: returns null).
 */
export async function prefillThreads(backbone: BackboneDecoder, threads: number, spawn: () => Worker): Promise<Pool | null> {
  if (threads < 2 || !(globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated || !(backbone.memory.buffer instanceof SharedArrayBuffer)) return null;
  try {
    const pool = await Pool.create(threads, backbone.memory, backbone.kernel, spawn);
    backbone.useThreads(pool);
    return pool;
  } catch (err) {
    console.warn(`vieneu-tts-web: the prefill runs on one thread (${err instanceof Error ? err.message : String(err)})`);
    return null;
  }
}

/** A prompt read: the backbone's state after it, where the steps go on from. */
export interface Prefilled {
  /** The hidden state of the prompt's last position (H floats). */
  hidden: Float32Array;
  /**
   * Read in another worker: each layer's keys and values, [kvHeads][length][headDim], for
   * backbone.ts start(). Absent if read into the backbone's own cache.
   */
  keys?: Float32Array[];
  values?: Float32Array[];
  /** Positions read. */
  length: number;
  /** Time the prefill took. */
  ms: number;
}

export interface Prefill {
  /** True if it reads while the caller goes on (its own worker). */
  readonly parallel: boolean;
  /** Reads `length` positions of prompt embeddings (length × H floats, handed over). */
  run(embeds: Float32Array, length: number): Promise<Prefilled>;
  /**
   * Gives up the reads asked so far (their sentence was cancelled): each stops at its next
   * layer and rejects, rather than work on to the end for nothing.
   */
  cancel(): void;
  /** Frees what it holds (its worker). */
  dispose(): void;
}

/** What a read given up rejects with. */
export const cancelled = () => new Error('prefill: cancelled');

/** The prefill in this worker, into `backbone`'s cache, a layer at a time with `pause()` in between. */
export class LocalPrefill implements Prefill {
  readonly parallel = false;
  /** Goes up at each cancel(): a read of an earlier one stops. */
  private epoch = 0;

  constructor(
    private readonly backbone: BackboneDecoder,
    private readonly pause: () => Promise<void>,
    private readonly pool: Pool | null = null,
  ) {}

  async run(embeds: Float32Array, length: number): Promise<Prefilled> {
    const t = performance.now();
    const epoch = this.epoch;
    const steps = this.backbone.prefillSteps(embeds, length);
    for (;;) {
      const r = steps.next();
      if (r.done) return { hidden: r.value, length, ms: performance.now() - t };
      // Audio decoded meanwhile goes on to the page (and a cancel comes in).
      await this.pause();
      if (epoch !== this.epoch) throw cancelled();
    }
  }

  cancel(): void {
    this.epoch++;
  }

  dispose(): void {
    this.pool?.dispose();
    this.backbone.useThreads(null);
  }
}

// ── In a worker of its own ────────────────────────────────────────────────────────────

/** What the prefill worker needs: the backbone's weights and its shape. */
export interface PrefillInit {
  weights: BackboneWeights;
  shape: BackboneShape;
  /** Threads for its matrix products (prefillThreads). */
  threads: number;
  /** The model worker's int8 kernel (simd.ts useInt8Kernel). */
  kernel: Int8Kernel;
}

/** Model worker → prefill worker. `cancel`: the runs asked before it. */
export type PrefillRequest = ({ type: 'init' } & PrefillInit) | { type: 'run'; id: number; embeds: Float32Array; length: number } | { type: 'cancel' };

/** Prefill worker → model worker. */
export type PrefillResponse =
  | { type: 'ready' }
  | { type: 'init-error'; message: string }
  | ({ type: 'done'; id: number } & Prefilled)
  | { type: 'error'; id: number; message: string };

/** The prefill in a worker of its own. */
export class PrefillWorker implements Prefill {
  readonly parallel = true;
  private next = 1;
  private readonly waiting = new Map<number, { resolve: (p: Prefilled) => void; reject: (err: Error) => void }>();
  private broken: Error | null = null;

  private constructor(private readonly worker: Worker) {}

  /**
   * Starts `worker` (prefill-worker.ts) with the weights (handed over, not copied: they are gone here).
   * `onBroken`: the worker died later. The caller makes the worker: its URL is relative to
   * the caller's module.
   */
  static start(worker: Worker, init: PrefillInit, onBroken: (err: Error) => void): Promise<PrefillWorker> {
    const prefill = new PrefillWorker(worker);
    return new Promise<PrefillWorker>((resolve, reject) => {
      let started = false;
      worker.onmessage = (e: MessageEvent<PrefillResponse>) => {
        const msg = e.data;
        if (msg.type === 'ready') {
          started = true;
          return resolve(prefill);
        }
        if (msg.type === 'init-error') {
          worker.terminate();
          return reject(new Error(msg.message));
        }
        const job = prefill.waiting.get(msg.id);
        if (!job) return;
        prefill.waiting.delete(msg.id);
        if (msg.type === 'done') job.resolve({ hidden: msg.hidden, keys: msg.keys, values: msg.values, length: msg.length, ms: msg.ms });
        else job.reject(new Error(msg.message));
      };
      worker.onerror = (e) => {
        e.preventDefault();
        const err = new Error(e.message || 'prefill worker failed');
        prefill.broken = err;
        for (const job of prefill.waiting.values()) job.reject(err);
        prefill.waiting.clear();
        worker.terminate();
        if (started) onBroken(err);
        else reject(err);
      };
      const msg: PrefillRequest = { type: 'init', ...init };
      worker.postMessage(msg, transferables(init.weights));
    });
  }

  run(embeds: Float32Array, length: number): Promise<Prefilled> {
    if (this.broken) return Promise.reject(this.broken);
    const id = this.next++;
    return new Promise<Prefilled>((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      const msg: PrefillRequest = { type: 'run', id, embeds, length };
      this.worker.postMessage(msg, [embeds.buffer]);
    });
  }

  cancel(): void {
    if (this.broken || !this.waiting.size) return;
    const msg: PrefillRequest = { type: 'cancel' };
    this.worker.postMessage(msg);
  }

  dispose(): void {
    this.worker.terminate();
  }
}

/** The buffers of `p`, to hand over (each array owns its buffer). */
export const buffersOf = (p: Prefilled): ArrayBuffer[] => [p.hidden, ...(p.keys ?? []), ...(p.values ?? [])].map((a) => a.buffer as ArrayBuffer);
