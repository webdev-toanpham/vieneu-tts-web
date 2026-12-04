// The backbone's prefill: reading a chunk's prompt at once (ONNX Runtime, prefill-ort.ts).
//
// It runs in a worker of its own (prefill-worker.ts), so that the next chunk's prompt is
// read while this chunk's frames are generated: on a phone, the prefill was about a third
// of a sentence's time, between the chunks. Where a worker cannot start another, it runs
// in place, between the chunks.

/** A prompt read: the backbone's state after it, where the steps go on from (backbone.ts start). */
export interface Prefilled {
  /** The hidden state of the prompt's last position (H floats). */
  hidden: Float32Array;
  /** Each layer's keys and values, [kvHeads][length][headDim]. */
  keys: Float32Array[];
  values: Float32Array[];
  /** Positions read. */
  length: number;
  /** Time ONNX Runtime took. */
  ms: number;
}

export interface Prefill {
  /** True if it reads while the caller goes on (its own worker). */
  readonly parallel: boolean;
  /** Reads `length` positions of prompt embeddings (length × H floats, handed over). */
  run(embeds: Float32Array, length: number): Promise<Prefilled>;
  /** Frees what it holds (its worker). */
  dispose(): void;
}

/** What ONNX Runtime needs: the prefill graph and the backbone's weights, and its settings. */
export interface PrefillInit {
  graph: ArrayBuffer;
  data: ArrayBuffer;
  /** ONNX Runtime's threads (1 if the page is not cross-origin isolated). */
  threads: number;
  wasmPaths?: string | { mjs?: string; wasm?: string };
}

/** The prefill in this worker. */
export class LocalPrefill implements Prefill {
  readonly parallel = false;

  private constructor(private readonly runner: (embeds: Float32Array, length: number) => Promise<Prefilled>) {}

  static async start(init: PrefillInit): Promise<LocalPrefill> {
    const { openPrefill } = await import('./prefill-ort');
    return new LocalPrefill(await openPrefill(init));
  }

  run(embeds: Float32Array, length: number): Promise<Prefilled> {
    return this.runner(embeds, length);
  }

  dispose(): void {}
}

// ── In a worker of its own ────────────────────────────────────────────────────────────

/** Model worker → prefill worker. */
export type PrefillRequest = ({ type: 'init' } & PrefillInit) | { type: 'run'; id: number; embeds: Float32Array; length: number };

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
   * Starts `worker` (prefill-worker.ts) with the graph and weights (handed over, not copied).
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
      worker.postMessage(msg, [init.graph, init.data]);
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

  dispose(): void {
    this.worker.terminate();
  }
}

/** The buffers of `p`, to hand over (each array owns its buffer: prefill-ort.ts). */
export const buffersOf = (p: Prefilled): ArrayBuffer[] => [p.hidden, ...p.keys, ...p.values].map((a) => a.buffer as ArrayBuffer);
