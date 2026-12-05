// The prefill's int8 matrix products (simd.ts qgemm) on several threads: helper workers
// (helper.ts) share the backbone's WebAssembly memory, and each takes a slice of the output
// columns (a slice of the weights); the thread that asks does a slice too. They meet through
// a SharedArrayBuffer with Atomics.wait/notify, so handing a product out costs microseconds.
// Needs a cross-origin-isolated page (SharedArrayBuffer), and the asking thread must be a
// worker (Atomics.wait is not allowed on a page's main thread).

import { simdModule, type Qgemm, type QgemmRunner } from './simd';

// Control block (Int32Array): sequence, done count, stop, then qgemm's 9 arguments (xs a float).
const C = { seq: 0, done: 1, stop: 2, args: 3 };
const XS = C.args + 5;

/** What a helper worker gets first. */
export interface HelperInit {
  control: SharedArrayBuffer;
  memory: WebAssembly.Memory;
  index: number;
  threads: number;
}

/** Columns [from, to) of n that thread `i` of `threads` takes: multiples of 8 (qgemm's step). */
export function columns(n: number, threads: number, i: number): [number, number] {
  const cut = (j: number) => (j >= threads ? n : Math.floor((n * j) / threads / 8) * 8);
  return [cut(i), cut(i + 1)];
}

/** Thread i's part of qgemm(x, rows, k, w, n, xs, ws, out, ldo): its columns. */
function part(run: Qgemm, a: ArrayLike<number>, xs: number, threads: number, i: number): void {
  const [from, to] = columns(a[4], threads, i);
  if (from < to) run(a[0], a[1], a[2], a[3] + from * a[2], to - from, xs, a[6] + from * 4, a[7] + from * 4, a[8]);
}

const qgemmOf = (memory: WebAssembly.Memory): Qgemm => new WebAssembly.Instance(simdModule(true), { env: { memory } }).exports.qgemm as Qgemm;

export class Pool implements QgemmRunner {
  readonly threads: number;
  private readonly control: Int32Array;
  private readonly floats: Float32Array;
  private readonly workers: Worker[];
  private readonly run: Qgemm;
  private seq = 0;

  private constructor(threads: number, control: SharedArrayBuffer, workers: Worker[], memory: WebAssembly.Memory) {
    this.threads = threads;
    this.control = new Int32Array(control);
    this.floats = new Float32Array(control);
    this.workers = workers;
    this.run = qgemmOf(memory);
  }

  /**
   * `threads` threads in all (this one, and threads − 1 helpers made by `spawn`) on `memory`
   * (shared). Resolves when every helper is ready.
   */
  static async create(threads: number, memory: WebAssembly.Memory, spawn: () => Worker): Promise<Pool> {
    const control = new SharedArrayBuffer((C.args + 9) * 4);
    const workers: Worker[] = [];
    try {
      for (let i = 1; i < threads; i++) workers.push(spawn());
      await Promise.all(
        workers.map(
          (w, i) =>
            new Promise<void>((resolve, reject) => {
              w.onmessage = () => resolve();
              w.onerror = (e) => {
                e.preventDefault();
                reject(new Error(e.message || 'helper worker failed'));
              };
              const init: HelperInit = { control, memory, index: i + 1, threads };
              w.postMessage(init);
            }),
        ),
      );
    } catch (err) {
      for (const w of workers) w.terminate();
      throw err;
    }
    return new Pool(threads, control, workers, memory);
  }

  /** qgemm on every thread, this one included; returns when all are done. */
  readonly qgemm: Qgemm = (...args) => {
    const c = this.control;
    for (let i = 0; i < 9; i++) c[C.args + i] = args[i];
    this.floats[XS] = args[5];
    Atomics.store(c, C.done, 0);
    Atomics.store(c, C.seq, ++this.seq);
    Atomics.notify(c, C.seq);
    part(this.run, args, args[5], this.threads, 0);
    const helpers = this.threads - 1;
    for (let done = Atomics.load(c, C.done); done < helpers; done = Atomics.load(c, C.done)) Atomics.wait(c, C.done, done);
  };

  dispose(): void {
    Atomics.store(this.control, C.stop, 1);
    Atomics.store(this.control, C.seq, ++this.seq);
    Atomics.notify(this.control, C.seq);
    for (const w of this.workers) w.terminate();
  }
}

/** Each thread's part of qgemm, one after another on this thread: for tests of the split. */
export class SerialPool implements QgemmRunner {
  private readonly run: Qgemm;

  constructor(
    readonly threads: number,
    memory: WebAssembly.Memory,
  ) {
    this.run = qgemmOf(memory);
  }

  readonly qgemm: Qgemm = (...args) => {
    for (let i = this.threads - 1; i >= 0; i--) part(this.run, args, args[5], this.threads, i);
  };
}

/** A helper worker's loop (helper.ts): waits for products and computes its columns of each. */
export function helperLoop(init: HelperInit): void {
  const c = new Int32Array(init.control);
  const f = new Float32Array(init.control);
  const run = qgemmOf(init.memory);
  const args = new Array<number>(9);
  let seen = 0;
  for (;;) {
    // Only a new sequence number is a new product (a wait can also return without one).
    while (Atomics.load(c, C.seq) === seen) Atomics.wait(c, C.seq, seen);
    seen = Atomics.load(c, C.seq);
    if (c[C.stop]) return;
    for (let i = 0; i < 9; i++) args[i] = c[C.args + i];
    part(run, args, f[XS], init.threads, init.index);
    Atomics.add(c, C.done, 1);
    Atomics.notify(c, C.done);
  }
}
