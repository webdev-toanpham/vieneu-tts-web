// The MOSS audio codec, which turns frames of codes into 48 kHz audio.
//
// It runs in a worker of its own (codec-worker.ts), on its own ONNX Runtime and threads,
// while the next frames are generated: the generation (acoustic.ts, backbone.ts) keeps one
// core busy, the codec takes the others (on a phone with two fast cores, the second). Where
// a worker cannot start another, it runs in place, between frames.
//
// Tried and dropped:
// - The codec in a worker of its own while ONNX Runtime still ran the generation on all the
//   threads: they fought for the same cores (no gain on an M4).
// - On WebGPU in a worker of its own (branch experiment/webgpu-codec). On an M4, 5-6 ms a
//   frame and RTF 0.27 rather than 0.29; on an iPhone 13 Pro Max, 29-70 ms a frame (slower
//   than its CPU) and the page crashed after a few calls. It also needs ONNX Runtime's
//   WebGPU build (29 MB more WebAssembly).

import type * as Ort from 'onnxruntime-web/wasm';
import type { OrtWasmPaths } from './protocol';

/** The streaming decoder's state tensors (codec_browser_onnx_meta.json, streaming_decode). */
export interface CodecSpec {
  transformer_offsets: Array<{ input_name: string; output_name: string; shape: number[] }>;
  attention_caches: Array<{
    offset_input_name: string;
    offset_output_name: string;
    offset_shape: number[];
    cached_keys_input_name: string;
    cached_keys_output_name: string;
    cached_values_input_name: string;
    cached_values_output_name: string;
    cache_shape: number[];
    cached_positions_input_name: string;
    cached_positions_output_name: string;
    positions_shape: number[];
  }>;
}

/** Codebooks per frame. */
export const NVQ = 16;

const size = (dims: number[]) => dims.reduce((a, b) => a * b, 1);

/** The codec's streaming decoder: same audio as decoding all frames at once, bounded memory. */
export class CodecStream {
  private readonly state: Record<string, Ort.Tensor> = {};

  constructor(
    private readonly ort: typeof Ort,
    private readonly session: Ort.InferenceSession,
    private readonly spec: CodecSpec,
  ) {
    const i32 = (data: Int32Array, dims: number[]) => new ort.Tensor('int32', data, dims);
    for (const o of spec.transformer_offsets) this.state[o.input_name] = i32(new Int32Array(size(o.shape)), o.shape);
    for (const a of spec.attention_caches) {
      this.state[a.offset_input_name] = i32(new Int32Array(size(a.offset_shape)), a.offset_shape);
      this.state[a.cached_keys_input_name] = new ort.Tensor('float32', new Float32Array(size(a.cache_shape)), a.cache_shape);
      this.state[a.cached_values_input_name] = new ort.Tensor('float32', new Float32Array(size(a.cache_shape)), a.cache_shape);
      // -1 marks an empty slot
      this.state[a.cached_positions_input_name] = i32(new Int32Array(size(a.positions_shape)).fill(-1), a.positions_shape);
    }
  }

  /** Mono 48 kHz audio of the next frames (`codes`: K × 16, frame by frame). */
  async decode(codes: Int32Array): Promise<Float32Array> {
    const K = codes.length / NVQ;
    const out = await this.session.run({
      audio_codes: new this.ort.Tensor('int32', codes, [1, K, NVQ]),
      audio_code_lengths: new this.ort.Tensor('int32', Int32Array.from([K]), [1]),
      ...this.state,
    });
    for (const o of this.spec.transformer_offsets) this.state[o.input_name] = out[o.output_name];
    for (const a of this.spec.attention_caches) {
      this.state[a.offset_input_name] = out[a.offset_output_name];
      this.state[a.cached_keys_input_name] = out[a.cached_keys_output_name];
      this.state[a.cached_values_input_name] = out[a.cached_values_output_name];
      this.state[a.cached_positions_input_name] = out[a.cached_positions_output_name];
    }
    const audio = out.audio.data as Float32Array;
    const M = out.audio.dims[2];
    const len = Number(out.audio_lengths.data[0]);
    const mono = new Float32Array(len);
    for (let i = 0; i < len; i++) mono[i] = (audio[i] + audio[M + i]) / 2;
    return mono;
  }
}

/** Decoded audio, and the time the codec took. */
export interface Decoded {
  audio: Float32Array;
  ms: number;
}

/**
 * Streams of frames to decode. A stream is one chunk's audio: frames go in order, and a new
 * stream starts from a fresh state. Results come in the order asked.
 */
export interface Codec {
  /** True if it decodes while the caller goes on (its own worker): no need to wait for it. */
  readonly parallel: boolean;
  decode(stream: number, codes: Int32Array): Promise<Decoded>;
}

/** The codec in this worker. */
export class LocalCodec implements Codec {
  readonly parallel = false;
  private current = Number.NaN;
  private stream: CodecStream | null = null;
  private queue: Promise<unknown> = Promise.resolve();

  constructor(
    private readonly ort: typeof Ort,
    private readonly session: Ort.InferenceSession,
    private readonly spec: CodecSpec,
  ) {}

  decode(stream: number, codes: Int32Array): Promise<Decoded> {
    const run = async () => {
      if (stream !== this.current || !this.stream) {
        this.current = stream;
        this.stream = new CodecStream(this.ort, this.session, this.spec);
      }
      const t = performance.now();
      const audio = await this.stream.decode(codes);
      return { audio, ms: performance.now() - t };
    };
    const result = this.queue.then(run, run);
    this.queue = result.catch(() => undefined);
    return result;
  }
}

// ── In a worker of its own ────────────────────────────────────────────────────────────

/** Model worker → codec worker. */
export type CodecRequest =
  | {
      type: 'init';
      ortWasmPaths?: OrtWasmPaths;
      threads: number;
      model: ArrayBuffer;
      data: ArrayBuffer;
      dataPath: string;
      spec: CodecSpec;
    }
  | { type: 'decode'; id: number; stream: number; codes: Int32Array };

/** Codec worker → model worker. */
export type CodecResponse =
  | { type: 'ready' }
  | { type: 'init-error'; message: string }
  | { type: 'audio'; id: number; audio: Float32Array; ms: number }
  | { type: 'error'; id: number; message: string };

/** The codec in a worker of its own. */
export class CodecWorker implements Codec {
  readonly parallel = true;
  private next = 1;
  private readonly waiting = new Map<number, { resolve: (d: Decoded) => void; reject: (err: Error) => void }>();
  private broken: Error | null = null;

  private constructor(private readonly worker: Worker) {}

  /**
   * Starts `worker` (codec-worker.ts) with the codec's files (handed over, not copied).
   * `onBroken`: the worker died later (e.g. out of memory). The caller makes the worker:
   * its URL is relative to the caller's module.
   */
  static start(worker: Worker, init: Omit<Extract<CodecRequest, { type: 'init' }>, 'type'>, onBroken: (err: Error) => void): Promise<CodecWorker> {
    const codec = new CodecWorker(worker);
    return new Promise<CodecWorker>((resolve, reject) => {
      let started = false;
      worker.onmessage = (e: MessageEvent<CodecResponse>) => {
        const msg = e.data;
        if (msg.type === 'ready') {
          started = true;
          return resolve(codec);
        }
        if (msg.type === 'init-error') {
          worker.terminate();
          return reject(new Error(msg.message));
        }
        const job = codec.waiting.get(msg.id);
        if (!job) return;
        codec.waiting.delete(msg.id);
        if (msg.type === 'audio') job.resolve({ audio: msg.audio, ms: msg.ms });
        else job.reject(new Error(msg.message));
      };
      worker.onerror = (e) => {
        e.preventDefault();
        const err = new Error(e.message || 'codec worker failed');
        codec.broken = err;
        for (const job of codec.waiting.values()) job.reject(err);
        codec.waiting.clear();
        worker.terminate();
        if (started) onBroken(err);
        else reject(err);
      };
      const msg: CodecRequest = { type: 'init', ...init };
      worker.postMessage(msg, [init.model, init.data]);
    });
  }

  decode(stream: number, codes: Int32Array): Promise<Decoded> {
    if (this.broken) return Promise.reject(this.broken);
    const id = this.next++;
    return new Promise<Decoded>((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      const msg: CodecRequest = { type: 'decode', id, stream, codes };
      this.worker.postMessage(msg, [codes.buffer]);
    });
  }
}
