// The MOSS audio codec, which turns frames of codes into 48 kHz audio (moss.ts runs it).
//
// It runs in a worker of its own (codec-worker.ts) while the next frames are generated: the
// generation (acoustic.ts, backbone.ts) keeps one core busy, the codec another (on a phone
// with two fast cores, the second). Where a worker cannot start another, it runs in place,
// between frames.
//
// Tried and dropped:
// - The codec on ONNX Runtime in a worker of its own while ONNX Runtime still ran the
//   generation on all the threads: they fought for the same cores (no gain on an M4).
// - On WebGPU in a worker of its own (branch experiment/webgpu-codec). On an M4, 5-6 ms a
//   frame and RTF 0.27 rather than 0.29; on an iPhone 13 Pro Max, 29-70 ms a frame (slower
//   than its CPU) and the page crashed after a few calls. It also needs ONNX Runtime's
//   WebGPU build (29 MB more WebAssembly).
// - int8 matrix products: the audio changes (28-31 dB SNR with int8 weights; ~22 dB with
//   7-bit inputs too). When this was tried they were no faster than fp32 either without
//   relaxed SIMD (i32x4.dot_i16x8_s is three instructions on ARM: 30 GMAC/s on an M4 both
//   ways); simd.ts's 'extmul' kernel has since doubled that, the audio would still change.
//   With relaxed SIMD the fp32 products fuse their multiply-adds (x1.7), which Safari on
//   iOS 26 does not have.

import type { CodecWeights, MossDecoder } from './moss';
import type { Int8Kernel } from './simd';
import { transferables } from './transfer';

/** The streaming decoder's state tensors (codec_browser_onnx_meta.json, streaming_decode). */
export interface CodecSpec {
  transformer_offsets: Array<{ input_name: string; output_name: string; shape: number[] }>;
  attention_caches: Array<{
    /** The transformer (decoder module) and layer the cache belongs to, and its window. */
    decoder_index: number;
    layer_index: number;
    context: number;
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
  /** Frees what it holds (its worker). */
  dispose(): void;
}

/** The codec in this worker. */
export class LocalCodec implements Codec {
  readonly parallel = false;
  private current = Number.NaN;

  constructor(private readonly decoder: MossDecoder) {}

  decode(stream: number, codes: Int32Array): Promise<Decoded> {
    try {
      if (stream !== this.current) {
        this.current = stream;
        this.decoder.reset();
      }
      const t = performance.now();
      const audio = this.decoder.decode(codes);
      return Promise.resolve({ audio, ms: performance.now() - t });
    } catch (err) {
      return Promise.reject(err instanceof Error ? err : new Error(String(err)));
    }
  }

  dispose(): void {}
}

// ── In a worker of its own ────────────────────────────────────────────────────────────

/** Model worker → codec worker. */
export type CodecRequest =
  | {
      type: 'init';
      weights: CodecWeights;
      /** Most frames a call decodes. */
      maxFrames: number;
      /** The model worker's int8 kernel (simd.ts useInt8Kernel): with a relaxed one, sgemm fuses its multiply-adds. */
      kernel?: Int8Kernel;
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
   * Starts `worker` (codec-worker.ts) with the codec's weights (handed over, not copied).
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
      worker.postMessage(msg, transferables(init.weights));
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

  dispose(): void {
    this.worker.terminate();
  }
}
