// Messages between VieneuTTS (the page) and the worker running the model.

import type { ModelFileName } from './files';
import type { Int8Kernel } from './simd';

/** Seconds of speech kept ahead of its playback when a sentence is generated in step with it (`realtime: true`). */
export const REALTIME_LEAD = 2;

/** Formerly where ONNX Runtime found its WebAssembly files; ONNX Runtime is no longer used. */
export type OrtWasmPaths = string | { mjs?: string; wasm?: string };

export interface WorkerConfig {
  threads?: number;
  /** The prefill in a worker of its own (true) or the model's (false); default: by the device's memory. */
  prefillWorker?: boolean;
  /** false: the plain int8 kernels even where the browser has relaxed SIMD. */
  relaxedSimd?: boolean;
  /** This int8 kernel rather than the fastest (if it runs here), to compare speeds. */
  int8Kernel?: Int8Kernel;
  /** Where the model pack is; null: the models' own files only; absent: the default place. */
  modelBase?: string | null;
  files?: Partial<Record<ModelFileName, string>>;
  /** null: no caching. */
  cacheName: string | null;
}

/** Page → worker. `init` comes first, once. */
export type Request =
  | { type: 'init'; config: WorkerConfig }
  | { type: 'load' }
  /**
   * `lead`: generate in step with playback, at most this many seconds of speech ahead of it
   * (absent: as fast as the device can).
   */
  | { type: 'synth'; id: number; text: string; voice: string; lead?: number }
  | { type: 'cancel'; id: number };

/** Worker → page. */
export type Response =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready' }
  | { type: 'load-error'; message: string }
  /**
   * Before a sentence's audio, its length: likely (by its syllables) and at most (its chunks'
   * frame caps), pauses included, in seconds; and the lead it is generated with, if in step
   * with playback.
   */
  | { type: 'estimate'; id: number; seconds: number; maxSeconds: number; lead?: number }
  /** The next piece of a sentence's audio, in order (~0.8 s). */
  | { type: 'audio'; id: number; audio: Float32Array }
  /** The sentence is complete: its audio is the pieces sent before, joined. */
  | { type: 'done'; id: number; sampleRate: number; stats: SpeechStats }
  | { type: 'error'; id: number; message: string };

/** Where the time of one sentence went, in milliseconds: to compare devices, or tune `threads`. */
export interface SpeechStats {
  /** From the start of the sentence (model loaded, earlier sentences done) to its end. */
  ms: number;
  /**
   * Of `ms`, the time the generation waited for the playback (`realtime`): 0 if it ran as
   * fast as it could. The device's own speed is `ms - idleMs`.
   */
  idleMs: number;
  /** From the start to the first piece of audio. */
  firstAudioMs: number;
  /** Audio frames generated, 12.5 a second of speech. */
  frames: number;
  /** The chunks' frame caps, added up: what `frames` could have been at most. */
  maxFrames: number;
  /**
   * Preparing each chunk's prompt (text, phonemes) and waiting for the backbone's prefill to
   * read it. In its own worker it reads the next chunk's prompt during this chunk: only what
   * is left to wait for counts.
   */
  prefillMs: number;
  /** The prefill's own time reading the prompts, wherever it ran (on `threads` threads). */
  prefillWorkMs: number;
  /** The acoustic decoder, 16 runs a frame. */
  acousticMs: number;
  /** Scoring and sampling the codes (SIMD matvec against the embedding tables). */
  logitsMs: number;
  /** The backbone's step, once a frame. */
  backboneMs: number;
  /** The codec turning frames into audio (in a worker of its own: at the same time as the rest). */
  codecMs: number;
}
