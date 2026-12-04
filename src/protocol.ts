// Messages between VieneuTTS (the page) and the worker running the model.

import type { ModelFileName } from './files';

/** Where ONNX Runtime finds its WebAssembly files: a URL prefix, or each file's URL. */
export type OrtWasmPaths = string | { mjs?: string; wasm?: string };

export interface WorkerConfig {
  ortWasmPaths?: OrtWasmPaths;
  threads?: number;
  files?: Partial<Record<ModelFileName, string>>;
  /** null: no caching. */
  cacheName: string | null;
}

/** Page → worker. `init` comes first, once. */
export type Request =
  | { type: 'init'; config: WorkerConfig }
  | { type: 'load' }
  | { type: 'synth'; id: number; text: string; voice: string }
  | { type: 'cancel'; id: number };

/** Worker → page. */
export type Response =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready' }
  | { type: 'load-error'; message: string }
  | { type: 'done'; id: number; audio: Float32Array; sampleRate: number }
  | { type: 'error'; id: number; message: string };
