/// <reference lib="webworker" />
// The audio codec in a worker of its own (see codec.ts), started by the model's worker:
// frames in, 48 kHz audio out, in the order asked.

import * as ort from 'onnxruntime-web/wasm';
import { LocalCodec, type CodecRequest, type CodecResponse } from './codec';
import { capSharedMemory } from './wasm-memory';

declare const self: DedicatedWorkerGlobalScope;

// Its own ONNX Runtime memory: the codec needs ~200 MB of it (iOS, see wasm-memory.ts).
capSharedMemory(8192); // 512 MB

const post = (msg: CodecResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

let codec: Promise<LocalCodec> | null = null;

self.onmessage = (e: MessageEvent<CodecRequest>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    if (msg.ortWasmPaths) ort.env.wasm.wasmPaths = msg.ortWasmPaths as typeof ort.env.wasm.wasmPaths;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, msg.threads) : 1;
    codec = ort.InferenceSession.create(new Uint8Array(msg.model), {
      executionProviders: ['wasm'],
      enableCpuMemArena: false,
      enableMemPattern: false,
      extra: { session: { disable_prepacking: '1' } },
      externalData: [{ path: msg.dataPath, data: new Uint8Array(msg.data) }],
    }).then((session) => new LocalCodec(ort, session, msg.spec));
    codec.then(
      () => post({ type: 'ready' }),
      (err: unknown) => post({ type: 'init-error', message: message(err) }),
    );
    return;
  }
  const { id, stream, codes } = msg;
  if (!codec) return post({ type: 'error', id, message: 'codec: not started' });
  codec
    .then((c) => c.decode(stream, codes))
    .then(
      ({ audio, ms }) => post({ type: 'audio', id, audio, ms }, [audio.buffer]),
      (err: unknown) => post({ type: 'error', id, message: message(err) }),
    );
};
