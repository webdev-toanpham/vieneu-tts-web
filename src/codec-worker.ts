/// <reference lib="webworker" />
// The audio codec in a worker of its own (see codec.ts), started by the model's worker:
// frames in, 48 kHz audio out, in the order asked. No ONNX Runtime here: moss.ts.

import { LocalCodec, type CodecRequest, type CodecResponse } from './codec';
import { MossDecoder } from './moss';
import { useRelaxedSimd } from './simd';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: CodecResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

let codec: LocalCodec | null = null;

self.onmessage = (e: MessageEvent<CodecRequest>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    useRelaxedSimd(msg.relaxed !== false);
    try {
      codec = new LocalCodec(MossDecoder.load(new Uint8Array(msg.model), new Uint8Array(msg.data), msg.spec, msg.maxFrames));
      post({ type: 'ready' });
    } catch (err) {
      post({ type: 'init-error', message: message(err) });
    }
    return;
  }
  const { id, stream, codes } = msg;
  if (!codec) return post({ type: 'error', id, message: 'codec: not started' });
  codec.decode(stream, codes).then(
    ({ audio, ms }) => post({ type: 'audio', id, audio, ms }, [audio.buffer]),
    (err: unknown) => post({ type: 'error', id, message: message(err) }),
  );
};
