// The MOSS audio codec, which turns frames of codes into 48 kHz audio.
//
// Tried and dropped:
// - On the CPU in a worker of its own, beside the generation. ONNX Runtime already spreads
//   each step over its threads; with one thread of its own the codec was ~3× slower and as
//   slow as the generation, and a fifth busy thread slowed the generation down (no gain on
//   an M4, ~30 MB more memory).
// - On WebGPU in a worker of its own (branch experiment/webgpu-codec). On an M4, 5-6 ms a
//   frame and RTF 0.27 rather than 0.29; on an iPhone 13 Pro Max, 29-70 ms a frame (slower
//   than its CPU) and the page crashed after a few calls. It also needs ONNX Runtime's
//   WebGPU build (29 MB more WebAssembly).

import type * as Ort from 'onnxruntime-web/wasm';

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
