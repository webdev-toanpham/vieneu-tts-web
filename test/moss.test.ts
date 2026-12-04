import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web/wasm';
import voices from '../src/assets/voices.json';
import type { CodecSpec } from '../src/codec';
import { MossDecoder } from '../src/moss';
import { fs, testData } from './data';

// The codec (45 MB, not in the repo): `npm run test-data`, or VIENEU_CODEC, VIENEU_CODEC_DATA, VIENEU_CODEC_META.
const modelPath = testData('VIENEU_CODEC', 'moss_audio_tokenizer_decode_step.onnx');
const dataPath = testData('VIENEU_CODEC_DATA', 'moss_audio_tokenizer_decode_shared.data');
const metaPath = testData('VIENEU_CODEC_META', 'codec_browser_onnx_meta.json');

/** The codec's graph on ONNX Runtime, its state carried from call to call (what the library ran before moss.ts). */
class CodecStream {
  private state: Record<string, ort.Tensor> = {};

  constructor(
    private readonly session: ort.InferenceSession,
    private readonly spec: CodecSpec,
  ) {
    const size = (dims: number[]) => dims.reduce((a, b) => a * b, 1);
    const i32 = (data: Int32Array, dims: number[]) => new ort.Tensor('int32', data, dims);
    for (const o of spec.transformer_offsets) this.state[o.input_name] = i32(new Int32Array(size(o.shape)), o.shape);
    for (const a of spec.attention_caches) {
      this.state[a.offset_input_name] = i32(new Int32Array(size(a.offset_shape)), a.offset_shape);
      this.state[a.cached_keys_input_name] = new ort.Tensor('float32', new Float32Array(size(a.cache_shape)), a.cache_shape);
      this.state[a.cached_values_input_name] = new ort.Tensor('float32', new Float32Array(size(a.cache_shape)), a.cache_shape);
      this.state[a.cached_positions_input_name] = i32(new Int32Array(size(a.positions_shape)).fill(-1), a.positions_shape);
    }
  }

  async decode(codes: Int32Array): Promise<Float32Array> {
    const K = codes.length / 16;
    const out = await this.session.run({
      audio_codes: new ort.Tensor('int32', codes, [1, K, 16]),
      audio_code_lengths: new ort.Tensor('int32', Int32Array.from([K]), [1]),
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
    return Float32Array.from({ length: Number(out.audio_lengths.data[0]) }, (_, i) => (audio[i] + audio[M + i]) / 2);
  }
}

describe.skipIf(!modelPath || !dataPath || !metaPath)('MossDecoder, against ONNX Runtime', () => {
  if (!modelPath || !dataPath || !metaPath) return;

  it('decodes real codes as the graph does, group after group', async () => {
    const model = new Uint8Array(fs.readFileSync(modelPath));
    const data = new Uint8Array(fs.readFileSync(dataPath));
    const spec = (JSON.parse(new TextDecoder().decode(fs.readFileSync(metaPath))) as { streaming_decode: CodecSpec }).streaming_decode;
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(model, {
      executionProviders: ['wasm'],
      externalData: [{ path: 'moss_audio_tokenizer_decode_shared.data', data }],
    });
    const decoder = MossDecoder.load(model, data, spec, 10);
    const presets = voices.presets as Record<string, { codes: number[][] }>;
    let orTime = 0;
    let ownTime = 0;
    for (const name of ['Mai Anh', 'Thiền Tâm Đức']) {
      const codes = presets[name].codes;
      const stream = new CodecStream(session, spec);
      decoder.reset();
      let signal = 0;
      let noise = 0;
      let worst = 0;
      for (let at = 0; at < codes.length; at += 10) {
        const group = Int32Array.from(codes.slice(at, at + 10).flat());
        let t = performance.now();
        const ref = await stream.decode(group.slice());
        orTime += performance.now() - t;
        t = performance.now();
        const got = decoder.decode(group);
        ownTime += performance.now() - t;
        expect(got.length).toBe(ref.length);
        ref.forEach((r, i) => {
          signal += r * r;
          noise += (r - got[i]) ** 2;
          worst = Math.max(worst, Math.abs(r - got[i]));
        });
      }
      const snr = 10 * Math.log10(signal / noise);
      console.log(`${name}: ${codes.length} frames, SNR vs ORT ${snr.toFixed(1)} dB, max |diff| ${worst.toExponential(1)}`);
      expect(snr).toBeGreaterThan(80);
    }
    console.log(`time: ORT ${orTime.toFixed(0)} ms, own ${ownTime.toFixed(0)} ms (1 thread each)`);
  }, 300_000);
});
