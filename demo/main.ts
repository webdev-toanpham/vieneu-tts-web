// Vite's dev server pre-bundles onnxruntime-web away from its .wasm files, so the demo
// passes their URLs (see "Bundlers" in the README).
import ortMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { DEFAULT_VOICE, VieneuTTS, listVoices, supportIssue, toWav } from '../src/index';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const text = $<HTMLTextAreaElement>('text');
const voice = $<HTMLSelectElement>('voice');
const speak = $<HTMLButtonElement>('speak');
const stop = $<HTMLButtonElement>('stop');
const progress = $<HTMLProgressElement>('progress');
const status = $<HTMLParagraphElement>('status');
const audio = $<HTMLAudioElement>('audio');

const issue = supportIssue();
if (issue) status.textContent = `Trình duyệt này không chạy được tốt (${issue}); vẫn thử được nhưng có thể rất chậm.`;

for (const v of await listVoices()) voice.add(new Option(`${v.name} — ${v.description}`, v.name, false, v.name === DEFAULT_VOICE));

const tts = new VieneuTTS({
  ortWasmPaths: { mjs: ortMjs, wasm: ortWasm },
  onProgress: ({ loaded, total }) => {
    progress.hidden = loaded >= total;
    progress.max = total;
    progress.value = loaded;
    status.textContent = `Đang tải model… ${Math.floor((loaded / total) * 100)}% (${(loaded / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB)`;
  },
});

let controller: AbortController | null = null;

speak.onclick = async () => {
  controller?.abort();
  controller = new AbortController();
  speak.disabled = true;
  stop.disabled = false;
  status.textContent = 'Đang tạo giọng…';
  const started = performance.now();
  try {
    const { audio: samples, sampleRate } = await tts.synthesize(text.value, { voice: voice.value, signal: controller.signal });
    const seconds = samples.length / sampleRate;
    const took = (performance.now() - started) / 1000;
    status.textContent = `${seconds.toFixed(1)} s âm thanh, tạo trong ${took.toFixed(1)} s.`;
    URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(toWav(samples, sampleRate));
    void audio.play();
  } catch (err) {
    status.textContent = err instanceof DOMException && err.name === 'AbortError' ? 'Đã dừng.' : `Lỗi: ${String(err)}`;
  } finally {
    progress.hidden = true;
    speak.disabled = false;
    stop.disabled = true;
  }
};

stop.onclick = () => controller?.abort();
