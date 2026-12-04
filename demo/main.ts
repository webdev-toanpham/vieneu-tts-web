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
if (issue) status.textContent = `Trình duyệt này có thể chạy chậm hoặc thiếu bộ nhớ (${issue}); vẫn thử được.`;

for (const v of await listVoices()) voice.add(new Option(`${v.name} — ${v.description}`, v.name, false, v.name === DEFAULT_VOICE));

// ?threads=2: fewer threads can be faster on phones with a few fast cores.
const threads = Number(new URLSearchParams(location.search).get('threads')) || undefined;

const tts = new VieneuTTS({
  ortWasmPaths: { mjs: ortMjs, wasm: ortWasm },
  threads,
  onProgress: ({ loaded, total }) => {
    progress.hidden = loaded >= total;
    progress.max = total;
    progress.value = loaded;
    status.textContent = `Đang tải model… ${Math.floor((loaded / total) * 100)}% (${(loaded / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB)`;
  },
});

/**
 * Plays pieces of audio one after the other as they come. When a piece comes late (the
 * device generates slower than it plays), it keeps a bigger lead from then on, so the
 * reading stops once rather than at every piece.
 */
class StreamPlayer {
  private ctx: AudioContext | null = null;
  private next = 0;
  private lead = 0.1;
  private sources: AudioBufferSourceNode[] = [];

  /** Call from a click: browsers (iOS Safari especially) only start audio on a user gesture. */
  unlock(): void {
    this.ctx ??= new AudioContext();
    void this.ctx.resume();
  }

  push(samples: Float32Array, sampleRate: number): void {
    const ctx = this.ctx!;
    const buffer = ctx.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples as Float32Array<ArrayBuffer>, 0);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    if (this.next && this.next < ctx.currentTime) this.lead = Math.min(3, this.lead + 0.5); // ran dry
    const at = Math.max(this.next, ctx.currentTime + this.lead);
    source.start(at);
    source.onended = () => (this.sources = this.sources.filter((s) => s !== source));
    this.sources.push(source);
    this.next = at + buffer.duration;
  }

  stop(): void {
    for (const s of this.sources) s.stop();
    this.sources = [];
    this.next = 0;
    this.lead = 0.1;
  }
}

const player = new StreamPlayer();
let controller: AbortController | null = null;

speak.onclick = async () => {
  player.unlock();
  player.stop();
  controller?.abort();
  controller = new AbortController();
  speak.disabled = true;
  stop.disabled = false;
  status.textContent = 'Đang tạo giọng…';
  const started = performance.now();
  let firstAt = 0;
  try {
    const { audio: samples, sampleRate } = await tts.synthesize(text.value, {
      voice: voice.value,
      signal: controller.signal,
      onAudio: (piece) => {
        firstAt ||= performance.now();
        player.push(piece, 48000);
        status.textContent = `Đang đọc (bắt đầu sau ${((firstAt - started) / 1000).toFixed(1)} s)…`;
      },
    });
    const seconds = samples.length / sampleRate;
    const took = (performance.now() - started) / 1000;
    status.textContent =
      `${seconds.toFixed(1)} s âm thanh, tạo trong ${took.toFixed(1)} s (×${(seconds / took).toFixed(1)} thời gian thực); ` +
      `bắt đầu đọc sau ${((firstAt - started) / 1000).toFixed(1)} s.`;
    URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(toWav(samples, sampleRate)); // to play again or download
  } catch (err) {
    status.textContent = err instanceof DOMException && err.name === 'AbortError' ? 'Đã dừng.' : `Lỗi: ${String(err)}`;
  } finally {
    progress.hidden = true;
    speak.disabled = false;
    stop.disabled = true;
  }
};

stop.onclick = () => {
  controller?.abort();
  player.stop();
};
