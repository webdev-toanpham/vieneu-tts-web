import { DEFAULT_VOICE, StreamPlayer, VieneuTTS, listVoices, supportIssue, toWav } from '../src/index';
import { isolate } from './isolate';

await isolate();

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const text = $<HTMLTextAreaElement>('text');
const voice = $<HTMLSelectElement>('voice');
const speak = $<HTMLButtonElement>('speak');
const stop = $<HTMLButtonElement>('stop');
const progress = $<HTMLProgressElement>('progress');
const status = $<HTMLParagraphElement>('status');
const audio = $<HTMLAudioElement>('audio');

const issue = supportIssue();
if (issue === 'missing-api') status.textContent = 'Trình duyệt này thiếu Web Worker hoặc WebAssembly SIMD: không chạy được model.';
else if (issue === 'too-small') status.textContent = 'Máy báo dưới 2 GB bộ nhớ: có thể không đủ để chạy model; vẫn thử được.';

for (const v of await listVoices()) voice.add(new Option(`${v.name} — ${v.description}`, v.name, false, v.name === DEFAULT_VOICE));

// ?threads=2: fewer threads can be faster on phones with a few fast cores.
const threads = Number(new URLSearchParams(location.search).get('threads')) || undefined;

const tts = new VieneuTTS({
  threads,
  // The model pack next to the page (vite.config.js); the models' own files if it is not there.
  modelBase: './model/',
  onProgress: ({ loaded, total }) => {
    progress.hidden = loaded >= total;
    progress.max = total;
    progress.value = loaded;
    status.textContent = `Đang tải model… ${Math.floor((loaded / total) * 100)}% (${(loaded / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB)`;
  },
});

// Plays the speech as it comes; on a device slower than speech, it holds back enough first.
let reading = '';
const player = new StreamPlayer({ onBuffering: (b) => (status.textContent = b ? 'Đang đệm (máy tạo giọng chậm hơn tốc độ đọc)…' : reading) });
let controller: AbortController | null = null;

speak.onclick = async () => {
  player.unlock();
  player.start();
  controller?.abort();
  controller = new AbortController();
  speak.disabled = true;
  stop.disabled = false;
  status.textContent = 'Đang tạo giọng…';
  const started = performance.now();
  let firstAt = 0;
  try {
    const { audio: samples, sampleRate, stats } = await tts.synthesize(text.value, {
      voice: voice.value,
      signal: controller.signal,
      // Played as it is generated: no faster than it plays, which spares the battery.
      realtime: true,
      onEstimate: (e) => player.expect(e),
      onAudio: (piece) => {
        if (!firstAt) {
          firstAt = performance.now();
          status.textContent = reading = `Đang đọc (âm thanh đầu sau ${((firstAt - started) / 1000).toFixed(1)} s)…`;
        }
        player.push(piece, 48000);
      },
    });
    player.end();
    const seconds = samples.length / sampleRate;
    // The device's own time: without the waits for the playback.
    const took = (stats.ms - stats.idleMs) / 1000;
    status.textContent =
      `${seconds.toFixed(1)} s âm thanh, máy tạo mất ${took.toFixed(1)} s (×${(seconds / took).toFixed(1)} thời gian thực)` +
      (stats.idleMs > 500 ? `, nghỉ ${(stats.idleMs / 1000).toFixed(1)} s theo nhịp phát` : '') +
      `; bắt đầu đọc sau ${((firstAt - started) / 1000).toFixed(1)} s.`;
    URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(toWav(samples, sampleRate)); // to play again or download
  } catch (err) {
    player.end(); // nothing more is coming: what there is plays out, then the audio output rests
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
