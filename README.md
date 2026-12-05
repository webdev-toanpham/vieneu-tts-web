# vieneu-tts-web

[VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo — Vietnamese text-to-speech — running entirely in the browser: no server, no Python. The model runs in Web Workers, on WebAssembly SIMD kernels of its own (no ONNX Runtime): its int8 layers read each prompt at once, then generate frame by frame, with the audio codec beside them; the text side of VieNeu (normalization of numbers, dates, money, units, URLs…, phonemization, chunking, pauses) is ported to TypeScript, with [sea-g2p](https://github.com/pnnbao97/sea-g2p) compiled to WebAssembly.

> **Tiếng Việt:** Chạy giọng đọc VieNeu-TTS v3 Turbo ngay trong trình duyệt, không cần máy chủ, trên máy tính lẫn điện thoại: chỉ cần trình duyệt có WebAssembly SIMD (Chrome/Edge 91+, Firefox 114+, Safari 16.4+), không bắt buộc cross-origin isolation, ~350–500 MB bộ nhớ. Lần đầu tải ~272 MB model (giữ lại trong bộ nhớ đệm của trình duyệt). Trên Chrome máy Mac M4: tạo giọng nhanh gấp ~8 lần thời gian nói, phát sau ~0.3 s. Máy chậm hơn tốc độ đọc thì `StreamPlayer` đệm vừa đủ một lần rồi phát liền mạch. Trang `demo/bench.html` đo tốc độ trên máy.

**Status: experimental.** Measured in Chrome on an Apple M4 Mac mini, long text (~19 s of speech), model loaded from the cache:

| Page | Kernels | Prompts read | RTF | First audio |
| --- | --- | --- | --- | --- |
| cross-origin isolated | relaxed SIMD | own worker, 4 threads | 0.12 | 0.30 s |
| cross-origin isolated | plain SIMD (as Safari) | own worker, 4 threads | 0.18 | 0.53 s |
| not isolated | relaxed SIMD | own worker, 1 thread | 0.13 | 0.60 s |
| not isolated | plain SIMD | model's worker, 1 thread | 0.29 | 1.33 s |

RTF is generation time over speech time (under 1: faster than speech plays). The first load downloads ~272 MB; later loads take under a second from the cache. On the same machine slowed to a quarter of its speed (every thread of the browser's renderer stopped 3/4 of the time), as a stand-in for a low-end Android phone (relaxed SIMD, prompts read in the model's worker, not isolated): RTF 0.61, first audio 2.6 s. Slowed to a twelfth, speech came at 0.7× real time; `StreamPlayer` held back 1.5 s once, then played all 18 s without a gap. Phones: an iPhone 13 Pro Max ran 0.3.0 at RTF ~0.4 (2 threads); 0.4.0 is yet to be measured there.

## Requirements

- **A browser with WebAssembly SIMD and module workers**: Chrome or Edge 91+, Firefox 114+, Safari 16.4+, on a computer or a phone. `supportIssue()` tells whether this one can run the model.
- **Memory**: the model takes ~350 MB once loaded with `prefillWorker: false` (its WebAssembly memories: backbone 150 MB, sea-g2p 65, codec 80, tables and acoustic decoder 22), ~500 MB with the prompts read in a worker of their own (the default, except where the browser says the device has under 4 GB: a second copy of the backbone). Devices that report under 2 GB are turned away (`'too-small'`).

What makes it faster, where available:

- **A cross-origin-isolated page**: the prompts are read on several threads (each chunk's first audio sooner). Without it everything works, on one thread per worker. To isolate the page, your server sends, for every file of the app:

  ```
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  ```

  With `require-corp`, every cross-origin resource the page loads must allow it (CORS or `Cross-Origin-Resource-Policy`). The model's own downloads (Hugging Face, GitHub) do.
- **Relaxed SIMD** (Chrome 114+, desktop and Android): the int8 products run ~3× faster and the codec's ~1.5×; the browser is detected, nothing to set.

## Install

Not on npm yet: install it from GitHub, at a release tag. npm builds `dist/` while installing.

```bash
npm install github:webdev-toanpham/vieneu-tts-web#v0.4.0
```

## Usage

```ts
import { VieneuTTS, isSupported, listVoices, toWav } from 'vieneu-tts-web';

if (isSupported()) {
  const tts = new VieneuTTS({
    onProgress: ({ loaded, total }) => console.log(`downloading ${Math.round((loaded / total) * 100)}%`),
  });

  const { audio, sampleRate } = await tts.synthesize('Xin chào! Hôm nay là ngày 12/03/2025.', { voice: 'Mai Anh' });
  new Audio(URL.createObjectURL(toWav(audio, sampleRate))).play();
}
```

Create one `VieneuTTS` and keep it: each instance holds its own copy of the model. Sentences are generated one at a time, in the order asked.

To start playing before the sentence is complete, play it piece by piece with `StreamPlayer`. Where the device generates slower than speech plays, it holds back just enough first (measured as the pieces come, against the sentence's estimated length) to play the rest without gaps:

```ts
import { StreamPlayer } from 'vieneu-tts-web';

const player = new StreamPlayer({ onBuffering: (b) => (status.textContent = b ? 'buffering…' : '') });

button.onclick = async () => {
  player.unlock(); // on a user gesture: browsers start audio only then
  player.start(); // a new sentence: whatever was playing stops
  await tts.synthesize(text, {
    onEstimate: (e) => player.expect(e),
    onAudio: (piece) => player.push(piece),
  });
  player.end(); // play what is held back
};
```

Or take the pieces with `onAudio` and play them your own way.

## API

### `new VieneuTTS(options?)`

| Option | |
| --- | --- |
| `onProgress({ loaded, total })` | Download progress in bytes, while the model loads for the first time. |
| `threads` | Threads reading the prompts (their int8 matrix products). The frames are generated on one thread and the audio decoded on another (the codec's worker) either way. Default: up to 4 on a computer, 2 on a phone or tablet (an iPhone 13 Pro Max has two fast cores); always 1 when the page is not cross-origin isolated. |
| `prefillWorker` | Read each chunk's prompt in a worker of its own, while the chunk before is generated (`true`), or in the model's worker between chunks (`false`: ~150 MB less memory, a little slower). Default: `true`, unless the browser says the device has under 4 GB of memory. |
| `relaxedSimd` | `false` runs the plain SIMD kernels even where the browser has relaxed SIMD (as browsers without it do), to compare. Default: `true`. |
| `ortWasmPaths` | Deprecated, ignored: ONNX Runtime is no longer used (since 0.4.0). |
| `files` | Other URLs for some model files (copies of the same files, e.g. on your own server), by name: see `MODEL_FILES`. |
| `cacheName` | Cache API bucket for the downloads (default `CACHE_NAME`); `null` downloads every time. |

- **`synthesize(text, { voice?, signal?, onAudio?, onEstimate? }): Promise<{ audio, sampleRate, stats }>`** — speech for `text`, read the way VieNeu-TTS's server reads it: split into chunks of up to 256 characters at sentence (then clause) boundaries, normalized, phonemized, and joined with VieNeu's pauses. `audio` is a mono `Float32Array` at 48 kHz. `onAudio(piece)` gets it piece by piece (~0.8 s each, in order) as it is generated; the pieces joined are `audio`. `onEstimate({ seconds, maxSeconds })` comes first: the speech's likely length (by its syllables; voices take 0.85–1.35× of it) and its longest (the chunks' frame caps). Aborting `signal` rejects with an `AbortError` and stops the model at the next frame (every 80 ms of audio). `stats` says where the time went (`SpeechStats`: total, first audio, frames, and each stage), to compare devices or tune `threads`. Loads the model first if needed.
- **`load(): Promise<void>`** — download (the first time) and start the model ahead of the first sentence. Rejects if a download fails; calling again retries.
- **`dispose()`** — stop the worker and free its memory; pending sentences reject.

### Other exports

- **`listVoices(): Promise<VoiceInfo[]>`** — the 25 preset voices (`{ name, description, gender, region }`), featured ones first. `DEFAULT_VOICE` is `'Hải Đăng'`, VieNeu's default.
- **`isSupported()`**, **`supportIssue()`** — whether this browser can run the model; the reason if not: `'missing-api'` (no Web Workers or WebAssembly SIMD) or `'too-small'` (the browser reports under 2 GB of memory). Since 0.4.0, pages that are not cross-origin isolated are no longer turned away (`'not-isolated'` is not returned any more), nor devices with few cores. **`hasWasmSimd()`** — the SIMD check alone.
- **`MODEL_FILES`**, **`DOWNLOAD_SIZE`**, **`CACHE_NAME`**, **`clearCache()`** — the files downloaded (pinned revisions), their total size, and where they are kept.
- **`StreamPlayer`** — plays a sentence while it is generated (see [Usage](#usage)): `unlock()` (on a user gesture), `start(estimate?)`, `expect(estimate)`, `push(piece)`, `end()`, `stop()`. Options: `context` (an `AudioContext` of yours), `minLead` (seconds held at least, 0.15), `onBuffering(holding)`.
- **`toWav(audio, sampleRate): Blob`**, **`toInt16(audio)`** — helpers to play or store the audio.

## Bundlers

The library is plain ES modules: `index.js` starts `worker.js` with `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`, which loads `sea_g2p_bg.wasm` next to itself and starts `prefill-worker.js`, `codec-worker.js` and (cross-origin isolated) `helper.js` the same way. No dependencies. Bundlers that understand `new URL(…, import.meta.url)` should pick everything up; so far it has been used with Vite.

**Vite:** build workers as ES modules (and send the isolation headers, for threads):

```ts
// vite.config.ts
export default defineConfig({
  worker: { format: 'es' },
  server: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
  preview: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
});
```

**nginx:**

```nginx
add_header Cross-Origin-Opener-Policy "same-origin" always;
add_header Cross-Origin-Embedder-Policy "require-corp" always;
```

## How it works

For each request, what VieNeu-TTS's server does, in the worker:

1. **Text** (`src/text.ts`): split into sentences and chunks of ≤ 256 normalized characters, classify the pause after each (paragraph 0.7 s, sentence 0.5 s, clause 0.3 s); merge chunks that are too short.
2. **Phonemes**: sea-g2p (Rust → WebAssembly, `src/g2p/`) normalizes and phonemizes; emotion cues (`[cười]`, `<|emotion_N|>`) become their tokens.
3. **Tokens** (`src/tokenizer.ts`): the model's byte-level BPE tokenizer.
4. **Prompt** (`src/model.ts`): style token, phoneme tokens, then the voice's reference audio codes, embedded with the model's tied tables plus the voice's speaker anchor.
5. **Model** (int8): the 12-layer backbone reads the prompt at once (`src/backbone.ts` prefill: an int8 kernel taking 4 rows at a time, on helper threads when the page is cross-origin isolated, `src/pool.ts`; in a worker of its own, `src/prefill.ts`, it reads the next chunk's prompt while this chunk is generated), then for each frame (12.5 per second) the acoustic decoder picks 16 codes — temperature 0.8, top-k 25, top-p 0.95, repetition penalty 1.2 over the last 64 frames — and the backbone steps once, until it predicts the end of speech or reaches the frame cap for the chunk's length. The backbone, the acoustic decoder (16 runs a frame) and the codec run without ONNX Runtime (`src/backbone.ts`, `src/acoustic.ts`, `src/moss.ts`): the same computation as VieNeu's ONNX graphs, with their weights (read from the graphs, `src/onnx.ts`), their dynamic int8 quantization and an int8 WebAssembly SIMD kernel (`src/simd.ts`, ~3× ONNX Runtime Web's per thread), on one thread, the key/value cache kept in place. The codes are scored against the tied embedding tables with WebAssembly SIMD too.
6. **Audio**: the MOSS codec's streaming decoder turns groups of 10 frames into 48 kHz audio (the same audio as groups of 25, with less memory) in a worker of its own while the next frames are generated (`src/codec.ts`), sent on as soon as it is decoded; chunks are joined with their pauses, minus the silence already at their edges. It runs without ONNX Runtime too (`src/moss.ts`: four transformers at 50–400 Hz over windowed caches; fp32 matrix products, softmax and GELU in WebAssembly SIMD): about as fast in its products, but it attends only to the cache positions that hold something and copies no state in and out.

Steps 1–4 are checked against VieNeu-TTS's own Python on the same inputs (`test/`): identical chunks, pauses, phonemes, frame caps and token ids, and the same prompt embeddings to 4 decimals. The model's parts are checked against VieNeu's ONNX graphs on ONNX Runtime (a test dependency only): the acoustic decoder to 3e-6, the backbone's steps to 1e-7 until a value quantizes one step apart (then ~1e-3), the codec's audio to 116 dB SNR. The prefill matches the prefill graph to float rounding through its first layers; further on, one value quantizing a step apart grows through the layers, as much as ONNX Runtime's own output moves when its input changes by one part in a million. Sampling is random, as in VieNeu, so two runs of the same text differ slightly.

Not ported: the server's audio watermark, and its retry when a chunk "babbles" past its expected length (VieNeu's own streaming path does not have that either).

The files, downloaded the first time and kept in the Cache API (all pinned, ~272 MB):

| | Size | From |
| --- | --- | --- |
| Backbone weights and prefill graph | 105 MB | `pnnbao-ump/VieNeu-TTS-v3-Turbo` (onnx_int8) |
| Embedding tables and speaker projection (`vieneu_v3_heads.npz`) | 52 MB | same |
| Acoustic decoder | 7 MB | same |
| sea-g2p dictionary | 63 MB | `pnnbao97/sea-g2p` v0.9.1 |
| Audio codec (streaming decoder) | 45 MB | `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX` |

## Development

```bash
npm install
npm test               # unit tests; the comparisons with VieNeu need the data below
npm run test-data      # downloads the dictionary, heads and backbone (223 MB) into .test-data/
npm run demo           # demo page at http://localhost:5173, benchmark at /bench.html
npm run build          # dist/
```

- `scripts/sea-g2p-wasm/` — rebuilds `src/g2p/` from sea-g2p's sources (Rust, wasm-pack).
- `scripts/make-fixtures.py`, `scripts/make-model-fixtures.py` — regenerate `test/fixtures/` from a VieNeu-TTS checkout.

## License

Apache-2.0. Ports VieNeu-TTS and includes sea-g2p (both Apache-2.0); the model and codec it downloads are Apache-2.0 too. See [NOTICE](NOTICE).
