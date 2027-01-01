# vieneu-tts-web

[VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo — Vietnamese text-to-speech — running entirely in the browser: no server, no Python. The model runs in Web Workers, on WebAssembly SIMD kernels of its own (no ONNX Runtime): its int8 layers read each prompt at once, then generate frame by frame, with the audio codec beside them; the text side of VieNeu (normalization of numbers, dates, money, units, URLs…, phonemization, chunking, pauses) is ported to TypeScript, with [sea-g2p](https://github.com/pnnbao97/sea-g2p) compiled to WebAssembly.

> **Tiếng Việt:** Chạy giọng đọc VieNeu-TTS v3 Turbo ngay trong trình duyệt, không cần máy chủ, trên máy tính lẫn điện thoại: chỉ cần trình duyệt có WebAssembly SIMD (Chrome/Edge 91+, Firefox 114+, Safari 16.4+), không bắt buộc cross-origin isolation, ~350–500 MB bộ nhớ. Lần đầu tải ~135 MB model (gói đã nén lại còn một nửa so với 272 MB của các tệp gốc, âm thanh không đổi; giữ lại trong bộ nhớ đệm của trình duyệt). Trên Chrome máy Mac M4: tạo giọng nhanh gấp ~10 lần thời gian nói, phát sau ~0.2 s. Máy chậm hơn tốc độ đọc thì `StreamPlayer` đệm vừa đủ một lần rồi phát liền mạch. Để đỡ tốn pin trên điện thoại: phát bằng `StreamPlayer` và gọi `synthesize` với `realtime: true` (tạo giọng theo nhịp phát, xem [Battery](#battery)). Trang `demo/bench.html` đo tốc độ và có chế độ đo pin. Dùng thử ngay: [webdev-toanpham.github.io/vieneu-tts-web](https://webdev-toanpham.github.io/vieneu-tts-web/).

**Live demo: [webdev-toanpham.github.io/vieneu-tts-web](https://webdev-toanpham.github.io/vieneu-tts-web/)** (and its [benchmark](https://webdev-toanpham.github.io/vieneu-tts-web/bench.html), with a battery test). The first visit downloads the model, ~135 MB.

**Status: experimental.** Measured in Chrome on an Apple M4 Mac mini, long text (~19 s of speech), model loaded from the cache:

| Page | Kernels | Prompts read | RTF | First audio |
| --- | --- | --- | --- | --- |
| cross-origin isolated | relaxed SIMD | own worker, 4 threads | 0.10 | 0.22 s |
| cross-origin isolated | plain SIMD (as Safari) | own worker, 4 threads | 0.15 | 0.30 s |
| not isolated | relaxed SIMD | own worker, 1 thread | 0.11 | 0.35 s |
| not isolated | plain SIMD | model's worker, 1 thread | 0.17 | 0.61 s |

RTF is generation time over speech time (under 1: faster than speech plays). The first load downloads ~135 MB (the [model pack](#the-model-pack): half the models' own files); later loads take under a second from the cache. Safari 26 on the same machine (plain SIMD, the kernels an iPhone runs; isolated, 2 threads): RTF 0.17, first audio 0.51 s. With 0.4.0, on the same machine slowed to a quarter of its speed (every thread of the browser's renderer stopped 3/4 of the time), as a stand-in for a low-end Android phone (relaxed SIMD, prompts read in the model's worker, not isolated): RTF 0.61, first audio 2.6 s. Slowed to a twelfth, speech came at 0.7× real time; `StreamPlayer` held back 1.5 s once, then played all 18 s without a gap. On an iPhone (Safari 26.5, 2 threads; one run after the other, the phone warm): 0.4.0 at RTF 0.39 with its first audio after 1.33 s, 0.5.0 at RTF 0.31 and 0.86 s (the frames' thread 22.7 → 13.8 ms a frame, the codec 25 → 21.7: the codec's thread now sets the pace).

## Requirements

- **A browser with WebAssembly SIMD and module workers**: Chrome or Edge 91+, Firefox 114+, Safari 16.4+, on a computer or a phone. `supportIssue()` tells whether this one can run the model.
- **Memory**: the model takes ~350 MB once loaded with `prefillWorker: false` (its WebAssembly memories: backbone 150 MB, sea-g2p 65, codec 80, tables and acoustic decoder 22), ~500 MB with the prompts read in a worker of their own (the default, except where the browser says the device has under 4 GB: a second copy of the backbone). Devices that report under 2 GB are turned away (`'too-small'`).

What makes it faster, where available:

- **A cross-origin-isolated page**: the prompts are read on several threads (each chunk's first audio sooner). Without it everything works, on one thread per worker. To isolate the page, your server sends, for every file of the app:

  ```
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  ```

  With `require-corp`, every cross-origin resource the page loads must allow it (CORS or `Cross-Origin-Resource-Policy`). The model's downloads do (the pack on GitHub Pages; Hugging Face and GitHub for the models' own files).
- **Relaxed SIMD** (Chrome 114+, desktop and Android): the int8 products run 1.5–3× faster and the codec's ~1.5×; the browser is detected, nothing to set.
- **An ARM processor** (phones, Apple Silicon): the int8 products have kernels of their own there, with and without relaxed SIMD, that take fewer instructions for the same sums (without relaxed SIMD: 3× the general kernel's speed in Chrome, 1.8× in Safari). Detected too.

## Install

Not on npm yet: install it from GitHub, at a release tag. npm builds `dist/` while installing.

```bash
npm install github:webdev-toanpham/vieneu-tts-web#v0.6.0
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
    realtime: true, // no faster than it plays: see Battery
    onEstimate: (e) => player.expect(e),
    onAudio: (piece) => player.push(piece),
  });
  player.end(); // play what is held back
};
```

Or take the pieces with `onAudio` and play them your own way.

## Battery

On a phone, what uses the battery is the model's arithmetic, many times what playing the speech takes: on an iPhone, 0.4.0 took ~0.9 s of processor time for a second of speech (of each 80 ms frame: 21 ms to generate it, 23 for the codec, and as much again reading the prompts on two threads); 0.5.0 takes 0.64 s. What the library does about it, and what a page can do:

- **Less work for the same audio.** The int8 kernels are picked for the browser and the processor, and their weights laid out so that a step reads them front to back in one pass (104 MB of them at every frame, which was half the step's time); the attention, in the codec and in the prompts, is computed only against the positions that are not masked. All of it bit for bit the audio of before (`src/simd.ts`, `src/moss.ts`, `src/backbone.ts`). Processor time for a second of speech, 0.4.0 → 0.5.0, on an M4 (all threads, the prompts' counted as busy throughout): 0.30 → 0.22 s in Chrome with relaxed SIMD, 0.46 → 0.27 s with plain SIMD; in Safari, whose kernels an iPhone runs, 0.44 → 0.32 s (the frames' thread 12.4 → 7.0 ms a frame, the prompts 35% less); on an iPhone, ~0.9 → 0.64 s.
- **`realtime: true`** when the speech is played while it is generated: once the generation is 2 s of speech ahead of the playback it waits, a frame at a time, rather than run every core flat out to finish a sentence that takes ten times longer to play. Nothing is generated for nothing when the listener stops, the device stays cooler, and the same work can cost less energy (below). A device slower than speech never waits. Without it, a sentence is generated as fast as the device can: right for speech wanted whole (a file to save).
- **`StreamPlayer` lets the audio output rest**: a running `AudioContext` keeps the audio hardware and a real-time thread awake even in silence, so the player suspends its own context 2 s after the last audio (`suspendAfter`) and resumes it at the next piece; it asks for `latencyHint: 'playback'` (larger buffers, fewer wake-ups). If you play the pieces yourself, do the same.
- **A cancelled sentence stops at once**: at the next frame, and the prompt being read for its next chunk at the next layer. Abort the `signal` when the listener stops or leaves.
- Keep one `VieneuTTS` and let it idle: its workers use no processor time between sentences. `dispose()` frees its memory, not energy.

Measured with the processor's own energy counters (M4 Mac mini, Chrome, long text; CPU energy per second of speech, the idle machine's taken out):

| Kernels | 0.4.0 | 0.5.0 |
| --- | --- | --- |
| plain SIMD (as Safari, 2 threads) | 2.6 J | 1.7 J |
| relaxed SIMD (4 threads) | 1.5 J | 1.3 J |

With `realtime` the same sentences took between as much and 15% less from one run to the next, within what the measurement can tell on this machine (and nothing less when the same work came in bursts of seconds rather than frame by frame): how much it saves depends on how the device runs a core that works part of the time. On a phone, `demo/bench.html` has a battery test: so many minutes of speech, each sentence given the time it takes to play; run it with and without "Theo nhịp phát" and compare the battery before and after.

## API

### `new VieneuTTS(options?)`

| Option | |
| --- | --- |
| `onProgress({ loaded, total })` | Download progress in bytes, while the model loads for the first time. `total` is known from the start (`DOWNLOAD_SIZE`), and changes only if the pack has to be given up for the models' own files. |
| `threads` | Threads reading the prompts (their int8 matrix products). The frames are generated on one thread and the audio decoded on another (the codec's worker) either way. Default: up to 4 on a computer, 2 on a phone or tablet (an iPhone 13 Pro Max has two fast cores); always 1 when the page is not cross-origin isolated. |
| `prefillWorker` | Read each chunk's prompt in a worker of its own, while the chunk before is generated (`true`), or in the model's worker between chunks (`false`: ~150 MB less memory, a little slower). Default: `true`, unless the browser says the device has under 4 GB of memory. |
| `relaxedSimd` | `false` runs the plain SIMD kernels even where the browser has relaxed SIMD (as browsers without it do), to compare. Default: `true`. |
| `int8Kernel` | The int8 kernel to run rather than the fastest of this browser and processor, to compare speeds (ignored if it cannot run here): `'dot16'`, `'extmul'` or `'extmul2'` (plain SIMD: the general one, and ARM's two), `'rdot7'` or `'rdot8'` (relaxed SIMD: the general one, and ARM's). The audio is the same with all. |
| `ortWasmPaths` | Deprecated, ignored: ONNX Runtime is no longer used (since 0.4.0). |
| `modelBase` | Where the [model pack](#the-model-pack) is: the URL of a folder holding a copy of its parts, e.g. on your own server (relative URLs are taken from the page). Default: `MODEL_BASE`. `null`: no pack, the models' own files are downloaded (twice the size). |
| `files` | Other URLs for some of the models' own files (copies of the same files, e.g. on your own server), by name: see `MODEL_FILES`. They are what is downloaded where the pack cannot be had; and a file given a URL here is read from it rather than from the default pack (give `modelBase` too, for a pack of your own first). |
| `cacheName` | Cache API bucket for the downloads (default `CACHE_NAME`); `null` downloads every time. |

- **`synthesize(text, { voice?, signal?, onAudio?, onEstimate?, realtime? }): Promise<{ audio, sampleRate, stats }>`** — speech for `text`, read the way VieNeu-TTS's server reads it: split into chunks of up to 256 characters at sentence (then clause) boundaries, normalized, phonemized, and joined with VieNeu's pauses. `audio` is a mono `Float32Array` at 48 kHz. `onAudio(piece)` gets it piece by piece (~0.8 s each, in order) as it is generated; the pieces joined are `audio`. `onEstimate({ seconds, maxSeconds })` comes first: the speech's likely length (by its syllables; voices take 0.85–1.35× of it) and its longest (the chunks' frame caps). Aborting `signal` rejects with an `AbortError` and stops the model at the next frame (every 80 ms of audio). `realtime: true` (or a number of seconds, default 2) generates in step with the playback, never further ahead of it than that: see [Battery](#battery); the promise then resolves about when the speech would end playing, and the estimate carries the `lead`. `stats` says where the time went (`SpeechStats`: total, of which `idleMs` waiting for the playback, first audio, frames, and each stage), to compare devices or tune `threads`. Loads the model first if needed.
- **`load(): Promise<void>`** — download (the first time) and start the model ahead of the first sentence. Rejects if a download fails; calling again retries.
- **`dispose()`** — stop the worker and free its memory; pending sentences reject.

### Other exports

- **`listVoices(): Promise<VoiceInfo[]>`** — the 25 preset voices (`{ name, description, gender, region }`), featured ones first. `DEFAULT_VOICE` is `'Hải Đăng'`, VieNeu's default.
- **`isSupported()`**, **`supportIssue()`** — whether this browser can run the model; the reason if not: `'missing-api'` (no Web Workers or WebAssembly SIMD) or `'too-small'` (the browser reports under 2 GB of memory). Since 0.4.0, pages that are not cross-origin isolated are no longer turned away (`'not-isolated'` is not returned any more), nor devices with few cores. **`hasWasmSimd()`** — the SIMD check alone.
- **`MODEL_BASE`**, **`PACK_FILES`**, **`DOWNLOAD_SIZE`** — where the model pack is, its parts (`{ url, file, size, rawSize, group }` each) and their total size: the download. **`MODEL_FILES`** — the models' own files (pinned revisions), which the pack is made from and which are downloaded where it cannot be had. **`CACHE_NAME`**, **`clearCache()`** — where the downloads are kept.
- **`StreamPlayer`** — plays a sentence while it is generated (see [Usage](#usage)): `unlock()` (on a user gesture), `start(estimate?)`, `expect(estimate)`, `push(piece)`, `end()`, `stop()`. Options: `context` (an `AudioContext` of yours), `minLead` (seconds held at least, 0.15), `onBuffering(holding)`, `suspendAfter` (seconds of silence after which its context is suspended until the next piece: 2 for a context of its own, `false` for one of yours).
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
5. **Model** (int8): the 12-layer backbone reads the prompt at once (`src/backbone.ts` prefill: an int8 kernel taking 4 rows at a time, on helper threads when the page is cross-origin isolated, `src/pool.ts`; in a worker of its own, `src/prefill.ts`, it reads the next chunk's prompt while this chunk is generated), then for each frame (12.5 per second) the acoustic decoder picks 16 codes — temperature 0.8, top-k 25, top-p 0.95, repetition penalty 1.2 over the last 64 frames — and the backbone steps once, until it predicts the end of speech or reaches the frame cap for the chunk's length. The backbone, the acoustic decoder (16 runs a frame) and the codec run without ONNX Runtime (`src/backbone.ts`, `src/acoustic.ts`, `src/moss.ts`): the same computation as VieNeu's ONNX graphs, with their weights (read from the graphs, `src/onnx.ts`), their dynamic int8 quantization and int8 WebAssembly SIMD kernels (`src/simd.ts`: for x86 and for ARM, with relaxed SIMD and without, all giving the same sums; 3–10× ONNX Runtime Web's per thread), on one thread, the key/value cache kept in place. The codes are scored against the tied embedding tables with WebAssembly SIMD too.
6. **Audio**: the MOSS codec's streaming decoder turns groups of 10 frames into 48 kHz audio (the same audio as groups of 25, with less memory) in a worker of its own while the next frames are generated (`src/codec.ts`), sent on as soon as it is decoded; chunks are joined with their pauses, minus the silence already at their edges. It runs without ONNX Runtime too (`src/moss.ts`: four transformers at 50–400 Hz over windowed caches; fp32 matrix products, softmax and GELU in WebAssembly SIMD): about as fast in its products, but it attends only to the cache positions that hold something (a few new positions at a time, each block over the window it can see) and copies no state in and out.

Steps 1–4 are checked against VieNeu-TTS's own Python on the same inputs (`test/`): identical chunks, pauses, phonemes, frame caps and token ids, and the same prompt embeddings to 4 decimals. The model's parts are checked against VieNeu's ONNX graphs on ONNX Runtime (a test dependency only): the acoustic decoder to 3e-6, the backbone's steps to 1e-7 until a value quantizes one step apart (then ~1e-3), the codec's audio to 116 dB SNR. The prefill matches the prefill graph to float rounding through its first layers; further on, one value quantizing a step apart grows through the layers, as much as ONNX Runtime's own output moves when its input changes by one part in a million. Sampling is random, as in VieNeu, so two runs of the same text differ slightly.

Not ported: the server's audio watermark, and its retry when a chunk "babbles" past its expected length (VieNeu's own streaming path does not have that either).

## The model pack

The models' own files are 272 MB, and their hosts send them as they are. The library downloads a **pack** of them instead (`src/pack.ts`): 135 MB in 10 parts of at most 19 MB, each a gzip stream that the browser inflates itself as it arrives (`DecompressionStream`; no decoder is shipped). The model computes with the same numbers:

| | Own files | In the pack | What changes |
| --- | --- | --- | --- |
| sea-g2p dictionary | 63 MB | 6.5 MB | Its words and phonemes front-coded, its offsets and ids derived again, its Thai and Indonesian tables left out (the Vietnamese pipeline never reads them: `src/seap.ts`). The dictionary rebuilt in the browser is the published one without those tables, byte for byte; it also takes 13 MB less memory. |
| Embedding tables and speaker projection | 52 MB | 12.2 MB | The audio table comes as the int8 rows the library made of it anyway (`src/model.ts`). Bit for bit what was computed before. |
| Backbone (int8) | 105 MB | 81.8 MB | Nothing: gzip alone. |
| Acoustic decoder (int8) | 7 MB | 5.6 MB | Nothing. |
| Audio codec (fp32) | 45 MB | 28.5 MB | Its large weights are rounded to 16 bits of mantissa (a part in 131,072) and stored a byte plane at a time. The audio of the same codes differs by 100 dB under the signal: less than 16-bit audio can hold. |

All of it checked in `test/pack.test.ts` and `test/seap.test.ts` (with the files of `npm run test-data`): the weights read from the pack against those read from the ONNX graphs, the phonemes and the normalized text of 12,000 texts against the published dictionary's, the codec's audio against the unrounded codec's.

- **Where the pack cannot be had**, the models' own files are downloaded instead, as earlier versions did, and a warning in the console says why: its host does not answer (within 20 s), or answers with an error or with something that is not the pack. (Every browser that can run the model can inflate it.) A download that breaks on the way is an error: `load()` rejects, and calling it again goes on from what the cache has.
- **A browser that has the models' own files in its cache** from an earlier version goes on reading them: nothing is downloaded again.
- **In the cache** the parts are kept inflated (188 MB, where the models' own files took 272 MB): later loads have nothing to inflate.
- **Two parts download at a time**, the one being read and the next, and from the start the host is asked for the headers of the parts after them, four at a time (`src/loader.ts`). GitHub Pages' edge fetches a file whole from its origin before it sends any of it, if nobody near asked for the file in the last 10 minutes, which is nearly every first load: 1.5 s for each part in its turn, and 12 to 27 s for a first load on a 300 Mbit/s line (the models' own files, twice the bytes, came in 8 to 16 s). Asked ahead, it has each part ready when its turn comes: the same first load takes 5 s.
- **A copy of your own:** `npm run pack` makes the pack in `model/` from the models' own files, and lists its parts in `src/assets/pack.json`, which the library is built with. A part's name carries a hash of its bytes, so a changed part is another file (another Node or processor may deflate the same content to other bytes: other names, and a list that changes with them). Put the folder on any static host (one that allows cross-origin reads, if it is not the page's own), with the `NOTICE.txt` and `LICENSE.txt` made beside the parts (the models' license asks for them), and give its URL as `modelBase`; `node scripts/pack-model.mjs --check https://your.host/model/` tells whether what is hosted there is what the library expects, and what the sources give. `npm run pack -- --codec-bits 23` keeps the codec's weights whole (37.8 MB rather than 28.5).

The models' own files, all pinned (`MODEL_FILES`):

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
npm run test-data      # downloads the models' own files (273 MB) into .test-data/
npm run pack           # makes the model pack from them: model/ (135 MB) and src/assets/pack.json
npm run demo           # demo page at http://localhost:5173, benchmark (and battery test) at /bench.html
npm run demo:build     # the same as static files in demo/dist, with the pack of model/ (what GitHub Pages serves)
npm run build          # dist/
```

- `scripts/pack-model.mjs` — makes the model pack, or checks a hosted copy of it (`--check`): see [The model pack](#the-model-pack).
- `scripts/sea-g2p-wasm/` — rebuilds `src/g2p/` from sea-g2p's sources (Rust, wasm-pack).
- `scripts/make-fixtures.py`, `scripts/make-model-fixtures.py` — regenerate `test/fixtures/` from a VieNeu-TTS checkout.

## License

Apache-2.0. Ports VieNeu-TTS and includes sea-g2p (both Apache-2.0); the model, the codec and the dictionary it downloads are Apache-2.0 too, and so is the pack made of them. See [NOTICE](NOTICE).
