# vieneu-tts-web

[VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo — Vietnamese text-to-speech — running entirely in the browser: no server, no Python. The model runs on [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebAssembly, several threads) in a Web Worker; the text side of VieNeu (normalization of numbers, dates, money, units, URLs…, phonemization, chunking, pauses) is ported to TypeScript, with [sea-g2p](https://github.com/pnnbao97/sea-g2p) compiled to WebAssembly.

> **Tiếng Việt:** Chạy giọng đọc VieNeu-TTS v3 Turbo ngay trong trình duyệt, không cần máy chủ. Lần đầu tải ~273 MB model (giữ lại trong bộ nhớ đệm của trình duyệt), sau đó đọc nhanh hơn thời gian nói trên máy tính. Không hỗ trợ điện thoại (hết bộ nhớ hoặc quá chậm).

**Status: experimental.** Measured in Chrome on an Apple M4 MacBook: speech is generated 1.7–2.5× faster than it plays (RTF 0.4–0.6), the first load downloads ~273 MB and later loads take ~1 s from the cache, and the worker uses ~560 MB of memory.

## Requirements

- **A computer.** Phones and tablets ran out of memory or read slower than speech in tests; `supportIssue()` returns `'mobile'` for them.
- **A cross-origin-isolated page**, for WebAssembly threads. Your server sends, for every file of the app:

  ```
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  ```

  With `require-corp`, every cross-origin resource the page loads must allow it (CORS or `Cross-Origin-Resource-Policy`). The model's own downloads (Hugging Face, GitHub) do.
- `onnxruntime-web` 1.31 (a peer dependency).

Tested in Chrome on macOS. Other desktop browsers with WebAssembly threads should work, but have not been tried yet.

## Install

Not on npm yet: install it from GitHub, at a release tag. npm builds `dist/` while installing.

```bash
npm install github:webdev-toanpham/vieneu-tts-web#v0.1.0 onnxruntime-web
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

## API

### `new VieneuTTS(options?)`

| Option | |
| --- | --- |
| `onProgress({ loaded, total })` | Download progress in bytes, while the model loads for the first time. |
| `ortWasmPaths` | Where ONNX Runtime's `.wasm`/`.mjs` are: a URL prefix, or `{ mjs, wasm }`. Default: next to `onnxruntime-web`, as your bundler resolves it. See [Bundlers](#bundlers). |
| `threads` | ONNX Runtime threads. Default: up to 4 (the speed levels off there); 1 when the page is not cross-origin isolated. |
| `files` | Other URLs for some model files (copies of the same files, e.g. on your own server), by name: see `MODEL_FILES`. |
| `cacheName` | Cache API bucket for the downloads (default `CACHE_NAME`); `null` downloads every time. |

- **`synthesize(text, { voice?, signal? }): Promise<{ audio, sampleRate }>`** — speech for `text`, read the way VieNeu-TTS's server reads it: split into chunks of up to 256 characters at sentence (then clause) boundaries, normalized, phonemized, and joined with VieNeu's pauses. `audio` is a mono `Float32Array` at 48 kHz. Aborting `signal` rejects with an `AbortError` and stops the model at the next frame (every 80 ms of audio). Loads the model first if needed.
- **`load(): Promise<void>`** — download (the first time) and start the model ahead of the first sentence. Rejects if a download fails; calling again retries.
- **`dispose()`** — stop the worker and free its memory; pending sentences reject.

### Other exports

- **`listVoices(): Promise<VoiceInfo[]>`** — the 25 preset voices (`{ name, description, gender, region }`), featured ones first. `DEFAULT_VOICE` is `'Hải Đăng'`, VieNeu's default.
- **`isSupported()`**, **`supportIssue()`** — whether this browser should run the model; the reason if not: `'missing-api'`, `'not-isolated'`, `'mobile'` or `'too-small'` (under 4 GB of memory or 4 cores).
- **`MODEL_FILES`**, **`DOWNLOAD_SIZE`**, **`CACHE_NAME`**, **`clearCache()`** — the files downloaded (pinned revisions), their total size, and where they are kept.
- **`toWav(audio, sampleRate): Blob`**, **`toInt16(audio)`** — helpers to play or store the audio.

## Bundlers

The library is plain ES modules: `index.js` starts `worker.js` with `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`, and the worker imports `onnxruntime-web/wasm` and loads `sea_g2p_bg.wasm` next to itself. Bundlers that understand `new URL(…, import.meta.url)` should pick everything up; so far it has been used with Vite.

**Vite:** its dev server pre-bundles `onnxruntime-web` away from its `.wasm` files. Pass their URLs, and build workers as ES modules:

```ts
import ortMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

const tts = new VieneuTTS({ ortWasmPaths: { mjs: ortMjs, wasm: ortWasm } });
```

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
5. **Model** (ONNX, int8): the 12-layer backbone reads the prompt once, then for each frame (12.5 per second) the acoustic decoder picks 16 codes — temperature 0.8, top-k 25, top-p 0.95, repetition penalty 1.2 over the last 64 frames — and the backbone steps once, until it predicts the end of speech or reaches the frame cap for the chunk's length.
6. **Audio**: the MOSS codec's streaming decoder turns groups of 25 frames into 48 kHz audio; chunks are joined with their pauses, minus the silence already at their edges.

Steps 1–4 are checked against VieNeu-TTS's own Python on the same inputs (`test/`): identical chunks, pauses, phonemes, frame caps and token ids, and the same prompt embeddings to 4 decimals. Sampling is random, as in VieNeu, so two runs of the same text differ slightly.

Not ported: the server's audio watermark, and its retry when a chunk "babbles" past its expected length (VieNeu's own streaming path does not have that either).

The files, downloaded the first time and kept in the Cache API (all pinned, ~273 MB):

| | Size | From |
| --- | --- | --- |
| Backbone weights, prefill and decode graphs | 106 MB | `pnnbao-ump/VieNeu-TTS-v3-Turbo` (onnx_int8) |
| Embedding tables and speaker projection (`vieneu_v3_heads.npz`) | 52 MB | same |
| Acoustic decoder | 7 MB | same |
| sea-g2p dictionary | 63 MB | `pnnbao97/sea-g2p` v0.9.1 |
| Audio codec (streaming decoder) | 45 MB | `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX` |

## Development

```bash
npm install
npm test               # unit tests; the comparisons with VieNeu need the data below
npm run test-data      # downloads the dictionary and heads (115 MB) into .test-data/
npm run demo           # demo page at http://localhost:5173
npm run build          # dist/
```

- `scripts/sea-g2p-wasm/` — rebuilds `src/g2p/` from sea-g2p's sources (Rust, wasm-pack).
- `scripts/make-fixtures.py`, `scripts/make-model-fixtures.py` — regenerate `test/fixtures/` from a VieNeu-TTS checkout.

## License

Apache-2.0. Ports VieNeu-TTS and includes sea-g2p (both Apache-2.0); the model and codec it downloads are Apache-2.0 too. See [NOTICE](NOTICE).
