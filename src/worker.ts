/// <reference lib="webworker" />
// VieNeu-TTS v3 Turbo in a worker: what its server does for one request,
// with the model running on ONNX Runtime (WebAssembly, several threads) and the text
// pipeline in TypeScript plus sea-g2p compiled to WebAssembly. For one sentence:
// text → chunks (text.ts) → phonemes → token ids → prompt embeddings (model.ts) → backbone
// prefill, then frame by frame: the acoustic decoder picks 16 codes, the backbone steps
// once; the MOSS codec turns groups of frames into 48 kHz audio. Chunks are joined with
// the server's pauses.
//
// Ported from VieNeu-TTS a379529 (onnx_runtime_lite.OnnxV3LiteEngine.infer_stream and
// v3turbo.infer_stream). Left out: the watermark, and the CUDA-only scheduler.

import * as ort from 'onnxruntime-web/wasm';
import initG2p, { SeaG2p, puncNorm } from './g2p/sea_g2p.js';
import config from './assets/config.json';
import tokenizerJson from './assets/tokenizer.json';
import voicesJson from './assets/voices.json';
import { MODEL_FILES, type ModelFile, type ModelFileName } from './files';
import type { Request, Response, SpeechStats, WorkerConfig } from './protocol';
import { ChunkJoiner, GAP_SILENCE, maxExpectedFrames, normalizeToChunks, phonemize, type G2p } from './text';
import { PhonemeTokenizer } from './tokenizer';
import { Embedder, RepetitionWindow, SAMPLING, headsFromNpz, readNpz, sample, speakerAnchor, type Heads, type VoicePreset } from './model';
import { CodecStream, type CodecSpec } from './codec';
import { mergeBackbone } from './onnx';
import { SimdArena } from './simd';
import { capSharedMemory } from './wasm-memory';

declare const self: DedicatedWorkerGlobalScope;

// Before ONNX Runtime makes its memory: 1 GB at most rather than 4 (iOS, see wasm-memory.ts).
capSharedMemory();

const post = (msg: Response, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const SAMPLE_RATE = 48000;
/** The server's cap on frames per chunk (24 s). */
const MAX_FRAMES = 300;
/**
 * Frames decoded by the codec at once (0.8 s of audio). The server streams up to 25; the
 * audio is the same, and each call's working memory grows with it (~60 MB more at 25).
 */
const CODEC_GROUP = 10;

const presets = voicesJson.presets as Record<string, VoicePreset>;
const tokenizer = new PhonemeTokenizer(tokenizerJson);

let settings: WorkerConfig = { cacheName: null };

function configure(c: WorkerConfig): void {
  settings = c;
  if (c.ortWasmPaths) ort.env.wasm.wasmPaths = c.ortWasmPaths as typeof ort.env.wasm.wasmPaths;
  // Threads need a cross-origin-isolated page; four is where the measured speed levels off.
  const auto = Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 1));
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, c.threads ?? auto) : 1;
}

/** A model file, at the URL the page chose for it if any. */
const fileFor = (name: ModelFileName): ModelFile => ({ ...MODEL_FILES[name], url: settings.files?.[name] ?? MODEL_FILES[name].url });

// ── Downloads (kept in the Cache API) ─────────────────────────────────────────────────

class Cancelled extends Error {}

/** Progress over every file, posted at most a few times a second. */
class Progress {
  private loaded = 0;
  private last = 0;
  private readonly total = Object.values(MODEL_FILES).reduce((n, f) => n + f.size, 0);

  add(bytes: number): void {
    this.loaded += bytes;
    const now = performance.now();
    if (now - this.last < 200 && this.loaded < this.total) return;
    this.last = now;
    post({ type: 'progress', loaded: Math.min(this.loaded, this.total), total: this.total });
  }
}

async function openCache(): Promise<Cache | null> {
  if (!settings.cacheName) return null;
  try {
    return await caches.open(settings.cacheName);
  } catch {
    return null; // no Cache API here (or storage blocked): download every time
  }
}

async function download(file: ModelFile, cache: Cache | null, progress: Progress): Promise<ArrayBuffer> {
  const hit = await cache?.match(file.url).catch(() => undefined);
  if (hit) {
    const buf = await hit.arrayBuffer();
    if (buf.byteLength === file.size) {
      progress.add(file.size);
      return buf;
    }
  }
  const res = await fetch(file.url);
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status} khi tải ${file.url.split('/').pop()}`);
  // The cache writes its copy as the bytes come in, rather than from a second copy in memory
  // (a broken download fails the write; a wrong size is caught on the next load).
  void cache?.put(file.url, res.clone()).catch(() => undefined);
  let out = new Uint8Array(file.size);
  let at = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > out.length) {
      const grown = new Uint8Array(Math.max(out.length * 2, at + value.length));
      grown.set(out.subarray(0, at));
      out = grown;
    }
    out.set(value, at);
    at += value.length;
    progress.add(value.length);
  }
  const buf = at === out.length ? out.buffer : out.buffer.slice(0, at);
  if (at !== file.size) throw new Error(`Tải ${file.url.split('/').pop()} không trọn vẹn (${at}/${file.size} byte)`);
  return buf;
}

// ── The model ─────────────────────────────────────────────────────────────────────────

interface Model {
  g2p: G2p;
  heads: Heads;
  /** Where the heads are, and their matvec. */
  arena: SimdArena;
  /** Prefill and decode in one (onnx.ts): an empty past runs the prefill. */
  backbone: ort.InferenceSession;
  acoustic: ort.InferenceSession;
  codec: ort.InferenceSession;
  codecSpec: CodecSpec;
}

let model: Promise<Model> | null = null;

/** The heads, copied into WebAssembly memory for SIMD matvec (the npz buffer can go). */
function loadHeads(npz: ArrayBuffer): { heads: Heads; arena: SimdArena } {
  const arrays = readNpz(npz);
  // + 4 floats each: arrays start on 16 bytes
  const floats = [...arrays.values()].reduce((n, a) => n + a.data.length + 4, 0);
  const arena = new SimdArena(floats, config.hidden_size, Math.max(config.audio_vocab_size, config.text_vocab_size));
  return { heads: headsFromNpz(arrays, (n) => arena.alloc(n)), arena };
}

function loadModel(): Promise<Model> {
  model ??= (async () => {
    const cache = await openCache();
    const progress = new Progress();
    const get = (name: ModelFileName) => download(fileFor(name), cache, progress);
    // Low memory: no pre-packed copy of the weights, no arena keeping peak allocations.
    const lean: ort.InferenceSession.SessionOptions = {
      executionProviders: ['wasm'],
      enableCpuMemArena: false,
      enableMemPattern: false,
      extra: { session: { disable_prepacking: '1' } },
    };
    const session = (bytes: ArrayBuffer | Uint8Array, externalData?: ort.ExternalDataFileDescription[]) =>
      ort.InferenceSession.create(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), { ...lean, ...(externalData ? { externalData } : {}) });

    await initG2p(); // sea_g2p_bg.wasm next to sea_g2p.js (in dist: next to worker.js)
    const sea = new SeaG2p(new Uint8Array(await get('dictionary')));
    const g2p: G2p = {
      normalize: (text, punc) => sea.normalize(text, punc),
      run: (text, punc) => sea.run(text, punc),
      puncNorm: (text) => puncNorm(text),
    };
    const { heads, arena } = loadHeads(await get('heads'));

    // The prefill and decode graphs read the same weights: one session holds both (onnx.ts),
    // so the weights are loaded once.
    const graph = mergeBackbone(new Uint8Array(await get('prefill')), new Uint8Array(await get('decode')));
    const backbone = await session(graph, [
      { path: 'vieneu_backbone_shared.data', data: new Uint8Array(await get('backbone')) },
    ]);
    const acoustic = await session(await get('acoustic'));
    const codecSpec = (JSON.parse(new TextDecoder().decode(await get('codecMeta'))) as { streaming_decode: CodecSpec })
      .streaming_decode;
    const codecData = [{ path: 'moss_audio_tokenizer_decode_shared.data', data: new Uint8Array(await get('codecData')) }];
    const codec = await session(await get('codec'), codecData);
    post({ type: 'ready' });
    return { g2p, heads, arena, backbone, acoustic, codec, codecSpec };
  })().catch((err: unknown) => {
    model = null; // tried again next time (e.g. back online)
    const message = err instanceof Error ? err.message : String(err);
    // ONNX Runtime could not get its memory: say what helps.
    const hint = /out of memory/i.test(message) ? 'Không đủ bộ nhớ để khởi động model (đóng bớt tab, hoặc đóng hẳn trình duyệt rồi mở lại). ' : '';
    post({ type: 'load-error', message: hint + message });
    throw err;
  });
  return model;
}

const voiceCache = new Map<string, { embedder: Embedder; codes: number[][] }>();

function voiceFor(m: Model, name: string) {
  const id = presets[name] ? name : voicesJson.default_voice;
  let v = voiceCache.get(id);
  if (!v) {
    const preset = presets[id];
    v = { embedder: new Embedder(config, m.heads, speakerAnchor(m.heads, preset.speaker_emb)), codes: preset.codes };
    voiceCache.set(id, v);
  }
  return v;
}

// ── Generation ────────────────────────────────────────────────────────────────────────

const H = config.hidden_size;
const L = config.num_hidden_layers;
const NVQ = config.n_vq;
const VA = config.audio_vocab_size;
const L_LOC = config.local_num_hidden_layers;
const HEADS_LOC = config.local_num_attention_heads;

const f32 = (data: Float32Array, dims: number[]) => new ort.Tensor('float32', data, dims);
const i64 = (values: number[], dims: number[]) => new ort.Tensor('int64', BigInt64Array.from(values, BigInt), dims);

/** Where a sentence's time goes: a stopwatch adding each lap to one of SpeechStats' totals. */
class Laps {
  readonly stats: SpeechStats = { ms: 0, firstAudioMs: 0, frames: 0, prefillMs: 0, acousticMs: 0, logitsMs: 0, backboneMs: 0, codecMs: 0 };
  private readonly start = performance.now();
  private last = this.start;

  lap(key: 'prefillMs' | 'acousticMs' | 'logitsMs' | 'backboneMs' | 'codecMs'): void {
    const now = performance.now();
    this.stats[key] += now - this.last;
    this.last = now;
  }

  audio(): void {
    this.stats.firstAudioMs ||= performance.now() - this.start;
  }

  done(): SpeechStats {
    this.stats.ms = performance.now() - this.start;
    return this.stats;
  }
}

/** Audio of one chunk's phonemes, at most `maxFrames` frames (12.5 a second), handed to `onAudio` as it is decoded. */
async function generate(
  m: Model,
  voice: ReturnType<typeof voiceFor>,
  ids: number[],
  maxFrames: number,
  check: () => void,
  laps: Laps,
  onAudio: (audio: Float32Array) => void,
): Promise<void> {
  const { embedder } = voice;
  const prompt = embedder.prompt(ids, voice.codes);
  const T = prompt.length;
  // Empty past: the backbone runs its prefill graph over the whole prompt.
  const noPast = f32(new Float32Array(0), [1, config.num_key_value_heads, 0, config.head_dim]);
  const preFeed: Record<string, ort.Tensor> = { inputs_embeds: f32(prompt.data, [1, T, H]), position_ids: i64([0], [1, 1]) };
  for (let i = 0; i < L; i++) preFeed[`past_k_${i}`] = preFeed[`past_v_${i}`] = noPast;
  const outNames = m.backbone.outputNames;
  const pre = await m.backbone.run(preFeed);
  let h = (pre[outNames[0]].data as Float32Array).slice((T - 1) * H, T * H);
  let past = outNames.slice(1).map((n) => pre[n]);
  laps.lap('prefillMs');

  const hist = Array.from({ length: NVQ }, () => new RepetitionWindow(SAMPLING.repetitionWindow));
  const logits = new Float32Array(VA);
  const textLogits = new Float32Array(config.text_vocab_size);
  const sgs = config.speech_generation_start_token_id;
  const startEmb = m.heads.textEmb.subarray(sgs * H, (sgs + 1) * H);
  const emptyPast = f32(new Float32Array(0), [1, HEADS_LOC, 0, H / HEADS_LOC]);
  const pastFeed = (outs: ort.InferenceSession.OnnxValueMapType, names: readonly string[]) => {
    const feed: Record<string, ort.Tensor> = {};
    for (let i = 0; i < L_LOC; i++) {
      feed[`past_k_${i}`] = outs[names[1 + i]];
      feed[`past_v_${i}`] = outs[names[1 + L_LOC + i]];
    }
    return feed;
  };
  const emptyFeed: Record<string, ort.Tensor> = {};
  for (let i = 0; i < L_LOC; i++) emptyFeed[`past_k_${i}`] = emptyFeed[`past_v_${i}`] = emptyPast;

  const tok = new Float32Array(2 * H);
  const slot = new Float32Array(H);
  const acNames = m.acoustic.outputNames;
  const codec = new CodecStream(ort, m.codec, m.codecSpec);
  let pending: number[][] = [];
  const decodePending = async () => {
    const audio = await codec.decode(Int32Array.from(pending.flat()));
    pending = [];
    laps.lap('codecMs');
    onAudio(audio);
  };

  for (let f = 0; f < maxFrames; f++) {
    check();
    // One frame: the acoustic decoder reads the backbone's state plus <speech start>, then
    // feeds back each code it picks; 16 codes, one per codebook.
    tok.set(h, 0);
    tok.set(startEmb, H);
    let o = await m.acoustic.run({ token_emb: f32(tok, [1, 2, H]), position_ids: i64([0, 1], [1, 2]), ...emptyFeed });
    laps.lap('acousticMs');
    let hid = o[acNames[0]].data as Float32Array;
    const slot0 = hid.slice(0, H);
    const codes: number[] = new Array(NVQ);
    m.arena.matvec(m.heads.audioEmb, 0, VA, H, hid, H, logits);
    codes[0] = sample(logits, hist[0], SAMPLING);
    hist[0].add(codes[0]);
    laps.lap('logitsMs');
    for (let ch = 1; ch < NVQ; ch++) {
      const e = (ch - 1) * VA + codes[ch - 1];
      o = await m.acoustic.run({
        token_emb: f32(m.heads.audioEmb.slice(e * H, (e + 1) * H), [1, 1, H]),
        position_ids: i64([ch + 1], [1, 1]),
        ...pastFeed(o, acNames),
      });
      laps.lap('acousticMs');
      hid = o[acNames[0]].data as Float32Array;
      m.arena.matvec(m.heads.audioEmb, ch * VA * H, VA, H, hid, 0, logits);
      codes[ch] = sample(logits, hist[ch], SAMPLING);
      hist[ch].add(codes[ch]);
      laps.lap('logitsMs');
    }
    // End of speech: the frame's text slot predicts <speech end>.
    m.arena.matvec(m.heads.textEmb, 0, config.text_vocab_size, H, slot0, 0, textLogits);
    let best = 0;
    for (let v = 1; v < textLogits.length; v++) if (textLogits[v] > textLogits[best]) best = v;
    const eos = best === config.speech_generation_end_token_id;
    pending.push(codes);
    laps.stats.frames++;
    laps.lap('logitsMs');

    if (!eos) {
      embedder.row(sgs, codes, slot, 0);
      const feed: Record<string, ort.Tensor> = { inputs_embeds: f32(slot, [1, 1, H]), position_ids: i64([T + f], [1, 1]) };
      for (let i = 0; i < L; i++) {
        feed[`past_k_${i}`] = past[i];
        feed[`past_v_${i}`] = past[L + i];
      }
      const d = await m.backbone.run(feed);
      h = (d[outNames[0]].data as Float32Array).slice(0, H);
      past = outNames.slice(1).map((n) => d[n]);
      laps.lap('backboneMs');
    }
    if (pending.length >= CODEC_GROUP || eos) await decodePending();
    if (eos) break;
  }
  if (pending.length) await decodePending();
}

/**
 * A sentence, like the server's /v1/audio/speech: chunks joined by their pauses, handed to
 * `emit` piece by piece (~0.8 s each) as they are generated.
 */
async function speak(m: Model, text: string, voiceName: string, check: () => void, laps: Laps, emit: (audio: Float32Array) => void): Promise<void> {
  const voice = voiceFor(m, voiceName);
  const [chunks, gaps] = normalizeToChunks(text, m.g2p);
  const joiner = new ChunkJoiner(SAMPLE_RATE, emit);
  for (const [i, chunk] of chunks.entries()) {
    const phonemes = phonemize(chunk, m.g2p);
    const ids = tokenizer.encode(phonemes);
    if (!ids.length) continue;
    joiner.startChunk(GAP_SILENCE[gaps[i - 1] ?? 'sentence']);
    await generate(m, voice, ids, Math.min(MAX_FRAMES, maxExpectedFrames(phonemes)), check, laps, (audio) => joiner.push(audio));
    joiner.endChunk();
  }
  // Nothing to say (punctuation only): a moment of silence, so reading moves on.
  if (!joiner.length) emit(new Float32Array(SAMPLE_RATE / 5));
}

// ── Requests: one sentence at a time, in order ────────────────────────────────────────

type Synth = Extract<Request, { type: 'synth' }>;
const queue: Synth[] = [];
let current: Synth | null = null;
let currentCancelled = false;

self.onmessage = (e: MessageEvent<Request>) => {
  const msg = e.data;
  if (msg.type === 'init') return configure(msg.config);
  if (msg.type === 'load') return void loadModel().catch(() => undefined); // reported as load-error
  if (msg.type === 'cancel') {
    const i = queue.findIndex((r) => r.id === msg.id);
    if (i >= 0) queue.splice(i, 1);
    if (current?.id === msg.id) currentCancelled = true; // stops at the next frame
    return;
  }
  queue.push(msg);
  void drain();
};

async function drain(): Promise<void> {
  if (current) return;
  while (queue.length) {
    const req = (current = queue.shift()!);
    currentCancelled = false;
    const check = () => {
      if (currentCancelled) throw new Cancelled();
    };
    try {
      const m = await loadModel();
      check();
      const laps = new Laps();
      // Pieces are copied, not transferred: the joiner still reads them.
      await speak(m, req.text, req.voice, check, laps, (audio) => {
        laps.audio();
        post({ type: 'audio', id: req.id, audio });
      });
      post({ type: 'done', id: req.id, sampleRate: SAMPLE_RATE, stats: laps.done() });
    } catch (err) {
      if (!(err instanceof Cancelled)) post({ type: 'error', id: req.id, message: err instanceof Error ? err.message : String(err) });
    }
  }
  current = null;
}
