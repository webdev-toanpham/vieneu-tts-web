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
import type { Request, Response, WorkerConfig } from './protocol';
import { GAP_SILENCE, maxExpectedFrames, normalizeToChunks, pausePadSamples, phonemize, type G2p } from './text';
import { PhonemeTokenizer } from './tokenizer';
import { Embedder, RepetitionWindow, SAMPLING, headsFromNpz, matvec, readNpz, sample, speakerAnchor, type Heads, type VoicePreset } from './model';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: Response, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const SAMPLE_RATE = 48000;
/** The server's cap on frames per chunk (24 s). */
const MAX_FRAMES = 300;
/** Frames decoded by the codec at once (the server streams up to 25). */
const CODEC_GROUP = 25;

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
  // The Blob takes a copy; ONNX Runtime may take over `buf`.
  void cache?.put(file.url, new Response(new Blob([buf]))).catch(() => undefined);
  return buf;
}

// ── The model ─────────────────────────────────────────────────────────────────────────

interface CodecSpec {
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

interface Model {
  g2p: G2p;
  heads: Heads;
  prefill: ort.InferenceSession;
  decode: ort.InferenceSession;
  acoustic: ort.InferenceSession;
  codec: ort.InferenceSession;
  codecSpec: CodecSpec;
}

let model: Promise<Model> | null = null;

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
    const session = (bytes: ArrayBuffer, externalData?: ort.ExternalDataFileDescription[]) =>
      ort.InferenceSession.create(new Uint8Array(bytes), { ...lean, ...(externalData ? { externalData } : {}) });

    await initG2p(); // sea_g2p_bg.wasm next to sea_g2p.js (in dist: next to worker.js)
    const sea = new SeaG2p(new Uint8Array(await get('dictionary')));
    const g2p: G2p = {
      normalize: (text, punc) => sea.normalize(text, punc),
      run: (text, punc) => sea.run(text, punc),
      puncNorm: (text) => puncNorm(text),
    };
    const heads = headsFromNpz(readNpz(await get('heads')));

    // The prefill and decode graphs share the backbone's weights (each session keeps a copy).
    const backbone = [{ path: 'vieneu_backbone_shared.data', data: new Uint8Array(await get('backbone')) }];
    const prefill = await session(await get('prefill'), backbone);
    const decode = await session(await get('decode'), backbone);
    const acoustic = await session(await get('acoustic'));
    const codecSpec = (JSON.parse(new TextDecoder().decode(await get('codecMeta'))) as { streaming_decode: CodecSpec })
      .streaming_decode;
    const codecData = [{ path: 'moss_audio_tokenizer_decode_shared.data', data: new Uint8Array(await get('codecData')) }];
    const codec = await session(await get('codec'), codecData);
    post({ type: 'ready' });
    return { g2p, heads, prefill, decode, acoustic, codec, codecSpec };
  })().catch((err: unknown) => {
    model = null; // tried again next time (e.g. back online)
    post({ type: 'load-error', message: err instanceof Error ? err.message : String(err) });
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
const i32 = (data: Int32Array, dims: number[]) => new ort.Tensor('int32', data, dims);
const size = (dims: number[]) => dims.reduce((a, b) => a * b, 1);

/** The MOSS codec's streaming decoder: same audio as decoding all frames at once, bounded memory. */
class CodecStream {
  private readonly state: Record<string, ort.Tensor> = {};

  constructor(
    private readonly session: ort.InferenceSession,
    private readonly spec: CodecSpec,
  ) {
    for (const o of spec.transformer_offsets) this.state[o.input_name] = i32(new Int32Array(size(o.shape)), o.shape);
    for (const a of spec.attention_caches) {
      this.state[a.offset_input_name] = i32(new Int32Array(size(a.offset_shape)), a.offset_shape);
      this.state[a.cached_keys_input_name] = f32(new Float32Array(size(a.cache_shape)), a.cache_shape);
      this.state[a.cached_values_input_name] = f32(new Float32Array(size(a.cache_shape)), a.cache_shape);
      // -1 marks an empty slot
      this.state[a.cached_positions_input_name] = i32(new Int32Array(size(a.positions_shape)).fill(-1), a.positions_shape);
    }
  }

  /** Mono 48 kHz audio of `frames` (K × 16 codes). */
  async decode(frames: number[][]): Promise<Float32Array> {
    const K = frames.length;
    const out = await this.session.run({
      audio_codes: i32(Int32Array.from(frames.flat()), [1, K, NVQ]),
      audio_code_lengths: i32(Int32Array.from([K]), [1]),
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

const join = (parts: Float32Array[]) => {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
};

/** Audio of one chunk's phonemes, at most `maxFrames` frames (12.5 a second). */
async function generate(m: Model, voice: ReturnType<typeof voiceFor>, ids: number[], maxFrames: number, check: () => void): Promise<Float32Array> {
  const { embedder } = voice;
  const prompt = embedder.prompt(ids, voice.codes);
  const T = prompt.length;
  const pre = await m.prefill.run({ inputs_embeds: f32(prompt.data, [1, T, H]) });
  let h = (pre[m.prefill.outputNames[0]].data as Float32Array).slice((T - 1) * H, T * H);
  let past = m.prefill.outputNames.slice(1).map((n) => pre[n]);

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

  const codec = new CodecStream(m.codec, m.codecSpec);
  const audio: Float32Array[] = [];
  let pending: number[][] = [];
  const tok = new Float32Array(2 * H);
  const slot = new Float32Array(H);
  const acNames = m.acoustic.outputNames;

  for (let f = 0; f < maxFrames; f++) {
    check();
    // One frame: the acoustic decoder reads the backbone's state plus <speech start>, then
    // feeds back each code it picks; 16 codes, one per codebook.
    tok.set(h, 0);
    tok.set(startEmb, H);
    let o = await m.acoustic.run({ token_emb: f32(tok, [1, 2, H]), position_ids: i64([0, 1], [1, 2]), ...emptyFeed });
    let hid = o[acNames[0]].data as Float32Array;
    const slot0 = hid.slice(0, H);
    const codes: number[] = new Array(NVQ);
    matvec(m.heads.audioEmb, 0, VA, H, hid, H, logits);
    codes[0] = sample(logits, hist[0], SAMPLING);
    hist[0].add(codes[0]);
    for (let ch = 1; ch < NVQ; ch++) {
      const e = (ch - 1) * VA + codes[ch - 1];
      o = await m.acoustic.run({
        token_emb: f32(m.heads.audioEmb.slice(e * H, (e + 1) * H), [1, 1, H]),
        position_ids: i64([ch + 1], [1, 1]),
        ...pastFeed(o, acNames),
      });
      hid = o[acNames[0]].data as Float32Array;
      matvec(m.heads.audioEmb, ch * VA * H, VA, H, hid, 0, logits);
      codes[ch] = sample(logits, hist[ch], SAMPLING);
      hist[ch].add(codes[ch]);
    }
    // End of speech: the frame's text slot predicts <speech end>.
    matvec(m.heads.textEmb, 0, config.text_vocab_size, H, slot0, 0, textLogits);
    let best = 0;
    for (let v = 1; v < textLogits.length; v++) if (textLogits[v] > textLogits[best]) best = v;
    const eos = best === config.speech_generation_end_token_id;
    pending.push(codes);

    if (!eos) {
      embedder.row(sgs, codes, slot, 0);
      const feed: Record<string, ort.Tensor> = { inputs_embeds: f32(slot, [1, 1, H]), position_ids: i64([T + f], [1, 1]) };
      for (let i = 0; i < L; i++) {
        feed[`past_k_${i}`] = past[i];
        feed[`past_v_${i}`] = past[L + i];
      }
      const d = await m.decode.run(feed);
      h = (d[m.decode.outputNames[0]].data as Float32Array).slice(0, H);
      past = m.decode.outputNames.slice(1).map((n) => d[n]);
    }
    if (pending.length >= CODEC_GROUP || eos) {
      audio.push(await codec.decode(pending));
      pending = [];
    }
    if (eos) break;
  }
  if (pending.length) audio.push(await codec.decode(pending));
  return join(audio);
}

/** A sentence, like the server's /v1/audio/speech: chunks joined by their pauses. */
async function speak(m: Model, text: string, voiceName: string, check: () => void): Promise<Float32Array> {
  const voice = voiceFor(m, voiceName);
  const [chunks, gaps] = normalizeToChunks(text, m.g2p);
  const parts: Float32Array[] = [];
  let prev: Float32Array | null = null;
  for (const [i, chunk] of chunks.entries()) {
    const phonemes = phonemize(chunk, m.g2p);
    const ids = tokenizer.encode(phonemes);
    if (!ids.length) continue;
    const wav = await generate(m, voice, ids, Math.min(MAX_FRAMES, maxExpectedFrames(phonemes)), check);
    if (!wav.length) continue;
    if (prev) {
      const pad = pausePadSamples(prev, wav, SAMPLE_RATE, GAP_SILENCE[gaps[i - 1] ?? 'sentence']);
      if (pad > 0) parts.push(new Float32Array(pad));
    }
    parts.push(wav);
    prev = wav;
  }
  // Nothing to say (punctuation only): a moment of silence, so reading moves on.
  return parts.length ? join(parts) : new Float32Array(SAMPLE_RATE / 5);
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
      const audio = await speak(m, req.text, req.voice, check);
      post({ type: 'done', id: req.id, audio, sampleRate: SAMPLE_RATE }, [audio.buffer]);
    } catch (err) {
      if (!(err instanceof Cancelled)) post({ type: 'error', id: req.id, message: err instanceof Error ? err.message : String(err) });
    }
  }
  current = null;
}
