/// <reference lib="webworker" />
// VieNeu-TTS v3 Turbo in a worker: what its server does for one request, with the text
// pipeline in TypeScript plus sea-g2p compiled to WebAssembly. For one sentence:
// text → chunks (text.ts) → phonemes → token ids → prompt embeddings (model.ts) → backbone
// prefill (backbone.ts, in a worker of its own if memory allows: prefill.ts), then frame by
// frame on this thread: the acoustic decoder picks 16 codes (acoustic.ts), the backbone steps
// once (backbone.ts); meanwhile the MOSS codec turns groups of frames into 48 kHz audio in a
// worker of its own (codec.ts, moss.ts), and the prefill reads the next chunk's prompt.
// Chunks are joined with the server's pauses.
//
// Ported from VieNeu-TTS a379529 (onnx_runtime_lite.OnnxV3LiteEngine.infer_stream and
// v3turbo.infer_stream). Left out: the watermark, and the CUDA-only scheduler.

import initG2p, { SeaG2p, puncNorm } from './g2p/sea_g2p.js';
import config from './assets/config.json';
import tokenizerJson from './assets/tokenizer.json';
import voicesJson from './assets/voices.json';
import { ModelSource, type GroupContent } from './loader';
import { acousticFromPack, backboneFromPack, codecFromPack, dictionaryFromPack, headsBytes, headsFromPack, type PackGroupName } from './pack';
import type { Request, Response, SpeechStats, WorkerConfig } from './protocol';
import { ChunkJoiner, GAP_SILENCE, maxExpectedFrames, normalizeToChunks, phonemize, syllableCount, type G2p } from './text';
import { PhonemeTokenizer } from './tokenizer';
import { Embedder, RepetitionWindow, SAMPLING, headsFromNpz, readNpz, sample, speakerAnchor, type Heads, type VoicePreset } from './model';
import { AcousticDecoder, acousticWeights } from './acoustic';
import { CodecWorker, LocalCodec, type Codec, type CodecSpec, type Decoded } from './codec';
import { MossDecoder, codecWeights, type CodecWeights } from './moss';
import { BackboneDecoder, backboneWeights, type BackboneShape, type BackboneWeights } from './backbone';
import { LocalPrefill, PrefillWorker, prefillThreads, type Prefill, type Prefilled } from './prefill';
import { SimdArena, defaultInt8Kernel, useInt8Kernel, useRelaxedSimd } from './simd';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: Response, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const SAMPLE_RATE = 48000;
/** Audio frames a second. */
const FRAME_RATE = 12.5;
/** About the slowest the voices speak (syllables a second), for an estimate of a sentence's length. */
const SYLLABLES_PER_SECOND = 4;
/** The server's cap on frames per chunk (24 s). */
const MAX_FRAMES = 300;
/**
 * Frames decoded by the codec at once (0.8 s of audio). The server streams up to 25; the
 * audio is the same, and each call's working memory grows with it (~60 MB more at 25).
 */
const CODEC_GROUP = 10;
/** A chunk's first group: smaller, for its first audio sooner (the codec's per-frame cost is the same). */
const FIRST_GROUP = 4;

const presets = voicesJson.presets as Record<string, VoicePreset>;
const tokenizer = new PhonemeTokenizer(tokenizerJson);

let settings: WorkerConfig = { cacheName: null };

function configure(c: WorkerConfig): void {
  settings = c;
  // The fastest int8 kernel of this browser and CPU, unless the page asks for another (to compare).
  if (c.int8Kernel) useInt8Kernel(c.int8Kernel);
  else useRelaxedSimd(c.relaxedSimd !== false);
}

/**
 * Whether the prefill gets a worker of its own, reading the next chunk while this one is
 * generated: a second copy of the backbone (~130 MB). Not where the browser says the device
 * has under 4 GB (Chrome tells; Safari and Firefox do not).
 */
function prefillInWorker(): boolean {
  if (settings.prefillWorker !== undefined) return settings.prefillWorker;
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return memory === undefined || memory >= 4;
}

/**
 * Threads for the prefill's matrix products, if the page is cross-origin isolated (else one):
 * up to 4, leaving one core for the generation (and the codec's).
 */
const threadsForPrefill = () =>
  (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated ? Math.max(1, settings.threads ?? Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
const spawnHelper = () => new Worker(new URL('./helper.ts', import.meta.url), { type: 'module' });

const BACKBONE: BackboneShape = {
  layers: config.num_hidden_layers,
  heads: config.num_attention_heads,
  kvHeads: config.num_key_value_heads,
  headDim: config.head_dim,
  maxPositions: config.max_position_embeddings,
};

// ── Downloads (kept in the Cache API) ─────────────────────────────────────────────────

class Cancelled extends Error {}

/** Progress over everything there is to read, posted at most a few times a second. */
function progressPoster(): (loaded: number, total: number) => void {
  let last = 0;
  return (loaded, total) => {
    const now = performance.now();
    if (now - last < 200 && loaded < total) return;
    last = now;
    post({ type: 'progress', loaded, total });
  };
}

async function openCache(): Promise<Cache | null> {
  if (!settings.cacheName) return null;
  try {
    return await caches.open(settings.cacheName);
  } catch {
    return null; // no Cache API here (or storage blocked): download every time
  }
}

// ── The model ─────────────────────────────────────────────────────────────────────────

interface Model {
  g2p: G2p;
  heads: Heads;
  /** Where the heads are, and their matvec. */
  arena: SimdArena;
  /** The backbone's prefill (the prompt at once), in a worker of its own or here (prefill.ts). */
  prefill: Prefill;
  /** Its steps, run here (backbone.ts). */
  backbone: BackboneDecoder;
  /** Run here, not in ONNX Runtime (acoustic.ts). */
  acoustic: AcousticDecoder;
  /** In a worker of its own if it can (codec.ts). */
  codec: Codec;
}

let model: Promise<Model> | null = null;

/**
 * sea-g2p with its dictionary. Kept when the rest of a load fails or a worker dies: its
 * WebAssembly memory keeps the dictionary either way, and a second one would add to it.
 */
let g2p: G2p | null = null;

/** What the model is read from (loader.ts): everything, but the dictionary once sea-g2p has it. */
const GROUPS: PackGroupName[] = ['dictionary', 'heads', 'backbone', 'acoustic', 'codec'];

/** The buffer of `bytes` (a file as downloaded: the whole of its buffer). */
const bufferOf = (bytes: Uint8Array): ArrayBuffer =>
  (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)) as ArrayBuffer;

/**
 * The heads, copied into WebAssembly memory for SIMD matvec (what they were read from can
 * go): the audio table as int8 (12.6 MB rather than 50: model.ts EmbeddingRows; the pack has
 * it that way already), the rest as is.
 */
function loadHeads(content: GroupContent<'heads'>): { heads: Heads; arena: SimdArena } {
  const sized = (bytes: number) => new SimdArena(bytes, { h: config.hidden_size, maxRows: Math.max(config.audio_vocab_size, config.text_vocab_size) });
  if (content.pack) {
    const arena = sized(headsBytes(content.pack));
    return { heads: headsFromPack(content.pack, (n) => arena.alloc(n), (n) => arena.allocInt8(n), (n) => arena.allocInt32(n)), arena };
  }
  const arrays = readNpz(bufferOf(content.files.heads));
  // + 16 bytes each: arrays start on 16 bytes; the audio table's rows have a scale and a sum each
  const bytes = [...arrays].reduce((n, [name, a]) => n + (name === 'audio_emb' ? a.data.length + (a.data.length / config.hidden_size) * 8 + 48 : a.data.length * 4 + 16), 0);
  const arena = sized(bytes);
  return { heads: headsFromNpz(arrays, (n) => arena.alloc(n), (n) => arena.allocInt8(n), (n) => arena.allocInt32(n)), arena };
}

const backboneOf = (content: GroupContent<'backbone'>): BackboneWeights =>
  content.pack ? backboneFromPack(content.pack, BACKBONE.layers) : backboneWeights(content.files.prefill, content.files.backbone, BACKBONE.layers, BACKBONE.headDim);

const codecOf = (content: GroupContent<'codec'>): CodecWeights => {
  if (content.pack) return codecFromPack(content.pack);
  const spec = (JSON.parse(new TextDecoder().decode(content.files.codecMeta)) as { streaming_decode: CodecSpec }).streaming_decode;
  return codecWeights(content.files.codec, content.files.codecData, spec);
};

function loadModel(): Promise<Model> {
  model ??= (async () => {
    const source = await ModelSource.open({
      modelBase: settings.modelBase,
      files: settings.files,
      cache: await openCache(),
      groups: GROUPS.filter((group) => group !== 'dictionary' || !g2p),
      onProgress: progressPoster(),
      warn: (message) => console.warn(`vieneu-tts-web: ${message}`),
    });

    if (!g2p) {
      await initG2p(); // sea_g2p_bg.wasm next to sea_g2p.js (in dist: next to worker.js)
      const sea = new SeaG2p(await source.read('dictionary', (c) => (c.pack ? dictionaryFromPack(c.pack) : c.files.dictionary)));
      g2p = {
        normalize: (text, punc) => sea.normalize(text, punc),
        run: (text, punc) => sea.run(text, punc),
        puncNorm: (text) => puncNorm(text),
      };
    }
    const { heads, arena } = await source.read('heads', loadHeads);

    // The backbone's steps run here, with their own copy of its weights (packed for the
    // kernels); then the weights go to the prefill's worker, if it has one, for its copy.
    const inWorker = typeof Worker !== 'undefined' && prefillInWorker();
    const threads = typeof Worker !== 'undefined' ? threadsForPrefill() : 1;
    // Here, the prefill's helpers share the weights: a shared memory.
    const local = { ...BACKBONE, shared: threads > 1 };
    let backbone!: BackboneDecoder;
    const forWorker = await source.read('backbone', (c) => {
      const weights = backboneOf(c);
      backbone = BackboneDecoder.from(weights, inWorker ? { ...BACKBONE, prefillRows: 0 } : local);
      return inWorker ? weights : null;
    });
    const acoustic = await source.read('acoustic', (c) => AcousticDecoder.from(c.pack ? acousticFromPack(c.pack) : acousticWeights(c.files.acoustic), config.local_num_attention_heads));
    const died = () => (model = null); // a worker died: start again for the next sentence
    const inPlace = (what: string, err: unknown) =>
      console.warn(`vieneu-tts-web: the ${what} runs in the model's worker (${err instanceof Error ? err.message : String(err)})`);
    // The generation keeps this thread; the prefill and the codec have one each, started at once.
    // If they cannot, here (their weights went to the worker: read again, from the cache).
    const startPrefill = async (): Promise<Prefill> => {
      if (forWorker)
        try {
          const worker = new Worker(new URL('./prefill-worker.ts', import.meta.url), { type: 'module' });
          return await PrefillWorker.start(worker, { weights: forWorker, shape: BACKBONE, threads, kernel: defaultInt8Kernel() }, died);
        } catch (err) {
          inPlace('prefill', err);
          // This copy has no room for the prefill's arrays: load it again with them.
          backbone = await source.read('backbone', (c) => BackboneDecoder.from(backboneOf(c), local));
        }
      return new LocalPrefill(backbone, yieldToEvents, await prefillThreads(backbone, threads, spawnHelper));
    };
    const startCodec = async (): Promise<Codec> => {
      // (read outside the try: a download that fails is the load's error, not the worker's)
      const weights = await source.read('codec', codecOf);
      if (typeof Worker === 'undefined') return new LocalCodec(MossDecoder.from(weights, CODEC_GROUP));
      try {
        const worker = new Worker(new URL('./codec-worker.ts', import.meta.url), { type: 'module' });
        return await CodecWorker.start(worker, { weights, maxFrames: CODEC_GROUP, kernel: defaultInt8Kernel() }, died);
      } catch (err) {
        inPlace('codec', err);
      }
      return new LocalCodec(MossDecoder.from(await source.read('codec', codecOf), CODEC_GROUP));
    };
    const [prefill, codec] = await Promise.allSettled([startPrefill(), startCodec()]);
    if (prefill.status === 'rejected' || codec.status === 'rejected') {
      // The one that started would hold its memory through the next try: stop it.
      for (const r of [prefill, codec]) if (r.status === 'fulfilled') r.value.dispose();
      throw prefill.status === 'rejected' ? prefill.reason : (codec as PromiseRejectedResult).reason;
    }
    post({ type: 'ready' });
    void source.tidy();
    return { g2p, heads, arena, prefill: prefill.value, backbone, acoustic, codec: codec.value };
  })().catch((err: unknown) => {
    model = null; // tried again next time (e.g. back online)
    const message = err instanceof Error ? err.message : String(err);
    // The browser would not give the memory: say what helps.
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
const NVQ = config.n_vq;
const VA = config.audio_vocab_size;

/** Where a sentence's time goes: a stopwatch adding each lap to one of SpeechStats' totals. */
class Laps {
  readonly stats: SpeechStats = { ms: 0, idleMs: 0, firstAudioMs: 0, frames: 0, maxFrames: 0, prefillMs: 0, prefillWorkMs: 0, acousticMs: 0, logitsMs: 0, backboneMs: 0, codecMs: 0 };
  private readonly start = performance.now();
  private last = this.start;

  lap(key: 'prefillMs' | 'acousticMs' | 'logitsMs' | 'backboneMs'): void {
    const now = performance.now();
    this.stats[key] += now - this.last;
    this.last = now;
  }

  /** Starts the next lap without counting this one (the codec's time is counted apart). */
  skip(): void {
    this.last = performance.now();
  }

  audio(): void {
    this.stats.firstAudioMs ||= performance.now() - this.start;
  }

  done(): SpeechStats {
    this.stats.ms = performance.now() - this.start;
    return this.stats;
  }
}

// ── In step with playback ─────────────────────────────────────────────────────────────

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * The work between a chunk's last frame and the next chunk's first audio, in seconds (its
 * prompt read, if that is done here; its first frames; their decoding), as last measured: a
 * sentence generated in step with its playback keeps this in hand on top of its lead, so
 * that the lead is still there when the next chunk's audio comes.
 */
let chunkGap = 0;

/**
 * A sentence generated in step with its playback (Request.lead). Speech plays in real time
 * from its first piece of audio, so frames further than the lead ahead of that are not
 * needed yet. Generating them at once keeps the cores at full speed for audio that plays
 * much later, or never if the listener stops; waiting, a frame at a time, spreads the same
 * work over the time the speech takes to play: on a phone the cores stay cooler, and the
 * work costs less energy (measured: ~15% less in Chrome on an M4, in bursts of seconds
 * nothing less). A device slower than speech never gets ahead, and never waits.
 */
class Pace {
  /** performance.now() of the sentence's first audio: where its playback starts. */
  private from = 0;
  /** Seconds of speech generated so far: frames, and the pauses between chunks. */
  private generated = 0;
  /** Time waited, ms (SpeechStats.idleMs). */
  idleMs = 0;

  constructor(readonly lead: number) {}

  /** A piece of audio went out. */
  heard(): void {
    this.from ||= performance.now();
  }

  /** `seconds` more of speech are generated. */
  add(seconds: number): void {
    this.generated += seconds;
  }

  /** Waits while the next frame would be further ahead than wanted; true if it waited. */
  async wait(check: () => void): Promise<boolean> {
    const ahead = () => (this.generated - this.lead - chunkGap) * 1000 - (performance.now() - this.from);
    if (!this.from || ahead() <= 0) return false;
    const t = performance.now();
    try {
      // In steps: a cancel is seen within a fifth of a second.
      for (let ms = ahead(); ms > 0; ms = ahead()) {
        await sleep(Math.min(ms, 200));
        check();
      }
    } finally {
      this.idleMs += performance.now() - t;
    }
    return true;
  }
}

/** Each chunk's audio is a stream of the codec's: decoded from a fresh state. */
let codecStreams = 0;

/**
 * A sentence's audio, in order: the codec's results and the joiner's chunk boundaries, each
 * run once the ones before it have. The codec in its own worker decodes behind the
 * generation, which goes on meanwhile, to the next chunk too.
 */
class AudioQueue {
  private chain: Promise<void> = Promise.resolve();
  /** Decodes asked and not back yet. */
  outstanding = 0;

  /** `step` once all before it have run. */
  then(step: () => void | Promise<void>): void {
    this.chain = this.chain.then(step);
    this.chain.catch(() => undefined); // seen by done()
  }

  /** A decode asked of the codec: its audio goes to `onAudio` in turn. */
  decoded(result: Promise<Decoded>, onAudio: (d: Decoded) => void): void {
    this.outstanding++;
    result.catch(() => undefined); // seen in turn
    this.then(async () => {
      const d = await result;
      this.outstanding--;
      onAudio(d);
    });
  }

  /** Everything queued so far has run (rejects if a step failed). */
  done(): Promise<void> {
    return this.chain;
  }
}

/** Lets queued events (the codec worker's audio) be handled: the frame loop never waits otherwise. */
const yieldChannel = new MessageChannel();
const yielded: Array<() => void> = [];
yieldChannel.port1.onmessage = () => yielded.shift()?.();
const yieldToEvents = () =>
  new Promise<void>((resolve) => {
    yielded.push(resolve);
    yieldChannel.port2.postMessage(null);
  });

/** A chunk's prompt, given to the prefill. */
interface Prompt {
  prefilled: Promise<Prefilled>;
  /** Most frames of its audio (12.5 a second). */
  maxFrames: number;
  /** The pause before it. */
  pause: number;
}

/** Audio of one chunk from its prompt `p`, handed to `onAudio` as it is decoded. */
async function generate(
  m: Model,
  voice: ReturnType<typeof voiceFor>,
  p: Prompt,
  check: () => void,
  laps: Laps,
  queue: AudioQueue,
  onAudio: (audio: Float32Array) => void,
  pace: Pace | null,
): Promise<void> {
  const { embedder } = voice;
  const { maxFrames } = p;
  const pre = await p.prefilled.catch((err: unknown) => {
    check(); // given up because the sentence was cancelled: that, not the read's error
    throw err;
  });
  check();
  // Read in the prefill's worker: its cache comes over (else it is in place already).
  if (pre.keys && pre.values) m.backbone.start(pre.keys, pre.values, pre.length);
  const h = pre.hidden;
  laps.stats.prefillWorkMs += pre.ms;
  laps.lap('prefillMs');

  const hist = Array.from({ length: NVQ }, () => new RepetitionWindow(SAMPLING.repetitionWindow));
  const logits = new Float32Array(VA);
  const textLogits = new Float32Array(config.text_vocab_size);
  const sgs = config.speech_generation_start_token_id;
  const startEmb = m.heads.textEmb.subarray(sgs * H, (sgs + 1) * H);

  const tok = new Float32Array(2 * H);
  const hid = new Float32Array(2 * H);
  const slot = new Float32Array(H);
  const code = new Float32Array(H);
  // Groups of frames go to the codec. In its own worker it decodes while the next frames are
  // generated, and the audio comes back in order; in this one, it decodes in between.
  const stream = ++codecStreams;
  let pending: number[][] = [];
  let groups = 0;
  const decodePending = async () => {
    queue.decoded(m.codec.decode(stream, Int32Array.from(pending.flat())), ({ audio, ms }) => {
      laps.stats.codecMs += ms;
      onAudio(audio);
    });
    pending = [];
    groups++;
    if (!m.codec.parallel) {
      await queue.done();
      laps.skip();
    }
  };

  for (let f = 0; f < maxFrames; f++) {
    check();
    // In step with the playback: not further ahead of it than asked.
    if (pace && (await pace.wait(check))) laps.skip();
    // Audio decoded meanwhile goes on to the page now, not at the end of the chunk.
    if (queue.outstanding) await yieldToEvents();
    // One frame: the acoustic decoder reads the backbone's state plus <speech start>, then
    // feeds back each code it picks; 16 codes, one per codebook.
    tok.set(h, 0);
    tok.set(startEmb, H);
    m.acoustic.reset();
    m.acoustic.run(tok, 2, hid);
    laps.lap('acousticMs');
    const slot0 = hid.slice(0, H);
    const codes: number[] = new Array(NVQ);
    m.arena.matvec8(m.heads.audioEmb, 0, VA, H, hid, H, logits);
    codes[0] = sample(logits, hist[0], SAMPLING);
    hist[0].add(codes[0]);
    laps.lap('logitsMs');
    for (let ch = 1; ch < NVQ; ch++) {
      const e = (ch - 1) * VA + codes[ch - 1];
      m.heads.audioEmb.get(e, code);
      m.acoustic.run(code, 1, hid);
      laps.lap('acousticMs');
      m.arena.matvec8(m.heads.audioEmb, ch * VA, VA, H, hid, 0, logits);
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
    pace?.add(1 / FRAME_RATE);
    laps.lap('logitsMs');

    if (!eos) {
      embedder.row(sgs, codes, slot, 0);
      m.backbone.step(slot, h);
      laps.lap('backboneMs');
    }
    // A smaller first group: the chunk's first audio sooner.
    if (pending.length >= (groups ? CODEC_GROUP : FIRST_GROUP) || eos) await decodePending();
    if (eos) break;
  }
  if (pending.length) await decodePending();
}

/**
 * A sentence, like the server's /v1/audio/speech: chunks joined by their pauses, handed to
 * `emit` piece by piece (~0.8 s each) as they are generated. `estimate` gets its likely and
 * longest length first, in seconds. With `pace`, in step with its playback.
 */
async function speak(
  m: Model,
  text: string,
  voiceName: string,
  check: () => void,
  laps: Laps,
  emit: (audio: Float32Array) => void,
  estimate: (seconds: number, maxSeconds: number) => void,
  pace: Pace | null,
): Promise<void> {
  const voice = voiceFor(m, voiceName);
  const [chunks, gaps] = normalizeToChunks(text, m.g2p);
  const joiner = new ChunkJoiner(SAMPLE_RATE, emit);
  const queue = new AudioQueue();
  // The chunks with something to say, phonemized up front (a few ms each): the sentence's
  // length is known within bounds before its first audio (a player buffers by it).
  const parts = chunks.flatMap((chunk, i) => {
    const phonemes = phonemize(chunk, m.g2p);
    const ids = tokenizer.encode(phonemes);
    const maxFrames = Math.min(MAX_FRAMES, maxExpectedFrames(phonemes));
    return ids.length ? [{ ids, pause: GAP_SILENCE[gaps[i - 1] ?? 'sentence'], maxFrames, syllables: syllableCount(phonemes) }] : [];
  });
  laps.stats.maxFrames = parts.reduce((n, p) => n + p.maxFrames, 0);
  const pauses = parts.reduce((s, p, i) => s + (i ? p.pause : 0), 0);
  estimate(
    pauses + parts.reduce((s, p) => s + Math.min(p.maxFrames / FRAME_RATE, p.syllables / SYLLABLES_PER_SECOND), 0),
    pauses + laps.stats.maxFrames / FRAME_RATE,
  );
  let at = 0;
  /** The next chunk's prompt, given to the prefill. */
  const nextPrompt = (): Prompt | null => {
    const part = parts[at++];
    if (!part) return null;
    const prompt = voice.embedder.prompt(part.ids, voice.codes);
    const prefilled = m.prefill.run(prompt.data, prompt.length);
    prefilled.catch(() => undefined); // seen in turn (or not at all, if cancelled before)
    return { prefilled, pause: part.pause, maxFrames: part.maxFrames };
  };
  const started = performance.now();
  /** When the chunk before was generated, and the time waited for the playback by then (0: no chunk before). */
  let generatedAt = 0;
  let idleThen = 0;
  let next = nextPrompt();
  while (next) {
    const p = next;
    const [since, idle, between] = [generatedAt || started, idleThen, generatedAt > 0];
    let heard = false;
    const onAudio = (audio: Float32Array) => {
      // The work a chunk's start took (the waits for the playback are not work). The first
      // chunk's counts until one between two chunks is measured: at most what that takes.
      if (!heard && (between || !chunkGap)) chunkGap = (performance.now() - since - ((pace?.idleMs ?? 0) - idle)) / 1000;
      heard = true;
      joiner.push(audio);
    };
    queue.then(() => joiner.startChunk(p.pause));
    if (generatedAt) pace?.add(p.pause);
    // In its own worker, the prefill reads the next chunk's prompt while this one is generated.
    if (m.prefill.parallel) next = nextPrompt();
    await generate(m, voice, p, check, laps, queue, onAudio, pace);
    generatedAt = performance.now();
    idleThen = pace?.idleMs ?? 0;
    // Here, it reads it while the codec finishes this one.
    if (!m.prefill.parallel) next = nextPrompt();
    queue.then(() => joiner.endChunk());
  }
  await queue.done();
  laps.skip();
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
    if (current?.id === msg.id) {
      currentCancelled = true; // stops at the next frame
      // And the prompt being read for it (its next chunk's) at the next layer, not at its end.
      void model?.then((m) => m.prefill.cancel()).catch(() => undefined);
    }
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
      const pace = req.lead !== undefined && req.lead >= 0 ? new Pace(req.lead) : null;
      try {
        // Pieces are copied, not transferred: the joiner still reads them.
        await speak(
          m,
          req.text,
          req.voice,
          check,
          laps,
          (audio) => {
            laps.audio();
            pace?.heard();
            post({ type: 'audio', id: req.id, audio });
          },
          (seconds, maxSeconds) => post({ type: 'estimate', id: req.id, seconds, maxSeconds, lead: pace?.lead }),
          pace,
        );
      } catch (err) {
        m.prefill.cancel(); // the next chunk's prompt is not needed any more
        throw err;
      }
      laps.stats.idleMs = pace?.idleMs ?? 0;
      post({ type: 'done', id: req.id, sampleRate: SAMPLE_RATE, stats: laps.done() });
    } catch (err) {
      if (!(err instanceof Cancelled)) post({ type: 'error', id: req.id, message: err instanceof Error ? err.message : String(err) });
    }
  }
  current = null;
}
