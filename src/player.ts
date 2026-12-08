// Playing a sentence while it is generated (SynthesizeOptions.onAudio), without gaps where
// the device generates slower than speech plays.
//
// Where speech comes at a rate r (seconds of audio per second) below 1, playing the rest R
// of it straight through needs R·(1/r − 1) seconds held before starting: the player measures
// r as the pieces come, estimates R from the sentence's estimated length (onEstimate), and
// holds back that much (then plays everything at once when the sentence is complete). The
// pieces come in bursts (a piece every 0.8 s of audio, later at a chunk's start), so it also
// holds the wait for the next piece: well above real time that is the first piece itself.
// If it runs dry anyway (the rate dropped, the voice speaks slower than estimated), it holds
// back again, by the new numbers.
//
// Between sentences it lets the audio output rest: a running AudioContext keeps the device's
// audio hardware and a real-time thread awake even in silence, so the player suspends its
// context a moment after the last audio and resumes it at the next piece.

import type { SpeechEstimate } from './tts';

export interface StreamPlayerOptions {
  /** Plays through this context (default: one of its own, made by unlock()). */
  context?: AudioContext;
  /** Seconds held at least before playing starts (default 0.15). */
  minLead?: number;
  /** Told when the player starts holding audio back (true) and when it plays again (false). */
  onBuffering?: (buffering: boolean) => void;
  /**
   * Seconds of silence after which the player suspends its AudioContext, so that the device's
   * audio output powers down while nothing plays; the next piece resumes it. Default: 2 for a
   * context of its own, `false` (never) for a `context` of yours, which may play other things.
   */
  suspendAfter?: number | false;
}

/** Margin over the estimated length: slower voices take up to ~1.35× the estimate. */
const SLOW_VOICE = 1.35;
/** Margin over the measured rate's prediction. */
const SAFETY = 1.15;
/**
 * A generation in step with playback (estimate.lead) may wait once it is that far ahead; its
 * frames not decoded yet (a piece and its decoding) count there and not here: within this
 * much of the lead, a piece may have been waited for, and says nothing of the device's speed.
 */
const PACED_WITHIN = 1.2;

export class StreamPlayer {
  private ctx: AudioContext | null;
  private readonly minLead: number;
  private readonly suspendAfter: number | false;
  private resting: ReturnType<typeof setTimeout> | null = null;
  private readonly onBuffering?: (buffering: boolean) => void;
  private readonly sources = new Set<AudioBufferSourceNode>();
  private held: AudioBuffer[] = [];
  private heldSeconds = 0;
  /** Context time at which the scheduled audio ends. */
  private until = 0;
  private playing = false;
  private buffering = false;
  private complete = false;
  /** Between start() and end() or stop(): more audio is coming, the context stays awake for it. */
  private underway = false;
  /** performance.now() of the sentence's first piece. */
  private firstAt = 0;
  private pieces = 0;
  /** Seconds of the sentence received so far, and of its first piece. */
  private received = 0;
  private first = 0;
  /** The sentence's rate while the generation cannot have waited for the playback (see PACED_WITHIN), or 0. */
  private ownRate = 0;
  /** The last sentence's rate (seconds of audio a second), for the next one's start. */
  private lastRate = 0;
  private estimate: SpeechEstimate | null = null;

  constructor(options: StreamPlayerOptions = {}) {
    this.ctx = options.context ?? null;
    this.minLead = options.minLead ?? 0.15;
    this.suspendAfter = options.suspendAfter ?? (options.context ? false : 2);
    this.onBuffering = options.onBuffering;
  }

  /** Call from a click or a key press: browsers (iOS Safari especially) start audio only on a user gesture. */
  unlock(): void {
    this.ctx ??= ownContext();
    this.wake();
    this.rest();
  }

  /** A new sentence: what was playing stops. `estimate`: its length, if known yet (or later: expect()). */
  start(estimate?: SpeechEstimate): void {
    this.stop();
    this.estimate = estimate ?? null;
    this.underway = true;
    this.rest();
  }

  /** The sentence's estimated length (SynthesizeOptions.onEstimate). */
  expect(estimate: SpeechEstimate): void {
    this.estimate = estimate;
  }

  /** The sentence's next piece of audio (SynthesizeOptions.onAudio). */
  push(samples: Float32Array, sampleRate = 48000): void {
    const ctx = this.ctx;
    if (!ctx) throw new Error('StreamPlayer: call unlock() first (on a user gesture)');
    const buffer = ctx.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples as Float32Array<ArrayBuffer>, 0);
    const now = performance.now();
    if (!this.pieces) {
      this.firstAt = now;
      this.first = buffer.duration;
    } else {
      // This piece tells the device's speed unless it may have been waited for (realtime).
      const elapsed = (now - this.firstAt) / 1000;
      const lead = this.estimate?.lead;
      if (elapsed > 0 && (lead === undefined || this.received - elapsed <= lead - PACED_WITHIN)) this.ownRate = (this.received + buffer.duration - this.first) / elapsed;
    }
    this.pieces++;
    this.received += buffer.duration;
    this.held.push(buffer);
    this.heldSeconds += buffer.duration;
    this.pump();
  }

  /** The sentence is complete: what is held back plays now. */
  end(): void {
    this.complete = true;
    this.underway = false;
    // In step with playback, the pieces came at the playback's rate: the device's is that of the first ones.
    const rate = this.estimate?.lead === undefined ? this.rate() : this.ownRate;
    if (rate) this.lastRate = rate;
    this.pump();
  }

  /** Stops playing and forgets the sentence. */
  stop(): void {
    for (const s of this.sources) s.stop();
    this.sources.clear();
    this.held = [];
    this.heldSeconds = 0;
    this.until = 0;
    this.playing = false;
    this.complete = false;
    this.underway = false;
    this.firstAt = 0;
    this.pieces = 0;
    this.received = 0;
    this.first = 0;
    this.ownRate = 0;
    this.estimate = null;
    this.setBuffering(false);
    this.rest();
  }

  /** Seconds of audio a second since the first piece (which came after the prompt was read), or 0. */
  private rate(): number {
    const elapsed = (performance.now() - this.firstAt) / 1000;
    return this.pieces < 2 || elapsed <= 0 ? 0 : (this.received - this.first) / elapsed;
  }

  /** Seconds to hold before playing on: enough for the rest to come in time at the measured rate. */
  private lead(): number {
    // Before a second piece, the last sentence's rate (none: wait for it).
    const rate = this.rate() || this.lastRate;
    if (!rate) return Infinity;
    // The wait for the next piece, in seconds of playing (pieces are ~0.8 s).
    const piece = this.pieces > 1 ? (this.received - this.first) / (this.pieces - 1) : 0.8;
    const burst = piece / rate;
    if (rate >= 1) return Math.max(this.minLead, burst);
    const e = this.estimate;
    const likely = e ? Math.min(e.seconds * SLOW_VOICE, e.maxSeconds) : 2 * this.received;
    const rest = Math.max(likely - this.received, 0.1 * likely);
    return Math.max(this.minLead, rest * (1 / rate - 1) * SAFETY + burst);
  }

  private pump(): void {
    const ctx = this.ctx!;
    const now = ctx.currentTime;
    if (this.playing && this.until < now) this.playing = false; // ran dry: hold back again
    if (!this.playing) {
      if (!this.complete && this.heldSeconds < this.lead()) {
        if (this.pieces > 1 || this.until) this.setBuffering(true);
        return;
      }
      this.playing = true;
      this.until = now + 0.05;
      this.setBuffering(false);
    }
    for (const buffer of this.held) {
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
      source.start(this.until);
      source.onended = () => this.sources.delete(source);
      this.sources.add(source);
      this.until += buffer.duration;
    }
    this.held = [];
    this.heldSeconds = 0;
    this.wake();
    this.rest();
  }

  /** The context runs again (it stood still while suspended: what was scheduled plays from now). */
  private wake(): void {
    const ctx = this.ctx;
    if (ctx && ctx.state !== 'running' && ctx.state !== 'closed') void ctx.resume().catch(() => undefined);
  }

  /**
   * Suspends the context once nothing has played for `suspendAfter` seconds; not in the middle
   * of a sentence (its next piece may be long in coming on a slow device, and would then find
   * the context asleep).
   */
  private rest(): void {
    const ctx = this.ctx;
    if (this.resting !== null) clearTimeout(this.resting);
    this.resting = null;
    if (!ctx || this.suspendAfter === false || this.underway) return;
    const quiet = Math.max(0, this.until - ctx.currentTime) + this.suspendAfter;
    this.resting = setTimeout(() => {
      this.resting = null;
      // Audio scheduled meanwhile set a new time; nothing to do unless all has played.
      if (this.until <= ctx.currentTime && ctx.state === 'running') void ctx.suspend().catch(() => undefined);
    }, quiet * 1000);
  }

  private setBuffering(b: boolean): void {
    if (b === this.buffering) return;
    this.buffering = b;
    this.onBuffering?.(b);
  }
}

/**
 * The player's own context. `latencyHint: 'playback'`: speech needs no low latency, and the
 * browser then hands the output larger buffers, less often (the setting that uses least power).
 */
function ownContext(): AudioContext {
  try {
    return new AudioContext({ latencyHint: 'playback' });
  } catch {
    return new AudioContext(); // an old browser that takes no options
  }
}
