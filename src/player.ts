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

import type { SpeechEstimate } from './tts';

export interface StreamPlayerOptions {
  /** Plays through this context (default: one of its own, made by unlock()). */
  context?: AudioContext;
  /** Seconds held at least before playing starts (default 0.15). */
  minLead?: number;
  /** Told when the player starts holding audio back (true) and when it plays again (false). */
  onBuffering?: (buffering: boolean) => void;
}

/** Margin over the estimated length: slower voices take up to ~1.35× the estimate. */
const SLOW_VOICE = 1.35;
/** Margin over the measured rate's prediction. */
const SAFETY = 1.15;

export class StreamPlayer {
  private ctx: AudioContext | null;
  private readonly minLead: number;
  private readonly onBuffering?: (buffering: boolean) => void;
  private readonly sources = new Set<AudioBufferSourceNode>();
  private held: AudioBuffer[] = [];
  private heldSeconds = 0;
  /** Context time at which the scheduled audio ends. */
  private until = 0;
  private playing = false;
  private buffering = false;
  private complete = false;
  /** performance.now() of the sentence's first piece. */
  private firstAt = 0;
  private pieces = 0;
  /** Seconds of the sentence received so far, and of its first piece. */
  private received = 0;
  private first = 0;
  /** The last sentence's rate (seconds of audio a second), for the next one's start. */
  private lastRate = 0;
  private estimate: SpeechEstimate | null = null;

  constructor(options: StreamPlayerOptions = {}) {
    this.ctx = options.context ?? null;
    this.minLead = options.minLead ?? 0.15;
    this.onBuffering = options.onBuffering;
  }

  /** Call from a click or a key press: browsers (iOS Safari especially) start audio only on a user gesture. */
  unlock(): void {
    this.ctx ??= new AudioContext();
    void this.ctx.resume();
  }

  /** A new sentence: what was playing stops. `estimate`: its length, if known yet (or later: expect()). */
  start(estimate?: SpeechEstimate): void {
    this.stop();
    this.estimate = estimate ?? null;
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
    if (!this.pieces) {
      this.firstAt = performance.now();
      this.first = buffer.duration;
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
    const rate = this.rate();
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
    this.firstAt = 0;
    this.pieces = 0;
    this.received = 0;
    this.first = 0;
    this.estimate = null;
    this.setBuffering(false);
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
  }

  private setBuffering(b: boolean): void {
    if (b === this.buffering) return;
    this.buffering = b;
    this.onBuffering?.(b);
  }
}
