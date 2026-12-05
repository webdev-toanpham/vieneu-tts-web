import { afterEach, describe, expect, it, vi } from 'vitest';
import { StreamPlayer } from '../src/player';

/** An AudioContext whose clock is `clock.t` (seconds), recording when each buffer starts. */
function fakeContext(clock: { t: number }) {
  const starts: Array<{ at: number; duration: number }> = [];
  const ctx = {
    get currentTime() {
      return clock.t;
    },
    destination: {},
    resume: async () => undefined,
    createBuffer: (_channels: number, length: number, rate: number) => ({ duration: length / rate, copyToChannel() {} }),
    createBufferSource() {
      const source = {
        buffer: null as { duration: number } | null,
        onended: null,
        connect() {},
        start: (at: number) => starts.push({ at, duration: source.buffer!.duration }),
        stop() {},
      };
      return source;
    },
  };
  return { ctx: ctx as unknown as AudioContext, starts };
}

/** Plays a sentence of `pieces` pieces of 0.8 s (the first 0.32 s, after `first` s) that come at `rate` × real time. */
function play(player: StreamPlayer, clock: { t: number }, rate: number, pieces: number, first = 1, late: Record<number, number> = {}) {
  clock.t = first;
  for (let i = 0; i < pieces; i++) {
    const seconds = i === 0 ? 0.32 : 0.8;
    if (i) clock.t += seconds / rate + (late[i] ?? 0);
    player.push(new Float32Array(Math.round(seconds * 48000)));
  }
  player.end();
}

/** The gaps in the playback once it started (seconds of silence between pieces). */
const gaps = (starts: Array<{ at: number; duration: number }>) => starts.slice(1).map((s, i) => +(s.at - (starts[i].at + starts[i].duration)).toFixed(6));

describe('StreamPlayer', () => {
  afterEach(() => vi.restoreAllMocks());

  const setup = () => {
    const clock = { t: 0 };
    vi.spyOn(performance, 'now').mockImplementation(() => clock.t * 1000);
    const { ctx, starts } = fakeContext(clock);
    const buffering: boolean[] = [];
    const player = new StreamPlayer({ context: ctx, onBuffering: (b) => buffering.push(b) });
    return { clock, starts, buffering, player };
  };

  it('starts at once where speech comes faster than it plays', () => {
    const { clock, starts, buffering, player } = setup();
    player.start({ seconds: 10, maxSeconds: 24 });
    play(player, clock, 5, 13);
    expect(starts).toHaveLength(13);
    expect(starts[0].at).toBeLessThan(1 + 0.8 / 5 + 0.1); // after the second piece
    expect(gaps(starts).every((g) => g === 0)).toBe(true);
    expect(buffering).toEqual([]);
  });

  it('holds back enough, once, where speech comes slower than it plays', () => {
    for (const rate of [0.9, 0.6, 0.4]) {
      const { clock, starts, buffering, player } = setup();
      player.start({ seconds: 10, maxSeconds: 24 });
      play(player, clock, rate, 14); // 10.7 s of speech
      expect(starts).toHaveLength(14);
      // no gap once it plays: the rest came in time
      expect(gaps(starts).every((g) => g === 0)).toBe(true);
      // and it did not wait for the whole sentence
      expect(starts[0].at).toBeLessThan(clock.t);
      expect(buffering[0]).toBe(true);
      expect(buffering.filter((b) => b)).toHaveLength(1);
    }
  });

  it('allows for a piece coming late near real time (a chunk starting)', () => {
    const { clock, starts, player } = setup();
    player.start({ seconds: 10, maxSeconds: 24 });
    play(player, clock, 1.05, 14, 1, { 7: 0.4 }); // as measured at 8× slowdown (worker mode)
    expect(gaps(starts).every((g) => g === 0)).toBe(true);
  });

  it('holds back again if it runs dry, and starts the next sentence at the last one’s rate', () => {
    const { clock, starts, player } = setup();
    // estimated far too short: it runs dry, then holds back by the measured rate
    player.start({ seconds: 2, maxSeconds: 3 });
    play(player, clock, 0.5, 20);
    expect(starts).toHaveLength(20);
    expect(gaps(starts).filter((g) => g > 0).length).toBeGreaterThanOrEqual(1);
    // the next sentence: slow from its first piece, so it does not start on it
    starts.length = 0;
    player.start({ seconds: 10, maxSeconds: 24 });
    clock.t += 1;
    player.push(new Float32Array(Math.round(0.32 * 48000)));
    expect(starts).toHaveLength(0);
  });

  it('plays what it holds when the sentence ends, and nothing after stop()', () => {
    const { clock, starts, player } = setup();
    player.start({ seconds: 30, maxSeconds: 60 });
    clock.t = 1;
    player.push(new Float32Array(16000));
    expect(starts).toHaveLength(0);
    player.end();
    expect(starts).toHaveLength(1);
    player.start();
    player.push(new Float32Array(16000));
    player.stop();
    player.end();
    expect(starts).toHaveLength(1);
  });
});
