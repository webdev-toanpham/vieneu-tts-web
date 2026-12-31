// Benchmark page (bench.html): how fast this device generates speech, and where the time
// goes, for a few thread counts. Open it on the phone to test; results can be copied.
//
// Each run happens in a freshly loaded page, so no earlier model is still in memory, and
// results are kept in localStorage: when a phone kills the page (out of memory), the run
// shows as crashed rather than taking the earlier results with it.
//   ?threads=2&length=medium   preselect      &run   run once on load
//   ?pack=URL    the model pack from there (default: model/ next to the page); ?pack=0: no pack,
//                the models' own files (twice the download)
//   ?local       the models' own files from /models/ (copies in demo/public/models/), not cached
//   ?cache=name  downloads kept in Cache API bucket bench-<name> (with ?local: kept at all)
//   ?prefill=worker|local   where the prompts are read (default: by the device's memory)
//   ?relaxed=0   the plain kernels, as in browsers without relaxed SIMD
//   ?kernel=dot16|extmul|extmul2|rdot7|rdot8   that int8 kernel, if it runs here (default: the fastest), to compare
//   ?realtime    in step with playback (SynthesizeOptions.realtime), as a page playing the speech asks
//   ?minutes=10  a battery test: sentence after sentence until that many minutes of speech, each
//                given the time it takes to play. Note the battery before and after (Chrome
//                reads it itself), with and without ?realtime.
//   ?report=URL  each result, and each line of the log, is also POSTed there (a collector on the
//                computer, for a phone's)
import { MODEL_FILES, VieneuTTS, supportIssue, type ModelFileName, type SpeechStats } from '../src/index';
import { RELAXED_SIMD, bestInt8Kernel, type Int8Kernel } from '../src/simd';
import { isolate } from './isolate';

// Before anything else: on the first visit to a host without the isolation headers, the page loads again.
await isolate();

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const out = $<HTMLPreElement>('out');
const rows = $<HTMLTableSectionElement>('rows');
const run = $<HTMLButtonElement>('run');
const threadsSelect = $<HTMLSelectElement>('threads');
const lengthSelect = $<HTMLSelectElement>('length');
const minutesSelect = $<HTMLSelectElement>('minutes');
const realtimeBox = $<HTMLInputElement>('realtime');
const params = new URLSearchParams(location.search);
const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

const TEXTS: Record<string, string> = {
  short: 'Xin chào các bạn, hôm nay trời đẹp quá.',
  medium: 'Buổi sáng hôm ấy, sương mù phủ kín cả thung lũng. Hẹn gặp lúc 7h30 ngày 12/03/2025 tại TP.HCM, giá chỉ 1.500.000đ.',
  long:
    'Buổi sáng hôm ấy, sương mù phủ kín cả thung lũng. Những con đường nhỏ dẫn lên núi trở nên ẩm ướt và trơn trượt, nhưng người dân trong làng vẫn dậy từ rất sớm để chuẩn bị cho phiên chợ đầu tháng. ' +
    'Bà cụ bán rau ngồi ở góc chợ, tay thoăn thoắt bó từng mớ rau muống, miệng không ngớt chào mời khách qua đường. Bọn trẻ con chạy nhảy khắp nơi, tiếng cười vang cả một góc trời.',
};

interface Config {
  threads: string;
  length: string;
  /** In step with playback. */
  realtime: boolean;
  /** Minutes of speech of a battery test (0: one sentence, timed). */
  minutes: number;
}
type Result = Config & Record<string, unknown>;

// ── Kept across page loads ────────────────────────────────────────────────────────────

const KEY = 'vieneu-bench';
interface Saved {
  results: Result[];
  /** The run in progress: still here on load means the page died during it. */
  running?: Config;
  log: string[];
}
function load(): Saved {
  try {
    return { results: [], log: [], ...JSON.parse(localStorage.getItem(KEY) ?? '{}') } as Saved;
  } catch {
    return { results: [], log: [] };
  }
}
function save(s: Saved): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    // private mode: results last as long as the page
  }
}
const saved = load();

const log = (s: string) => {
  out.textContent += s + '\n';
  saved.log = [...saved.log, s].slice(-200);
  save(saved);
  // To the collector too, line by line: what a page that dies or hangs got to.
  const report = params.get('report');
  if (report) navigator.sendBeacon(report, JSON.stringify({ log: s }));
};

const kernel = (['dot16', 'extmul', 'extmul2', 'rdot7', 'rdot8'] as const).find((k) => k === params.get('kernel')) as Int8Kernel | undefined;
const info = {
  ua: navigator.userAgent,
  cores: navigator.hardwareConcurrency,
  memoryGB: (navigator as { deviceMemory?: number }).deviceMemory,
  issue: supportIssue(),
  isolated: crossOriginIsolated,
  relaxedSimd: RELAXED_SIMD,
  int8Kernel: bestInt8Kernel(params.get('relaxed') !== '0'),
};

function addRow(r: Result) {
  const f = r.frameMs as Record<string, number> | undefined;
  const b = r.battery as { from: number; to: number; charging: boolean } | undefined;
  const what = `${r.length}${r.realtime ? ', theo nhịp phát' : ''}`;
  const cells = r.error
    ? [r.threads, what, '–', '–', String(r.error), '–', '–']
    : r.minutes
      ? [r.threads, what, r.rtf, '–', `${r.speechMin} phút giọng trong ${r.wallMin} phút` + (b ? `; pin ${Math.round(b.from * 100)}% → ${Math.round(b.to * 100)}%${b.charging ? ' (đang sạc!)' : ''}` : ''), r.cpu ?? '–', '–']
      : [r.threads, what, r.rtf, `${((r.firstAudioMs as number) / 1000).toFixed(1)} s`, `${f?.acoustic} / ${f?.logits} / ${f?.backbone} / ${f?.codec}`, r.cpu ?? '–', r.memoryMB ?? '–'];
  const tr = rows.insertRow();
  for (const c of cells) tr.insertCell().textContent = String(c);
}

out.textContent = saved.log.join('\n') + (saved.log.length ? '\n' : '');
if (saved.running) {
  saved.results.push({ ...saved.running, error: 'crash: trang bị tải lại giữa chừng (hết bộ nhớ?)' });
  saved.running = undefined;
  save(saved);
}
for (const r of saved.results) addRow(r);

// ── One run ───────────────────────────────────────────────────────────────────────────

/** Memory of the page and its workers (Chrome only, cross-origin isolated); given up after 3 s. */
async function memoryMB(): Promise<number | undefined> {
  const measure = (performance as { measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }> }).measureUserAgentSpecificMemory;
  if (!measure) return undefined;
  const timeout = new Promise<undefined>((resolve) => setTimeout(resolve, 3000));
  try {
    const r = await Promise.race([measure.call(performance), timeout]);
    return r && r.bytes > 50e6 ? Math.round(r.bytes / 1e6) : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Seconds of processor time (all threads) a sentence took, at most: the frames' thread, the
 * codec's, and the prompts' threads (which wait for one another at times). What the battery
 * pays for, with the screen.
 */
function cpuSeconds(stats: SpeechStats, threads: number | undefined): number {
  const coarse = matchMedia('(pointer: coarse)').matches;
  const prompts = crossOriginIsolated ? (threads ?? (coarse ? 2 : Math.min(4, (navigator.hardwareConcurrency || 2) - 1))) : 1;
  return (stats.acousticMs + stats.logitsMs + stats.backboneMs + stats.codecMs + stats.prefillWorkMs * prompts) / 1000;
}

interface Battery {
  level: number;
  charging: boolean;
}

/**
 * The battery test: `text` again and again until `minutes` of speech, each sentence given
 * the time it takes to play before the next (as a page reading aloud). Keeps the screen on.
 */
async function soak(tts: VieneuTTS, text: string, config: Config, threads: number | undefined): Promise<Result> {
  const nav = navigator as Navigator & { getBattery?: () => Promise<Battery>; wakeLock?: { request(type: 'screen'): Promise<{ release(): Promise<void> }> } };
  const battery = await nav.getBattery?.().catch(() => undefined);
  const from = battery?.level;
  const lock = await nav.wakeLock?.request('screen').catch(() => undefined);
  const t0 = performance.now();
  let [speech, work, cpu, sentences] = [0, 0, 0, 0];
  try {
    while (speech < config.minutes * 60) {
      let first = 0;
      const { audio, sampleRate, stats } = await tts.synthesize(text, { realtime: config.realtime, onAudio: () => (first ||= performance.now()) });
      const seconds = audio.length / sampleRate;
      await sleep(Math.max(0, first + seconds * 1000 - performance.now()));
      speech += seconds;
      work += (stats.ms - stats.idleMs) / 1000;
      cpu += cpuSeconds(stats, threads);
      sentences++;
      run.textContent = `Pin: ${(speech / 60).toFixed(1)}/${config.minutes} phút`;
    }
  } finally {
    await lock?.release().catch(() => undefined);
  }
  return {
    ...config,
    sentences,
    speechMin: +(speech / 60).toFixed(1),
    wallMin: +((performance.now() - t0) / 60000).toFixed(1),
    rtf: +(work / speech).toFixed(2),
    cpu: +(cpu / speech).toFixed(2),
    battery: battery && from !== undefined ? { from, to: battery.level, charging: battery.charging } : undefined,
  };
}

async function bench(config: Config): Promise<Result> {
  const threads = config.threads === 'auto' ? undefined : Number(config.threads);
  const text = TEXTS[config.length];
  const files = params.has('local')
    ? (Object.fromEntries(Object.entries(MODEL_FILES).map(([k, f]) => [k, `/models/${f.url.split('/').pop()}`])) as Partial<Record<ModelFileName, string>>)
    : undefined;
  log(`— threads ${config.threads}, ${config.length} text`);
  let read = 0;
  const tts = new VieneuTTS({
    threads,
    prefillWorker: params.has('prefill') ? params.get('prefill') === 'worker' : undefined,
    relaxedSimd: params.get('relaxed') !== '0',
    int8Kernel: kernel,
    modelBase: files || params.get('pack') === '0' ? null : params.get('pack') || './model/',
    files,
    cacheName: params.has('cache') ? `bench-${params.get('cache')}` : files ? null : undefined,
    onProgress: ({ loaded, total }) => {
      read = total;
      run.textContent = `Đang tải ${Math.floor((loaded / total) * 100)}%`;
    },
  });
  try {
    let t = performance.now();
    await tts.load();
    const loadMs = Math.round(performance.now() - t);
    log(`loaded in ${loadMs} ms (${(read / 1e6).toFixed(1)} MB read); memory ${await memoryMB()} MB`);
    run.textContent = 'Đang đo…';
    // A short sentence first: the first run of each graph is slower.
    await tts.synthesize('Xin chào.');
    if (config.minutes) return await soak(tts, text, config, threads);
    t = performance.now();
    const { audio, sampleRate, stats } = await tts.synthesize(text, { realtime: config.realtime });
    const seconds = audio.length / sampleRate;
    const perFrame = (k: keyof SpeechStats) => +(stats[k] / stats.frames).toFixed(1);
    return {
      ...config,
      loadMs,
      readMB: +(read / 1e6).toFixed(1),
      audioS: +seconds.toFixed(1),
      ms: Math.round(stats.ms),
      idleMs: Math.round(stats.idleMs),
      // the device's own speed: the waits for the playback (realtime) left out
      rtf: +((stats.ms - stats.idleMs) / 1000 / seconds).toFixed(2),
      cpu: +(cpuSeconds(stats, threads) / seconds).toFixed(2),
      firstAudioMs: Math.round(stats.firstAudioMs),
      prefillMs: Math.round(stats.prefillMs),
      prefillWorkMs: Math.round(stats.prefillWorkMs),
      frames: stats.frames,
      maxFrames: stats.maxFrames,
      frameMs: { acoustic: perFrame('acousticMs'), logits: perFrame('logitsMs'), backbone: perFrame('backboneMs'), codec: perFrame('codecMs') },
      memoryMB: await memoryMB(),
    };
  } finally {
    tts.dispose();
  }
}

async function runOnce(config: Config): Promise<void> {
  saved.running = config;
  save(saved);
  let result: Result;
  try {
    result = await bench(config);
  } catch (err) {
    result = { ...config, error: String(err) };
  }
  saved.running = undefined;
  saved.results.push(result);
  save(saved);
  log(JSON.stringify(result));
  addRow(result);
  const report = params.get('report');
  if (report) navigator.sendBeacon(report, JSON.stringify({ info, kernel, result }));
}

// ── Controls ──────────────────────────────────────────────────────────────────────────

for (const [select, name] of [
  [threadsSelect, 'threads'],
  [lengthSelect, 'length'],
] as const)
  if (params.get(name)) select.value = params.get(name)!;
const minutes = params.get('minutes');
if (minutes) {
  // any number of minutes can be asked for in the address
  if (![...minutesSelect.options].some((o) => o.value === minutes)) minutesSelect.add(new Option(`${minutes} phút`, minutes));
  minutesSelect.value = minutes;
}
realtimeBox.checked = params.has('realtime');

const chosen = (): Config => ({ threads: threadsSelect.value, length: lengthSelect.value, realtime: realtimeBox.checked, minutes: Number(minutesSelect.value) || 0 });

// A run starts from a fresh page: nothing of an earlier model left in memory.
run.onclick = () => {
  const next = new URLSearchParams(params);
  const c = chosen();
  next.set('threads', c.threads);
  next.set('length', c.length);
  if (c.realtime) next.set('realtime', '');
  else next.delete('realtime');
  if (c.minutes) next.set('minutes', String(c.minutes));
  else next.delete('minutes');
  next.set('run', '');
  location.search = next.toString();
};
$<HTMLButtonElement>('copy').onclick = () => void navigator.clipboard.writeText(JSON.stringify({ info, results: saved.results, log: saved.log }, null, 2));
$<HTMLButtonElement>('clear').onclick = () => {
  saved.results = [];
  saved.log = [];
  save(saved);
  rows.textContent = '';
  out.textContent = '';
};

if (params.has('run') || params.has('auto')) {
  // Not again on reload.
  const rest = new URLSearchParams(params);
  rest.delete('run');
  rest.delete('auto');
  history.replaceState(null, '', `${location.pathname}?${rest}`);
  run.disabled = true;
  log(JSON.stringify(info));
  runOnce(chosen())
    .then(() => log('DONE'))
    .finally(() => {
      run.disabled = false;
      run.textContent = 'Chạy';
    });
}
