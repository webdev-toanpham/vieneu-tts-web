// Benchmark page (bench.html): how fast this device generates speech, and where the time
// goes, for a few thread counts. Open it on the phone to test; results can be copied.
//
// Each run happens in a freshly loaded page, so no earlier model is still in memory, and
// results are kept in localStorage: when a phone kills the page (out of memory), the run
// shows as crashed rather than taking the earlier results with it.
//   ?threads=2&length=medium   preselect      &run   run once on load
//   ?local       model files from /models/ (copies in demo/public/models/), not cached
//   ?cache=name  with ?local: cache them, in Cache API bucket bench-<name>
//   ?prefill=worker|local   where the prompts are read (default: by the device's memory)
//   ?relaxed=0   the plain kernels, as in browsers without relaxed SIMD
import { MODEL_FILES, VieneuTTS, supportIssue, type ModelFileName, type SpeechStats } from '../src/index';
import { RELAXED_SIMD } from '../src/simd';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const out = $<HTMLPreElement>('out');
const rows = $<HTMLTableSectionElement>('rows');
const run = $<HTMLButtonElement>('run');
const threadsSelect = $<HTMLSelectElement>('threads');
const lengthSelect = $<HTMLSelectElement>('length');
const params = new URLSearchParams(location.search);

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
};

const info = { ua: navigator.userAgent, cores: navigator.hardwareConcurrency, memoryGB: (navigator as { deviceMemory?: number }).deviceMemory, issue: supportIssue(), isolated: crossOriginIsolated, relaxedSimd: RELAXED_SIMD };

function addRow(r: Result) {
  const f = r.frameMs as Record<string, number> | undefined;
  const cells = r.error
    ? [r.threads, r.length, '–', '–', String(r.error), '–']
    : [r.threads, r.length, r.rtf, `${((r.firstAudioMs as number) / 1000).toFixed(1)} s`, `${f?.acoustic} / ${f?.logits} / ${f?.backbone} / ${f?.codec}`, r.memoryMB ?? '–'];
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

async function bench(config: Config): Promise<Result> {
  const threads = config.threads === 'auto' ? undefined : Number(config.threads);
  const text = TEXTS[config.length];
  const files = params.has('local')
    ? (Object.fromEntries(Object.entries(MODEL_FILES).map(([k, f]) => [k, `/models/${f.url.split('/').pop()}`])) as Partial<Record<ModelFileName, string>>)
    : undefined;
  log(`— threads ${config.threads}, ${config.length} text`);
  const tts = new VieneuTTS({
    threads,
    prefillWorker: params.has('prefill') ? params.get('prefill') === 'worker' : undefined,
    relaxedSimd: params.get('relaxed') !== '0',
    files,
    cacheName: files && !params.has('cache') ? null : files ? `bench-${params.get('cache')}` : undefined,
    onProgress: ({ loaded, total }) => (run.textContent = `Đang tải ${Math.floor((loaded / total) * 100)}%`),
  });
  try {
    let t = performance.now();
    await tts.load();
    const loadMs = Math.round(performance.now() - t);
    log(`loaded in ${loadMs} ms; memory ${await memoryMB()} MB`);
    run.textContent = 'Đang đo…';
    // A short sentence first: the first run of each graph is slower.
    await tts.synthesize('Xin chào.');
    t = performance.now();
    const { audio, sampleRate, stats } = await tts.synthesize(text);
    const seconds = audio.length / sampleRate;
    const perFrame = (k: keyof SpeechStats) => +(stats[k] / stats.frames).toFixed(1);
    return {
      ...config,
      loadMs,
      audioS: +seconds.toFixed(1),
      ms: Math.round(stats.ms),
      rtf: +(stats.ms / 1000 / seconds).toFixed(2),
      firstAudioMs: Math.round(stats.firstAudioMs),
      prefillMs: Math.round(stats.prefillMs),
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
}

// ── Controls ──────────────────────────────────────────────────────────────────────────

for (const [select, name] of [
  [threadsSelect, 'threads'],
  [lengthSelect, 'length'],
] as const)
  if (params.get(name)) select.value = params.get(name)!;

const chosen = (): Config => ({ threads: threadsSelect.value, length: lengthSelect.value });

// A run starts from a fresh page: nothing of an earlier model left in memory.
run.onclick = () => {
  const next = new URLSearchParams(params);
  const c = chosen();
  next.set('threads', c.threads);
  next.set('length', c.length);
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
