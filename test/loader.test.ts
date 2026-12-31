import { afterEach, describe, expect, it } from 'vitest';
import { GROUP_FILES, type ModelFile, type ModelFileName, type PackFile } from '../src/files';
import { ModelSource, inflated, type FileCache, type GroupContent, type SourceOptions } from '../src/loader';
import { BadPart, writePart, type PackGroupName } from '../src/pack';
import { sameBytes, zlib } from './data';

// A small pack and small "own files" of the same five groups, on hosts that exist only here.
const BASE = 'https://pack.test/model/';
const ORIGIN = 'https://models.test/';
const GROUPS = Object.keys(GROUP_FILES) as PackGroupName[];
const PARTS: Record<PackGroupName, number> = { dictionary: 1, heads: 1, backbone: 3, acoustic: 1, codec: 2 };

let seed = 7;
const noise = (n: number) => Int8Array.from({ length: n }, () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 16) & 31);

/** What each part's tensor holds, and each own file. */
const tensors = new Map<string, Int8Array>();
const pack: Record<string, PackFile> = {};
/** What each URL gives; and what the cache keeps of a part: its bytes inflated, under another name. */
const hosted = new Map<string, Uint8Array>();
const kept = new Map<string, Uint8Array>();
for (const group of GROUPS)
  for (let i = 0; i < PARTS[group]; i++) {
    const name = PARTS[group] > 1 ? `${group}${i + 1}` : group;
    const data = noise(20_000 + 1000 * i);
    tensors.set(name, data);
    const raw = writePart(group, [{ name, data }], i === 0 ? { first: group } : undefined);
    const bytes = new Uint8Array(zlib.gzipSync(raw));
    const file = `${name}-${'0123456789'.slice(i) + '0123456789'.slice(0, i)}.bin`;
    pack[name] = { url: BASE + file, file, size: bytes.length, rawSize: raw.length, group };
    hosted.set(BASE + file, bytes);
    kept.set(inflated(BASE + file), raw);
  }
const originals = {} as Record<ModelFileName, ModelFile>;
for (const name of Object.values(GROUP_FILES).flat()) {
  const bytes = new Uint8Array(noise(30_000 + name.length).buffer);
  originals[name] = { url: `${ORIGIN}${name}.bin`, size: bytes.length };
  hosted.set(originals[name].url, bytes);
}
const sizeOf = (files: Array<{ size: number }>) => files.reduce((n, f) => n + f.size, 0);
const PACK_BYTES = sizeOf(Object.values(pack));
const OWN_BYTES = sizeOf(Object.values(originals));
const partsOf = (group: PackGroupName) => Object.values(pack).filter((p) => p.group === group);
const ownOf = (group: PackGroupName) => GROUP_FILES[group].map((name) => originals[name]);

/** A Cache: a body is kept once it has come whole. */
class FakeCache implements FileCache {
  readonly entries = new Map<string, Uint8Array>();
  /** Writes still going on. */
  readonly writes: Array<Promise<unknown>> = [];

  /** With what a browser that downloaded `urls` would hold. */
  constructor(urls: string[] = []) {
    for (const url of urls) this.entries.set(url, (kept.get(url) ?? hosted.get(url))!);
  }

  async match(url: string): Promise<Response | undefined> {
    const bytes = this.entries.get(url);
    return bytes ? new Response(bytes.slice()) : undefined;
  }

  put(url: string, response: Response): Promise<void> {
    const write = response.arrayBuffer().then((buf) => void this.entries.set(url, new Uint8Array(buf)));
    this.writes.push(write.catch(() => undefined));
    return write;
  }

  async delete(url: string): Promise<boolean> {
    return this.entries.delete(url);
  }

  async keys(): Promise<Array<{ url: string }>> {
    return [...this.entries.keys()].map((url) => ({ url }));
  }

  async settled(): Promise<string[]> {
    await Promise.all(this.writes);
    return [...this.entries.keys()].sort();
  }
}

/** `bytes` in chunks; with `fail`, the stream breaks after them rather than ending. */
function body(bytes: Uint8Array, fail?: Error): ReadableStream<Uint8Array> {
  let at = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (at < bytes.length) controller.enqueue(bytes.slice(at, (at += 4096)));
      else if (fail) controller.error(fail);
      else controller.close();
    },
  });
}

type Answer = (signal?: AbortSignal | null) => Response | Promise<Response>;

/** The hosts: every file above, unless a test says otherwise for a URL. */
class Hosts {
  readonly requests: string[] = [];
  readonly answers = new Map<string, Answer>();

  /** No pack on its host: 404 for all its parts. */
  withoutPack(): this {
    for (const p of Object.values(pack)) this.answers.set(p.url, () => new Response('Not found', { status: 404 }));
    return this;
  }

  readonly fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    this.requests.push(url);
    const answer = this.answers.get(url);
    if (answer) return answer(init?.signal);
    const bytes = hosted.get(url);
    return bytes ? new Response(body(bytes)) : new Response('<!DOCTYPE html><title>Not found</title>', { status: 404 });
  }) as typeof fetch;
}

interface Run {
  cache: FakeCache | null;
  hosts: Hosts;
  warnings: string[];
  progress: Array<[loaded: number, total: number]>;
  source: ModelSource;
  /** Reads `group`, and tells where it came from: its content is checked against what was hosted. */
  read(group: PackGroupName): Promise<'pack' | 'files'>;
  readAll(): Promise<Array<'pack' | 'files'>>;
}

async function open(options: Partial<SourceOptions> & { hosts?: Hosts } = {}): Promise<Run> {
  const hosts = options.hosts ?? new Hosts();
  const cache = options.cache === undefined ? new FakeCache() : (options.cache as FakeCache | null);
  const warnings: string[] = [];
  const progress: Array<[number, number]> = [];
  const source = await ModelSource.open({
    modelBase: BASE,
    pack,
    originals,
    fetch: hosts.fetch,
    onProgress: (loaded, total) => progress.push([loaded, total]),
    warn: (message) => warnings.push(message),
    ...options,
    cache,
  });
  const check = (group: PackGroupName) => (content: GroupContent<PackGroupName>) => {
    if (content.pack) {
      expect(content.pack.meta).toEqual({ first: group });
      for (const p of partsOf(group)) {
        const name = Object.keys(pack).find((n) => pack[n] === p)!;
        expect(sameBytes(content.pack.i8(name), tensors.get(name)!), name).toBe(true);
      }
      return 'pack' as const;
    }
    const files = content.files as Record<string, Uint8Array>;
    expect(Object.keys(files)).toEqual([...GROUP_FILES[group]]);
    for (const name of GROUP_FILES[group]) expect(sameBytes(files[name], hosted.get(originals[name].url)!), name).toBe(true);
    return 'files' as const;
  };
  const read = (group: PackGroupName) => source.read(group, check(group));
  return {
    cache,
    hosts,
    warnings,
    progress,
    source,
    read,
    readAll: async () => {
      const from: Array<'pack' | 'files'> = [];
      for (const group of GROUPS) from.push(await read(group));
      return from;
    },
  };
}

/** Progress never goes back, and ends with all of `total` read. */
function expectProgress(run: Run, total: number): void {
  expect(run.progress.length).toBeGreaterThan(0);
  let last = 0;
  for (const [loaded, of] of run.progress) {
    expect(loaded).toBeGreaterThanOrEqual(last);
    expect(loaded).toBeLessThanOrEqual(of);
    last = loaded;
  }
  expect(run.progress[run.progress.length - 1]).toEqual([total, total]);
}

/** The cache's names for the pack's parts, and for the models' own files. */
const packUrls = Object.values(pack).map((p) => inflated(p.url)).sort();
const ownUrls = Object.values(originals).map((f) => f.url).sort();

describe('ModelSource', () => {
  it('downloads the pack, a part at a time, and keeps it in the cache, inflated', async () => {
    const run = await open();
    expect(run.progress).toEqual([]);
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual(Object.values(pack).map((p) => p.url));
    expect(await run.cache!.settled()).toEqual(packUrls);
    for (const url of packUrls) expect(sameBytes(run.cache!.entries.get(url)!, kept.get(url)!)).toBe(true);
    expect(run.progress[0][1]).toBe(PACK_BYTES); // known from the first byte
    expectProgress(run, PACK_BYTES);
    expect(run.warnings).toEqual([]);
  });

  it('reads the pack from the cache the next time, asking nothing of any host', async () => {
    const run = await open({ cache: new FakeCache(packUrls) });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual([]);
    expectProgress(run, PACK_BYTES);
  });

  it('downloads every time without a cache', async () => {
    const run = await open({ cache: null });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests.length).toBe(packUrls.length);
    expectProgress(run, PACK_BYTES);
  });

  it("reads the models' own files if the cache has them (from before the pack): nothing to download", async () => {
    const run = await open({ cache: new FakeCache(ownUrls) });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(run.hosts.requests).toEqual([]);
    expectProgress(run, OWN_BYTES);
    expect(run.warnings).toEqual([]);
  });

  it('decides group by group: the pack for those the cache has no whole copy of', async () => {
    // The dictionary's and the heads' own files, and one of the backbone's two: the pack for the rest.
    const cache = new FakeCache([originals.dictionary.url, originals.heads.url, originals.prefill.url, inflated(pack.codec1.url)]);
    const run = await open({ cache });
    expect(await run.readAll()).toEqual(['files', 'files', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual([...partsOf('backbone'), ...partsOf('acoustic'), pack.codec2].map((p) => p.url));
    expectProgress(run, sizeOf([originals.dictionary, originals.heads, ...partsOf('backbone'), ...partsOf('acoustic'), ...partsOf('codec')]));
  });

  it('prefers the pack in the cache to own files in the cache', async () => {
    const run = await open({ cache: new FakeCache([...packUrls, ...ownUrls]) });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual([]);
  });

  it("reads the models' own files if the pack is not on its host, asking for it once", async () => {
    const run = await open({ hosts: new Hosts().withoutPack() });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    // One part asked for; then nothing more of that host.
    expect(run.hosts.requests).toEqual([pack.dictionary.url, ...Object.values(originals).map((f) => f.url)]);
    expect(await run.cache!.settled()).toEqual(ownUrls);
    expect(run.warnings).toEqual([expect.stringMatching(/dictionary.*HTTP 404/)]); // said once
    expectProgress(run, OWN_BYTES);
  });

  it('reads own files from the cache the time after that, without asking for the pack again', async () => {
    const first = await open({ hosts: new Hosts().withoutPack() });
    await first.readAll();
    await first.cache!.settled();
    const second = await open({ cache: first.cache, hosts: new Hosts().withoutPack() });
    expect(await second.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(second.hosts.requests).toEqual([]);
    expect(second.warnings).toEqual([]);
  });

  it('takes a page in place of a part for what it is, and keeps none of it', async () => {
    const hosts = new Hosts();
    for (const p of Object.values(pack)) hosts.answers.set(p.url, () => new Response('<!DOCTYPE html><html><body>The app</body></html>'.repeat(40)));
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(await run.cache!.settled()).toEqual(ownUrls);
    expect(run.warnings[0]).toMatch(/not a part of the model pack/);
  });

  it('gives a damaged part up for own files, and the parts after it', async () => {
    const hosts = new Hosts();
    const damaged = hosted.get(pack.backbone2.url)!.slice();
    damaged[damaged.length >> 1] ^= 0x55;
    hosts.answers.set(pack.backbone2.url, () => new Response(body(damaged)));
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'files', 'files', 'files']);
    expect(run.hosts.requests).toEqual([pack.dictionary.url, pack.heads.url, pack.backbone1.url, pack.backbone2.url, ...[...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')].map((f) => f.url)]);
    // Nothing of the group given up stays in the cache.
    expect(await run.cache!.settled()).toEqual([inflated(pack.dictionary.url), inflated(pack.heads.url), ...[...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')].map((f) => f.url)].sort());
    expect(run.warnings).toEqual([expect.stringMatching(/backbone2-.*part damaged/)]);
    // What was read of the parts stays read; the own files' bytes come on top.
    const total = run.progress[run.progress.length - 1][1];
    expect(total).toBe(sizeOf([pack.dictionary, pack.heads, pack.backbone1, pack.backbone2, ...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')]));
    expectProgress(run, total);
  });

  it('still reads from the cache the groups it has whole, when the pack is given up', async () => {
    const cache = new FakeCache([...partsOf('codec'), ...partsOf('acoustic')].map((p) => inflated(p.url)));
    const run = await open({ cache, hosts: new Hosts().withoutPack() });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual([pack.dictionary.url, ...[...ownOf('dictionary'), ...ownOf('heads'), ...ownOf('backbone')].map((f) => f.url)]);
  });

  it('downloads again a part the cache holds cut short', async () => {
    const cache = new FakeCache(packUrls);
    for (const p of [pack.heads, pack.backbone3]) cache.entries.set(inflated(p.url), kept.get(inflated(p.url))!.subarray(0, 5000));
    const run = await open({ cache });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual([pack.heads.url, pack.backbone3.url]);
    await cache.settled();
    for (const url of packUrls) expect(sameBytes(cache.entries.get(url)!, kept.get(url)!)).toBe(true);
    expectProgress(run, PACK_BYTES);
    expect(run.warnings).toEqual([]);
  });

  it('gives up a group whose part in the cache is not one, and forgets its parts', async () => {
    const cache = new FakeCache(packUrls);
    const garbled = kept.get(inflated(pack.backbone2.url))!.slice();
    garbled.fill(0x41, 0, 64);
    cache.entries.set(inflated(pack.backbone2.url), garbled);
    const run = await open({ cache });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'files', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual(ownOf('backbone').map((f) => f.url));
    expect(await cache.settled()).toEqual([...packUrls.filter((url) => !url.includes('backbone')), ...ownOf('backbone').map((f) => f.url)].sort());
    expect(run.warnings).toEqual([expect.stringMatching(/backbone.*not a part of the model pack/)]);
  });

  it('downloads again an own file the cache holds cut short', async () => {
    const cache = new FakeCache(ownUrls);
    cache.entries.set(originals.backbone.url, hosted.get(originals.backbone.url)!.subarray(0, 100));
    const run = await open({ cache });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(run.hosts.requests).toEqual([originals.backbone.url]);
  });

  it('fails when a download stops early, and goes on from the cache when asked again', async () => {
    const hosts = new Hosts();
    const part = hosted.get(pack.backbone2.url)!;
    hosts.answers.set(pack.backbone2.url, () => new Response(body(part.subarray(0, 9000))));
    const run = await open({ hosts });
    expect(await run.read('dictionary')).toBe('pack');
    await expect(run.read('backbone')).rejects.toThrow(new RegExp(`Tải ${pack.backbone2.file} không trọn vẹn \\(9000/${part.length} byte\\)`));
    expect(run.warnings).toEqual([]); // a broken download, not a pack given up
    expect(await run.cache!.settled()).toEqual([inflated(pack.backbone1.url), inflated(pack.dictionary.url)].sort());

    hosts.answers.clear();
    hosts.requests.length = 0;
    const again = await open({ cache: run.cache, hosts });
    expect(await again.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(hosts.requests).not.toContain(pack.dictionary.url);
    expect(hosts.requests).not.toContain(pack.backbone1.url);
    expect(hosts.requests).toContain(pack.backbone2.url);
    expectProgress(again, PACK_BYTES);
  });

  it('fails when the connection breaks during a download', async () => {
    const hosts = new Hosts();
    const lost = new TypeError('network error');
    hosts.answers.set(pack.heads.url, () => new Response(body(hosted.get(pack.heads.url)!.subarray(0, 9000), lost)));
    const run = await open({ hosts });
    await expect(run.read('heads')).rejects.toBe(lost);
    expect(await run.cache!.settled()).toEqual([]);
    expect(run.warnings).toEqual([]);
  });

  it("reads the models' own files if the pack's host cannot be reached", async () => {
    const hosts = new Hosts();
    for (const p of Object.values(pack)) hosts.answers.set(p.url, () => Promise.reject(new TypeError('Failed to fetch')));
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(run.hosts.requests.filter((url) => url.startsWith(BASE))).toEqual([pack.dictionary.url]);
    expect(run.warnings[0]).toMatch(/no answer.*Failed to fetch/);
  });

  it("reads the models' own files if the pack's host does not answer in time", async () => {
    const hosts = new Hosts();
    let aborted = 0;
    hosts.answers.set(
      pack.dictionary.url,
      (signal) =>
        new Promise<Response>((_, reject) =>
          signal!.addEventListener('abort', () => {
            aborted++;
            reject(new DOMException('The operation was aborted.', 'AbortError'));
          }),
        ),
    );
    const run = await open({ hosts, timeout: 30 });
    const started = performance.now();
    expect(await run.read('dictionary')).toBe('files');
    expect(performance.now() - started).toBeGreaterThanOrEqual(25);
    expect(aborted).toBe(1);
    expect(await run.read('heads')).toBe('files');
  });

  it('fails if neither the pack nor own files can be had', async () => {
    const hosts = new Hosts().withoutPack();
    hosts.answers.set(originals.dictionary.url, () => new Response('gone', { status: 410 }));
    const run = await open({ hosts });
    await expect(run.read('dictionary')).rejects.toThrow(/HTTP 410 khi tải dictionary\.bin/);
  });

  it('reads own files where the content of the parts is not what the reader expects', async () => {
    const cache = new FakeCache(packUrls);
    const run = await open({ cache });
    let calls = 0;
    const made = await run.source.read('backbone', (content) => {
      calls++;
      if (content.pack) throw new BadPart('no such tensor');
      return Object.keys(content.files);
    });
    expect(made).toEqual(['prefill', 'backbone']);
    expect(calls).toBe(2);
    expect(run.warnings).toEqual([expect.stringMatching(/backbone.*no such tensor/)]);
    // Such parts are of no use in the cache.
    expect(await cache.settled()).toEqual([...packUrls.filter((url) => !url.includes('backbone')), ...ownOf('backbone').map((f) => f.url)].sort());
    // Any other error is the reader's own.
    await expect(run.source.read('acoustic', () => Promise.reject(new RangeError('out of memory')))).rejects.toThrow(RangeError);
  });

  it("reads the models' own files only, with no pack (modelBase: null)", async () => {
    const run = await open({ modelBase: null });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(run.hosts.requests).toEqual(Object.values(originals).map((f) => f.url));
    expectProgress(run, OWN_BYTES);
  });

  it('reads the pack at the place given, with or without its last slash', async () => {
    const run = await open({ modelBase: BASE.slice(0, -1) });
    expect(await run.read('heads')).toBe('pack');
    expect(run.hosts.requests).toEqual([pack.heads.url]);
  });

  it("reads a file the page has its own copy of from there, not from the default pack", async () => {
    const mine = 'https://my.test/copies/backbone.data';
    hosted.set(mine, hosted.get(originals.backbone.url)!);
    // No modelBase: the default pack, whose parts are the same here.
    const run = await open({ modelBase: undefined, files: { backbone: mine } });
    expect(await run.read('backbone')).toBe('files');
    expect(run.hosts.requests).toEqual([originals.prefill.url, mine]);
    expect(await run.cache!.settled()).toEqual([mine, originals.prefill.url].sort());
    // With a pack of its own too, the page's copies are what the pack falls back to.
    const both = await open({ files: { backbone: mine }, hosts: new Hosts().withoutPack() });
    expect(await both.read('backbone')).toBe('files');
    expect(both.hosts.requests).toEqual([pack.backbone1.url, originals.prefill.url, mine]);
    const fine = await open({ files: { backbone: mine } });
    expect(await fine.read('backbone')).toBe('pack');
  });

  it('counts only the groups it is asked for, and reads no other', async () => {
    const run = await open({ groups: ['heads', 'codec'] });
    expect(await run.read('heads')).toBe('pack');
    expect(await run.read('codec')).toBe('pack');
    expectProgress(run, sizeOf([pack.heads, ...partsOf('codec')]));
    await expect(run.read('dictionary')).rejects.toThrow(/not to be read/);
  });

  it('reads groups at the same time, and a group again without counting it twice', async () => {
    const run = await open();
    expect(await Promise.all([run.read('backbone'), run.read('codec'), run.read('heads')])).toEqual(['pack', 'pack', 'pack']);
    expect(await run.read('dictionary')).toBe('pack');
    expect(await run.read('acoustic')).toBe('pack');
    expectProgress(run, PACK_BYTES);
    await run.cache!.settled();
    const before = run.hosts.requests.length;
    expect(await run.read('backbone')).toBe('pack'); // from the cache now
    expect(run.hosts.requests.length).toBe(before);
    expectProgress(run, PACK_BYTES);
  });

  describe('in a browser that cannot inflate', () => {
    const real = globalThis.DecompressionStream;
    afterEach(() => void (globalThis.DecompressionStream = real));

    it("reads the models' own files, without asking for the pack", async () => {
      // @ts-expect-error a browser older than DecompressionStream
      delete globalThis.DecompressionStream;
      const run = await open({ cache: new FakeCache(packUrls) });
      expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
      expect(run.hosts.requests).toEqual(Object.values(originals).map((f) => f.url));
      expect(run.warnings).toEqual([]);
    });
  });

  it("tidies the cache of another pack's parts, and of nothing else", async () => {
    const old = [`${BASE}backbone1-aaaaaaaaaa.bin?inflated`, `${BASE}dictionary-0000000000.bin?inflated`, `${BASE}heads-bbbbbbbbbb.bin`];
    const others = [`${BASE}notes.txt`, `${BASE}other/backbone1-aaaaaaaaaa.bin?inflated`, 'https://elsewhere.test/model/heads-aaaaaaaaaa.bin?inflated', originals.heads.url];
    const cache = new FakeCache(packUrls);
    for (const url of [...old, ...others]) cache.entries.set(url, new Uint8Array(3));
    const run = await open({ cache });
    await run.source.tidy();
    expect(await cache.settled()).toEqual([...packUrls, ...others].sort());
    // Nothing to tidy without a pack, or a cache.
    await (await open({ modelBase: null, cache })).source.tidy();
    await (await open({ cache: null })).source.tidy();
    expect(await cache.settled()).toEqual([...packUrls, ...others].sort());
  });
});
