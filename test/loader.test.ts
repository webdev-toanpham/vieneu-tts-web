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

interface BodyOptions {
  /** The stream breaks with it after the bytes, rather than ending. */
  fail?: Error;
  /** After its first chunk, the stream waits for this. */
  hold?: Promise<unknown>;
  /** The bytes of a chunk (4096 by default), and how long the stream takes to send each, ms. */
  chunk?: number;
  every?: number;
  /** Waited for before each chunk: its turn on a line that other streams share. */
  turn?: () => Promise<unknown>;
  /** The request's: aborted, the stream breaks there. */
  signal?: AbortSignal | null;
  /** Told once, when the stream is over: ended, broken or let go. */
  done?: (how: 'ended' | 'broken' | 'aborted' | 'cancelled') => void;
}

/** `bytes` in chunks. */
function body(bytes: Uint8Array, { fail, hold, chunk = 4096, every, turn, signal, done }: BodyOptions = {}): ReadableStream<Uint8Array> {
  let at = 0;
  let over = false;
  const end = (how: 'ended' | 'broken' | 'aborted' | 'cancelled') => {
    if (!over) done?.(how);
    over = true;
  };
  return new ReadableStream<Uint8Array>({
    start(controller) {
      signal?.addEventListener('abort', () => {
        if (over) return;
        end('aborted');
        controller.error(new DOMException('The operation was aborted.', 'AbortError'));
      });
    },
    async pull(controller) {
      if (at > 0 && hold) await hold;
      if (every) await new Promise((resolve) => setTimeout(resolve, every));
      if (turn && at < bytes.length) await turn();
      if (over) return;
      if (at < bytes.length) return controller.enqueue(bytes.slice(at, (at += chunk)));
      end(fail ? 'broken' : 'ended');
      if (fail) controller.error(fail);
      else controller.close();
    },
    cancel: () => end('cancelled'),
  });
}

type Answer = (signal?: AbortSignal | null) => Response | Promise<Response>;

/** The hosts: every file above, unless a test says otherwise for a URL. */
class Hosts {
  readonly requests: string[] = [];
  readonly answers = new Map<string, Answer>();
  /** Bodies being sent, and the most there were at a time. */
  open = 0;
  most = 0;
  /** Requests not over yet (asked, and not answered or not sent whole), and the most there were at a time. */
  out = 0;
  mostOut = 0;
  /** The URLs whose download was stopped by who asked for it. */
  readonly aborted: string[] = [];
  /** The URLs whose headers were asked for (HEAD), and those of them given up before the answer. */
  readonly headed: string[] = [];
  readonly unheaded: string[] = [];
  /** The answers to HEAD wait for this. */
  headers?: Promise<unknown>;
  /** A slow line, which all the bodies share: how long it takes to carry a chunk, ms, and the bytes of a chunk. */
  line?: { every: number; chunk: number };
  private busy: Promise<unknown> = Promise.resolve();
  /** How long every answer takes to begin, ms: a host slow to answer. */
  wait?: number;
  private readonly sent = new WeakSet<Response>();

  /** No pack on its host: 404 for all its parts. */
  withoutPack(): this {
    for (const p of Object.values(pack)) this.answers.set(p.url, () => new Response('Not found', { status: 404 }));
    return this;
  }

  /** What `url` holds (or `bytes` in its place), sent as a host would: counted while it is sent. */
  send(url: string, signal?: AbortSignal | null, options: BodyOptions & { bytes?: Uint8Array } = {}): Response {
    this.most = Math.max(this.most, ++this.open);
    const done = (how: 'ended' | 'broken' | 'aborted' | 'cancelled') => {
      this.open--;
      this.out--;
      if (how === 'aborted') this.aborted.push(url);
      options.done?.(how);
    };
    // On the slow line, one chunk at a time of all the bodies', each in its turn.
    const { line } = this;
    const turn = line && (() => (this.busy = this.busy.then(() => new Promise((resolve) => setTimeout(resolve, line.every)))));
    const response = new Response(body(options.bytes ?? hosted.get(url)!, { chunk: line?.chunk, turn, ...options, signal, done }));
    this.sent.add(response);
    return response;
  }

  readonly fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const signal = init?.signal;
    const stopped = () => new DOMException('The operation was aborted.', 'AbortError');
    if (init?.method === 'HEAD') {
      // Headers only: not a download (`requests` are those).
      this.headed.push(url);
      const gone = new Promise<never>((_, reject) => signal?.addEventListener('abort', () => (this.unheaded.push(url), reject(stopped()))));
      await Promise.race([this.headers, gone]);
      return new Response(null, { status: hosted.has(url) && !this.answers.has(url) ? 200 : 404 });
    }
    this.requests.push(url);
    if (signal?.aborted) throw stopped();
    this.mostOut = Math.max(this.mostOut, ++this.out);
    const answer = this.answers.get(url) ?? (() => (hosted.has(url) ? this.send(url, signal) : new Response('<!DOCTYPE html><title>Not found</title>', { status: 404 })));
    const response = this.wait ? new Promise((resolve) => setTimeout(resolve, this.wait)).then(() => answer(signal)) : Promise.resolve(answer(signal));
    // Over with its answer, unless that is a body being sent (over when it has been).
    response.then(
      (res) => this.sent.has(res) || this.out--,
      () => this.out--,
    );
    if (!signal) return response;
    // Aborted before the answer: there is none, as with the browser's fetch (what the host then sends goes nowhere).
    return new Promise<Response>((resolve, reject) => {
      let answered = false;
      response.then((res) => {
        answered = true;
        resolve(res);
      }, reject);
      signal.addEventListener('abort', () => {
        if (answered) return;
        this.aborted.push(url);
        void response.then((res) => res.body?.cancel()).catch(() => undefined);
        reject(stopped());
      });
    });
  }) as typeof fetch;

  /** The requests made of the pack's host. */
  get asked(): string[] {
    return this.requests.filter((url) => url.startsWith(BASE));
  }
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
  it('downloads the pack, its parts in turn, and keeps it in the cache, inflated', async () => {
    const run = await open();
    expect(run.progress).toEqual([]);
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual(Object.values(pack).map((p) => p.url));
    expect(run.hosts.aborted).toEqual([]);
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

  it('asks for the next part while one downloads: two at a time, from the first', async () => {
    const hosts = new Hosts();
    // The first part is slow to answer: the second is asked for meanwhile, and no other.
    let askedBeforeItCame = 0;
    hosts.answers.set(pack.dictionary.url, async (signal) => {
      await new Promise((resolve) => setTimeout(resolve, 20));
      askedBeforeItCame = hosts.requests.length;
      return hosts.send(pack.dictionary.url, signal);
    });
    const run = await open({ hosts });
    expect(hosts.requests).toEqual([]); // nothing before the first read
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(askedBeforeItCame).toBe(2);
    expect(hosts.most).toBe(2);
    expect(hosts.requests).toEqual(Object.values(pack).map((p) => p.url)); // in the order they are read
    expect(await run.cache!.settled()).toEqual(packUrls);
    expectProgress(run, PACK_BYTES);
  });

  it('has the next part there when its turn comes, however long the reader takes', async () => {
    const run = await open();
    const order: string[] = [];
    for (const group of GROUPS)
      await run.source.read(group, async (content) => {
        // While a group is made into something, the parts after it come; once they have, nothing more is asked for.
        while (run.hosts.open > 0) await new Promise((resolve) => setTimeout(resolve, 1));
        await new Promise((resolve) => setTimeout(resolve, 5));
        order.push(`${group}: ${run.hosts.asked.length} asked, ${run.hosts.open} coming`);
        expect(content.pack).toBeDefined();
      });
    const parts = Object.values(pack);
    const last = (group: PackGroupName) => parts.indexOf(partsOf(group).at(-1)!);
    // Two parts beyond the group being read at most: asked for as the group's own were taken.
    expect(order).toEqual(GROUPS.map((group) => `${group}: ${Math.min(parts.length, last(group) + 3)} asked, 0 coming`));
    expect(run.hosts.most).toBe(2);
  });

  it('downloads two parts at a time on a slow line, too', async () => {
    const hosts = new Hosts();
    hosts.line = { every: 1, chunk: 512 }; // some 25 chunks a part, which the parts coming at a time share
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(hosts.mostOut).toBe(2);
    expect(hosts.requests).toEqual(Object.values(pack).map((p) => p.url));
    expectProgress(run, PACK_BYTES);
  });

  it('downloads two parts at a time from a host slow to answer, too', async () => {
    const hosts = new Hosts();
    hosts.wait = 25; // every answer takes that long to begin, and then comes at once
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(hosts.mostOut).toBe(2);
    expect(hosts.requests).toEqual(Object.values(pack).map((p) => p.url));
  });

  it('asks the host for the headers of the parts to come, once, when the first is read', async () => {
    const run = await open();
    expect(run.hosts.headed).toEqual([]); // nothing before the first read
    let headed: string[] = [];
    let asked: string[] = [];
    await run.source.read('dictionary', () => void ((headed = run.hosts.headed.slice()), (asked = run.hosts.asked.slice())));
    // The first two are downloaded at once; the host is told of the others, which it can get ready meanwhile.
    expect(asked.slice(0, 2)).toEqual([pack.dictionary.url, pack.heads.url]);
    expect(headed).toEqual(Object.values(pack).slice(2).map((p) => p.url));
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.headed).toEqual(headed);
    expect(run.hosts.unheaded).toEqual([]);
  });

  it('asks for the headers of the parts to download only: none of those in the cache, none without a pack', async () => {
    // An earlier load stopped after the first part of the backbone: the two after it are downloaded at once.
    const cache = new FakeCache([pack.dictionary, pack.heads, pack.backbone1].map((p) => inflated(p.url)));
    const some = await open({ cache });
    expect(await some.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(some.hosts.headed).toEqual([pack.acoustic, pack.codec1, pack.codec2].map((p) => p.url));
    const all = await open({ cache: new FakeCache(packUrls) });
    await all.readAll();
    expect(all.hosts.headed).toEqual([]);
    const own = await open({ cache: new FakeCache(ownUrls) });
    await own.readAll();
    expect(own.hosts.headed).toEqual([]);
    const none = await open({ modelBase: null });
    await none.readAll();
    expect(none.hosts.headed).toEqual([]);
  });

  it('does not wait for the headers it asked for, and lets go of them with the pack', async () => {
    // A host that never answers for headers: the downloads go on all the same. Four parts' headers at a
    // time are asked for; let go of in the end, there is no part left whose download has not started.
    const four = Object.values(pack).slice(2, 6).map((p) => p.url);
    const slow = new Hosts();
    slow.headers = new Promise(() => undefined);
    const run = await open({ hosts: slow, timeout: 60 });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(slow.headed).toEqual(four);
    expect(slow.unheaded).toEqual([]);
    await new Promise((resolve) => setTimeout(resolve, 120));
    expect(slow.unheaded).toEqual(four);
    expect(slow.headed).toEqual(four);
    // No pack on that host: what was asked of it is given up with it, and nothing more is asked.
    const absent = new Hosts().withoutPack();
    absent.headers = new Promise(() => undefined);
    const other = await open({ hosts: absent });
    expect(await other.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(absent.headed).toEqual(four);
    expect(absent.unheaded).toEqual(four);
  });

  it('asks for the headers of the next parts as the first are answered, in their order', async () => {
    const hosts = new Hosts();
    let answer!: () => void;
    hosts.headers = new Promise<void>((resolve) => (answer = resolve));
    // (the downloads wait meanwhile: after its first bytes, each part for the headers' answers)
    for (const p of Object.values(pack)) hosts.answers.set(p.url, (signal) => hosts.send(p.url, signal, { hold: hosts.headers }));
    const run = await open({ hosts });
    const all = run.readAll();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(hosts.headed).toEqual(Object.values(pack).slice(2, 6).map((p) => p.url));
    answer();
    expect(await all).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(hosts.headed).toEqual(Object.values(pack).slice(2).map((p) => p.url));
    expect(hosts.unheaded).toEqual([]);
  });

  it('stops what it asked for ahead when the download being read breaks', async () => {
    const hosts = new Hosts();
    const lost = new TypeError('network error');
    let breakNow!: () => void;
    const until = new Promise<void>((resolve) => (breakNow = resolve));
    hosts.answers.set(pack.heads.url, (signal) => hosts.send(pack.heads.url, signal, { bytes: hosted.get(pack.heads.url)!.subarray(0, 9000), fail: lost, hold: until }));
    // The part after it never ends by itself.
    hosts.answers.set(pack.backbone1.url, (signal) => hosts.send(pack.backbone1.url, signal, { hold: new Promise(() => undefined) }));
    const run = await open({ hosts });
    expect(await run.read('dictionary')).toBe('pack');
    const heads = run.read('heads');
    await new Promise((resolve) => setTimeout(resolve, 15));
    expect(hosts.asked).toEqual([pack.dictionary.url, pack.heads.url, pack.backbone1.url]);
    breakNow();
    await expect(heads).rejects.toBe(lost);
    expect(hosts.aborted).toEqual([pack.backbone1.url]);
    expect(hosts.open).toBe(0);
    expect(await run.cache!.settled()).toEqual([inflated(pack.dictionary.url)]);
    expect(run.warnings).toEqual([]);
  });

  it('tells of a download that broke ahead of its turn when its turn comes, and finishes the one being read', async () => {
    const hosts = new Hosts();
    const lost = new TypeError('network error');
    let broke!: () => void;
    const headsBroke = new Promise<void>((resolve) => (broke = resolve));
    // The dictionary goes on once the heads, asked for behind it, have broken.
    hosts.answers.set(pack.dictionary.url, (signal) => hosts.send(pack.dictionary.url, signal, { hold: headsBroke }));
    hosts.answers.set(pack.heads.url, (signal) => hosts.send(pack.heads.url, signal, { bytes: hosted.get(pack.heads.url)!.subarray(0, 9000), fail: lost, done: broke }));
    const run = await open({ hosts });
    expect(await run.read('dictionary')).toBe('pack');
    await expect(run.read('heads')).rejects.toBe(lost);
    // Nothing was asked for after the part that broke.
    expect(hosts.asked).toEqual([pack.dictionary.url, pack.heads.url]);
    expect(hosts.aborted).toEqual([]);
    expect(await run.cache!.settled()).toEqual([inflated(pack.dictionary.url)]);
    expect(run.warnings).toEqual([]);
  });

  it('gives the pack up at the turn of a part that is not there, not before', async () => {
    const hosts = new Hosts();
    hosts.answers.set(pack.heads.url, () => new Response('Not found', { status: 404 }));
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['pack', 'files', 'files', 'files', 'files']);
    // The part after the missing one may have been asked for before the answer came; none after.
    expect(hosts.asked.slice(0, 2)).toEqual([pack.dictionary.url, pack.heads.url]);
    expect(hosts.asked.length).toBeLessThanOrEqual(3);
    expect(run.warnings).toEqual([expect.stringMatching(/heads.*HTTP 404/)]);
    expect(await run.cache!.settled()).toEqual([inflated(pack.dictionary.url), ...[...ownOf('heads'), ...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')].map((f) => f.url)].sort());
    expect(hosts.open).toBe(0);
  });

  it('asks for the parts the cache does not have while it reads those it has', async () => {
    // An earlier load stopped after the heads.
    const cache = new FakeCache([inflated(pack.dictionary.url), inflated(pack.heads.url)]);
    const run = await open({ cache });
    let asked: string[] = [];
    await run.source.read('dictionary', () => void (asked = run.hosts.asked.slice()));
    expect(asked).toEqual([pack.backbone1.url, pack.backbone2.url]);
    expect(await run.readAll()).toEqual(['pack', 'pack', 'pack', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual(Object.values(pack).slice(2).map((p) => p.url));
    expect(run.hosts.most).toBe(2);
    expect(await cache.settled()).toEqual(packUrls);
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

  it("reads the models' own files if the pack is not on its host, asking no more of it than its first parts", async () => {
    const run = await open({ hosts: new Hosts().withoutPack() });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    // The first part and the one asked for with it; then nothing more of that host.
    expect(run.hosts.requests).toEqual([pack.dictionary.url, pack.heads.url, ...Object.values(originals).map((f) => f.url)]);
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
    expect(hosts.asked).toEqual([pack.dictionary.url, pack.heads.url]); // no part after those asked for at first
    expect(await run.cache!.settled()).toEqual(ownUrls);
    expect(run.warnings).toEqual([expect.stringMatching(/not a part of the model pack/)]);
  });

  it('gives a damaged part up for own files, and the parts after it', async () => {
    const hosts = new Hosts();
    const damaged = hosted.get(pack.backbone2.url)!.slice();
    damaged[damaged.length >> 1] ^= 0x55;
    // The damaged part goes on once the part after it has been asked for, which does not end by itself.
    let asked!: () => void;
    const next = new Promise<void>((resolve) => (asked = resolve));
    hosts.answers.set(pack.backbone2.url, (signal) => hosts.send(pack.backbone2.url, signal, { bytes: damaged, hold: next }));
    hosts.answers.set(pack.backbone3.url, (signal) => (asked(), hosts.send(pack.backbone3.url, signal, { hold: new Promise(() => undefined) })));
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'files', 'files', 'files']);
    // The part after the damaged one was asked for with it, and stopped; no part after that.
    expect(run.hosts.requests).toEqual([...Object.values(pack).slice(0, 5), ...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')].map((f) => f.url));
    expect(hosts.aborted).toEqual([pack.backbone3.url]);
    expect(hosts.open).toBe(0);
    // Nothing of the group given up stays in the cache.
    expect(await run.cache!.settled()).toEqual([inflated(pack.dictionary.url), inflated(pack.heads.url), ...[...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')].map((f) => f.url)].sort());
    expect(run.warnings).toEqual([expect.stringMatching(/backbone2-.*part damaged/)]);
    // What was read of the parts stays read (of the part after the damaged one: what had come); the own files' bytes come on top.
    const total = run.progress[run.progress.length - 1][1];
    const least = sizeOf([pack.dictionary, pack.heads, pack.backbone1, pack.backbone2, ...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')]);
    expect(total).toBeGreaterThanOrEqual(least);
    expect(total).toBeLessThanOrEqual(least + pack.backbone3.size);
    expectProgress(run, total);
  });

  it('keeps no part of a group given up: not one that came ahead of its turn and is still on its way into the cache', async () => {
    /** A cache that takes its time to keep what it is given. */
    class SlowCache extends FakeCache {
      override put(url: string, response: Response): Promise<void> {
        const write = new Promise((resolve) => setTimeout(resolve, 40)).then(() => super.put(url, response));
        this.writes.push(write.catch(() => undefined));
        return write;
      }
    }
    const hosts = new Hosts();
    const damaged = hosted.get(pack.backbone1.url)!.slice();
    damaged[damaged.length >> 1] ^= 0x55;
    // The damaged part ends once the part after it, asked for with it, has come whole.
    let came!: () => void;
    const next = new Promise<void>((resolve) => (came = resolve)).then(() => new Promise((resolve) => setTimeout(resolve, 10)));
    hosts.answers.set(pack.backbone1.url, (signal) => hosts.send(pack.backbone1.url, signal, { bytes: damaged, hold: next }));
    hosts.answers.set(pack.backbone2.url, (signal) => hosts.send(pack.backbone2.url, signal, { done: came }));
    const cache = new SlowCache();
    const run = await open({ cache, hosts });
    expect(await run.readAll()).toEqual(['pack', 'pack', 'files', 'files', 'files']);
    expect(hosts.asked).toEqual([pack.dictionary, pack.heads, pack.backbone1, pack.backbone2].map((p) => p.url));
    expect(run.warnings).toEqual([expect.stringMatching(/backbone1-.*part damaged/)]);
    expect(await cache.settled()).toEqual([inflated(pack.dictionary.url), inflated(pack.heads.url), ...[...ownOf('backbone'), ...ownOf('acoustic'), ...ownOf('codec')].map((f) => f.url)].sort());
  });

  it('still reads from the cache the groups it has whole, when the pack is given up', async () => {
    const cache = new FakeCache([...partsOf('codec'), ...partsOf('acoustic')].map((p) => inflated(p.url)));
    const run = await open({ cache, hosts: new Hosts().withoutPack() });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'pack', 'pack']);
    expect(run.hosts.requests).toEqual([pack.dictionary.url, pack.heads.url, ...[...ownOf('dictionary'), ...ownOf('heads'), ...ownOf('backbone')].map((f) => f.url)]);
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
    hosts.answers.set(pack.backbone2.url, (signal) => hosts.send(pack.backbone2.url, signal, { bytes: part.subarray(0, 9000) }));
    // The part after it, if it was asked for by then, is still on its way.
    hosts.answers.set(pack.backbone3.url, (signal) => hosts.send(pack.backbone3.url, signal, { hold: new Promise(() => undefined) }));
    const run = await open({ hosts, groups: ['dictionary', 'backbone', 'acoustic', 'codec'] });
    expect(await run.read('dictionary')).toBe('pack');
    await expect(run.read('backbone')).rejects.toThrow(new RegExp(`Tải ${pack.backbone2.file} không trọn vẹn \\(9000/${part.length} byte\\)`));
    expect(run.warnings).toEqual([]); // a broken download, not a pack given up
    // The parts that came whole are kept: not the one cut short; and the one behind it was stopped.
    expect(await run.cache!.settled()).toEqual([inflated(pack.backbone1.url), inflated(pack.dictionary.url)].sort());
    expect(hosts.open).toBe(0);
    expect(hosts.asked).not.toContain(pack.acoustic.url);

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
    hosts.answers.set(pack.heads.url, (signal) => hosts.send(pack.heads.url, signal, { bytes: hosted.get(pack.heads.url)!.subarray(0, 9000), fail: lost }));
    const run = await open({ hosts, groups: ['heads'] });
    await expect(run.read('heads')).rejects.toBe(lost);
    expect(await run.cache!.settled()).toEqual([]);
    expect(run.warnings).toEqual([]);
  });

  it("reads the models' own files if the pack's host cannot be reached", async () => {
    const hosts = new Hosts();
    for (const p of Object.values(pack)) hosts.answers.set(p.url, () => Promise.reject(new TypeError('Failed to fetch')));
    const run = await open({ hosts });
    expect(await run.readAll()).toEqual(['files', 'files', 'files', 'files', 'files']);
    expect(hosts.asked).toEqual([pack.dictionary.url, pack.heads.url]);
    expect(run.warnings).toEqual([expect.stringMatching(/no answer.*Failed to fetch/)]);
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
    // The heads' part, which came whole while the dictionary's was waited for, is of no use: not kept.
    expect(hosts.asked).toEqual([pack.dictionary.url, pack.heads.url]);
    expect(await run.cache!.settled()).toEqual([...ownOf('dictionary'), ...ownOf('heads')].map((f) => f.url).sort());
  });

  it('waits for a part slow to answer for as long as its host sends another', async () => {
    const hosts = new Hosts();
    // The dictionary's answer comes after nearly three times the time allowed; the heads' part, asked for with it, comes all that while.
    hosts.answers.set(pack.dictionary.url, async (signal) => {
      await new Promise((resolve) => setTimeout(resolve, 400));
      return hosts.send(pack.dictionary.url, signal);
    });
    hosts.answers.set(pack.heads.url, (signal) => hosts.send(pack.heads.url, signal, { chunk: 128, every: 5 }));
    const run = await open({ hosts, timeout: 150, groups: ['dictionary', 'heads'] });
    expect(await run.read('dictionary')).toBe('pack');
    expect(await run.read('heads')).toBe('pack');
    expect(hosts.aborted).toEqual([]);
    expect(run.warnings).toEqual([]);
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
    const run = await open({ modelBase: BASE.slice(0, -1), groups: ['heads'] });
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
    expect(both.hosts.requests).toEqual([pack.backbone1.url, pack.backbone2.url, originals.prefill.url, mine]);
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
    // Read again at once: from the cache, where the parts just read are still being written.
    const before = run.hosts.requests.length;
    expect(await run.read('acoustic')).toBe('pack');
    expect(await run.read('backbone')).toBe('pack');
    expect(run.hosts.requests.length).toBe(before);
    expect(before).toBe(packUrls.length);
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
