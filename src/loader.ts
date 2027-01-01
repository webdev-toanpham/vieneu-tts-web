// Where the model comes from: the pack's parts (pack.ts), or the models' own files (files.ts
// MODEL_FILES) where the pack cannot be had; kept in the Cache API once downloaded.
//
// Each group of the pack (dictionary, heads, backbone, acoustic, codec) is read from
// - its parts in the cache, if they are all there;
// - else the models' own files in the cache, if they are all there (a browser that has
//   them from before the pack downloads nothing again);
// - else its parts, downloaded;
// - else the models' own files, downloaded: if the pack is not where it should be (no
//   answer, an HTTP error, something else than its parts), or cannot be inflated here.
// A download that breaks on the way is an error either way: loading again goes on from
// what the cache has.
//
// Two parts are downloaded at a time, the one being read and the next, and the host is asked
// for the headers of the others when the first is read, so that it has them ready (AT_ONCE
// and warm() say why).
//
// A part is kept in the cache inflated (under its URL with "?inflated": 188 MB of them,
// for 135 MB downloaded; the models' own files are 272 MB): the model then starts without
// inflating anything again, as soon as from those files (0.7 s on an M4, where inflating
// the parts each time took it to 1 s).

import { GROUP_FILES, MODEL_BASE, MODEL_FILES, PACK_FILES, type ModelFile, type ModelFileName, type PackFile } from './files';
import { BadPart, CutShort, PackGroup, canInflate, inflate, type PackGroupName } from './pack';

/** What the loader uses of a Cache (the Cache API's). */
export interface FileCache {
  match(url: string): Promise<Response | undefined>;
  put(url: string, response: Response): Promise<void>;
  delete(url: string): Promise<boolean>;
  keys(): Promise<ReadonlyArray<{ readonly url: string }>>;
}

export interface SourceOptions {
  /** Where the pack is (its parts' names are added to it); null: the models' own files only. Default: MODEL_BASE. */
  modelBase?: string | null;
  /** URLs of copies of the models' own files. */
  files?: Partial<Record<ModelFileName, string>>;
  /** Where what is downloaded is kept; null: nowhere. */
  cache: FileCache | null;
  /** The groups that will be read; all of them by default. */
  groups?: readonly PackGroupName[];
  /** Bytes read so far (downloaded, or from the cache) of all there are to read. */
  onProgress?(loaded: number, total: number): void;
  /** Told when the pack is given up for the models' own files. */
  warn?(message: string): void;
  /** How long a part's answer is waited for with nothing coming from the pack's host, ms, before the pack is given up (20 s by default). */
  timeout?: number;
  fetch?: typeof fetch;
  /** Other files than PACK_FILES and MODEL_FILES (tests). */
  pack?: Readonly<Record<string, PackFile>>;
  originals?: Readonly<Record<ModelFileName, ModelFile>>;
}

type FilesOf<G extends PackGroupName> = (typeof GROUP_FILES)[G][number];

/** A group as read: its parts of the pack, or the models' own files that hold it. */
export type GroupContent<G extends PackGroupName> = { pack: PackGroup; files?: undefined } | { pack?: undefined; files: Record<FilesOf<G>, Uint8Array> };

const GROUPS = Object.keys(GROUP_FILES) as PackGroupName[];
/**
 * Parts downloaded at a time: the one being read, and the next. A host may fetch a file from
 * its origin whole before it sends any of it (GitHub Pages does, for a file nobody asked for
 * in the last 10 minutes: 1.5 s for a part of 19 MB, which one part after the other adds up
 * to more than the download itself on a fast line). Asked for while the part before it
 * downloads, the next part is on its way when its turn comes. No more than two: they share
 * the line, and a connection that breaks loses what it had of each.
 */
const AT_ONCE = 2;
/**
 * Parts whose headers the host is asked for at a time (warm()): with the two downloading, no
 * more than the six connections a browser opens to a host that speaks HTTP/1.1, so that these
 * requests never stand in the way of a download.
 */
const WARMING = 4;
/** A part's file name: its name, a hash of its bytes. */
const PART_NAME = /^[a-z]+\d*-[0-9a-f]{10}\.bin$/;
/** What a part is kept under in the cache: not the bytes its URL gives, but what they inflate to. */
export const inflated = (url: string): string => `${url}?inflated`;
const nameOf = (url: string) => url.split('/').pop() ?? url;
const messageOf = (err: unknown) => (err instanceof Error ? err.message : String(err));
const ignore = () => undefined;

/** The download of a part, and what stops it. */
interface Download {
  bytes: Promise<Uint8Array>;
  abort: AbortController;
}

/** The pack was given up already (and that was said): this group's parts are not asked for. */
class NotThere extends BadPart {
  constructor() {
    super('the pack is not there');
  }
}

export class ModelSource {
  /** The pack's place, ending in "/"; null: not used. */
  private readonly base: string | null;
  private readonly cache: FileCache | null;
  private readonly fetch: typeof fetch;
  private readonly packFiles: PackFile[];
  private readonly originals: Readonly<Record<ModelFileName, ModelFile>>;
  /** What the cache had when the source was opened, by URL: read once. */
  private readonly hits = new Map<string, Response>();
  /** Each group to read: from the pack or not, its bytes, and those read so far. */
  private readonly plan = new Map<PackGroupName, { pack: boolean; cached: boolean; bytes: number; read: number }>();
  /** The pack was not where it should be: nothing more is asked of its host. */
  private down = false;
  /** The parts to download, in the order they will be read: each is asked for ahead of its turn. */
  private readonly queue: Array<{ part: PackFile; group: PackGroupName }> = [];
  /** Parts asked for ahead of their turn, by file: read when it comes. */
  private readonly ahead = new Map<string, Download>();
  /** Downloads of parts going on, or done and not read yet: AT_ONCE at most, but for groups read at the same time. */
  private window = 0;
  /** The host was asked for the headers of the parts to come (warm()). */
  private warmed = false;
  /** A download failed: no other part is asked for ahead of its turn. */
  private held = false;
  /** What stops each request going on: the downloads, and the headers asked for ahead. */
  private readonly flying = new Set<AbortController>();
  /** When the pack's host last sent something (bytes of a part), on performance.now()'s clock. */
  private heard = 0;
  /** Parts being written to the cache, by their name there. */
  private readonly writes = new Map<string, Promise<unknown>>();

  private constructor(private readonly options: SourceOptions) {
    const base = options.modelBase === undefined ? MODEL_BASE : options.modelBase;
    this.base = base === null || !canInflate() ? null : base.endsWith('/') ? base : `${base}/`;
    this.cache = options.cache;
    this.fetch = options.fetch ?? ((input, init) => fetch(input, init));
    this.packFiles = Object.values(options.pack ?? PACK_FILES);
    this.originals = options.originals ?? MODEL_FILES;
  }

  /** The source of the model for `options`, knowing what the cache already has. */
  static async open(options: SourceOptions): Promise<ModelSource> {
    const source = new ModelSource(options);
    for (const group of options.groups ?? GROUPS) {
      const parts = source.parts(group);
      const cached = parts.length > 0 && (await source.has(parts.map((p) => inflated(source.base + p.file))));
      // The models' own files, if the cache has those and not the parts: nothing to download.
      const pack = parts.length > 0 && (cached || !(await source.has(GROUP_FILES[group].map((name) => source.file(name).url))));
      source.plan.set(group, { pack, cached, bytes: pack ? sum(parts) : source.originalBytes(group), read: 0 });
      // To download: its parts that the cache does not have.
      if (pack) for (const part of parts) if (!source.hits.has(inflated(source.base + part.file))) source.queue.push({ part, group });
    }
    return source;
  }

  /**
   * What `make` makes of `group`: of its parts of the pack, or of the models' own files if
   * the parts cannot be had, or if `make` finds them wrong (a BadPart).
   */
  async read<G extends PackGroupName, T>(group: G, make: (content: GroupContent<G>) => T | Promise<T>): Promise<T> {
    const plan = this.plan.get(group);
    if (!plan) throw new Error(`loader: ${group} was not to be read`);
    if (plan.pack) {
      try {
        if (this.down && !plan.cached) throw new NotThere();
        const parts: Uint8Array[] = [];
        for (const part of this.parts(group)) parts.push(await this.part(part, group));
        return await make({ pack: new PackGroup(group, parts) });
      } catch (err) {
        if (!(err instanceof BadPart)) throw err;
        // Said once: the groups after the first to fail are not even asked for.
        if (!(err instanceof NotThere)) this.options.warn?.(`the model pack cannot be used (${group}: ${err.message}): the model's own files are read instead`);
        this.down = true;
        this.stop();
        // What was read of the parts was read; the files' bytes are still to read.
        plan.pack = false;
        plan.bytes = plan.read + this.originalBytes(group);
        // Parts that are not what they should be are of no use in the cache.
        for (const part of this.parts(group)) {
          const kept = inflated(this.base + part.file);
          await this.writes.get(kept); // (one that came whole ahead of its turn, still being written)
          await this.cache?.delete(kept).catch(ignore);
        }
      }
    }
    const files = {} as Record<FilesOf<G>, Uint8Array>;
    for (const name of GROUP_FILES[group] as ReadonlyArray<FilesOf<G>>) files[name] = await this.original(this.file(name), group);
    return make({ files });
  }

  /** Parts of another make of the pack (an older version's) leave the cache. */
  async tidy(): Promise<void> {
    const { base, cache } = this;
    if (!base || !cache) return;
    const current = new Set(this.packFiles.map((p) => inflated(base + p.file)));
    try {
      for (const { url } of await cache.keys()) if (url.startsWith(base) && PART_NAME.test(url.slice(base.length).split('?')[0]) && !current.has(url)) await cache.delete(url);
    } catch {
      // the cache is the browser's to keep
    }
  }

  /** The parts of `group` to read from the pack: none if the page has its own copies of the group's files. */
  private parts(group: PackGroupName): PackFile[] {
    if (this.base === null) return [];
    if (this.options.modelBase === undefined && GROUP_FILES[group].some((name) => this.options.files?.[name])) return [];
    return this.packFiles.filter((p) => p.group === group);
  }

  /** One of the models' own files, at the URL the page chose for it if any. */
  private file(name: ModelFileName): ModelFile {
    return { ...this.originals[name], url: this.options.files?.[name] ?? this.originals[name].url };
  }

  private originalBytes(group: PackGroupName): number {
    return sum(GROUP_FILES[group].map((name) => this.originals[name]));
  }

  /** Whether the cache has all of `urls` (kept for when they are read). */
  private async has(urls: string[]): Promise<boolean> {
    const { cache } = this;
    if (!cache) return false;
    const found = await Promise.all(urls.map((url) => cache.match(url).catch(ignore)));
    found.forEach((hit, i) => hit && this.hits.set(urls[i], hit));
    return found.every(Boolean);
  }

  private async cached(url: string): Promise<Response | undefined> {
    const hit = this.hits.get(url);
    this.hits.delete(url);
    return hit ?? (await this.cache?.match(url).catch(ignore)) ?? undefined;
  }

  private count(group: PackGroupName, bytes: number): void {
    const plan = this.plan.get(group)!;
    // Read again (a worker that could not start gave its copy back to nobody): counted once.
    plan.read = Math.max(0, Math.min(plan.bytes, plan.read + bytes));
    let loaded = 0;
    let total = 0;
    for (const p of this.plan.values()) {
      loaded += p.read;
      total += p.bytes;
    }
    this.options.onProgress?.(loaded, total);
  }

  /** A part of the pack, inflated: from the cache, else downloaded (and kept there, inflated). */
  private async part(part: PackFile, group: PackGroupName): Promise<Uint8Array> {
    const url = this.base + part.file;
    // Its turn has come: from here on it is not asked for ahead. If it was, that download is the part
    // (the cache may well have it already, from that very download).
    let download = this.ahead.get(part.file);
    this.ahead.delete(part.file);
    const queued = this.queue.findIndex((q) => q.part === part);
    if (queued >= 0) {
      // The parts after it are the next to ask for; those before it (groups not read in the order given) after them.
      const before = this.queue.splice(0, queued + 1);
      before.pop();
      this.queue.push(...before);
    }
    if (!download) {
      await this.writes.get(inflated(url)); // (read a moment ago, and still on its way to the cache)
      const hit = await this.cached(inflated(url));
      if (hit) {
        const buf = await hit.arrayBuffer().catch(() => null);
        if (buf?.byteLength === part.rawSize) {
          this.count(group, part.size);
          this.pump(); // (the parts that the cache does not have are on their way meanwhile)
          return new Uint8Array(buf);
        }
        // A write the browser cut short: gone, and downloaded again.
        await this.cache?.delete(inflated(url)).catch(ignore);
      }
      if (this.down) throw new NotThere();
      download = this.begin(part, group);
    }
    this.pump(); // (the first part read is what starts the downloads: with it, the part after it)
    try {
      return await download.bytes;
    } finally {
      // Its place goes to the part after those asked for.
      this.window--;
      this.pump();
    }
  }

  /** Asks for the next parts of the queue, as many as may be downloading at a time. */
  private pump(): void {
    if (this.down || this.held) return;
    while (this.queue.length > 0 && this.window < AT_ONCE) {
      const { part, group } = this.queue.shift()!;
      this.ahead.set(part.file, this.begin(part, group));
    }
    this.warm();
  }

  /**
   * Asks the host for the headers of the parts whose turn is yet to come, from when the first
   * downloads start. A host that fetches a file from its origin before it sends any of it
   * (AT_ONCE) then fetches several at the same time, and has each ready when it is asked for:
   * GitHub Pages has the ten parts within 2 to 3 s, where it took 1.5 s for each in its turn
   * (a first load on a 300 Mbit/s line: 5 s, where it took 15). What the host answers does not
   * matter, nor whether it does: after the time it has to answer, the request is let go of.
   */
  private warm(): void {
    if (this.warmed || this.queue.length === 0) return;
    this.warmed = true;
    const parts = this.queue.map((q) => q.part);
    const next = (): void => {
      // The next part that no download has been started for meanwhile (none, once the pack is given up).
      let part = parts.shift();
      while (part && !this.queue.some((q) => q.part === part)) part = parts.shift();
      if (!part) return;
      const abort = new AbortController();
      this.flying.add(abort);
      const timer = setTimeout(() => abort.abort(), this.options.timeout ?? 20_000);
      void this.fetch(this.base + part.file, { method: 'HEAD', signal: abort.signal })
        .catch(ignore)
        .then(() => {
          clearTimeout(timer);
          this.flying.delete(abort);
          next();
        });
    };
    for (let i = 0; i < WARMING; i++) next();
  }

  /** Starts the download of a part: failed or not, it is told to whoever reads the part. */
  private begin(part: PackFile, group: PackGroupName): Download {
    this.window++;
    const abort = new AbortController();
    const bytes = this.download(part, group, abort);
    bytes.catch(ignore);
    return { bytes, abort };
  }

  /** Lets go of the parts asked for ahead of their turn, and asks for no other. */
  private letGo(): void {
    this.queue.length = 0;
    for (const { abort } of this.ahead.values()) abort.abort();
    this.ahead.clear();
  }

  /** Stops everything asked of the pack's host: the pack is given up. */
  private stop(): void {
    this.letGo();
    for (const abort of this.flying) abort.abort();
  }

  /** A part of the pack downloaded, inflated as it comes, and kept in the cache once whole. */
  private async download(part: PackFile, group: PackGroupName, abort: AbortController): Promise<Uint8Array> {
    const url = this.base + part.file;
    this.flying.add(abort);
    try {
      // The host has so long to answer, counted from when it last sent something: on a slow line, the
      // answer for this part may come behind what is on its way of the part before it.
      const limit = this.options.timeout ?? 20_000;
      const asked = performance.now();
      let timer: ReturnType<typeof setTimeout>;
      const wait = (ms: number): void => {
        timer = setTimeout(() => {
          const left = limit - (performance.now() - Math.max(asked, this.heard));
          if (left > 0) wait(left);
          else abort.abort();
        }, ms);
      };
      wait(limit);
      let res: Response;
      try {
        res = await this.fetch(url, { signal: abort.signal });
      } catch (err) {
        throw new BadPart(`no answer for ${part.file}: ${messageOf(err)}`);
      } finally {
        clearTimeout(timer!);
      }
      if (!res.ok || !res.body) throw new BadPart(`HTTP ${res.status} for ${part.file}`);
      let bytes: Uint8Array;
      try {
        bytes = await inflate(res.body, part.size, part.rawSize, (n) => {
          if (abort.signal.aborted) return;
          this.heard = performance.now();
          this.count(group, n);
        });
      } catch (err) {
        if (err instanceof CutShort) throw new Error(`Tải ${part.file} không trọn vẹn (${err.received}/${err.size} byte)`);
        if (err instanceof BadPart) throw new BadPart(`${part.file}: ${err.message}`);
        throw err;
      }
      // Kept once it is known to be whole (gzip's own check). A copy of its own (the Blob):
      // the bytes returned may be handed over to another worker before the cache has them.
      const kept = inflated(url);
      const write = this.cache?.put(kept, new Response(new Blob([bytes as Uint8Array<ArrayBuffer>]))).catch(ignore);
      if (write) {
        this.writes.set(kept, write);
        void write.then(() => this.writes.get(kept) === write && this.writes.delete(kept));
      }
      return bytes;
    } catch (err) {
      abort.abort(); // (whatever was still coming of it)
      if (this.down) throw new NotThere(); // stopped with the pack given up
      // Told when the part's turn comes; meanwhile no other part is asked for ahead of its turn.
      this.held = true;
      // A download that breaks while it is being read fails the load: nothing asked for ahead goes on behind it.
      if (!(err instanceof BadPart) && !this.ahead.has(part.file)) this.letGo();
      throw err;
    } finally {
      this.flying.delete(abort);
    }
  }

  /** One of the models' own files: from the cache, else downloaded (and kept there as it comes). */
  private async original(file: ModelFile, group: PackGroupName): Promise<Uint8Array> {
    const hit = await this.cached(file.url);
    if (hit) {
      const buf = await hit.arrayBuffer().catch(() => null);
      if (buf?.byteLength === file.size) {
        this.count(group, file.size);
        return new Uint8Array(buf);
      }
    }
    const res = await this.fetch(file.url);
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status} khi tải ${nameOf(file.url)}`);
    // (a broken download fails the cache's write; a wrong size is caught on the next load)
    void this.cache?.put(file.url, res.clone()).catch(ignore);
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
      this.count(group, value.length);
    }
    if (at !== file.size) throw new Error(`Tải ${nameOf(file.url)} không trọn vẹn (${at}/${file.size} byte)`);
    return out;
  }
}

const sum = (files: ReadonlyArray<{ size: number }>) => files.reduce((n, f) => n + f.size, 0);
