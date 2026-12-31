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
  /** How long a part's host has to answer, ms, before the pack is given up (20 s by default). */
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
/** A part's file name: its name, a hash of its bytes. */
const PART_NAME = /^[a-z]+\d*-[0-9a-f]{10}\.bin$/;
/** What a part is kept under in the cache: not the bytes its URL gives, but what they inflate to. */
export const inflated = (url: string): string => `${url}?inflated`;
const nameOf = (url: string) => url.split('/').pop() ?? url;
const messageOf = (err: unknown) => (err instanceof Error ? err.message : String(err));
const ignore = () => undefined;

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
        // What was read of the parts was read; the files' bytes are still to read.
        plan.pack = false;
        plan.bytes = plan.read + this.originalBytes(group);
        // Parts that are not what they should be are of no use in the cache.
        for (const part of this.parts(group)) await this.cache?.delete(inflated(this.base + part.file)).catch(ignore);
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
    const hit = await this.cached(inflated(url));
    if (hit) {
      const buf = await hit.arrayBuffer().catch(() => null);
      if (buf?.byteLength === part.rawSize) {
        this.count(group, part.size);
        return new Uint8Array(buf);
      }
      // A write the browser cut short: gone, and downloaded again.
      await this.cache?.delete(inflated(url)).catch(ignore);
    }
    if (this.down) throw new NotThere();
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), this.options.timeout ?? 20_000);
    let res: Response;
    try {
      res = await this.fetch(url, { signal: abort.signal });
    } catch (err) {
      throw new BadPart(`no answer for ${part.file}: ${messageOf(err)}`);
    } finally {
      clearTimeout(timer);
    }
    if (!res.ok || !res.body) {
      abort.abort();
      throw new BadPart(`HTTP ${res.status} for ${part.file}`);
    }
    let bytes: Uint8Array;
    try {
      bytes = await inflate(res.body, part.size, part.rawSize, (n) => this.count(group, n));
    } catch (err) {
      abort.abort();
      if (err instanceof CutShort) throw new Error(`Tải ${part.file} không trọn vẹn (${err.received}/${err.size} byte)`);
      if (err instanceof BadPart) throw new BadPart(`${part.file}: ${err.message}`);
      throw err;
    }
    // Kept once it is known to be whole (gzip's own check). A copy of its own (the Blob):
    // the bytes returned may be handed over to another worker before the cache has them.
    void this.cache?.put(inflated(url), new Response(new Blob([bytes as Uint8Array<ArrayBuffer>]))).catch(ignore);
    return bytes;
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
