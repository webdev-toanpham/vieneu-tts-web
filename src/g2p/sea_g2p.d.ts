/* tslint:disable */
/* eslint-disable */

export class SeaG2p {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * `dict`: the whole `sea_g2p.bin`. One copy serves the normalizer and the G2P engine.
     */
    constructor(dict: Uint8Array | number[]);
    /**
     * `Normalizer("vi").normalize(text, punc_norm)`.
     */
    normalize(text: string, punc_norm: boolean): string;
    /**
     * `G2P("vi").convert(text, punc_norm)`.
     */
    phonemize(text: string, punc_norm: boolean): string;
    /**
     * Normalization then phonemization: `SEAPipeline("vi").run(text, punc_norm)`.
     */
    run(text: string, punc_norm: boolean): string;
}

/**
 * `punc_norm(text)`: settle the trailing punctuation of a chunk.
 */
export function puncNorm(text: string): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_seag2p_free: (a: number, b: number) => void;
    readonly puncNorm: (a: number, b: number) => [number, number];
    readonly seag2p_new: (a: number, b: number) => [number, number, number];
    readonly seag2p_normalize: (a: number, b: number, c: number, d: number) => [number, number];
    readonly seag2p_phonemize: (a: number, b: number, c: number, d: number) => [number, number];
    readonly seag2p_run: (a: number, b: number, c: number, d: number) => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
