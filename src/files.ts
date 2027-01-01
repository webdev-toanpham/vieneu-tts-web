// What the model downloads the first time: by default the model pack, which is the models'
// own files made about half as large (pack.ts); and, where a part of the pack cannot be had,
// those files themselves, as they are published.
//
// Both at fixed revisions, so that the files never change under the code (and the browser's
// cache stays valid): the pack's parts carry a hash of their content in their names
// (assets/pack.json, written by `npm run pack`); the int8 ONNX export of VieNeu-TTS v3 Turbo
// and its heads, the MOSS audio codec and sea-g2p's dictionary are pinned by commit and tag.
// All the hosts allow cross-origin reads (CORS), which a cross-origin-isolated page needs.

import pack from './assets/pack.json';
import type { PackGroupName } from './pack';

const VIENEU = 'https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/61b85e3d937fbbacb387714180e8182823512523/onnx_int8/';
const CODEC = 'https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/resolve/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae/';
const SEA_G2P = 'https://raw.githubusercontent.com/pnnbao97/sea-g2p/v0.9.1/python/sea_g2p/';

export interface ModelFile {
  url: string;
  /** Bytes. */
  size: number;
}

/**
 * The models' own files, by name: what the pack is made from, and what the library reads
 * instead where it cannot get the pack. Host copies of them elsewhere with `VieneuOptions.files`.
 */
export const MODEL_FILES = {
  dictionary: { url: `${SEA_G2P}sea_g2p.bin`, size: 62_829_820 },
  heads: { url: `${VIENEU}vieneu_v3_heads.npz`, size: 52_219_622 },
  backbone: { url: `${VIENEU}vieneu_backbone_shared.data`, size: 103_891_968 },
  prefill: { url: `${VIENEU}vieneu_prefill.onnx`, size: 1_090_823 },
  acoustic: { url: `${VIENEU}vieneu_acoustic_cached.onnx`, size: 7_207_223 },
  codecMeta: { url: `${CODEC}codec_browser_onnx_meta.json`, size: 17_036 },
  codec: { url: `${CODEC}moss_audio_tokenizer_decode_step.onnx`, size: 351_400 },
  codecData: { url: `${CODEC}moss_audio_tokenizer_decode_shared.data`, size: 44_198_912 },
} as const satisfies Record<string, ModelFile>;

export type ModelFileName = keyof typeof MODEL_FILES;

/** The models' own files that hold what each group of the pack holds, in the order they are read. */
export const GROUP_FILES = {
  dictionary: ['dictionary'],
  heads: ['heads'],
  backbone: ['prefill', 'backbone'],
  acoustic: ['acoustic'],
  codec: ['codecMeta', 'codec', 'codecData'],
} as const satisfies Record<PackGroupName, readonly ModelFileName[]>;

/** Where the pack is by default. Host a copy elsewhere with `VieneuOptions.modelBase`. */
export const MODEL_BASE = 'https://webdev-toanpham.github.io/vieneu-tts-web/model/';

/** A part of the pack: `url` is its place under MODEL_BASE. */
export interface PackFile extends ModelFile {
  /** Its file's name: the part's, and a hash of its bytes. */
  file: string;
  /** What it holds a part of. */
  group: PackGroupName;
  /** Bytes once inflated. */
  rawSize: number;
}

/** The parts of the pack, by name ("heads", "backbone1"…), in the order they are loaded. */
export const PACK_FILES: Readonly<Record<string, PackFile>> = Object.fromEntries(
  Object.entries(pack.files as Record<string, { group: string; file: string; size: number; rawSize: number }>).map(([name, f]) => [
    name,
    { url: MODEL_BASE + f.file, file: f.file, size: f.size, group: f.group as PackGroupName, rawSize: f.rawSize },
  ]),
);

/** Total download, in bytes: the pack (~134 MB; the models' own files are 272 MB). */
export const DOWNLOAD_SIZE: number = Object.values(PACK_FILES).reduce((n, f) => n + f.size, 0);

/** Cache API bucket the files are kept in. */
export const CACHE_NAME = 'vieneu-tts-web-1';
