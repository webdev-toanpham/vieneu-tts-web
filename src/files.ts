// What the model downloads the first time, at fixed revisions so the files never change
// under the code (and the browser's cache stays valid): the int8 ONNX export of
// VieNeu-TTS v3 Turbo and its heads, the MOSS audio codec, and sea-g2p's dictionary.
// All three hosts allow cross-origin reads (CORS), which a cross-origin-isolated page needs.

const VIENEU = 'https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/61b85e3d937fbbacb387714180e8182823512523/onnx_int8/';
const CODEC = 'https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/resolve/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae/';
const SEA_G2P = 'https://raw.githubusercontent.com/pnnbao97/sea-g2p/v0.9.1/python/sea_g2p/';

export interface ModelFile {
  url: string;
  /** Bytes. */
  size: number;
}

/** Every file the model needs, by name. Host copies of the same files elsewhere with `VieneuOptions.files`. */
export const MODEL_FILES = {
  dictionary: { url: `${SEA_G2P}sea_g2p.bin`, size: 62_829_820 },
  heads: { url: `${VIENEU}vieneu_v3_heads.npz`, size: 52_219_622 },
  backbone: { url: `${VIENEU}vieneu_backbone_shared.data`, size: 103_891_968 },
  prefill: { url: `${VIENEU}vieneu_prefill.onnx`, size: 1_090_823 },
  decode: { url: `${VIENEU}vieneu_decode_step.onnx`, size: 1_062_040 },
  acoustic: { url: `${VIENEU}vieneu_acoustic_cached.onnx`, size: 7_207_223 },
  codecMeta: { url: `${CODEC}codec_browser_onnx_meta.json`, size: 17_036 },
  codec: { url: `${CODEC}moss_audio_tokenizer_decode_step.onnx`, size: 351_400 },
  codecData: { url: `${CODEC}moss_audio_tokenizer_decode_shared.data`, size: 44_198_912 },
} as const satisfies Record<string, ModelFile>;

export type ModelFileName = keyof typeof MODEL_FILES;

/** Total download, in bytes (~273 MB). */
export const DOWNLOAD_SIZE: number = Object.values(MODEL_FILES).reduce((n, f) => n + f.size, 0);

/** Cache API bucket the files are kept in. Bumped whenever MODEL_FILES changes. */
export const CACHE_NAME = 'vieneu-tts-web-1';
