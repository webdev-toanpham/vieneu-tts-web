// vieneu-tts-web: VieNeu-TTS v3 Turbo (Vietnamese text-to-speech) running in the browser.

import { CACHE_NAME } from './files';

export { VieneuTTS, type VieneuOptions, type SynthesizeOptions, type Speech, type SpeechEstimate } from './tts';
export { DEFAULT_VOICE, listVoices, type VoiceInfo } from './voices';
export { hasWasmSimd, isSupported, supportIssue, type SupportIssue } from './support';
export { CACHE_NAME, DOWNLOAD_SIZE, MODEL_BASE, MODEL_FILES, PACK_FILES, type ModelFile, type ModelFileName, type PackFile } from './files';
export type { OrtWasmPaths, SpeechStats } from './protocol';
export type { Int8Kernel } from './simd';
export { toInt16, toWav } from './wav';
export { StreamPlayer, type StreamPlayerOptions } from './player';

/** Deletes the downloaded model from the browser's cache (it downloads again when next needed). */
export async function clearCache(cacheName: string = CACHE_NAME): Promise<boolean> {
  return typeof caches === 'undefined' ? false : caches.delete(cacheName);
}
