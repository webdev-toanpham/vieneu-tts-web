// Downloads the large files some tests compare against into .test-data/ (~275 MB):
// sea-g2p's dictionary, the model's heads and its backbone, at the revisions src/files.ts pins.
import { createWriteStream, existsSync, mkdirSync, statSync } from 'node:fs';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

const dir = new URL('../.test-data/', import.meta.url);
const VIENEU = 'https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/61b85e3d937fbbacb387714180e8182823512523/onnx_int8/';
const CODEC = 'https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/resolve/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae/';
const files = {
  'sea_g2p.bin': ['https://raw.githubusercontent.com/pnnbao97/sea-g2p/v0.9.1/python/sea_g2p/sea_g2p.bin', 62_829_820],
  'vieneu_v3_heads.npz': [`${VIENEU}vieneu_v3_heads.npz`, 52_219_622],
  'vieneu_prefill.onnx': [`${VIENEU}vieneu_prefill.onnx`, 1_090_823],
  'vieneu_decode_step.onnx': [`${VIENEU}vieneu_decode_step.onnx`, 1_062_040],
  'vieneu_acoustic_cached.onnx': [`${VIENEU}vieneu_acoustic_cached.onnx`, 7_207_223],
  'moss_audio_tokenizer_decode_step.onnx': [`${CODEC}moss_audio_tokenizer_decode_step.onnx`, 351_400],
  'moss_audio_tokenizer_decode_shared.data': [`${CODEC}moss_audio_tokenizer_decode_shared.data`, 44_198_912],
  'codec_browser_onnx_meta.json': [`${CODEC}codec_browser_onnx_meta.json`, 17_036],
  'vieneu_backbone_shared.data': [`${VIENEU}vieneu_backbone_shared.data`, 103_891_968],
};

mkdirSync(dir, { recursive: true });
for (const [name, [url, size]] of Object.entries(files)) {
  const path = new URL(name, dir);
  if (existsSync(path) && statSync(path).size === size) {
    console.log(`${name}: already there`);
    continue;
  }
  console.log(`${name}: downloading ${(size / 1e6).toFixed(0)} MB…`);
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  await pipeline(Readable.fromWeb(res.body), createWriteStream(path));
  if (statSync(path).size !== size) throw new Error(`${name}: expected ${size} bytes, got ${statSync(path).size}`);
}
