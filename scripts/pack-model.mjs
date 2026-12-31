// Makes the model pack: what the library downloads, about half the size of the models' own
// files (src/pack.ts says how; src/packer.ts makes it). From those files, in .test-data/
// (downloaded first if they are not there), it writes
//   model/<part>-<hash>.bin     the parts, to put on a host (README: "The model pack")
//   model/NOTICE.txt            where they come from and under what license, to host with them
//   model/LICENSE.txt           that license (Apache-2.0: the models', and this project's)
//   src/assets/pack.json        their names and sizes, which the library is built with
//
//   node scripts/pack-model.mjs [--out DIR] [--codec-bits N] [--part-size MB]
//   node scripts/pack-model.mjs --check [DIR or URL]
//
// --codec-bits   bits of mantissa kept in the codec's float32 weights (16; 23 keeps them whole)
// --part-size    most megabytes of a part (19)
// --check        makes nothing: reads the parts src/assets/pack.json names, from DIR (model/)
//                or from the URL they are hosted under, and tells whether each is the file
//                the library expects, holding what these sources give.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { gunzipSync, gzipSync } from 'node:zlib';
import { rolldown } from 'rolldown';

const root = new URL('../', import.meta.url);
const at = (p) => decodeURIComponent(new URL(p, root).pathname);
const MB = (n) => (n / 1e6).toFixed(2).padStart(7);
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
/** A part's file: its name, and the start of its bytes' hash (a changed part is another file). */
const fileOf = (part) => `${part.name}-${sha256(part.bytes).slice(0, 10)}.bin`;
const PART_FILE = /^[a-z]+\d*-[0-9a-f]{10}\.bin$/;

const args = process.argv.slice(2);
const option = (name) => {
  const i = args.indexOf(name);
  if (i < 0) return undefined;
  const value = args[i + 1];
  const bare = value === undefined || value.startsWith('--');
  args.splice(i, bare ? 1 : 2);
  return bare ? '' : value;
};
const check = option('--check');
const out = option('--out') || 'model';
const codecBits = Number(option('--codec-bits') || 16);
const partBytes = Math.round(Number(option('--part-size') || 19) * 1e6);
if (args.length || !(codecBits >= 1 && codecBits <= 23) || !(partBytes > 0)) {
  console.error('usage: node scripts/pack-model.mjs [--out DIR] [--codec-bits 1…23] [--part-size MB] | --check [DIR or URL]');
  process.exit(2);
}

// The models' own files, at the revisions src/files.ts pins.
execFileSync(process.execPath, [at('scripts/fetch-test-data.mjs')], { stdio: 'inherit' });

// The packer is TypeScript, like the library: bundled to run here.
const work = mkdtempSync(join(tmpdir(), 'vieneu-pack-'));
let packer;
try {
  const bundle = await rolldown({ cwd: at('.'), input: at('src/packer.ts'), platform: 'node', logLevel: 'silent' });
  await bundle.write({ file: join(work, 'packer.mjs'), format: 'esm' });
  await bundle.close();
  packer = await import(pathToFileURL(join(work, 'packer.mjs')).href);
} finally {
  rmSync(work, { recursive: true, force: true });
}

const files = Object.fromEntries(Object.entries(packer.MODEL_FILES).map(([name, f]) => [name, new Uint8Array(readFileSync(at(`.test-data/${f.url.split('/').pop()}`)))]));
const original = Object.values(packer.MODEL_FILES).reduce((n, f) => n + f.size, 0);
const manifestPath = at('src/assets/pack.json');

if (check !== undefined) {
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
  const from = check || 'model';
  const read = async (file) => {
    if (!/^https?:/.test(from)) return new Uint8Array(readFileSync(join(from, file)));
    const res = await fetch(new URL(file, from.endsWith('/') ? from : `${from}/`));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return new Uint8Array(await res.arrayBuffer());
  };
  // The parts again, cut where the manifest's were: what they inflate to does not depend on
  // the gzip that made them (the fastest will do here).
  const cuts = {};
  for (const f of Object.values(manifest.files)) (cuts[f.group] ??= []).push(f.tensors);
  const parts = await packer.buildPack(files, { codecBits: manifest.codecBits, cuts, gzip: (b) => gzipSync(b, { level: 1 }) });
  let bad = 0;
  const problem = (what) => (bad++, console.error(what));
  if (parts.map((p) => p.name).join() !== Object.keys(manifest.files).join()) problem(`pack.json names ${Object.keys(manifest.files).join(', ')}; these sources give ${parts.map((p) => p.name).join(', ')}`);
  for (const part of parts) {
    const entry = manifest.files[part.name];
    if (!entry) continue;
    try {
      if (sha256(part.raw) !== entry.sha256) throw new Error('pack.json is not of these sources and this packer (run `npm run pack`)');
      const bytes = await read(entry.file);
      if (bytes.length !== entry.size) throw new Error(`${bytes.length} bytes, pack.json says ${entry.size}`);
      if (!entry.file.endsWith(`-${sha256(bytes).slice(0, 10)}.bin`)) throw new Error('its hash is not the one in its name');
      if (sha256(gunzipSync(bytes)) !== entry.sha256) throw new Error('holds something else than these sources give');
      console.log(`${entry.file}: ok`);
    } catch (err) {
      problem(`${entry.file}: ${err.message}`);
    }
  }
  console.log(bad ? `${bad} problem(s)` : `the pack at ${from} is the one the library expects, and what these sources give`);
  process.exit(bad ? 1 : 0);
}

console.log(`packing (codec: ${codecBits} bits of mantissa; parts of at most ${partBytes / 1e6} MB)…`);
const parts = await packer.buildPack(files, { codecBits, partBytes, gzip: (b) => gzipSync(b, { level: 9 }) });

mkdirSync(at(out), { recursive: true });
for (const f of readdirSync(at(out))) if (PART_FILE.test(f)) rmSync(join(at(out), f));
// `tensors` and `sha256` (of what the part inflates to) are for --check and the tests: they
// make the same parts again from the sources. The library reads the rest.
const manifest = { format: 1, codecBits, partBytes, files: {} };
const groups = {};
for (const part of parts) {
  const file = fileOf(part);
  writeFileSync(join(at(out), file), part.bytes);
  manifest.files[part.name] = { group: part.group, file, size: part.bytes.length, rawSize: part.raw.length, tensors: part.tensors, sha256: sha256(part.raw) };
  groups[part.group] = (groups[part.group] ?? 0) + part.bytes.length;
  console.log(`  ${file.padEnd(28)} ${MB(part.bytes.length)} MB  (${MB(part.raw.length)} MB inflated)`);
}
// What the parts are made of, and how they differ: the sources' license asks for it of whoever hosts them.
writeFileSync(
  join(at(out), 'NOTICE.txt'),
  `vieneu-tts-web model pack

These files are the model files listed below, made smaller to download by vieneu-tts-web
(https://github.com/webdev-toanpham/vieneu-tts-web: src/pack.ts says how, scripts/pack-model.mjs
makes them). They hold the same weights in another container, gzip-compressed, with these
changes:
- the heads' audio embedding table is stored as the int8 rows the library computes from it;
- the dictionary is stored without its Thai and Indonesian tables;
- the audio codec's float32 weights are ${codecBits < 23 ? `rounded to ${codecBits} bits of mantissa` : 'stored whole'};
- the ONNX graphs themselves are left out (the library does not run them).
Everything else is, bit for bit, what the files below hold.

${Object.values(packer.MODEL_FILES)
  .map((f) => `- ${f.url}`)
  .join('\n')}

VieNeu-TTS v3 Turbo (https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo), the MOSS Audio
Tokenizer Nano (https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX) and sea-g2p
(https://github.com/pnnbao97/sea-g2p) are licensed under the Apache License, Version 2.0, and so
are these files: see LICENSE.txt beside this file, or http://www.apache.org/licenses/LICENSE-2.0
`,
);
copyFileSync(at('LICENSE'), join(at(out), 'LICENSE.txt'));
const changed = !existsSync(manifestPath) || JSON.stringify(JSON.parse(readFileSync(manifestPath, 'utf8'))) !== JSON.stringify(manifest);
writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
const total = parts.reduce((n, p) => n + p.bytes.length, 0);
console.log(Object.entries(groups).map(([g, n]) => `${g} ${MB(n).trim()} MB`).join(', '));
console.log(`${parts.length} parts, ${MB(total).trim()} MB in ${out}/ (the models' own files: ${MB(original).trim()} MB; ${((1 - total / original) * 100).toFixed(1)}% less)`);
console.log(changed ? 'src/assets/pack.json changed: host the new parts, then build the library.' : 'src/assets/pack.json is unchanged.');
