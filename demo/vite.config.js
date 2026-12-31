// `npm run demo`: the demo page, cross-origin isolated (WebAssembly threads need it).
// `npm run demo:build`: the demo and the benchmark as static files in demo/dist, for any host
// and path (GitHub Pages: there, public/coi-sw.js makes the pages isolated; isolate.ts).
//
// The pages read the model pack from model/ next to them (`npm run pack` makes it in the
// project's model/): the servers here serve that folder, and the build copies it into
// demo/dist. Without it the pages download the models' own files, like any page whose pack
// cannot be had.
import { copyFileSync, createReadStream, existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { isAbsolute, join } from 'node:path';
import { defineConfig } from 'vite';

const root = decodeURIComponent(new URL('.', import.meta.url).pathname);
const project = decodeURIComponent(new URL('..', import.meta.url).pathname);
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

function modelPack() {
  let building = false;
  let outDir = `${root}dist`;
  const serve = (req, res, next) => {
    const part = /^\/model\/([\w.-]+)$/.exec((req.url ?? '').split('?')[0])?.[1];
    if (!part) return next();
    const file = `${project}model/${part}`;
    if (!existsSync(file)) {
      res.statusCode = 404; // not the dev server's page in its place
      return res.end('not in model/: npm run pack');
    }
    res.setHeader('Content-Type', 'application/octet-stream');
    res.setHeader('Content-Length', statSync(file).size);
    if (req.method === 'HEAD') return res.end(); // (the library asks for the headers of the parts to come)
    createReadStream(file).pipe(res);
  };
  return {
    name: 'model-pack',
    configResolved(config) {
      building = config.command === 'build';
      outDir = isAbsolute(config.build.outDir) ? config.build.outDir : join(config.root, config.build.outDir);
    },
    configureServer: (server) => void server.middlewares.use(serve),
    configurePreviewServer: (server) => void server.middlewares.use(serve),
    closeBundle() {
      if (!building) return;
      const parts = Object.values(JSON.parse(readFileSync(`${project}src/assets/pack.json`, 'utf8')).files).map((f) => f.file);
      // With what says where the parts come from, and their license: hosted together.
      const all = [...parts, 'NOTICE.txt', 'LICENSE.txt'];
      const missing = all.filter((f) => !existsSync(`${project}model/${f}`));
      if (missing.length) return console.warn(`demo: built without the model pack (${missing.length} of its ${all.length} files are not in model/: npm run pack)`);
      mkdirSync(join(outDir, 'model'), { recursive: true });
      for (const f of all) copyFileSync(`${project}model/${f}`, join(outDir, 'model', f));
      console.log(`demo: the model pack (${parts.length} parts) is in ${join(outDir, 'model')}`);
    },
  };
}

export default defineConfig({
  root,
  base: './',
  plugins: [modelPack()],
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: 'es' },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    rollupOptions: { input: { index: `${root}index.html`, bench: `${root}bench.html` } },
  },
});
