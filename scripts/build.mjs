// Builds dist/: index.js (the page side), worker.js (the model), and prefill-worker.js,
// codec-worker.js and helper.js (the backbone's prefill, the audio codec and the prefill's
// helper threads, started by worker.js and prefill-worker.js), as ES
// modules that a bundler (Vite, webpack…) or the browser itself can load, with no
// dependencies. Plus sea-g2p's WebAssembly next to the worker. (`npm run build` then emits the types.)
import { copyFileSync, rmSync } from 'node:fs';
import { rolldown } from 'rolldown';

const root = new URL('../', import.meta.url);
const at = (p) => decodeURIComponent(new URL(p, root).pathname);

rmSync(at('dist'), { recursive: true, force: true });

const bundle = await rolldown({
  cwd: at('.'),
  input: {
    index: at('src/index.ts'),
    worker: at('src/worker.ts'),
    'prefill-worker': at('src/prefill-worker.ts'),
    'codec-worker': at('src/codec-worker.ts'),
    helper: at('src/helper.ts'),
  },
  plugins: [
    {
      // In the sources the workers are .ts files (bundlers compile them); in dist, .js. The
      // modules that start them are entries, at the root of dist/ like the workers.
      name: 'worker-url',
      transform(code, id) {
        const starts = { '/src/tts.ts': ['worker'], '/src/worker.ts': ['prefill-worker', 'codec-worker', 'helper'], '/src/prefill-worker.ts': ['helper'] };
        const file = Object.keys(starts).find((f) => id.endsWith(f));
        if (!file) return null;
        for (const name of starts[file]) {
          const from = `new URL('./${name}.ts', import.meta.url)`;
          if (!code.includes(from)) throw new Error(`build: ${from} not found in ${file}`);
          code = code.replace(from, `new URL('./${name}.js', import.meta.url)`);
        }
        return code;
      },
    },
  ],
});
await bundle.write({ dir: at('dist'), format: 'esm', entryFileNames: '[name].js', chunkFileNames: 'chunks/[name]-[hash].js' });
await bundle.close();

// sea_g2p.js (inside worker.js now) loads it from new URL('sea_g2p_bg.wasm', import.meta.url).
copyFileSync(at('src/g2p/sea_g2p_bg.wasm'), at('dist/sea_g2p_bg.wasm'));
console.log('built dist/');
