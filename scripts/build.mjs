// Builds dist/: index.js (the page side) and worker.js (the model), as ES modules that a
// bundler (Vite, webpack…) or the browser itself can load; onnxruntime-web stays an import.
// Plus sea-g2p's WebAssembly next to the worker. (`npm run build` then emits the types.)
import { copyFileSync, rmSync } from 'node:fs';
import { rolldown } from 'rolldown';

const root = new URL('../', import.meta.url);
const at = (p) => decodeURIComponent(new URL(p, root).pathname);

rmSync(at('dist'), { recursive: true, force: true });

const bundle = await rolldown({
  cwd: at('.'),
  input: { index: at('src/index.ts'), worker: at('src/worker.ts') },
  external: [/^onnxruntime-web(\/|$)/],
  plugins: [
    {
      // In the sources the worker is worker.ts (bundlers compile it); in dist, worker.js.
      name: 'worker-url',
      transform(code, id) {
        if (!id.endsWith('/src/tts.ts')) return null;
        const from = "new URL('./worker.ts', import.meta.url)";
        if (!code.includes(from)) throw new Error(`build: ${from} not found in tts.ts`);
        return code.replace(from, "new URL('./worker.js', import.meta.url)");
      },
    },
  ],
});
await bundle.write({ dir: at('dist'), format: 'esm', entryFileNames: '[name].js', chunkFileNames: 'chunks/[name]-[hash].js' });
await bundle.close();

// sea_g2p.js (inside worker.js now) loads it from new URL('sea_g2p_bg.wasm', import.meta.url).
copyFileSync(at('src/g2p/sea_g2p_bg.wasm'), at('dist/sea_g2p_bg.wasm'));
console.log('built dist/');
