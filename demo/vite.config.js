// `npm run demo`: the demo page, cross-origin isolated (WebAssembly threads need it).
// `npm run demo:build`: the demo and the benchmark as static files in demo/dist, for any host
// and path (GitHub Pages: there, public/coi-sw.js makes the pages isolated; isolate.ts).
import { defineConfig } from 'vite';

const root = decodeURIComponent(new URL('.', import.meta.url).pathname);
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  root,
  base: './',
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: 'es' },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    rollupOptions: { input: { index: `${root}index.html`, bench: `${root}bench.html` } },
  },
});
