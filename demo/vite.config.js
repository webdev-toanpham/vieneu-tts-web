// `npm run demo`: the demo page, cross-origin isolated (WebAssembly threads need it).
import { defineConfig } from 'vite';

const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  root: decodeURIComponent(new URL('.', import.meta.url).pathname),
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: 'es' },
});
