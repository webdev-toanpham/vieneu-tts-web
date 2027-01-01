// Large inputs some tests compare against (not in the repo): `npm run test-data` puts them in
// .test-data/, or an environment variable points at a copy. Tests that need them are
// skipped without.

const nodeFs = 'node:fs';
export const fs: { existsSync(p: string | URL): boolean; readFileSync(p: string | URL): Uint8Array } = await import(
  /* @vite-ignore */ nodeFs
);

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};

/** Path of a test input: `$variable`, else `.test-data/<file>`; null if neither exists. */
export function testData(variable: string, file: string): string | null {
  if (env[variable]) return env[variable]!;
  const local = new URL(`../.test-data/${file}`, import.meta.url);
  return fs.existsSync(local) ? decodeURIComponent(local.pathname) : null;
}

const nodeZlib = 'node:zlib';
/** gzip, as the packing script uses it. */
export const zlib: { gzipSync(data: Uint8Array, options?: { level?: number }): Uint8Array; gunzipSync(data: Uint8Array): Uint8Array } = await import(
  /* @vite-ignore */ nodeZlib
);

const nodeCrypto = 'node:crypto';
const hashes: { createHash(name: string): { update(data: Uint8Array): { digest(encoding: 'hex'): string } } } = await import(/* @vite-ignore */ nodeCrypto);
export const sha256 = (bytes: Uint8Array): string => hashes.createHash('sha256').update(bytes).digest('hex');

/** Whether two arrays hold the same bytes (the model's are too many for toEqual). */
export function sameBytes(a: ArrayBufferView, b: ArrayBufferView): boolean {
  const x = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  const y = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  if (x.length !== y.length) return false;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}
