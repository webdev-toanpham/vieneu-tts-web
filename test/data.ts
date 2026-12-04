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
