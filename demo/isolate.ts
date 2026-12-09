// On a host that cannot send the cross-origin isolation headers (GitHub Pages), a service
// worker of the demo's own adds them (public/coi-sw.js): registered on the first visit, after
// which the page loads once more, isolated. Where that does not work, the demo goes on without
// (the model then reads its prompts on one thread).

const RELOADED = 'vieneu-coi-reloaded';

/** Resolves once the page can go on; on the first visit, it reloads the page instead. */
export async function isolate(): Promise<void> {
  if (crossOriginIsolated || !isSecureContext || !('serviceWorker' in navigator)) return;
  let reloaded = false;
  try {
    reloaded = sessionStorage.getItem(RELOADED) !== null;
  } catch {
    return; // no storage to guard the reload: go on as it is
  }
  if (reloaded) return; // loaded again and still not isolated: this browser will not be
  try {
    await navigator.serviceWorker.register('./coi-sw.js');
    // The page is controlled once the worker has claimed it; its next load gets the headers.
    if (!navigator.serviceWorker.controller) await new Promise((resolve) => navigator.serviceWorker.addEventListener('controllerchange', resolve, { once: true }));
  } catch (err) {
    console.warn('vieneu-tts-web demo: no service worker, not isolated', err);
    return;
  }
  sessionStorage.setItem(RELOADED, '1');
  location.reload();
  await new Promise(() => undefined); // the page is going away
}
