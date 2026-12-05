/// <reference lib="webworker" />
// A helper thread of the prefill (pool.ts): it shares the backbone's memory and computes its
// columns of each int8 matrix product until told to stop.

import { helperLoop, type HelperInit } from './pool';

declare const self: DedicatedWorkerGlobalScope;

self.onmessage = (e: MessageEvent<HelperInit>) => {
  self.postMessage('ready');
  helperLoop(e.data);
};
