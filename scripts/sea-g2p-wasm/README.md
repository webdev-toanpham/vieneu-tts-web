# sea-g2p for the browser

[sea-g2p](https://github.com/pnnbao97/sea-g2p) (Apache-2.0) turns Vietnamese text into
the phonemes VieNeu-TTS reads: it normalizes numbers, dates, units, abbreviations, URLs…
and phonemizes Vietnamese with English code-switching. It is written in Rust and ships
for Python; `build.sh` builds it as WebAssembly so VieNeu-TTS can run in the browser.

`sea-g2p-wasm.patch` (against tag `v0.9.1`, the version VieNeu-TTS pins):

- the Python bindings (PyO3), the memory map and rayon become optional features
  (`python`, `mmap`; both on by default, so the Python build is unchanged);
- the dictionary can be read from bytes in memory, shared by the normalizer and the
  G2P engine without a second copy (`PhonemeDict::from_bytes`, `G2PEngine::from_bytes`);
- `src/wasm.rs` (feature `wasm`) exposes `SeaG2p` (`run`, `normalize`, `phonemize`)
  and `puncNorm` through wasm-bindgen — the same pipeline as `SEAPipeline("vi")`.

The output (`sea_g2p.js` + `sea_g2p_bg.wasm`) is committed under `src/g2p/`, so
building the library needs no Rust. The 63 MB dictionary is not: the library downloads
`python/sea_g2p/sea_g2p.bin` of the same tag from GitHub.

    bash scripts/sea-g2p-wasm/build.sh

Checked against the Python package on the sample book and tricky normalization cases
(numbers, dates, money, units, URLs, emails, English words): identical output.
