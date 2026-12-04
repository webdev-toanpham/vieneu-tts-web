#!/usr/bin/env bash
# Builds sea-g2p (Vietnamese text normalization + phonemizer used by VieNeu-TTS) as a
# WebAssembly module, into src/g2p/ (committed, so building the library needs no Rust).
#
# Needs: git, a Rust toolchain with the wasm32-unknown-unknown target, wasm-pack.
#   brew install rustup wasm-pack && rustup toolchain install stable --profile minimal \
#     && rustup target add wasm32-unknown-unknown
#
# The version must match the one the VieNeu-TTS model was trained and served with
# (its uv.lock pins sea-g2p 0.9.1): the phonemes it produces are the model's input.
set -euo pipefail

# Homebrew's rustup is keg-only: its cargo is not on PATH by default.
command -v cargo >/dev/null || export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"

VERSION=v0.9.1
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../../src/g2p"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

git clone --quiet --depth 1 --branch "$VERSION" https://github.com/pnnbao97/sea-g2p.git "$work/sea-g2p"
cd "$work/sea-g2p"
git apply "$here/sea-g2p-wasm.patch"
wasm-pack build --release --target web --out-name sea_g2p --out-dir "$work/pkg" . \
  --no-default-features --features wasm

mkdir -p "$out"
cp "$work/pkg/sea_g2p.js" "$work/pkg/sea_g2p.d.ts" "$work/pkg/sea_g2p_bg.wasm" "$work/pkg/sea_g2p_bg.wasm.d.ts" "$out/"
cp "$work/sea-g2p/LICENSE" "$out/LICENSE"
echo "sea-g2p $VERSION (wasm) -> $out"
