#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
echo "Building IronHeart WebAssembly engine (wasm32-unknown-unknown)..."
RUSTFLAGS="-C target-feature=+simd128 -C strip=symbols" cargo build \
  --target wasm32-unknown-unknown \
  --lib \
  --release \
  --no-default-features

mkdir -p extension/wasm extension/models
for kind in belief play pass; do
  cp "models/$kind.ihbn" "extension/models/$kind.ihbn"
done
cp target/wasm32-unknown-unknown/release/ironheart.wasm extension/wasm/ironheart.wasm
node scripts/audit_release.mjs --check-heart-lead
ls -lh extension/wasm/ironheart.wasm
echo "Done! Reload the unpacked extension in chrome://extensions."
