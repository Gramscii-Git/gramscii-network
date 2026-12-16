#!/bin/sh
# Builds the web app into src/gramscii_network/web, where the phone door serves it from.
# Needs Rust with the wasm32-unknown-unknown target and wasm-bindgen-cli at the version Cargo.lock names.
set -eu
cd "$(dirname "$0")"
# Paths compiled into the app name no folder of this machine.
RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$(pwd)=/web" \
  cargo build --release --target wasm32-unknown-unknown
out=../src/gramscii_network/web
rm -rf "$out"
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" target/wasm32-unknown-unknown/release/gramscii_network_web.wasm
cp index.html main.js key.js style.css "$out"/
