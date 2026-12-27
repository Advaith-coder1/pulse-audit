#!/bin/sh
# Builds a single runnable file for the JS runtime (no CommonJS module support): detector + memory test.
# Usage: sh tests/build_bundle.sh && js-exec tests/.build/memory_bundle.js
cd "$(dirname "$0")/.." || exit 1
mkdir -p tests/.build
(sed '/^module.exports = {/,$d' js/detector.js; cat tests/memory_test.js) > tests/.build/memory_bundle.js
