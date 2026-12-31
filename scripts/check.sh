#!/bin/sh
# Builds MoEMetal with its tests in ./build and runs every check that needs no model file.
# Close other heavy applications first. Usage: scripts/check.sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
[ -x .venv/bin/python ] || { python3 -m venv .venv; .venv/bin/python -m pip install --quiet ./gguf-py; }
CMAKE="$(command -v cmake || true)"
if [ -z "$CMAKE" ]; then
    .venv/bin/python -m pip install --quiet cmake
    CMAKE=.venv/bin/cmake
fi
CTEST="$(dirname "$(command -v "$CMAKE")")/ctest"
NATIVE="test-les-protected-cache test-les-active-ranges test-metal-moe-phases test-indexer-keys test-kv-grow
    test-kv-state-compat test-metal-hc-fusion test-metal-qwen4 test-ssd-rows test-recurrent-reset test-moemetal-update"

"$CMAKE" -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON > /dev/null
"$CMAKE" --build build --target moemetal forced-decode $NATIVE -j "$(sysctl -n hw.ncpu)"

"$CTEST" --test-dir build -R "^($(echo $NATIVE | tr ' ' '|')|test-metal-lent-experts)\$" --output-on-failure
.venv/bin/python tests/test-moemetal-onboarding.py
.venv/bin/python tests/test-moemetal-router.py build/bin/moemetal
.venv/bin/python tests/test-benchmarks.py
echo "All checks passed."
