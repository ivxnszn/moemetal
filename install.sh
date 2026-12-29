#!/bin/sh
# Builds MoEMetal and installs it for the current user. No Homebrew, no sudo.
#
#   ./install.sh              install to ~/.moemetal/app, with a link in ~/.local/bin
#   PREFIX=/path ./install.sh install somewhere else
#
# To remove it: rm -rf ~/.moemetal/app ~/.local/bin/moemetal ~/.local/bin/moemetal-chat
# Models stay in ~/.moemetal/models, and settings in ~/.config/moemetal.
set -eu
cd "$(dirname "$0")"
PREFIX="${PREFIX:-$HOME/.moemetal/app}"
LINKS="$HOME/.local/bin"
say() { printf '\n\033[1m%s\033[0m\n' "$1"; }
stop() { printf 'install.sh: %s\n' "$1" >&2; exit 1; }
fetch() {  # Python packages, inside the installation only.
    for attempt in 1 2 3; do
        "$PREFIX/libexec/bin/python" -m pip install --quiet --disable-pip-version-check --timeout 20 "$@" \
            2>> build-install.log && return
        echo "Download interrupted, trying again ($attempt of 3)"
    done
    stop "could not download the Python packages, see build-install.log. Check the network and run ./install.sh again."
}

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || stop "MoEMetal needs a Mac with Apple Silicon."
xcode-select -p >/dev/null 2>&1 || stop "Command Line Tools are missing. Run: xcode-select --install"
PYTHON=""
for name in python3 python3.14 python3.13 python3.12 python3.11 python3.10 /opt/homebrew/bin/python3; do
    if command -v "$name" >/dev/null 2>&1 && "$name" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        PYTHON="$name"; break
    fi
done
[ -n "$PYTHON" ] || stop "Python 3.10 or newer is missing. Get it from https://www.python.org/downloads/macos/"

say "1/3  Python tools"
mkdir -p "$PREFIX"
: > build-install.log
[ -x "$PREFIX/libexec/bin/python" ] || "$PYTHON" -m venv "$PREFIX/libexec"
fetch ./gguf-py
CMAKE="$(command -v cmake || true)"
if [ -z "$CMAKE" ]; then
    fetch cmake
    CMAKE="$PREFIX/libexec/bin/cmake"
fi

say "2/3  Build (a few minutes)"
"$CMAKE" -S . -B build-install -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" >> build-install.log 2>&1 || stop "configuration failed, see build-install.log"
"$CMAKE" --build build-install --target moemetal -j "$(sysctl -n hw.ncpu)" >> build-install.log 2>&1 || stop "build failed, see build-install.log"

say "3/3  Install"
"$CMAKE" --install build-install --component moemetal >> build-install.log 2>&1 || stop "installation failed, see build-install.log"
mkdir -p "$LINKS"
ln -sf "$PREFIX/bin/moemetal" "$LINKS/moemetal"
printf '#!/bin/sh\nexec "%s" "%s" "$@"\n' "$PREFIX/libexec/bin/python" "$PREFIX/share/moemetal/tools/moe/chat.py" > "$PREFIX/bin/moemetal-chat"
chmod +x "$PREFIX/bin/moemetal-chat"
ln -sf "$PREFIX/bin/moemetal-chat" "$LINKS/moemetal-chat"
"$PREFIX/bin/moemetal" --version

RUN=""
case ":$PATH:" in *":$LINKS:"*) ;; *) RUN="$LINKS/" ;; esac
cat <<END

Done. Next:
  ${RUN}moemetal         choose a model the first time, then start the server
  ${RUN}moemetal-chat    talk to it, from another Terminal window
END
