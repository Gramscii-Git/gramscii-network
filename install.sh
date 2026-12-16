#!/bin/sh
# Gramscii Network's installer, for macOS and Linux:
#
#   curl -LsSf https://github.com/Gramscii-Git/gramscii-network/releases/latest/download/install.sh | sh
#
# It installs uv if it is missing, then gramscii-network with uv, then runs `gramscii-network setup`, which installs
# llama-server if it is missing, brings this computer into the network on the wifi, or makes one, and runs it as a
# service of this user. Run it again to update: setup keeps the network this computer is in.
set -eu

VERSION=0.10.1
WHEEL="https://github.com/Gramscii-Git/gramscii-network/releases/download/v$VERSION/gramscii_network-$VERSION-py3-none-any.whl"

if ! command -v uv >/dev/null 2>&1; then
    if [ ! -x "$HOME/.local/bin/uv" ]; then
        echo "Installing uv, which installs Python programs (https://docs.astral.sh/uv/)..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    PATH="$HOME/.local/bin:$PATH"
fi

echo "Installing gramscii-network $VERSION..."
uv tool install --force --python 3.12 "$WHEEL"
PATH="$(uv tool dir --bin):$PATH"
export PATH

# setup asks questions: they reach the terminal even when this script came through a pipe.
if [ -t 0 ]; then
    exec gramscii-network setup
elif (: </dev/tty) 2>/dev/null; then
    exec gramscii-network setup </dev/tty
else
    echo "gramscii-network $VERSION is installed: run \`gramscii-network setup\` in a terminal to join a network."
fi
