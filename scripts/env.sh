#!/usr/bin/env bash
# Every step sources this file: the same folders, tools and port for all of them.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
export HONEYPOT_HOME="${HONEYPOT_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/v100-honeypot}"
if [[ "$HONEYPOT_HOME" != /* || "$(realpath -m "$HONEYPOT_HOME")/" == "$ROOT/"* ]]; then
    echo 'Set HONEYPOT_HOME to an absolute folder outside this checkout.' >&2
    exit 2
fi
export MODEL_DIR="${MODEL_DIR:-$HONEYPOT_HOME/model}" PACK_DIR="${PACK_DIR:-$HONEYPOT_HOME/packs}"
export BUILD_DIR="${BUILD_DIR:-$HONEYPOT_HOME/build}" RUN_DIR="$HONEYPOT_HOME/run"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}" PORT="${PORT:-18047}" JOBS="${JOBS:-$(nproc)}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
ONECAT="$BUILD_DIR/cargo/release/onecat"
URL="http://127.0.0.1:$PORT"

server_pid() {  # prints the process of the server that scripts/start.sh started, nothing when there is none
    local p
    [[ -s "$RUN_DIR/pid" ]] || return 0
    p=$(<"$RUN_DIR/pid")
    [[ -e "/proc/$p" && "$(readlink "/proc/$p/exe" 2>/dev/null)" == "$(realpath -m "$ONECAT")"* ]] && echo "$p" || true
}
