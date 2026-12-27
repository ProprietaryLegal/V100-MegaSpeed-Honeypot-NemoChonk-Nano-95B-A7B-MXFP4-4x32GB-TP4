#!/usr/bin/env bash
# Starts the server on the four cards of CUDA_VISIBLE_DEVICES and waits until it answers. More words go to `onecat serve` as they are.
# The first start packs the weights for the cards into $PACK_DIR (58 GB); later starts read that pack.
source "$(dirname "$0")/env.sh"
p=$(server_pid)
[[ -z "$p" ]] || { echo "The server runs already, process $p, $URL." >&2; exit 1; }
[[ -x "$ONECAT" ]] || { echo 'Run scripts/build.sh first.' >&2; exit 1; }
[[ -s "$MODEL_DIR/params.json" ]] || { echo 'Run scripts/model.sh first.' >&2; exit 1; }
python3 -I tools/hardware.py
while read -r switch _; do [[ "$switch" == ONECAT_*=* ]] && export "${switch?}"; done < config/switches
mkdir -p "$RUN_DIR" "$PACK_DIR"
if [[ "${ONECAT_M5_DRAFT_HEAD:-0}" == 1 ]]; then  # the drafter's small word table, made once from the model (420 MB, seconds)
    export ONECAT_M5_DRAFT_HEAD_DIR="$PACK_DIR/draft-head-768"
    if [[ ! -d "$ONECAT_M5_DRAFT_HEAD_DIR" ]]; then
        new=$(mktemp -d "$PACK_DIR/draft-head.XXXXXX")
        "$BUILD_DIR/draft_head" "$MODEL_DIR/consolidated-00004-of-00004.safetensors" config/draft-head-768.f16 "$new"
        mv "$new" "$ONECAT_M5_DRAFT_HEAD_DIR"
    fi
fi
log="$RUN_DIR/server-$(date -u +%Y%m%dT%H%M%SZ).log"
ln -sfn "$log" "$RUN_DIR/server.log"
LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64" setsid "$ONECAT" serve --model "$MODEL_DIR" --served-name nemochonk-nano --cache-dir "$PACK_DIR" --tp 4 \
    --gpu-memory-util 0.96 --host "${HOST:-127.0.0.1}" --port "$PORT" "$@" > "$log" 2>&1 < /dev/null &
p=$!
echo "$p" > "$RUN_DIR/pid"
echo "Starting, process $p, log $log"
until curl -sf -m 3 "$URL/ready" > /dev/null; do
    [[ -e "/proc/$p" ]] || { echo 'The server ended while starting:' >&2; tail -n 20 "$log" >&2; exit 1; }
    sleep 1
done
if grep -q 'left 0 GDN prefix snapshot slots' "$log"; then
    echo 'Warning: no card memory is left for saved chats. Every follow-up will read its chat again. See RUNNING.md, Memory.' >&2
fi
echo "Ready at $URL (model nemochonk-nano)."
