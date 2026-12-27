#!/usr/bin/env bash
# The measurements of README.md, on the running server. Use a machine that does nothing else. More words go to tools/bench.py.
source "$(dirname "$0")/env.sh"
out="$HONEYPOT_HOME/results/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
python3 -I tools/bench.py run --url "$URL" --out "$out" --smi "nvidia-smi -i $CUDA_VISIBLE_DEVICES" "$@"
echo "Figures: $out/results.json and $out/SUMMARY.md"
