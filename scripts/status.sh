#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
p=$(server_pid)
[[ -n "$p" ]] || { echo 'Not running.'; exit 1; }
echo "Running, process $p, $URL, log $(readlink "$RUN_DIR/server.log")"
curl -sf -m 5 "$URL/ready" || echo 'It does not answer yet.'
echo
