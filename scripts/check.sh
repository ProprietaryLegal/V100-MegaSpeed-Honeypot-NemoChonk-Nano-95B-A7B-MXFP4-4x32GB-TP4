#!/usr/bin/env bash
# check.sh --hardware : are the four cards, the links between them, the disk and the port what this build needs? Changes nothing.
# check.sh            : asks the running server three questions with known answers.
source "$(dirname "$0")/env.sh"
case "${1:-}" in
    --hardware) exec python3 -I tools/hardware.py ;;
    "") exec python3 -I tools/smoke.py "$URL" ;;
    *) echo "Usage: scripts/check.sh [--hardware]" >&2; exit 2 ;;
esac
