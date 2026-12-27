#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Compile five distinct mistakes against the very same acceptance check.
set -euo pipefail
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d)
h=kernels/spec_decode/live_rows.h
mkdir -p "$tmp/kernels/spec_decode"
for edit in 's/drafts\[j\] = ~drafts\[j\]/drafts[j] = drafts[j]/' \
            's/p < threshold/p <= threshold/' \
            's/if (!observe)/if (true)/' \
            's/r < 4/r < 3/g' \
            's/rows - dropped/rows/'; do
  sed "$edit" "csrc/core/$h" > "$tmp/$h"
  ! cmp -s "csrc/core/$h" "$tmp/$h" || exit 10
  g++ -std=c++17 -O2 -I "$tmp" csrc/sm70/tests/test_live_rows.cpp -o "$tmp/judge"
  if "$tmp/judge"; then echo "MISSED $edit"; exit 11; else rc=$?; fi
  (( rc >= 1 && rc <= 4 )) || exit "$rc"
  echo "caught $edit"
done
rm "$tmp/$h" "$tmp/judge"
rmdir "$tmp/kernels/spec_decode" "$tmp/kernels" "$tmp"
