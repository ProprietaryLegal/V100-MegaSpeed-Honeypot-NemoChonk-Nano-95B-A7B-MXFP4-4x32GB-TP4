#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Print four byte offsets for test_kstop_tp4. No staging of the 1.6 GB head.
set -euo pipefail
for rank in 0 1 2 3; do
  f=$1/rank$rank.1cw
  read -r manifest size base < <(od -An -tu8 -j16 -N24 -w24 "$f")
  offset=$(dd if="$f" bs=1M iflag=skip_bytes,count_bytes skip="$manifest" count="$size" status=none |
    jq -er --argjson r "$rank" 'select(.rank==$r and .tp_size==4) | .file_data_offset_in_arena as $off |
      .tensors[] | select(.name=="lm_head.weight" and .dtype=="fp16" and .nbytes==402653184 and .shape==[65536,3072]) | .offset-$off')
  ((offset >= 0 && base+offset+402653184 <= $(stat -c%s "$f")))
  echo "$((base+offset))"
done
