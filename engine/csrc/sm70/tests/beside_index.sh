#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Emit absolute byte ranges in the four .1cw files for bench_moe_beside.
set -euo pipefail
for rank in 0 1 2 3; do
  file=$1/rank$rank.1cw
  [[ $(head -c 8 "$file") == 1CW00001 ]]
  read -r start length data bytes < <(od -An -w32 -t u8 -j16 -N32 "$file")
  [[ $((data + bytes)) == "$(stat -c %s "$file")" ]]
  dd if="$file" iflag=skip_bytes,count_bytes skip="$start" count="$length" status=none |
    jq -er --argjson rank "$rank" --argjson data "$data" '
      select(.format == "1cw_v1" and .tp_size == 4 and .rank == $rank)
      | .file_data_offset_in_arena as $base
      | .tensors[]
      | select((.name|test("^layers\\.(14|16|18)\\.")) or .name=="embed_tokens.weight")
      | select(.offset >= $base)
      | [$rank,.name,($data+.offset-$base),.nbytes] | @tsv'
done
