#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# The seventh DSA layer is mixer 32, layers.57 in the original checkpoint.
set -euo pipefail
pack=${1:?TP4 pack}
dest=${2:?output directory}
mkdir -p "$dest"
for rank in 0 1 2 3; do
  file=$pack/rank$rank.1cw
  [[ $(head -c8 "$file") = 1CW00001 ]]
  read -r start size arena < <(od -An -tu8 -j16 -N24 -w24 "$file")
  meta=$(dd if="$file" iflag=skip_bytes,count_bytes skip="$start" count="$size" status=none)
  base=$(jq -er --argjson r "$rank" 'select(.rank==$r and .tp_size==4) | .file_data_offset_in_arena' <<< "$meta")
  names=(wq wo)
  if (( rank == 0 )); then names+=(wk wv); fi
  for key in "${names[@]}"; do
    read -r offset bytes < <(jq -er --arg k "layers.57.attention.$key.weight" '
      .tensors[] | select(.name==$k and .dtype=="fp16" and .layout=="row_major") |
      [.offset,.nbytes] | @tsv' <<< "$meta")
    (( offset >= base ))
    dst=$dest/$rank.$key
    dd if="$file" of="$dst" bs=1M iflag=skip_bytes,count_bytes skip="$((arena + offset - base))" count="$bytes" status=none
    [[ $(stat -c %s "$dst") == "$bytes" ]]
  done
done
sha256sum "$dest"/[0-3].w?
