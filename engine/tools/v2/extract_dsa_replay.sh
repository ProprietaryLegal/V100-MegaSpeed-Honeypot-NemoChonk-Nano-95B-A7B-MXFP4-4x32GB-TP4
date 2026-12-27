#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Write only the FP16 tensors used by test_dsa_decode_replay from a TP4 1CW pack.
set -euo pipefail
pack=${1:?TP4 pack folder}
dest=${2:?output folder}
mkdir -p "$dest"
for rank in 0 1 2 3; do
  file=$pack/rank$rank.1cw
  [[ $(head -c8 "$file") = 1CW00001 ]]
  read -r start size arena < <(od -An -tu8 -j16 -N24 -w24 "$file")
  meta=$(dd if="$file" iflag=skip_bytes,count_bytes skip="$start" count="$size" status=none)
  base=$(jq -er --argjson r "$rank" 'select(.rank == $r and .tp_size == 4) | .file_data_offset_in_arena' <<< "$meta")
  for layer in layers.5 mtp.layers.0; do
    names=(wq.weight wo.weight)
    if (( rank == 0 )); then
      names+=(wk.weight wv.weight indexer.wq_b.weight indexer.wk.weight indexer.weights_proj.weight
              indexer.q_input_norm.weight indexer.q_input_norm.bias indexer.k_norm.weight indexer.k_norm.bias)
    fi
    for name in "${names[@]}"; do
      key=$layer.attention.$name
      read -r offset bytes < <(jq -er --arg key "$key" '.tensors[] | select(.name == $key and .dtype == "fp16" and .layout == "row_major") | [.offset,.nbytes] | @tsv' <<< "$meta")
      dst=$dest/$rank.$key
      (( offset >= base ))
      dd if="$file" of="$dst" bs=1M iflag=skip_bytes,count_bytes skip="$((arena + offset - base))" count="$bytes" status=none
      [[ $(stat -c %s "$dst") == "$bytes" ]]
    done
  done
done
