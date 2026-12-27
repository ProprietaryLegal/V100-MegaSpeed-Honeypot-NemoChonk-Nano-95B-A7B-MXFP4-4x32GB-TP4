#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# TP4 pack -> residual weights and a 3072 -> 1024 -> 3072 multiply pair.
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
  extract() {
    local key=$1 dtype=$2 dst=$dest/$3 offset bytes
    read -r offset bytes < <(jq -er --arg key "$key" --arg dt "$dtype" '.tensors[] |
      select(.name == $key and .dtype == $dt and .layout == "row_major") | [.offset,.nbytes] | @tsv' <<< "$meta")
    (( offset >= base ))
    dd if="$file" of="$dst" bs=1M iflag=skip_bytes,count_bytes skip="$((arena + offset - base))" count="$bytes" status=none
    [[ $(stat -c %s "$dst") == "$bytes" ]]
  }
  extract layers.5.attention.wq.weight fp16 "$rank.q"
  extract layers.5.attention.wo.weight fp16 "$rank.o"
  if (( rank == 0 )); then
    extract layers.0.attention_connection.writer.write_logit fp32 write
    extract layers.0.attention_connection.writer.discount.retention_logit fp32 retain
    extract layers.1.ffn_connection.reader.read_logit fp32 read1
    extract layers.1.ffn_norm.weight fp16 norm1
    extract layers.5.shortcut_moe_reader.read_logit fp32 read2
    extract layers.5.shortcut_moe_pre_norm.weight fp16 norm2
  fi
done
