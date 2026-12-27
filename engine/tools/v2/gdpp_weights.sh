#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Reproduce the Mistral5 prompt mixer's fused input stride on each TP4 rank.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 PACK_DIR OUTPUT_DIR" >&2; exit 2; }
out=$2
mkdir -p "$out"
tensor() {
  local key=$1 dtype=$2 bytes=$3 pos
  pos=$(jq -er --arg k "$key" --arg t "$dtype" --argjson b "$bytes" '
    map(select(.name==$k and .dtype==$t and .nbytes==$b and .layout=="row_major" and .offset>=0)) |
    if length==1 then .[0].offset else error($k) end' <<< "$meta")
  dd if="$pack" bs=1M iflag=skip_bytes,count_bytes skip="$((data + pos + ${4:-0}))" count="${5:-$bytes}" status=none
}
for r in 0 1 2 3; do
  pack=$1/rank$r.1cw
  [[ $(head -c 8 "$pack") == 1CW00001 ]]
  read -r offset size data < <(od -An -tu8 -j16 -N24 -w24 "$pack")
  meta=$(dd if="$pack" iflag=skip_bytes,count_bytes skip="$offset" count="$size" status=none |
    jq -ce --argjson r "$r" 'select(.rank==$r and .tp_size==4 ) | .file_data_offset_in_arena as $base |
      [.tensors[] | select(.name|startswith("layers.0.attention.") or startswith("layers.2.attention.")) | .offset -= $base]')
  jq -e 'all(.[]; (.name|endswith("conv1d.bias")|not))' <<< "$meta" >/dev/null
  for layer in 0 2; do
    a=layers.$layer.attention
    {
      tensor "$a.wq.weight" fp16 $((768*6144))
      tensor "$a.wk.weight" fp16 $((2304*6144))
      tensor "$a.wv.weight" fp16 $((1152*6144))
      tensor "$a.wo_gate.weight" fp16 $((384*6144))
      tensor "$a.w_decay.weight" fp16 $((6*6144))
      tensor "$a.w_beta.weight" fp16 $((18*6144))
      head -c $((8*6144)) /dev/zero
      tensor "$a.wo.weight" fp16 $((3072*384*2))
      tensor "$a.q_conv1d.weight" fp16 $((768*8))
      tensor "$a.k_conv1d.weight" fp16 $((2304*8))
      tensor "$a.v_conv1d.weight" fp16 $((1152*8))
      tensor "$a.o_norm.weight" fp16 768
      tensor "$a.decay.A_log" fp32 24
      tensor "$a.decay.dt_bias" fp32 24
    } > "$out/$r.$layer.bin"
    sha256sum "$out/$r.$layer.bin"
  done
done
