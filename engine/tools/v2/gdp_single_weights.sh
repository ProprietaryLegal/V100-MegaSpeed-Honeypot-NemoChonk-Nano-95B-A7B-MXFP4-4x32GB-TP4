#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Extract the first GDP layer exactly as the Mistral 5 TP4 loader concatenates it.
# Arguments: rank0.1cw and an output directory for test_gdp_single.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 rank0.1cw DIR" >&2; exit 2; }
pack=$1
out=$2
mkdir -p "$out"
[[ $(head -c 8 "$pack") == 1CW00001 ]]
read -r offset size data < <(od -An -tu8 -j16 -N24 -w24 "$pack")
meta=$(dd if="$pack" iflag=skip_bytes,count_bytes skip="$offset" count="$size" status=none |
  jq -ce 'select(.rank==0 and .tp_size==4 and .file_data_offset_in_arena==0) |
          [.tensors[] | select((.name|startswith("layers.0.")) or
            (.name|startswith("layers.1.ffn_")) or .name=="embed_tokens.weight")]')
jq -e 'all(.[]; (.name|endswith("conv1d.bias")|not))' <<< "$meta" >/dev/null
tensor() {
  local key=$1 dtype=$2 bytes=$3 pos
  pos=$(jq -er --arg k "$key" --arg t "$dtype" --argjson b "$bytes" '
    map(select(.name==$k and .dtype==$t and .nbytes==$b and .layout=="row_major")) |
    if length==1 then .[0].offset else error($k) end' <<< "$meta")
  dd if="$pack" bs=1M iflag=skip_bytes,count_bytes skip="$((data + pos + ${4:-0}))" count="${5:-$bytes}" status=none
}
a=layers.0.attention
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
  tensor "${a}_norm.weight" fp16 6144
  tensor "${a}_connection.reader.read_logit" fp32 12
  tensor "${a}_connection.writer.write_logit" fp32 12
  tensor "${a}_connection.writer.discount.retention_logit" fp32 12
  tensor layers.1.ffn_connection.reader.read_logit fp32 12
  tensor layers.1.ffn_norm.weight fp16 6144
  # Embedding rows 8192..8447 supply varying inputs for the captured graph.
  tensor embed_tokens.weight fp16 $((262144*6144)) $((8192*6144)) $((256*6144))
} > "$out/layer.bin"
sha256sum "$out/layer.bin"
