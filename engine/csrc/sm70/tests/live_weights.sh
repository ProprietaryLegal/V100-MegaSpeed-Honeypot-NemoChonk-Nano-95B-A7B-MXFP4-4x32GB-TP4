#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Extract one real MoE layer, the draft head shard and twelve embedding rows.
set -euo pipefail
pack=$1 out=$2
mkdir -p "$out"
for rank in 0 1 2 3; do
  f="$pack/rank$rank.1cw"
  read -r manifest size base < <(od -An -tu8 -j16 -N24 -w24 "$f")
  dd if="$f" bs=1M iflag=skip_bytes,count_bytes skip="$manifest" count="$size" status=none > "$out/$rank.json"
  extract_live() {
    local offset bytes
    read -r offset bytes < <(jq -er --arg name "$1" '.file_data_offset_in_arena as $off | .tensors[] | select(.name==$name) | [(.offset-$off),.nbytes] | @tsv' "$out/$rank.json")
    (( offset >= 0 && bytes > 0 ))
    dd if="$f" bs=4M iflag=skip_bytes,count_bytes skip="$((base+offset))" count="${3:-$bytes}" status=none > "$out/$2"
  }
  extract_live layers.7.routed_expert_down_proj.weight "down$rank"
  if ((rank == 0)); then
    extract_live embed_tokens.weight input $((12*3072*2))
    extract_live lm_head.weight head
    extract_live layers.7.gate.weight gate
    extract_live layers.7.router_biases bias
    extract_live layers.7.routed_expert_norm.weight norm
    extract_live layers.7.routed_expert_up_proj.weight up
    for w in w1 w2; do
      extract_live "layers.7.shared_experts.$w.weight" "shared$w"
      extract_live "layers.7.experts.$w.weight" "$w"
      extract_live "layers.7.experts.$w.weight_scale" "$w.scale"
    done
  fi
done
cat "$out"/down{0,1,2,3} > "$out/down"
wc -c "$out"/{head,input,w1,w1.scale,w2,w2.scale,down}
