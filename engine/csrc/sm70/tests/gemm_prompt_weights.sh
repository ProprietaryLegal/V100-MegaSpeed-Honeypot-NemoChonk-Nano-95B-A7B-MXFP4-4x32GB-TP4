#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# TP4 block 08 (sublayer 14), the GDP and shortcut expert pair.
set -euo pipefail
pack=$1 out=$2
mkdir -p "$out"
for rank in 0 1 2 3; do
  file=$pack/rank$rank.1cw
  read -r manifest size base < <(od -An -tu8 -j16 -N24 -w24 "$file")
  dd if="$file" bs=1M iflag=skip_bytes,count_bytes skip="$manifest" count="$size" status=none |
    jq -er --argjson rank "$rank" 'select(.rank==$rank and .tp_size==4) |
        .file_data_offset_in_arena as $off | .tensors[] | select(.name|startswith("layers.14.")) |
        [.name, .offset-$off, .nbytes] | @tsv' > "$out/rank$rank.tsv"
  extract_gemm() {
    local offset bytes
    read -r offset bytes < <(awk -v key="layers.14.$1" '$1==key {print $2,$3}' "$out/rank$rank.tsv")
    (( offset >= 0 && bytes > 0 ))
    dd if="$file" bs=4M iflag=skip_bytes,count_bytes skip="$((base+offset))" count="$bytes" status=none
  }
  extract_gemm routed_expert_down_proj.weight > "$out/down$rank"
  if ((rank == 0)); then
    {
      for x in wq wk wv wo_gate w_decay w_beta; do extract_gemm "attention.$x.weight"; done
      head -c $((8*3072*2)) /dev/zero
    } > "$out/gdp"
    for x in q k v; do extract_gemm "attention.${x}_conv1d.weight"; done > "$out/conv"
    for x in attention.wo.weight attention.o_norm.weight attention.decay.A_log attention.decay.dt_bias \
        gate.weight router_biases routed_expert_up_proj.weight routed_expert_norm.weight \
        shared_experts.w1.weight shared_experts.w2.weight experts.w1.weight experts.w2.weight \
        experts.w1.weight_scale experts.w2.weight_scale; do
      extract_gemm "$x" > "$out/$x"
    done
  fi
done
cat "$out"/down{0,1,2,3} > "$out/down"
wc -c "$out/gdp" "$out/down" "$out/experts.w1.weight"
