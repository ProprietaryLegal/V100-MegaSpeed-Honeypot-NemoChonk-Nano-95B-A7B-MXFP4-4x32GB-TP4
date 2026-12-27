#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# test_shared_noise_law.cpp must fail on each of these builds, wrong on purpose, and pass on the right one. No card.
# Usage: test_shared_noise_broken.sh WORKDIR
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); work=$1; mkdir -p "$work"
rule=kernels/spec_decode/shared_noise_rule.h
build() {  # name, sed expression on the rule ('' for none)
  mkdir -p "$work/$1/kernels/spec_decode"
  sed -E "$2" "$here/$rule" > "$work/$1/$rule"
  if [ -n "$2" ] && cmp -s "$here/$rule" "$work/$1/$rule"; then echo "$1: the change did not take" >&2; exit 2; fi
  g++ -std=c++20 -O3 -march=native -I"$work/$1" -I"$here" -I"$here/include" "$here/tests/test_shared_noise_law.cpp" -o "$work/$1/law"
}
build right ''
build one_log         's/return -logf\(-log1pf\((.*)\)\);/return -log1pf(\1);/'
build no_place        's/ \^ static_cast<uint32_t>\(place\)\);/);/'
build no_seed         's/static_cast<uint32_t>\(seed\) \^ high/high/'
build noise_times_two 's/\* a\.inv_t \+ gumbel\(place, word\)/* a.inv_t + 1.02f * gumbel(place, word)/'
build no_temperature  's/- key_value\(c\.best\)\) \* a\.inv_t/- key_value(c.best))/'
build min_p_unscaled  's/weight\(mid, best, inv_t\) >= min_p/weight(mid, best, 1.0f) >= min_p/'
build top_k_ties_stay 's/word <= last/word <= kAll/'
build top_k_per_card  's/keep_here = static_cast<int32_t>\(keep - gone\)/keep_here = static_cast<int32_t>(keep)/'
build top_p_of_all    's/c\.total = before \+ keep \* mass\(.*$/;/'
build top_p_one_more  's/return static_cast<double>\(before\) < /return static_cast<double>(before) <= 1.05 * /'
build keep_without_totals 's/ \* static_cast<double>\(c\.draft_total\)//; s/ \* static_cast<double>\(c\.model_total\)//'
build rest_is_all_of_p   's/const float over = model_chance - draft_chance/const float over = model_chance/'
build rest_unscaled      's/return total == 0 \? 0\.0f : .*$/return 1.0f;/'
names=(keep_without_totals rest_is_all_of_p rest_unscaled one_log no_place no_seed noise_times_two no_temperature min_p_unscaled top_k_ties_stay top_k_per_card top_p_of_all top_p_one_more)
for n in right "${names[@]}"; do (e=0; "$work/$n/law" > "$work/$n.log" 2>&1 || e=$?; echo $e > "$work/$n.exit") & done
flags=(own_peak card_ids one_place draft_out own_total keep_all_likely model_again rest_has_drafts_noise draft_has_models_noise)
for b in "${flags[@]}"; do (e=0; "$work/right/law" --break $b > "$work/$b.log" 2>&1 || e=$?; echo $e > "$work/$b.exit") & done
wait
bad=0
[ "$(cat "$work/right.exit")" = 0 ] || { echo "right build FAILS"; bad=1; }
for n in "${names[@]}" "${flags[@]}"; do
  if [ "$(cat "$work/$n.exit")" = 1 ]; then echo "$n: caught by $(grep -c FAILS "$work/$n.log") lines: $(grep FAILS "$work/$n.log" | head -1 | cut -c1-110)"
  else echo "$n: NOT CAUGHT (exit $(cat "$work/$n.exit"))"; bad=1; fi
done
exit $bad
