#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# test_word_lists_law.cpp must fail on each of these builds, wrong on purpose, and pass on the right one. No card.
# Usage: test_word_lists_broken.sh WORKDIR
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); work=$1; mkdir -p "$work"
rule=kernels/spec_decode/word_list_rule.h
build() {  # name, sed expression on the rule ('' for none)
  mkdir -p "$work/$1/kernels/spec_decode"
  sed -E "$2" "$here/$rule" > "$work/$1/$rule"
  if [ -n "$2" ] && cmp -s "$here/$rule" "$work/$1/$rule"; then echo "$1: the change did not take" >&2; exit 2; fi
  g++ -std=c++20 -O3 -march=native -I"$work/$1" -I"$here" -I"$here/include" "$here/tests/test_word_lists_law.cpp" -o "$work/$1/law"
}
build right ''
build line_too_high       's/return bar - reach\(s\)/return bar - 0.8f * reach(s)/'
build reach_without_t     's/-logf\(s\.min_p\) \* s\.temperature/-logf(s.min_p)/'
build min_p_unscaled      's/weight_of\(score, best, a\.inv_t\) >= s\.min_p/weight_of(score, best, 1.0f) >= s.min_p/'
build no_temperature      's/return \(score - best\) \* a\.inv_t \+/return (score - best) +/'
build noise_times_two     's/\+ shared_noise::gumbel\(noise/+ 1.02f * shared_noise::gumbel(noise/'
build keep_without_totals 's/ \* static_cast<double>\(q_total\)//; s/ \* static_cast<double>\(p_total\)//'
build keep_too_often      's/uniform \* q < p/uniform * q < 1.03 * p/'
build ties_to_the_higher  's/a_id < b_id/a_id > b_id/'
names=(line_too_high reach_without_t min_p_unscaled no_temperature noise_times_two keep_without_totals keep_too_often ties_to_the_higher)
for n in right "${names[@]}"; do (e=0; "$work/$n/law" > "$work/$n.log" 2>&1 || e=$?; echo $e > "$work/$n.exit") & done
flags=(bar_is_rough_best limit_forgotten draft_has_models_noise rest_has_drafts_noise keep_all_likely rest_is_all_of_p one_place draft_out overflow_up_to_the_end law_of_one_word)
for b in "${flags[@]}"; do (e=0; "$work/right/law" --break $b > "$work/$b.log" 2>&1 || e=$?; echo $e > "$work/$b.exit") & done
wait
bad=0
[ "$(cat "$work/right.exit")" = 0 ] || { echo "right build FAILS"; bad=1; }
for n in "${names[@]}" "${flags[@]}"; do
  if [ "$(cat "$work/$n.exit")" = 1 ]; then echo "$n: caught by $(grep -c "FAILS\|no verdict" "$work/$n.log") lines: $(grep "FAILS\|no verdict" "$work/$n.log" | head -1 | cut -c1-120)"
  else echo "$n: NOT CAUGHT (exit $(cat "$work/$n.exit"))"; bad=1; fi
done
exit $bad
