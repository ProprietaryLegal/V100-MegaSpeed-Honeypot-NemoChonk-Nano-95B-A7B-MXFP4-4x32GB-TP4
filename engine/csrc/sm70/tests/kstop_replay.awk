# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# awk -v handoff=23.427 -f kstop_replay.awk curve.txt
# Supply one complete single-chat LIVE_CURVE snapshot (three rows in order).
# Costs in microseconds. Width medians are consecutive prep_round starts
# in the one-chat trace. Extrapolate with the BESIDE 4-to-8-row slope.
BEGIN {
    FS = "[][]"
    cost[1] = 6199.828
    cost[2] = 6987.979
    cost[3] = 7806.546
    extra = 456 + (502.82 - 373.32) / 4 * 20
    if (handoff !~ /^[0-9]+([.][0-9]+)?$/) fail("supply measured handoff in us")
}
function fail(msg) {
    bad = 1
    print "inconclusive", msg > "/dev/stderr"
    exit 1
}
{
    if (NR > 3 || $1 !~ ("LIVE_CURVE rounds=[0-9]+ missing=0 place=" NR " width=0[.]05 seen=$") ||
        $3 != " accepted=" || split($2, seen, ", ") != 20 || split($4, kept, ", ") != 20)
        fail("expected three complete 20-bin LIVE_CURVE rows")
    for (i = 1; i <= 20; i++) {
        if (seen[i] !~ /^[0-9]+$/ || kept[i] !~ /^[0-9]+$/ || kept[i]+0 > seen[i]+0)
            fail("invalid counts")
        count[NR] += seen[i]
        accepted[NR] += kept[i]
        below[NR,i] = count[NR]
        hits[NR,i] = accepted[NR]
    }
    if ($1 !~ ("rounds=" count[NR] " ") || count[NR] != count[1] ||
        (NR > 1 && accepted[NR] > accepted[NR-1])) fail("inconsistent snapshot")
}
END {
    if (bad) exit 1
    if (NR != 3 || !accepted[1] || !accepted[2]) fail("insufficient observations")
    n = count[1]
    tokens = n + accepted[1] + accepted[2] + accepted[3]
    baseline = n * cost[3] / tokens
    for (j = 1; j <= 2; j++) {
        best = 0
        for (i = 1; i < 20; i++) {
            # A prefix lost to a cut cannot earn another match if it already
            # failed. Products never increase, so it stays below this cut.
            loss = hits[j,i] < hits[j+1,i] ? hits[j,i] : hits[j+1,i]
            saved = below[j,i] * (cost[j+1] - cost[j] + handoff) - loss * baseline
            if (saved > best) { best = saved; cut[j] = i }
        }
        printf "after %d best conservative cut %.2f\n", j, cut[j] / 20
    }
    # Replay the actual policy. Binned marginals have no joint outcomes.
    d2 = below[1,6]
    d3 = below[2,9]
    a4 = n - below[3,18]
    a5 = n - below[3,19]
    q = accepted[3] / accepted[2]
    micro = n * cost[3] - (cost[2]-cost[1]) * d2 - (cost[3]-cost[2]) * d3
    micro += (3*n-d2-d3) * handoff + 10*n
    short = tokens - hits[1,6] * accepted[2] / accepted[1] - hits[2,9] * q
    adverse = tokens - hits[1,6] - hits[2,9]
    extended = short + (accepted[3]-hits[3,18])*q + (accepted[3]-hits[3,19])*q*q
    printf "rounds %d skip %d/%d at most %d/%d extra\n", n,d2,d3,a4,a5
    printf "us/token fixed3 %.2f short %.2f projected %.2f adverse %.2f\n", baseline, micro/short, \
        (micro + (a4 + q*a5)*(extra + handoff))/extended, (micro + (a4+a5)*(extra+handoff))/adverse
}
