"""P5-5d K3: the komi-retention gate's metric + alarm (pure, torch-free).

The K-track's guard for the risk KataGo never faced: on a board where wins and
wipeouts nearly coincide, margin-seeking self-play erodes the net's komi
awareness — the P5-5d pilot and the K1 mini-run both ended at an eroded ~55/53
komi-bucket split, read POST-HOC. This module turns the per-game
(komi, raw_margin, settled_margin) triples the Coach already logs
(`coach._sum_settle_infos` "margins") into a LIVE per-iteration retention read
plus a pre-registerable erosion alarm, so a citable run that loses komi
awareness fails cheaply at the gate instead of after the sweep.

Everything here is pure arithmetic over already-recorded data: no rng, no
training-path change, worker-count independent by construction (the margins
list is aggregated deterministically and the metric is order-insensitive).
Margins are Black-minus-White and komi-INCLUSIVE (`engine.score()`), so
`settled_margin > 0` is a Black settled win.
"""
from __future__ import annotations


def retention_buckets_default(komi_range):
    """Tercile bucket edges over the TRAINING komi range: the low bucket is the
    bottom third (komi <= lo_edge), the high bucket the top third. The K5/K6
    pre-regs may pin explicit edges instead (the K1 mini-run's recorded read on
    [-4, 10] used 1.5/6.5)."""
    lo, hi = komi_range
    w = (hi - lo) / 3.0
    return (lo + w, hi - w)


def retention_from_margins(margins, komi_range, buckets=None):
    """One iteration's komi-retention read from (komi, raw, settled) triples.

    Black settled-win rate in the LOW-komi bucket (komi_range[0] <= k <=
    lo_edge) vs the HIGH bucket (hi_edge <= k <= komi_range[1]); the scalar
    retention gap = low - high. A komi-AWARE net wins more as Black when the
    komi is low, so a healthy gap is positive; a komi-blind wipeout net reads
    ~0 (its settled sign ignores the komi).

    K2 TAIL games (komi outside the base range) are EXCLUDED by the range
    clamp: their outcome is forced by the komi itself (a +-25 wipeout cannot
    beat a +-26.5 komi), so counting them would inflate the gap and mask the
    very erosion this gate exists to catch.

    Returns a JSON-serializable dict recording the effective edges, bucket
    counts, win rates, and gap; win rates and gap are None when the bucket is
    EMPTY that iteration (a missing reading, never a fake 0)."""
    lo_edge, hi_edge = (buckets if buckets is not None
                        else retention_buckets_default(komi_range))
    r_lo, r_hi = komi_range
    lo_wins = lo_n = hi_wins = hi_n = 0
    for komi, _raw, settled in margins:
        if r_lo <= komi <= lo_edge:
            lo_n += 1
            lo_wins += settled > 0
        elif hi_edge <= komi <= r_hi:
            hi_n += 1
            hi_wins += settled > 0
    lo_rate = round(lo_wins / lo_n, 4) if lo_n else None
    hi_rate = round(hi_wins / hi_n, 4) if hi_n else None
    gap = round(lo_rate - hi_rate, 4) if lo_n and hi_n else None
    return {"lo_edge": lo_edge, "hi_edge": hi_edge,
            "lo_wins": lo_wins, "lo_n": lo_n,
            "hi_wins": hi_wins, "hi_n": hi_n,
            "lo_winrate": lo_rate, "hi_winrate": hi_rate, "gap": gap}


def retention_eroded(gaps, min_gap, n_consec):
    """True iff ANY window of `n_consec` CONSECUTIVE iterations read a
    retention gap below `min_gap` — run-invalidation semantics: erosion
    OCCURRED, even if retention later recovers (what invalidity means is the
    pre-reg's call; threshold values are pinned per run in the K5/K6 docs,
    not here). A None gap (an empty bucket that iteration) is a MISSING
    reading: it breaks the window rather than counting as eroded, so sparse
    komi draws cannot fire the alarm by themselves.

    Scope note: the Coach evaluates this LIVE over the gaps of the current
    process — a warm-started resume restarts that history, so a window
    spanning a resume boundary won't fire in-process. And a resumed run
    re-writes summaries.json / --out with only the NEW segment's iterations
    (run_az.write_bundle overwrites), so that single file is NOT the full
    gap history either. A resumable gated run (K5/K6 pre-reg) must therefore
    either forbid resumes or pin the post-hoc recompute over ALL segments'
    per-iteration records — per-segment out files, or the run.log komi-ret
    lines, which queue scripts append across resumes — fed to this function
    as one concatenated gap sequence."""
    run = 0
    for g in gaps:
        run = run + 1 if (g is not None and g < min_gap) else 0
        if run >= n_consec:
            return True
    return False
