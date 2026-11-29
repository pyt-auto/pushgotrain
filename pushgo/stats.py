"""Pure statistics helpers for the research analysis: Wilson score interval,
bootstrap CI for a ratio of means, the interquartile mean (IQM) and its
seed-cluster bootstrap.

Torch-free and stdlib-only, so the engine / AZ package can import these directly
instead of reaching UP into the top-level `analyze.py` CLI — which only resolved
when CWD == repo root and dragged the whole CLI in. `analyze.py` re-exports these
for back-compat, so `from analyze import wilson` keeps working.
"""
from __future__ import annotations

import math
import statistics


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, center - half, center + half


def boot_ratio(num: list[float], den: list[float], B: int, rng) -> tuple[float, float, float]:
    """Bootstrap CI for a ratio of means: sum(num)/sum(den)."""
    n = len(num)
    est = sum(num) / max(1e-9, sum(den)) * 100.0
    samples = []
    for _ in range(B):
        sn = sd = 0.0
        for _ in range(n):
            j = rng.randrange(n)
            sn += num[j]
            sd += den[j]
        samples.append(sn / max(1e-9, sd) * 100.0)
    samples.sort()
    return est, samples[int(0.025 * B)], samples[int(0.975 * B)]


def iqm(xs: list[float]) -> float:
    """Interquartile mean: the mean of the middle 50% (drop the top and bottom
    quartiles). Robust to outlier seeds — the headline aggregate for few-seed RL
    comparisons (Agarwal et al. 2021). Falls back to the plain mean for n < 4."""
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    if n < 4:
        return statistics.fmean(xs)
    lo, hi = n // 4, n - n // 4
    return statistics.fmean(xs[lo:hi])


def iqm_ci(per_seed: list[float], B: int, rng) -> tuple[float, float, float]:
    """Seed-level (cluster) stratified bootstrap CI of the IQM: resample the
    SEEDS with replacement and recompute the IQM each time. **Seeds are the unit
    of analysis** (Agarwal et al. 2021; Henderson et al. 2018) — NOT games, so
    this between-seed interval reflects run-to-run variability, the right
    uncertainty for a multi-seed claim."""
    est = iqm(per_seed)
    n = len(per_seed)
    samples = []
    for _ in range(B):
        resample = [per_seed[rng.randrange(n)] for _ in range(n)]
        samples.append(iqm(resample))
    samples.sort()
    return est, samples[int(0.025 * B)], samples[int(0.975 * B)]
