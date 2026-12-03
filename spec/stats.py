"""Statistical protocol (Section 6.5).

* Paired binary outcomes: exact McNemar test (two-sided binomial test on discordant pairs).
* Multiple comparisons: Holm step-down adjustment within a family (the six configurations).
  Confirmatory H1-H3 use Holm-adjusted p < 0.05/3; everything else is secondary at Holm-adjusted p < 0.05.
* Pooled differences: mean of the six configuration means; 95% (and 90%) intervals from a bootstrap that
  resamples questions within each benchmark and keeps both controllers (IQ and SC) of a question together.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import binomtest

SEED, N_BOOT = 20261202, 5000
BENCHMARK_ORDER = ("2wiki", "musique", "hotpotqa")  # fixed draw order (reproducible intervals)


def mcnemar(a: Sequence[float], b: Sequence[float]) -> dict:
    wins = int(sum(1 for x, y in zip(a, b) if x > y))
    losses = int(sum(1 for x, y in zip(a, b) if y > x))
    p = float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0
    return {"wins": wins, "losses": losses, "p": p}


def holm(ps: Sequence[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def pooled_clustered(diffs: Mapping[str, Mapping[str, float]], seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """diffs: {config: {qid: per-question difference}}; configs named '<benchmark>_<controller>'.
    Returns the pooled mean (points) and clustered-bootstrap 95% / 90% intervals."""
    rng = np.random.default_rng(seed)
    point = float(np.mean([np.mean(list(v.values())) for v in diffs.values()])) * 100
    boots = np.zeros(n_boot)
    for ds in [d for d in BENCHMARK_ORDER if any(c.split("_")[0] == d for c in diffs)]:
        cfgs = [c for c in diffs if c.split("_")[0] == ds]
        qids = sorted(diffs[cfgs[0]])
        M = np.array([[diffs[c][q] for q in qids] for c in cfgs])
        for b in range(n_boot):
            idx = rng.integers(0, len(qids), len(qids))
            boots[b] += M[:, idx].mean(1).sum()
    boots = boots / len(diffs) * 100

    def q(a):
        return round(float(np.percentile(boots, a)), 2)
    return {"mean": round(point, 2), "ci95": [q(2.5), q(97.5)], "ci90": [q(5), q(95)]}


def paired_ci(a: Sequence[float], b: Sequence[float], z: float = 1.645) -> list[float]:
    """Normal-approximation interval of the paired mean difference (points); z=1.645 gives the 90% interval
    used for the comparison with the full pool (TOST reading, margin +-2 points, not pre-registered)."""
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return [round(float(m - z * se), 1), round(float(m + z * se), 1)]
