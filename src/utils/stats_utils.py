"""Exact non-parametric and parametric statistical tests for small-sample multi-seed experiments.

For n=5 seeds per condition, there are only C(10, 5) = 252 possible group assignments,
so exact two-sided Fisher-Pitman permutation tests and exact Mann-Whitney U tests can be
computed without asymptotic Gaussian approximations.
"""

from __future__ import annotations

from itertools import combinations
import math
from typing import Dict, List


def summary_stats(vals: List[float]) -> Dict[str, object]:
    n = len(vals)
    mean = sum(vals) / n
    var_pop = sum((v - mean) ** 2 for v in vals) / n
    var_sample = sum((v - mean) ** 2 for v in vals) / max(1, n - 1)
    sd_sample = math.sqrt(var_sample)
    # 95% CI using t_{0.975, df} for common small sample sizes
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}.get(n, 1.96)
    ci95 = t_crit * sd_sample / math.sqrt(n)
    sorted_v = sorted(vals)
    median = sorted_v[n // 2] if n % 2 == 1 else 0.5 * (sorted_v[n // 2 - 1] + sorted_v[n // 2])
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(math.sqrt(var_pop), 4),
        "sd_sample": round(sd_sample, 4),
        "ci95_halfwidth": round(ci95, 4),
        "median": round(median, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "per_seed": [round(v, 4) for v in vals],
    }


def exact_two_sample_tests(a: List[float], b: List[float]) -> Dict[str, float]:
    """Compute exact two-sided permutation p-value, exact Mann-Whitney U p-value, and Hedges' g."""
    na, nb = len(a), len(b)
    pooled = list(a) + list(b)
    n_tot = na + nb
    mean_a = sum(a) / na
    mean_b = sum(b) / nb
    obs_diff = abs(mean_a - mean_b)

    # Exact Fisher-Pitman permutation test over all C(na+nb, na) splits
    tot_sum = sum(pooled)
    extreme_perm = 0
    total_perms = 0
    for idxs in combinations(range(n_tot), na):
        sa = sum(pooled[i] for i in idxs)
        sb = tot_sum - sa
        diff = abs((sa / na) - (sb / nb))
        if diff >= obs_diff - 1e-12:
            extreme_perm += 1
        total_perms += 1
    p_perm = extreme_perm / total_perms

    # Rank transform (average ranks for ties) for exact Mann-Whitney U test
    indexed = sorted(enumerate(pooled), key=lambda kv: kv[1])
    ranks = [0.0] * n_tot
    i = 0
    while i < n_tot:
        j = i
        while j + 1 < n_tot and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1

    obs_r_a = sum(ranks[:na])
    expected_r_a = na * (n_tot + 1) / 2.0
    obs_r_dev = abs(obs_r_a - expected_r_a)
    extreme_mwu = 0
    for idxs in combinations(range(n_tot), na):
        ra = sum(ranks[k] for k in idxs)
        if abs(ra - expected_r_a) >= obs_r_dev - 1e-12:
            extreme_mwu += 1
    p_mwu = extreme_mwu / total_perms

    # Hedges' g effect size (bias-corrected Cohen's d for small samples)
    va = sum((x - mean_a) ** 2 for x in a) / max(1, na - 1)
    vb = sum((x - mean_b) ** 2 for x in b) / max(1, nb - 1)
    s_pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    if s_pooled < 1e-12:
        hedges_g = 0.0 if obs_diff < 1e-12 else math.copysign(99.0, mean_a - mean_b)
    else:
        d = (mean_a - mean_b) / s_pooled
        corr = 1.0 - (3.0 / max(1.0, 4.0 * (na + nb) - 9.0))
        hedges_g = d * corr

    return {
        "mean_diff": round(mean_a - mean_b, 4),
        "p_permutation_exact": round(p_perm, 5),
        "p_mann_whitney_exact": round(p_mwu, 5),
        "hedges_g": round(hedges_g, 3),
    }
