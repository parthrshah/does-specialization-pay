"""Statistics for the pre-registered analysis plan (see docs/methodology.md, section 6).

Primary endpoint: per-query constraint-satisfaction rate, paired across conditions
  -> Wilcoxon signed-rank + sign-flip permutation test, BCa bootstrap CI (10,000 resamples),
     Holm correction over the planned contrasts (each team condition vs. the single agent).
Final Pass Rate (strict, binary): Cochran's Q omnibus -> exact McNemar per contrast, Holm.
RQ1: GEE logistic regression with query clusters (population-averaged analogue of a GLMM).
Power: minimum detectable difference for paired binary outcomes (McNemar approximation).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    return 1.0 if n == 0 else float(stats.binomtest(b, n, 0.5).pvalue)


def cochrans_q(x: np.ndarray) -> tuple[float, int, float]:
    """Cochran's Q for an (n_blocks x k_conditions) 0/1 matrix. Returns (Q, df, p)."""
    x = np.asarray(x, dtype=float)
    _, k = x.shape
    col = x.sum(axis=0)
    row = x.sum(axis=1)
    total = x.sum()
    denom = k * total - (row**2).sum()
    if denom == 0:
        return 0.0, k - 1, 1.0
    q = (k - 1) * (k * (col**2).sum() - total**2) / denom
    return float(q), k - 1, float(stats.chi2.sf(q, k - 1))


def wilcoxon_paired(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="zsplit").pvalue)


def permutation_paired(d: np.ndarray, n_perm: int = 10_000, seed: int = 0) -> float:
    """Sign-flip permutation test of mean(d) = 0 (two-sided)."""
    d = np.asarray(d, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def bootstrap_ci(d: np.ndarray, n_resamples: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """BCa bootstrap CI of the mean paired difference; percentile if BCa is degenerate."""
    d = np.asarray(d, dtype=float)
    if d.size < 2 or np.allclose(d, d[0]):
        return float(d.mean()), float(d.mean())
    for method in ("BCa", "percentile"):
        try:
            res = stats.bootstrap(
                (d,),
                np.mean,
                n_resamples=n_resamples,
                method=method,
                confidence_level=level,
                random_state=np.random.default_rng(seed),
            )
            lo, hi = res.confidence_interval
            if np.isfinite(lo) and np.isfinite(hi):
                return float(lo), float(hi)
        except Exception:  # noqa: BLE001, S112 - BCa can fail on degenerate data; try the next method
            continue
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def n_mcnemar(delta: float, p_disc: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Pairs needed to detect a difference `delta` in paired proportions (Connor 1987 approximation)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return (za * math.sqrt(p_disc) + zb * math.sqrt(max(p_disc - delta**2, 1e-12))) ** 2 / delta**2


def mde_mcnemar(n: int, p_disc: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest detectable difference in paired proportions with n pairs (bisection on n_mcnemar)."""
    lo, hi = 1e-4, math.sqrt(p_disc) - 1e-6
    for _ in range(100):
        mid = (lo + hi) / 2
        if n_mcnemar(mid, p_disc, alpha, power) > n:
            lo = mid
        else:
            hi = mid
    return hi


def gee_logistic(df, formula: str, group: str = "task_idx"):
    """Clustered logistic regression (GEE, exchangeable working correlation). Returns the fit or None."""
    import warnings

    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.gee(
                formula, groups=group, data=df, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()
            )
            fit = model.fit()
        return fit if np.all(np.isfinite(fit.bse)) else None
    except Exception:  # noqa: BLE001 - optional model; callers fall back to stratified tables
        return None
