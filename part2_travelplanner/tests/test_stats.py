"""The pre-registered statistics (parity/stats.py) against known values and simulation."""

import numpy as np
import pandas as pd
import pytest

from parity import stats


def test_holm_matches_hand_computation():
    # sorted: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.03, 0.06, 0.06
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_mcnemar_exact():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(10, 0) == pytest.approx(2 * 0.5**10)
    assert stats.mcnemar_exact(7, 7) == pytest.approx(1.0)


def test_cochrans_q_matches_statsmodels():
    from statsmodels.stats.contingency_tables import cochrans_q as sm_q

    rng = np.random.default_rng(0)
    x = (rng.random((180, 4)) < np.array([0.10, 0.15, 0.20, 0.30])).astype(float)
    q, dof, p = stats.cochrans_q(x)
    ref = sm_q(x)
    assert dof == 3
    assert q == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)


def test_paired_location_tests():
    assert stats.wilcoxon_paired(np.zeros(20)) == 1.0
    shifted = np.r_[np.full(25, 0.1), np.full(5, -0.05)]
    assert stats.wilcoxon_paired(shifted) < 0.01
    assert stats.permutation_paired(shifted, n_perm=5000) < 0.01
    sym = np.r_[np.full(15, 0.1), np.full(15, -0.1)]
    assert stats.permutation_paired(sym, n_perm=5000) > 0.5


def test_bootstrap_ci_brackets_the_mean():
    d = np.random.default_rng(1).normal(0.05, 0.2, 180)
    lo, hi = stats.bootstrap_ci(d, n_resamples=2000)
    assert lo < d.mean() < hi and hi - lo < 0.1


def test_mde_has_about_80_percent_power_by_simulation():
    n, p_disc = 180, 0.2
    delta = stats.mde_mcnemar(n, p_disc)
    assert 0.085 < delta < 0.10  # ~9.3 points
    assert stats.mde_mcnemar(n, p_disc, alpha=0.05 / 3) > delta  # Holm costs power
    rng = np.random.default_rng(2)
    pb, pc = (p_disc + delta) / 2, (p_disc - delta) / 2
    hits = 0
    for _ in range(1500):
        cells = rng.multinomial(n, [pb, pc, 1 - pb - pc])
        hits += stats.mcnemar_exact(int(cells[0]), int(cells[1])) < 0.05
    assert 0.70 < hits / 1500 < 0.88  # exact test is slightly conservative vs. the normal approximation


def test_gee_logistic_fits_clustered_data():
    rng = np.random.default_rng(3)
    rows = []
    for q in range(120):
        u = rng.normal(0, 1)
        for cond, eff in (("single", 0.0), ("supervisor", 0.8)):
            p = 1 / (1 + np.exp(-(-1.0 + eff + u)))
            rows.append({"task_idx": q, "condition": cond, "final_pass": int(rng.random() < p)})
    fit = stats.gee_logistic(pd.DataFrame(rows), "final_pass ~ C(condition, Treatment('single'))")
    assert fit is not None
    assert fit.params.iloc[1] > 0
