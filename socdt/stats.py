"""Cell-level inference for small numbers of independent cells."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def cell_bootstrap_ci(values_by_cell: np.ndarray, n_boot: int = 4000, seed: int = 0, stat=np.mean):
    """Percentile CI of a statistic over cells (cells resampled with replacement)."""
    v = np.asarray(values_by_cell, float)
    rng = np.random.default_rng(seed)
    b = np.array([stat(rng.choice(v, len(v), replace=True)) for _ in range(n_boot)])
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def signflip_test(diff_by_cell: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value (2^n assignments)."""
    d = np.asarray(diff_by_cell, float)
    obs = abs(d.mean())
    flips = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    null = np.abs((flips * d).mean(axis=1))
    return float(np.mean(null >= obs - 1e-12))


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj.tolist()


def gee_logit(df: pd.DataFrame, formula: str, group: str = "cell"):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    model = smf.gee(formula, group, df, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable())
    return model.fit()
