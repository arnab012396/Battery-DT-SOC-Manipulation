"""Residual diagnostics: bias, variance shift, normality/whiteness, heteroskedasticity,
variance components and effective sample size."""
from __future__ import annotations

import numpy as np
from scipy import stats


def moments(x):
    x = np.asarray(x, float)
    jb = stats.jarque_bera(x)
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1), skew=stats.skew(x),
                excess_kurtosis=stats.kurtosis(x), jb_stat=jb.statistic, jb_p=jb.pvalue,
                q01=np.quantile(x, .01), q99=np.quantile(x, .99))


def acf_by_episode(df, col="r_pp", max_lag=60, group="episode_id"):
    """Pooled within-episode autocorrelation (episodes are independent segments)."""
    num = np.zeros(max_lag + 1); den = 0.0
    for _, g in df.groupby(group, sort=False):
        x = g[col].to_numpy(float); x = x - x.mean()
        den += np.dot(x, x)
        for L in range(max_lag + 1):
            if len(x) > L:
                num[L] += np.dot(x[:len(x) - L], x[L:])
    return num / den


def ljung_box_episode(df, col="r_pp", lags=10, group="episode_id", max_episodes=300, seed=0):
    from statsmodels.stats.diagnostic import acorr_ljungbox
    ids = df[group].unique()
    rng = np.random.default_rng(seed)
    ids = rng.choice(ids, min(len(ids), max_episodes), replace=False)
    p = []
    for e in ids:
        x = df.loc[df[group] == e, col].to_numpy(float)
        if len(x) > 3 * lags:
            p.append(float(acorr_ljungbox(x - x.mean(), lags=[lags]).lb_pvalue.iloc[0]))
    p = np.array(p)
    return dict(episodes_tested=len(p), frac_reject_whiteness_5pct=float(np.mean(p < .05)))


def breusch_pagan(df, col="r_pp", features=("z_twin", "current_a", "soh")):
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    X = sm.add_constant(df[list(features)].to_numpy(float))
    y = df[col].to_numpy(float)
    res = sm.OLS(y, X).fit()
    lm, lm_p, f, f_p = het_breuschpagan(res.resid, X)
    return dict(bp_lm=lm, bp_p=lm_p, r2_mean_model=res.rsquared)


def variance_components(df, col="r_pp"):
    """Share of residual variance between cells, between episodes within cell, within episode."""
    x = df[col].to_numpy(float); tot = x.var()
    cm = df.groupby("cell")[col].transform("mean")
    em = df.groupby("episode_id")[col].transform("mean")
    return dict(total_var=tot, between_cell=float(cm.var()), between_episode_within_cell=float((em - cm).var()),
                within_episode=float((df[col] - em).var()))


def effective_n(acf1, n):
    """AR(1) effective sample size n (1-rho)/(1+rho)."""
    return n * (1 - acf1) / (1 + acf1)
