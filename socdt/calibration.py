"""Block 3 calibration methods.  Every method is fitted on *source* clean residuals only and
returns a function mapping a target episode to (lower, upper) per-sample bounds on r, plus
the standardised score used by sequential detectors.

GQ      global quantile bounds [q_{a/2}, q_{1-a/2}] of pooled source r            (Block 2 baseline)
CW      cell-weighted quantiles: each source cell gets equal total weight (weighted conformal,
        Barber et al. 2023) so long-recorded cells do not dominate
MCP     Mondrian (SOC-decile-conditional) bounds; bins with < n_min samples fall back to GQ
SHRINK  SOC x SOH Mondrian bounds shrunk toward the SOC-only bounds with weight n/(n+kappa)
BC      bias-corrected, locally scaled score (proposed):
            u = (r - mu_hat(x)) / s_hat(x),  x = (z_twin, i, i_ewma, SOH, t, T)
        mu_hat, s_hat = gradient-boosted regressions of r and |r - mu_hat| on x, *cross-fitted*
        across source cells; bounds are quantiles of the cross-fitted source u, mapped back
        as r in [mu_hat + s_hat*q_lo, mu_hat + s_hat*q_hi].  x never contains the reported SOC,
        so an attack on that channel cannot leak into mu_hat.
BC+OBT  BC plus online bias tracking on the target: an EWMA of the per-episode mean of u over
        *previous* target episodes is subtracted (cell-specific offset learned in operation).
BC+ACQ  BC plus adaptive conformal quantiles: after a warm-up of W0 episodes the bounds on u are the
        empirical (a/2, 1-a/2) quantiles of u over the last W previous target episodes (centre and
        scale both learned in operation; source bounds are used during warm-up).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["z_twin", "current_a", "i_ewma", "soh_causal", "t_h", "temp_c"]
METHODS = ("GQ", "CW", "MCP", "SHRINK", "BC", "BC+OBT", "BC+ACQ")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["t_h"] = df.t_s / 3600.0
    df["zb"] = np.clip((df.z_twin * 10).astype(int), 0, 9)
    df["hb"] = pd.cut(df.soh_causal, [-np.inf, .7, .8, .9, np.inf], labels=False).astype(int)
    # EWMA of current (time constant ~5 min at 10-s sampling) = polarisation proxy, per episode
    df["i_ewma"] = df.groupby(["cell", "episode_id"], sort=False).current_a.transform(lambda s: s.ewm(alpha=1 / 30).mean())
    return df


def wquantile(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return float(np.interp(q, c, x))


def _hgb(seed=0):
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                         min_samples_leaf=200, l2_regularization=1.0, random_state=seed)


class Calibrator:
    def __init__(self, method: str, alpha: float, n_min: int = 300, kappa: float = 2000.0,
                 obt_lambda: float = 0.2, obt_warmup: int = 3, max_fit: int = 120000, seed: int = 0,
                 acq_warmup: int = 5, acq_window: int = 20):
        self.method, self.alpha, self.n_min, self.kappa = method, alpha, n_min, kappa
        self.obt_lambda, self.obt_warmup, self.max_fit, self.seed = obt_lambda, obt_warmup, max_fit, seed
        self.acq_warmup, self.acq_window = acq_warmup, acq_window

    # ------------------------------------------------------------------ fit
    def fit(self, src: pd.DataFrame):
        a = self.alpha
        r = src.r_pp.to_numpy()
        self.glo, self.ghi = np.quantile(r, a / 2), np.quantile(r, 1 - a / 2)
        self.m, self.s = float(r.mean()), float(r.std())
        if self.method == "CW":
            w = 1.0 / src.groupby("cell").r_pp.transform("size").to_numpy()
            self.glo, self.ghi = wquantile(r, w, a / 2), wquantile(r, w, 1 - a / 2)
            self.m = float(np.average(r, weights=w)); self.s = float(np.sqrt(np.average((r - self.m) ** 2, weights=w)))
        if self.method in ("MCP", "SHRINK"):
            self.bins = {}
            for b, g in src.groupby("zb"):
                if len(g) >= self.n_min:
                    self.bins[b] = (np.quantile(g.r_pp, a / 2), np.quantile(g.r_pp, 1 - a / 2), len(g))
        if self.method == "SHRINK":
            self.bins2 = {}
            for (b, h), g in src.groupby(["zb", "hb"]):
                self.bins2[(b, h)] = (np.quantile(g.r_pp, a / 2), np.quantile(g.r_pp, 1 - a / 2), len(g))
        if self.method in ("BC", "BC+OBT", "BC+ACQ"):
            self._fit_bc(src)
        return self

    def _fit_bc(self, src):
        rng = np.random.default_rng(self.seed)
        cells = sorted(src.cell.unique())
        u_oof = []
        for c in cells:                                   # cross-fitting across source cells
            tr = src[src.cell != c]; te = src[src.cell == c]
            mu, sd = self._fit_mu_sd(tr, rng)
            u_oof.append((te.r_pp.to_numpy() - mu.predict(te[FEATURES])) /
                         np.maximum(sd.predict(te[FEATURES]), 0.05))
        u = np.concatenate(u_oof)
        w = np.concatenate([np.full(int((src.cell == c).sum()), 1.0 / (src.cell == c).sum()) for c in cells])
        self.ulo, self.uhi = wquantile(u, w, self.alpha / 2), wquantile(u, w, 1 - self.alpha / 2)
        self.u_src = u
        self.mu_model, self.sd_model = self._fit_mu_sd(src, rng)

    def _fit_mu_sd(self, d, rng):
        if len(d) > self.max_fit:
            d = d.iloc[rng.choice(len(d), self.max_fit, replace=False)]
        mu = _hgb(self.seed).fit(d[FEATURES], d.r_pp)
        res = np.abs(d.r_pp.to_numpy() - mu.predict(d[FEATURES]))
        sd = _hgb(self.seed + 1).fit(d[FEATURES], res * np.sqrt(np.pi / 2))   # E|e| = sigma sqrt(2/pi)
        return mu, sd

    # ------------------------------------------------------------------ apply
    def prepare_target(self, tgt: pd.DataFrame) -> pd.DataFrame:
        """Pre-compute centre/scale/bounds for every target sample (and OBT offsets)."""
        # Adaptive history belongs to a single monitored unit, never to a different cell.
        # The runner supplies episodes in chronological order within each unit.
        if self.method in ("BC+OBT", "BC+ACQ") and tgt.cell.nunique() > 1:
            pieces = []
            for idx in tgt.groupby("cell", sort=False).indices.values():
                part = self.prepare_target(tgt.iloc[idx]).copy()
                part.index = idx
                pieces.append(part)
            result = pd.concat(pieces).sort_index()
            result.index = tgt.index
            return result
        t = tgt.copy()
        if self.method in ("GQ", "CW"):
            t["lo"], t["hi"], t["c"], t["sc"] = self.glo, self.ghi, self.m, self.s
        elif self.method in ("MCP", "SHRINK"):
            lo = np.full(len(t), self.glo); hi = np.full(len(t), self.ghi)
            for b, (l, h, n) in self.bins.items():
                sel = (t.zb == b).to_numpy(); lo[sel], hi[sel] = l, h
            if self.method == "SHRINK":
                for (b, hb), (l, h, n) in self.bins2.items():
                    sel = ((t.zb == b) & (t.hb == hb)).to_numpy()
                    w = n / (n + self.kappa)
                    lo[sel] = w * l + (1 - w) * lo[sel]; hi[sel] = w * h + (1 - w) * hi[sel]
            t["lo"], t["hi"] = lo, hi
            t["c"] = 0.5 * (lo + hi); t["sc"] = (hi - lo) / (2 * 2.576)
        else:
            mu = self.mu_model.predict(t[FEATURES]); sd = np.maximum(self.sd_model.predict(t[FEATURES]), 0.05)
            off = np.zeros(len(t))
            if self.method == "BC+OBT":
                u = (t.r_pp.to_numpy() - mu) / sd
                ep_mean = pd.Series(u).groupby(t.episode_id.to_numpy(), sort=False).mean()
                order = t.drop_duplicates("episode_id").episode_id.to_numpy()
                ew, cnt, prev = 0.0, 0, {}
                for e in order:                              # offset uses previous episodes only
                    prev[e] = ew if cnt >= self.obt_warmup else 0.0
                    ew = ep_mean[e] if cnt == 0 else (1 - self.obt_lambda) * ew + self.obt_lambda * ep_mean[e]
                    cnt += 1
                off = t.episode_id.map(prev).to_numpy() * sd
            ulo = np.full(len(t), self.ulo); uhi = np.full(len(t), self.uhi)
            if self.method == "BC+ACQ":
                u = (t.r_pp.to_numpy() - mu) / sd
                ep = t.episode_id.to_numpy()
                starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]); ends = np.r_[starts[1:], len(ep)]
                for j, (a, b) in enumerate(zip(starts, ends)):   # quantiles of previous episodes only
                    if j >= self.acq_warmup:
                        lo_j = starts[max(0, j - self.acq_window)]
                        hist = u[lo_j:a]
                        ulo[a:b] = np.quantile(hist, self.alpha / 2); uhi[a:b] = np.quantile(hist, 1 - self.alpha / 2)
            t["c"] = mu + off + sd * 0.5 * (ulo + uhi) * (self.method == "BC+ACQ"); t["sc"] = sd
            t["lo"] = mu + off + sd * ulo; t["hi"] = mu + off + sd * uhi
        return t

    def source_u(self, src):
        """Standardised source scores (cross-fitted for BC) for sequential-detector thresholds."""
        if self.method in ("BC", "BC+OBT", "BC+ACQ"):
            return self.u_src
        p = self.prepare_target(src)
        return ((p.r_pp - p.c) / p.sc).to_numpy()


def with_alpha(cal: "Calibrator", src: pd.DataFrame, alpha: float) -> "Calibrator":
    """Re-derive bounds for another alpha without refitting the BC regressions."""
    import copy
    c = copy.copy(cal); c.alpha = alpha
    if cal.method in ("BC", "BC+OBT", "BC+ACQ"):
        cells = sorted(src.cell.unique())
        w = np.concatenate([np.full(int((src.cell == k).sum()), 1.0 / (src.cell == k).sum()) for k in cells])
        c.ulo, c.uhi = wquantile(cal.u_src, w, alpha / 2), wquantile(cal.u_src, w, 1 - alpha / 2)
        return c
    return Calibrator(cal.method, alpha, cal.n_min, cal.kappa).fit(src)


def as_method(cal: "Calibrator", method: str) -> "Calibrator":
    import copy
    c = copy.copy(cal); c.method = method
    return c
