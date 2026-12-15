"""Block F: Hierarchical bias-corrected e-detector (HBC-e).

Sequential monitoring with a conditional average-run-length reference. Empirical source ranks do not establish conditional e-validity after transfer.

Pipeline for one monitored unit (cell or temperature regime):

1. Bias-corrected score (Block C, BC):      u_k = (r_k - mu_hat(x_k)) / s_hat(x_k)
2. Hierarchical unit offset (commissioning): b_hat = w * mean(u over the first T_c hours),
       w = tau^2 / (tau^2 + v_c),   tau^2 = between-unit variance of unit-mean u in the source,
       v_c = (pooled within-unit variance of episode-mean u) / m_c   (m_c commissioning episodes).
   Optional capped tracker after each clean segment j:   b <- b + clip(lambda (xbar_j - b), -gamma, gamma)
3. Block statistic: s_b = mean(u - b) over non-overlapping blocks of W samples (W = 30, i.e. 5 min).
4. Conformal p-values against a reference of source block statistics built by the same pipeline:
       p+_b = (1 + #{R >= s_b}) / (n + 1),   p-_b = (1 + #{R <= s_b}) / (n + 1)
5. Calibrated e-values (Vovk & Wang mixture calibrator, integrates to 1 on [0, 1]):
       e(p) = (1 - p + p ln p) / (p (ln p)^2)
6. Dependence-robust segment e-value: a segment is at most N0 blocks (30 min) of one episode, and
       E_{j,t} = (1/N0) * sum_{b <= t} e_b,
   which is a valid e-value under ARBITRARY dependence between the blocks of the segment (linearity of
   expectation needs only marginal validity) and is non-decreasing in t, so it may be monitored within the
   segment without losing validity.
7. e-CUSUM across segments (Shin, Ramdas & Rinaldo 2023):  M_j = E_j * max(M_{j-1}, 1); alarm when the
   running value reaches c.  If successive segment e-values are conditionally valid, the average run length
   to a false alarm is at least c segments, for each side.  This is a theoretical guarantee; whether the
   conditional-validity assumption is not established by empirical null calibration. Repeated resets and partial segments are evaluated empirically.

The module also provides the event-rate CUSUM used as the baseline: per-sample two-sided CUSUM with reset
after each alarm, threshold h fitted on source data to a target false-alarm event rate.
"""
from __future__ import annotations

import numpy as np
from numba import njit

W_BLOCK = 30        # samples per block (5 min at 10 s)
N0_SEG = 6          # blocks per segment (30 min)
DT_S = 10.0


# ---------------------------------------------------------------- e-values
def mixture_e(p):
    """Vovk-Wang 'simple mixture' p-to-e calibrator, int_0^1 kappa p^(kappa-1) dkappa."""
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    lp = np.log(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = (1.0 - p + p * lp) / (p * lp * lp)
    return np.where(p > 1 - 1e-9, 0.5, e)


def conformal_p(s, ref_sorted):
    """One-sided conformal p-values of s against a sorted reference (upper and lower tail)."""
    n = len(ref_sorted)
    s = np.asarray(s, float)
    ge = n - np.searchsorted(ref_sorted, s, side="left")      # #{R >= s}
    le = np.searchsorted(ref_sorted, s, side="right")         # #{R <= s}
    return (1.0 + ge) / (n + 1.0), (1.0 + le) / (n + 1.0)


# ---------------------------------------------------------------- blocks
def episode_slices(ep_ids):
    ep = np.asarray(ep_ids)
    st = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    return st, np.r_[st[1:], len(ep)]


def block_means(u, a, b, w=W_BLOCK):
    """Means of non-overlapping blocks of w samples in u[a:b] (a trailing block of < w/2 samples is dropped).
    Returns (means, end_index) with end_index the absolute sample index of each block's last sample."""
    n = b - a
    nb = n // w + (1 if n % w >= w // 2 else 0)
    means = np.empty(nb); ends = np.empty(nb, dtype=np.int64)
    for j in range(nb):
        lo = a + j * w; hi = min(a + (j + 1) * w, b)
        means[j] = u[lo:hi].mean(); ends[j] = hi - 1
    return means, ends


# ---------------------------------------------------------------- hierarchical offset
def commissioning_mask(ep_ids, n_per_ep, hours=2.0, dt=DT_S):
    """Episodes (in time order) until `hours` of operation have accumulated (at least one)."""
    cum, out = 0.0, set()
    for e, n in zip(ep_ids, n_per_ep):
        if cum >= hours * 3600 and out:
            break
        out.add(e); cum += n * dt
    return out


def shrinkage_prior(u, units, eps):
    """tau^2 (between-unit variance of unit means) and sigma_ep^2 (pooled within-unit variance of episode means)."""
    import pandas as pd
    d = pd.DataFrame(dict(u=u, unit=units, ep=eps))
    unit_mean = d.groupby("unit").u.mean()
    ep_mean = d.groupby(["unit", "ep"]).u.mean().reset_index()
    ep_mean["c"] = ep_mean.u - ep_mean.unit.map(unit_mean)
    tau2 = float(max(unit_mean.var(ddof=1), 1e-6)) if len(unit_mean) > 1 else 1e-6
    sig2 = float(np.mean(ep_mean.c ** 2))
    return tau2, sig2


def shrunk_offset(u_comm_ep_means, tau2, sig2):
    m = len(u_comm_ep_means)
    if m == 0:
        return 0.0, 0.0
    w = tau2 / (tau2 + sig2 / m)
    return float(w * np.mean(u_comm_ep_means)), float(w)


# ---------------------------------------------------------------- e-CUSUM over a unit
def run_unit(raw_block_means, ref_sorted, c, b0=0.0, n0=N0_SEG, track=None, state=None):
    """Two one-sided e-CUSUMs over a unit's episodes in time order.

    raw_block_means: list (one per episode) of arrays of block means of u (offset NOT yet removed).
    track: None or (lambda, gamma) for the capped offset tracker (updated after every completed,
           non-alarmed segment).  state: optional (M_up, M_lo, b) to start from.
    Returns (alarms: list of bool arrays per episode, states: list of (M_up, M_lo, b) at each episode start)."""
    Mu, Ml, b = (1.0, 1.0, b0) if state is None else state
    alarms, states = [], []
    for bm in raw_block_means:
        states.append((Mu, Ml, b))
        al = np.zeros(len(bm), dtype=bool)
        su = sl = 0.0; nb = 0; seg_raw = []
        base_u, base_l = max(Mu, 1.0), max(Ml, 1.0)
        if track is None:                            # offset fixed within the episode: vectorise the e-values
            pu_all, pl_all = conformal_p(np.asarray(bm) - b, ref_sorted)
            eu_all, el_all = mixture_e(pu_all), mixture_e(pl_all)
        for j, x in enumerate(bm):
            if track is None:
                eu, el = eu_all[j], el_all[j]
            else:
                pu, pl = conformal_p(np.array([x - b]), ref_sorted)
                eu, el = float(mixture_e(pu)[0]), float(mixture_e(pl)[0])
            su += eu; sl += el; nb += 1; seg_raw.append(x)
            cu, cl = base_u * su / n0, base_l * sl / n0
            if cu >= c or cl >= c:
                al[j] = True
                Mu = Ml = 1.0; base_u = base_l = 1.0; su = sl = 0.0; nb = 0; seg_raw = []
                continue
            if nb == n0:
                Mu, Ml = cu, cl; base_u, base_l = max(Mu, 1.0), max(Ml, 1.0)
                if track is not None:
                    lam, gam = track
                    b += float(np.clip(lam * (np.mean(seg_raw) - b), -gam, gam))
                su = sl = 0.0; nb = 0; seg_raw = []
        if nb > 0:                                   # partial final segment closes at episode end
            Mu, Ml = base_u * su / n0, base_l * sl / n0
            if track is not None and len(seg_raw) >= n0 // 2:
                lam, gam = track
                b += float(np.clip(lam * (np.mean(seg_raw) - b), -gam, gam))
        alarms.append(al)
    return alarms, states


def growth_rate(ref_segments, ref_sorted, delta, n0=N0_SEG):
    """Expected log-growth per segment of the upper e-CUSUM when every block is shifted by delta:
    g(delta) = mean over reference segments of log( (1/N0) * sum e(p+(s_b + delta)) ).  The e-CUSUM detects a
    persistent offset through positive mean log-growth under suitable ergodic assumptions; this empirical estimate is not a necessary-and-sufficient detection condition."""
    out = []
    for seg in ref_segments:
        pu, _ = conformal_p(seg + delta, ref_sorted)
        out.append(np.log(mixture_e(pu).sum() / n0))
    return float(np.mean(out))


def detectable_offset(ref_segments, ref_sorted, n0=N0_SEG, lo=0.0, hi=10.0, tol=1e-3):
    """delta*: smallest persistent offset (score units) with positive expected log-growth."""
    if growth_rate(ref_segments, ref_sorted, hi, n0) <= 0:
        return np.inf
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if growth_rate(ref_segments, ref_sorted, mid, n0) > 0:
            hi = mid
        else:
            lo = mid
    return hi


def poisoning_budget(delta_star, lam, gamma):
    """Proposition F2 (stealthy drift budget of the capped tracker).
    Steady state of b <- b + clip(lam (x - b), -gamma, gamma) under a ramp x_j = s j: if s <= gamma the lag
    settles at s / lam; if s > gamma the lag grows without bound.  The e-CUSUM grows (detects) once the lag
    exceeds delta* in the idealised steady-state model. The value s* = min(gamma, lam * delta*) is a
    conditional drift reference, not a deterministic finite-horizon bound. Without tracking (lam = 0), s* = 0."""
    if lam <= 0:
        return 0.0
    return float(min(gamma, lam * delta_star))


# ---------------------------------------------------------------- event-rate CUSUM baseline
@njit(cache=True)
def cusum_events(u, starts, ends, k, h):
    """Two-sided CUSUM per episode (reset at episode start and after every alarm); returns alarm flags."""
    al = np.zeros(len(u), dtype=np.bool_)
    for e in range(len(starts)):
        gp = 0.0; gm = 0.0
        for i in range(starts[e], ends[e]):
            gp = max(0.0, gp + u[i] - k); gm = max(0.0, gm - u[i] - k)
            if gp > h or gm > h:
                al[i] = True; gp = 0.0; gm = 0.0
    return al


def fit_cusum_rate(u, starts, ends, rate_per_h, k=0.5, dt=DT_S):
    """Threshold h such that the source false-alarm event rate equals rate_per_h (bisection)."""
    hours = (ends - starts).sum() * dt / 3600.0
    lo, hi = 1e-3, 1e7                       # log-scale bisection: BC scores can be wide out of cell
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        r = cusum_events(u, starts, ends, k, mid).sum() / hours
        if r > rate_per_h:
            lo = mid
        else:
            hi = mid
    return hi
