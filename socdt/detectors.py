"""Residual-based detectors (numba).  All act on one episode's residual sequence.

Input is either the raw residual r (pp) or the standardised residual u = (r - m)/s.
Each returns a statistic g_k and the alarm decision uses a threshold h calibrated on
*source* clean data (Block 2: global per-sample FAR; Block 3: transfer-aware variants).

    ABS      g = |r|                                           (legacy, uncentred)
    SIGNED   alarm if r < L or r > U                            (two-sided quantile bounds)
    CHI2     g = u^2                                           (NIS-type, 1 dof)
    CUSUM    S+ = max(0, S+ + u - k), S- = max(0, S- - u - k), g = max(S+, S-), reset on alarm
             (Page 1954; two-sided form of Murguia & Ruths 2019)
    EWMA     w = lam u + (1-lam) w,  g = |w| / sqrt(lam/(2-lam))
    GLR      g = max_{W' <= W} (sum_{last W'} u)^2 / W'         (unknown-magnitude mean shift,
             Basseville & Nikiforov 1993, window-limited)
    SPRT     two-sided repeated Wald SPRT for +/-delta shift; statistic restarts at 0 when it
             crosses the lower (accept-H0) boundary, alarm on the upper boundary only
    PH       classic two-sided Page-Hinkley on deviations from the running episode mean
    Note: with SPRT delta = 2c and PH with known mean, both reduce to CUSUM with k = c; the
    parameters below are chosen so the three sequential tests are genuinely different.
"""
from __future__ import annotations

import numpy as np
from numba import njit

DETECTORS = ("abs", "signed", "chi2", "cusum", "ewma", "glr", "sprt", "ph")


@njit(cache=True)
def cusum_stat(u, k, h):
    n = len(u); g = np.empty(n); sp = 0.0; sn = 0.0
    for t in range(n):
        sp = max(0.0, sp + u[t] - k); sn = max(0.0, sn - u[t] - k)
        g[t] = max(sp, sn)
        if g[t] > h:
            sp = 0.0; sn = 0.0
    return g


@njit(cache=True)
def ewma_stat(u, lam):
    n = len(u); g = np.empty(n); w = 0.0; s = np.sqrt(lam / (2 - lam))
    for t in range(n):
        w = lam * u[t] + (1 - lam) * w
        g[t] = abs(w) / s
    return g


@njit(cache=True)
def glr_stat(u, W):
    n = len(u); g = np.empty(n)
    for t in range(n):
        best = 0.0; acc = 0.0
        for j in range(min(W, t + 1)):
            acc += u[t - j]
            v = acc * acc / (j + 1)
            if v > best:
                best = v
        g[t] = best
    return g


@njit(cache=True)
def sprt_stat(u, delta, a_low):
    """Two one-sided repeated SPRTs; log-likelihood ratio of N(+-delta,1) vs N(0,1)."""
    n = len(u); g = np.empty(n); lp = 0.0; ln = 0.0
    for t in range(n):
        lp += delta * u[t] - 0.5 * delta * delta
        ln += -delta * u[t] - 0.5 * delta * delta
        if lp < a_low:
            lp = 0.0
        if ln < a_low:
            ln = 0.0
        g[t] = max(lp, ln)
    return g


@njit(cache=True)
def ph_stat(u, delta):
    """Classic two-sided Page-Hinkley: deviations from the *running mean* of the episode.
    Self-centring makes it insensitive to a constant clean bias (and to slow attacks)."""
    n = len(u); g = np.empty(n); mp = 0.0; mn = 0.0; cp = 0.0; cn = 0.0; mean = 0.0
    for t in range(n):
        mean += (u[t] - mean) / (t + 1)
        cp += u[t] - mean - delta; cn += -(u[t] - mean) - delta
        mp = min(mp, cp); mn = min(mn, cn)
        g[t] = max(cp - mp, cn - mn)
    return g


def statistic(name: str, r: np.ndarray, m: float, s: float, p: dict) -> np.ndarray:
    """Detector statistic for residual r (pp) with source centre m and scale s."""
    u = (r - m) / s
    if name == "abs":
        return np.abs(r)
    if name == "signed":
        return r                                     # compared with two bounds
    if name == "chi2":
        return u * u
    if name == "cusum":
        return cusum_stat(u, p.get("k", 0.5), p.get("h_reset", 1e9))
    if name == "ewma":
        return ewma_stat(u, p.get("lam", 0.1))
    if name == "glr":
        return glr_stat(u, p.get("W", 30))
    if name == "sprt":
        return sprt_stat(u, p.get("delta", 1.0), p.get("a_low", -2.2))
    if name == "ph":
        return ph_stat(u, p.get("delta", 0.5))
    raise ValueError(name)


DEFAULT_PARAMS = {"cusum": {"k": 0.5}, "ewma": {"lam": 0.1}, "glr": {"W": 30},
                  "sprt": {"delta": 2.0, "a_low": -2.2}, "ph": {"delta": 0.25}}


def alarms(name: str, g: np.ndarray, thr) -> np.ndarray:
    if name == "signed":
        lo, hi = thr
        return (g < lo) | (g > hi)
    return g > thr
