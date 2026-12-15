"""Analytical model of bias-dependent detectability.

Let the clean residual at operating condition x (SOC, SOH, ...) be r ~ N(mu(x), sigma(x)^2)
and let a static two-sided detector raise an alarm when r < L or r > U (L < 0 < U, both
calibrated on source data).  Under an additive attack a (eq. 3) the per-sample detection
probability is

    P_D(a | x) = Phi((mu(x) + a - U)/sigma(x)) + Phi((L - mu(x) - a)/sigma(x))        (4)

and the false-alarm probability is P_D(0 | x).  Solving P_D = beta for the dominant tail
gives the minimum detectable attack (MDA) on each side

    a+_beta(x) =  U - mu(x) + sigma(x) Phi^-1(beta)                                   (5a)
    a-_beta(x) = -( mu(x) - L + sigma(x) Phi^-1(beta) )                                (5b)

so a clean bias mu(x) moves the two MDAs in *opposite* directions by the same amount.
We summarise this with the detectability asymmetry index

    AI(x) = (|a-_beta| - a+_beta) / (|a-_beta| + a+_beta)  ~  mu(x) / U   (symmetric bounds) (6)

AI > 0: positive attacks are easier to detect; AI < 0: negative attacks are easier.

For any detector that is a function of the centred statistic u = (r - m_src)/s_src
(CUSUM, EWMA, GLR, SPRT, PH, chi-square) the attack enters only through the effective magnitude

    a_eff(x) = a + (mu_target(x) - m_src)                                              (7)

i.e. a source/target bias mismatch Delta mu = mu_target - m_src is indistinguishable from an
attack of size Delta mu.  It inflates false alarms in one direction and hides attacks of the opposite
sign.  This is the link between *bias-dependent detectability* and *calibration transfer*.
The stealth headroom available to an informed attacker on side s is
H_s(x) = B_s - s mu(x) - z_beta sigma(x), with B_+ = U and B_- = |L|.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def p_detect(a, mu, sigma, lo, hi):
    a, mu, sigma = np.asarray(a, float), np.asarray(mu, float), np.asarray(sigma, float)
    return norm.cdf((mu + a - hi) / sigma) + norm.cdf((lo - mu - a) / sigma)


def mda(mu, sigma, lo, hi, beta=0.5):
    """Minimum detectable attack magnitudes (positive numbers) for + and - attacks."""
    zb = norm.ppf(beta)
    a_plus = hi - mu + sigma * zb
    a_minus = mu - lo + sigma * zb
    return np.maximum(a_plus, 0.0), np.maximum(a_minus, 0.0)


def asymmetry_index(mu, sigma, lo, hi, beta=0.5):
    ap, am = mda(mu, sigma, lo, hi, beta)
    return (am - ap) / np.maximum(am + ap, 1e-9)


def conditional_moments(df, by, col="r_pp", min_n=30):
    g = df.groupby(by, observed=True)[col]
    out = g.agg(mu="mean", sigma="std", n="size").reset_index()
    return out[out.n >= min_n]
