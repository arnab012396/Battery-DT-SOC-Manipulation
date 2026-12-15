"""Attack library on the reported-SOC telemetry channel.

The twin never consumes the reported SOC, so an additive manipulation a_k (percentage
points) of the reported value enters the residual one-to-one:

    r'_k = (z_rep,k + a_k/100 - z_twin,k) * 100 = r_k + a_k                          (3)

Attack set (onset k0, duration D, magnitude m >= 0, sign s in {-1,+1}, tau = k - k0):

    step        a = s m
    ramp        a = s m tau / D
    slow_drift  a = s m (tau / D)^2                       (convex; distinct from ramp)
    pulse       a = s m * 1[floor(tau / P) even]           (intermittent, period P)
    scale       a = s m * z_rep,k                          (multiplicative gain on SOC)
    noise       a ~ N(0, m^2)                              (jamming-like dither)
    replay      a = 100 (z_rep,k0-D+tau - z_rep,k)         (re-send the previous D samples)
    freeze      a = 100 (z_rep,k0 - z_rep,k)               (hold last value)
    delay       a = 100 (z_rep,k-d - z_rep,k)              (stale telemetry, d samples)
    informed    a = s * max(0, B_s - mu(x_k) - margin)     (bias-aligned, see detectability.py)
"""
from __future__ import annotations

import numpy as np

KINDS_MAG = ("step", "ramp", "slow_drift", "pulse", "scale", "noise")
KINDS_STATE = ("replay", "freeze", "delay")


def make_attack(kind: str, n: int, k0: int, dur: int, mag: float, sign: int,
                z_rep: np.ndarray | None = None, rng: np.random.Generator | None = None,
                period: int = 12, delay: int = 18) -> np.ndarray:
    a = np.zeros(n)
    k1 = min(n, k0 + dur)
    tau = np.arange(k1 - k0)
    if kind == "step":
        a[k0:k1] = sign * mag
    elif kind == "ramp":
        a[k0:k1] = sign * mag * tau / max(dur, 1)
    elif kind == "slow_drift":
        a[k0:k1] = sign * mag * (tau / max(dur, 1)) ** 2
    elif kind == "pulse":
        a[k0:k1] = sign * mag * ((tau // period) % 2 == 0)
    elif kind == "scale":
        a[k0:k1] = sign * mag * z_rep[k0:k1]
    elif kind == "noise":
        a[k0:k1] = (rng or np.random.default_rng(0)).normal(0, mag, k1 - k0)
    elif kind == "replay":
        src = np.clip(np.arange(k0 - dur, k1 - dur), 0, n - 1)
        a[k0:k1] = 100 * (z_rep[src] - z_rep[k0:k1])
    elif kind == "freeze":
        a[k0:k1] = 100 * (z_rep[k0] - z_rep[k0:k1])
    elif kind == "delay":
        src = np.clip(np.arange(k0, k1) - delay, 0, n - 1)
        a[k0:k1] = 100 * (z_rep[src] - z_rep[k0:k1])
    else:
        raise ValueError(kind)
    return a


def informed_attack(mu_x: np.ndarray, bound: float, sign: int, k0: int, dur: int,
                    margin: float = 0.0, cap: float = 10.0) -> np.ndarray:
    """Bias-aligned stealth attack (eq. 7): push the residual mean to just inside the bound.

    mu_x  : clean conditional residual mean at each sample (pp), assumed known to the attacker
    bound : the detector bound on the attacked side (U for s=+1, |L| for s=-1), pp
    """
    n = len(mu_x)
    a = np.zeros(n)
    k1 = min(n, k0 + dur)
    head = bound - sign * mu_x[k0:k1] - margin          # distance from clean mean to bound
    a[k0:k1] = sign * np.clip(head, 0.0, cap)
    return a
