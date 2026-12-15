"""Reported-SOC surrogate: what a production BMS would transmit to the monitoring layer.

The surrogate is a coulomb counter with the error sources analysed by
Movassagh et al. (Energies 2021): current-sensor gain and offset error, finite
integration step, stale capacity knowledge and output quantisation.  It is
reset to 100 % at a completed CC-CV charge, which is how commercial BMSs re-anchor.

    z_rep[k] = Q( 1 - (1/C_bms) * sum_j ((1+g) i_j + b) dt_j / 3600 ),   Q(.) = round to `quant`

C_bms is the most recent *reference* capacity measured before the episode
(strictly causal), whereas the truth label uses capacity interpolated between
reference tests (non-causal, label only).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BMSErrorModel:
    gain: float          # relative current-sensor gain error
    offset_a: float      # current-sensor offset, A
    quant: float = 0.001 # reported resolution (0.1 % SOC)

    @staticmethod
    def draw(seed: int, gain_sd: float = 0.005, offset_sd_a: float = 0.005) -> "BMSErrorModel":
        """Per-cell sensor errors drawn once (Hall-sensor class: 0.5 % gain, 5 mA offset)."""
        rng = np.random.default_rng(seed)
        return BMSErrorModel(gain=float(rng.normal(0, gain_sd)), offset_a=float(rng.normal(0, offset_sd_a)))


def reported_soc(t_s: np.ndarray, i_a: np.ndarray, c_bms_ah: float, z0: float,
                 err: BMSErrorModel, *, interval_current_a=None) -> np.ndarray:
    """Reported SOC. Default: left-hold point current; optional preceding-bin mean.

    interval_current_a[k] is the mean over [t[k-1], t[k]] and is available
    at t[k] in a completed-bin replay. Its first entry is unused.
    """
    t_s = np.asarray(t_s, dtype=float)
    i_a = np.asarray(i_a, dtype=float)
    if t_s.ndim != 1 or i_a.ndim != 1 or len(t_s) != len(i_a) or len(t_s) == 0:
        raise ValueError("time and current must be non-empty one-dimensional arrays of equal length")
    if not np.all(np.isfinite(t_s)) or not np.all(np.isfinite(i_a)):
        raise ValueError("time and current must contain only finite values")
    if np.any(np.diff(t_s) <= 0):
        raise ValueError("time must be strictly increasing for reported-SOC integration")
    if not np.isfinite(c_bms_ah) or c_bms_ah <= 0:
        raise ValueError("BMS capacity must be a finite positive value")
    if not np.isfinite(err.quant) or err.quant <= 0:
        raise ValueError("SOC quantisation step must be positive")
    if not np.isfinite(err.gain) or not np.isfinite(err.offset_a) or not np.isfinite(z0):
        raise ValueError("sensor errors and initial SOC must be finite")
    interval = np.r_[i_a[0], i_a[:-1]] if interval_current_a is None else np.asarray(interval_current_a, dtype=float)
    if interval.shape != i_a.shape or not np.all(np.isfinite(interval)):
        raise ValueError("interval current must be finite and aligned")
    i_meas = (1.0 + err.gain) * interval + err.offset_a
    dt = np.diff(t_s, prepend=t_s[0])
    q = np.cumsum(i_meas * dt) / 3600.0
    z = z0 - q / c_bms_ah
    return np.round(z / err.quant) * err.quant
