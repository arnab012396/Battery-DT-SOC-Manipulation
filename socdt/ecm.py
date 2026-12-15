"""Equivalent-circuit model (2-RC Thevenin / dual-polarisation) identified from NASA
reference profiles of *source* cells only.

OCV(z)  : pseudo-OCV from the 0.04 A (~C/50) low-current discharge (Barai et al. 2019),
          z normalised by the 1 A reference capacity measured at that time.
R0,R1,tau1,R2,tau2 : fitted per pulse to the 1 A / 10 min pulse + 20 min rest profile with the
          exact zero-order-hold solution of

    v1' = -v1/tau1 + i/C1 ,  v2' = -v2/tau2 + i/C2 ,  V = OCV(z) - R0 i - v1 - v2     (1)

and then generalised with a log-linear ageing/SOC regression

    log theta = a + b*f + c*z + d*z^2 ,   f = 1 - SOH                                      (2)

so the twin can be evaluated at any (z, SOH) without touching target-cell data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from numba import njit

from .episodes import reference_capacities
from .io_nasa import Step

Z_GRID = np.linspace(-0.15, 1.02, 235)
PARAMS = ("r0", "r1", "tau1", "r2", "tau2")


# --------------------------------------------------------------------------- OCV
def ocv_from_low_current(steps: list[Step], which: int = 0, r0_guess: float = 0.08) -> pd.DataFrame:
    """Offline source-cell pseudo-OCV from a completed 0.04 A discharge.

    The source reference capacity is evaluated retrospectively at the low-current
    test time (nearest endpoint outside the reference range). This is offline
    physical-model identification on training cells, not online target capacity.
    Target inference must still use only completed target reference tests.
    """
    lcd = [s for s in steps if s.comment == "low current discharge at 0.04A"]
    if len(lcd) <= which:
        raise ValueError("low-current discharge not available")
    s = lcd[which]
    if not any(r.comment == "reference discharge" and r.ah > 0.3 for r in steps):
        raise ValueError("offline source OCV requires valid measured reference capacities")
    ref = reference_capacities(steps)
    if ref.empty or not np.all(np.isfinite(ref.cap_ah)) or (ref.cap_ah <= 0).any():
        raise ValueError("offline source OCV requires valid measured reference capacities")
    # Fresh source OCV tests may precede the first 1 A reference discharge.
    # A completed offline training profile can be labelled retrospectively.
    c_ref = float(np.interp(s.t[0], ref.t, ref.cap_ah))
    c_label = c_ref
    available = ref[ref.t_available <= s.t[0]]
    c_prior = float(available.cap_ah.iloc[-1]) if not available.empty else np.nan
    q = np.r_[0.0, np.cumsum(0.5 * (s.i[1:] + s.i[:-1]) * np.diff(s.rt))] / 3600.0
    z = 1.0 - q / c_ref
    ocv = s.v + r0_guess * s.i
    bins = np.linspace(z.min(), 1.0, 160)
    idx = np.digitize(z, bins)
    zb = np.array([z[idx == k].mean() for k in np.unique(idx)])
    vb = np.array([ocv[idx == k].mean() for k in np.unique(idx)])
    o = np.argsort(zb)
    zb, vb = zb[o], np.maximum.accumulate(vb[o])            # enforce monotone OCV(z)
    if len(zb) < 2 or not np.all(np.isfinite(zb)) or not np.all(np.isfinite(vb)):
        raise ValueError("offline source OCV has insufficient valid points")
    return pd.DataFrame(dict(z=zb, ocv=vb, c_ref_ah=c_ref, c_label_ah=c_label,
                             c_prior_ah=c_prior, normalization="offline_source_reference",
                             c_lcd_ah=float(q[-1]), t=s.t[0]))


@dataclass
class OCVModel:
    z: np.ndarray
    ocv: np.ndarray
    docv: np.ndarray

    @staticmethod
    def from_curves(curves: list[pd.DataFrame]) -> "OCVModel":
        """Average of source-cell curves on a common grid (monotone PCHIP, linear extrapolation)."""
        vals = []
        for c in curves:
            f = PchipInterpolator(c.z.values, c.ocv.values, extrapolate=True)
            lo, hi = c.z.min(), c.z.max()
            zz = np.clip(Z_GRID, lo, hi)
            y = f(zz)
            # linear extension outside the measured range, using end slopes
            sl_lo = f.derivative()(lo); sl_hi = f.derivative()(hi)
            y = np.where(Z_GRID < lo, f(lo) + sl_lo * (Z_GRID - lo), y)
            y = np.where(Z_GRID > hi, f(hi) + sl_hi * (Z_GRID - hi), y)
            vals.append(y)
        ocv = np.mean(vals, axis=0)
        ocv = np.maximum.accumulate(ocv)
        docv = np.gradient(ocv, Z_GRID)
        docv = np.maximum(docv, 1e-3)
        return OCVModel(Z_GRID.copy(), ocv, docv)

    def __call__(self, z):
        return np.interp(z, self.z, self.ocv)


# --------------------------------------------------------------------------- pulses
@njit(cache=True)
def _simulate_2rc(t, i, ocv, theta):
    r0, r1, tau1, r2, tau2 = theta[0], theta[1], theta[2], theta[3], theta[4]
    v1 = v2 = 0.0
    out = np.empty(len(t))
    out[0] = ocv[0] - r0 * i[0]
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        a1, a2 = np.exp(-dt / tau1), np.exp(-dt / tau2)
        v1 = a1 * v1 + r1 * (1 - a1) * i[k - 1]
        v2 = a2 * v2 + r2 * (1 - a2) * i[k - 1]
        out[k] = ocv[k] - r0 * i[k] - v1 - v2
    return out


def fit_pulses(cell: str, steps: list[Step], max_pulses: int | None = None) -> pd.DataFrame:
    """Fit (1) to every 'pulsed load (discharge)' + following rest; returns one row per pulse."""
    ref = reference_capacities(steps)
    c0 = float(ref.cap_ah.iloc[0])
    rows = []
    q_since_full = 0.0
    n = 0
    for k, s in enumerate(steps):
        if s.comment != "pulsed load (discharge)":
            if s.comment not in ("pulsed load (rest)",):
                q_since_full = 0.0         # a pulse train starts from full charge
            continue
        # A rejected fit still discharged the physical cell. Advance the
        # throughput before any fit-eligibility or optimizer checks.
        dq = float(s.ah)
        if not np.isfinite(dq) or dq < 0:
            raise ValueError(f"{cell}: invalid discharge throughput at pulse {k}")
        q_before = q_since_full
        q_since_full += dq
        if k + 1 >= len(steps) or steps[k + 1].comment != "pulsed load (rest)" or k == 0:
            continue
        pre, post = steps[k - 1], steps[k + 1]
        if pre.comment != "pulsed load (rest)" or len(s.t) < 60 or len(post.t) < 60:
            continue
        # Match the covariate available to the online target twin: use only a
        # reference-capacity test completed before this pulse. Retrospective
        # interpolated capacity is retained as a label/diagnostic, not a fit input.
        past = ref[ref.t_available <= s.t[0]]
        if past.empty:
            continue
        c_causal = float(past.cap_ah.iloc[-1])
        c_true = float(np.interp(s.t[0], ref.t, ref.cap_ah))
        z_start = 1.0 - q_before / c_causal
        t = np.r_[s.t, post.t] - s.t[0]
        i = np.r_[s.i, post.i]
        v = np.r_[s.v, post.v]
        ocv0 = pre.v[-1]
        n_p = len(s.t)

        def resid(x):
            theta = np.exp(x[:5]); ocv1 = ocv0 - x[5]
            ocv = np.r_[np.linspace(ocv0, ocv1, n_p), np.full(len(post.t), ocv1)]
            return _simulate_2rc(t, i, ocv, theta) - v

        x0 = np.r_[np.log([0.08, 0.03, 30.0, 0.04, 600.0]), 0.05]
        lo = np.r_[np.log([0.005, 0.001, 2.0, 0.001, 120.0]), 0.0]
        hi = np.r_[np.log([0.5, 0.5, 120.0, 0.5, 5000.0]), 0.4]
        try:
            sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=200)
        except Exception:
            continue
        # Do not pass unconverged or non-finite pulse fits into the cross-cell
        # parameter regression.
        if not sol.success or not np.all(np.isfinite(sol.x)) or not np.all(np.isfinite(sol.fun)):
            continue
        th = np.exp(sol.x[:5])
        rmse = float(np.sqrt(np.mean(sol.fun ** 2)))
        rows.append(dict(cell=cell, step=k, t=s.t[0], z=z_start - dq / (2 * c_causal),
                         soh=c_true / c0, fade=1 - c_true / c0,
                         soh_causal=c_causal / c0, fade_causal=1 - c_causal / c0,
                         c_causal_ah=c_causal, c_label_ah=c_true,
                         r0=th[0], r1=th[1], tau1=th[2],
                         r2=th[3], tau2=th[4], docv_drop=sol.x[5], rmse_v=rmse,
                         fit_success=bool(sol.success), fit_nfev=int(sol.nfev),
                         fit_optimality=float(sol.optimality)))
        n += 1
        if max_pulses and n >= max_pulses:
            break
    return pd.DataFrame(rows)


@dataclass
class ParamModel:
    """log theta = a + b f + c z + d z^2 for each ECM parameter (eq. 2)."""
    coef: dict = field(default_factory=dict)

    @staticmethod
    def fit(pulses: pd.DataFrame, max_rmse_v: float = 0.01, cov: str = "fade_causal",
            cell_balanced: bool = True) -> "ParamModel":
        """Fit log-parameter regressions using source-cell pulse data only.

        The default `fade_causal` covariate is based on the latest reference
        capacity completed before each pulse, matching target-time SOH. The
        retrospective `fade` column is retained for descriptive reporting only.
        When `cell_balanced=True`, each source cell contributes equal total
        regression weight, preventing cells with more pulse records from
        dominating the fitted cross-cell model. This is especially important
        for leave-one-cell-out transfer.
        """
        required = {"cell", "rmse_v", "z", cov, *PARAMS}
        missing = required.difference(pulses.columns)
        if missing:
            raise ValueError(f"pulse table is missing required columns: {sorted(missing)}")
        p = pulses.loc[
            (pulses.rmse_v < max_rmse_v) & (pulses.z > 0.05) & (pulses.z < 1.0)
        ].copy()
        p = p.replace([np.inf, -np.inf], np.nan).dropna(subset=["cell", "z", cov, *PARAMS])
        if len(p) < 4:
            raise ValueError(f"insufficient valid pulse fits for four-parameter model: n={len(p)}")
        X = np.column_stack([np.ones(len(p)), p[cov].to_numpy(float),
                             p.z.to_numpy(float), p.z.to_numpy(float) ** 2])
        if np.linalg.matrix_rank(X) < X.shape[1]:
            raise ValueError("pulse-regression design matrix is rank deficient")
        if cell_balanced:
            counts = p.groupby("cell").size()
            w = p.cell.map((1.0 / counts).to_dict()).to_numpy(float)
        else:
            w = np.ones(len(p), dtype=float)
        sw = np.sqrt(w)
        coef = {}
        for name in PARAMS:
            y = np.log(p[name].to_numpy(float))
            coef[name] = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        return ParamModel(coef)

    def at(self, z, fade):
        z = np.clip(z, 0.05, 1.0)
        x = np.array([1.0, fade, z, z * z])
        return {k: float(np.exp(x @ c)) for k, c in self.coef.items()}

    def as_array(self) -> np.ndarray:
        return np.array([self.coef[k] for k in PARAMS])     # (5, 4)
