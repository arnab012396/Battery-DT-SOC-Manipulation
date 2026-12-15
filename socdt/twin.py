"""Voltage-aided EKF on a two-RC Thevenin battery model.

State x = [z, v1, v2]. For zero-order-hold current i[k-1] over dt[k]:

    z[k]   = z[k-1] - i[k-1] dt[k] / (3600 C)
    vj[k]  = aj vj[k-1] + Rj(1-aj)i[k-1], aj = exp(-dt[k]/tauj)
    y[k]   = OCV(z[k]) - R0(z[k]) i[k] - v1[k] - v2[k] + e[k]

When preceding-bin current is supplied, it replaces i[k-1] in propagation
only; the voltage equation still uses point current i[k].

The EKF Jacobian accounts for the SOC dependence of the fitted ECM parameters.
Covariance uses the Joseph update. An optional Sage-Husa variant adapts the
measurement-noise estimate.

The twin does not consume reported SOC. It is a separate voltage-aided
estimation path, but it shares the measured-current input and, in the nominal
configuration, the last-reference capacity used by the BMS surrogate. It is
therefore not an independent sensor channel; coordinated current/SOC attacks
must be evaluated explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class EKFConfig:
    q_z: float = 1e-9        # per-second process noise of z
    q_v: float = 1e-7        # per-second process noise of v1, v2 (V^2)
    r_v: float = 1e-4        # measurement noise (10 mV)^2
    p0_z: float = 1e-4       # initial SOC variance (anchor is exact, small)
    adaptive: bool = False   # Sage-Husa R adaptation
    forget_b: float = 0.995


@njit(cache=True)
def _params(z, fade, coef):
    zc = min(max(z, 0.05), 1.0)
    out = np.empty(5)
    for p in range(5):
        out[p] = np.exp(coef[p, 0] + coef[p, 1] * fade + coef[p, 2] * zc + coef[p, 3] * zc * zc)
    return out


@njit(cache=True)
def _params_with_grad(z, covariate, coef):
    """Return ECM parameters and their analytic SOC derivatives.

    Derivatives are zero outside the clipped SOC domain [0.05, 1.0].
    Parameter order is r0, r1, tau1, r2, tau2.
    """
    zc = min(max(z, 0.05), 1.0)
    active = z >= 0.05 and z <= 1.0
    out = np.empty(5)
    grad = np.zeros(5)
    for p in range(5):
        logp = coef[p, 0] + coef[p, 1] * covariate + coef[p, 2] * zc + coef[p, 3] * zc * zc
        out[p] = np.exp(logp)
        if active:
            grad[p] = out[p] * (coef[p, 2] + 2.0 * coef[p, 3] * zc)
    return out, grad


@njit(cache=True)
def _joseph_update(P, K, H, R):
    """Numerically stable scalar-measurement Joseph covariance update."""
    A = np.eye(3) - np.outer(K, H)
    Pn = A @ P @ A.T + R * np.outer(K, K)
    return 0.5 * (Pn + Pn.T)


@njit(cache=True)
def ekf_run(t, i, v, cap_ah, z0, ocv_z, ocv_v, ocv_d, coef, fade,
            q_z, q_v, r_v, p0_z, adaptive, forget_b, interval_current=None):
    n = len(t)
    zh = np.empty(n); vp = np.empty(n); innov = np.empty(n); s_out = np.empty(n); r_out = np.empty(n)
    x0, x1, x2 = z0, 0.0, 0.0
    P = np.zeros((3, 3)); P[0, 0] = p0_z; P[1, 1] = 1e-6; P[2, 2] = 1e-6
    R = r_v
    for k in range(n):
        if k > 0:
            dt = t[k] - t[k - 1]
            th_prev, dth_prev = _params_with_grad(x0, fade, coef)
            r1p, tau1p, r2p, tau2p = th_prev[1], th_prev[2], th_prev[3], th_prev[4]
            dr1p, dtau1p, dr2p, dtau2p = dth_prev[1], dth_prev[2], dth_prev[3], dth_prev[4]
            a1 = np.exp(-dt / tau1p); a2 = np.exp(-dt / tau2p)
            da1_dz = a1 * dt * dtau1p / (tau1p * tau1p)
            da2_dz = a2 * dt * dtau2p / (tau2p * tau2p)
            ip = i[k - 1] if interval_current is None else interval_current[k]
            f10 = da1_dz * (x1 - r1p * ip) + dr1p * (1.0 - a1) * ip
            f20 = da2_dz * (x2 - r2p * ip) + dr2p * (1.0 - a2) * ip
            x0 = x0 - ip * dt / (3600.0 * cap_ah)
            x1 = a1 * x1 + r1p * (1.0 - a1) * ip
            x2 = a2 * x2 + r2p * (1.0 - a2) * ip
            F = np.array([[1.0, 0.0, 0.0], [f10, a1, 0.0], [f20, 0.0, a2]])
            P = F @ P @ F.T
            P[0, 0] += q_z * dt; P[1, 1] += q_v * dt; P[2, 2] += q_v * dt

        th_now, dth_now = _params_with_grad(x0, fade, coef)
        r0 = th_now[0]
        ocv = np.interp(x0, ocv_z, ocv_v)
        docv = np.interp(x0, ocv_z, ocv_d)
        yhat = ocv - r0 * i[k] - x1 - x2
        # Include SOC-dependence of R0 in the measurement Jacobian.
        H = np.array([docv - dth_now[0] * i[k], -1.0, -1.0])
        PH = P @ H
        hph = H @ PH
        e = v[k] - yhat
        if adaptive and k > 0:
            dk = (1.0 - forget_b) / (1.0 - forget_b ** (k + 1))
            R = max((1.0 - dk) * R + dk * (e * e - hph), 1e-6)
        S = hph + R
        K = PH / S
        x0 += K[0] * e; x1 += K[1] * e; x2 += K[2] * e
        P = _joseph_update(P, K, H, R)
        zh[k] = x0; vp[k] = yhat; innov[k] = e; s_out[k] = S; r_out[k] = R
    return zh, vp, innov, s_out, r_out


@njit(cache=True)
def ekf_run_tv(t, i, v, cap_ah, z0, ocv_z, ocv_v, ocv_d, coef, cov,
               q_z, q_v, r_v, p0_z, adaptive, forget_b, interval_current=None):
    """EKF with measured time-varying parameter covariate.

    The previous sample's covariate drives the state transition over [t[k-1], t[k]];
    the current sample's covariate drives the voltage observation model at t[k].
    """
    n = len(t)
    zh = np.empty(n); vp = np.empty(n); innov = np.empty(n); s_out = np.empty(n); r_out = np.empty(n)
    x0, x1, x2 = z0, 0.0, 0.0
    P = np.zeros((3, 3)); P[0, 0] = p0_z; P[1, 1] = 1e-6; P[2, 2] = 1e-6
    R = r_v
    for k in range(n):
        if k > 0:
            dt = t[k] - t[k - 1]
            th_prev, dth_prev = _params_with_grad(x0, cov[k - 1], coef)
            r1p, tau1p, r2p, tau2p = th_prev[1], th_prev[2], th_prev[3], th_prev[4]
            dr1p, dtau1p, dr2p, dtau2p = dth_prev[1], dth_prev[2], dth_prev[3], dth_prev[4]
            a1 = np.exp(-dt / tau1p); a2 = np.exp(-dt / tau2p)
            da1_dz = a1 * dt * dtau1p / (tau1p * tau1p)
            da2_dz = a2 * dt * dtau2p / (tau2p * tau2p)
            ip = i[k - 1] if interval_current is None else interval_current[k]
            f10 = da1_dz * (x1 - r1p * ip) + dr1p * (1.0 - a1) * ip
            f20 = da2_dz * (x2 - r2p * ip) + dr2p * (1.0 - a2) * ip
            x0 = x0 - ip * dt / (3600.0 * cap_ah)
            x1 = a1 * x1 + r1p * (1.0 - a1) * ip
            x2 = a2 * x2 + r2p * (1.0 - a2) * ip
            F = np.array([[1.0, 0.0, 0.0], [f10, a1, 0.0], [f20, 0.0, a2]])
            P = F @ P @ F.T
            P[0, 0] += q_z * dt; P[1, 1] += q_v * dt; P[2, 2] += q_v * dt

        th_now, dth_now = _params_with_grad(x0, cov[k], coef)
        r0 = th_now[0]
        ocv = np.interp(x0, ocv_z, ocv_v)
        docv = np.interp(x0, ocv_z, ocv_d)
        yhat = ocv - r0 * i[k] - x1 - x2
        H = np.array([docv - dth_now[0] * i[k], -1.0, -1.0])
        PH = P @ H
        hph = H @ PH
        e = v[k] - yhat
        if adaptive and k > 0:
            dk = (1.0 - forget_b) / (1.0 - forget_b ** (k + 1))
            R = max((1.0 - dk) * R + dk * (e * e - hph), 1e-6)
        S = hph + R
        K = PH / S
        x0 += K[0] * e; x1 += K[1] * e; x2 += K[2] * e
        P = _joseph_update(P, K, H, R)
        zh[k] = x0; vp[k] = yhat; innov[k] = e; s_out[k] = S; r_out[k] = R
    return zh, vp, innov, s_out, r_out

def _validated_episode_arrays(ep):
    required = {"t_s", "current_a", "voltage_v"}
    missing = required.difference(ep.columns)
    if missing:
        raise ValueError(f"episode is missing required columns: {sorted(missing)}")
    t = ep.t_s.to_numpy(float)
    i = ep.current_a.to_numpy(float)
    v = ep.voltage_v.to_numpy(float)
    if len(t) == 0 or len(t) != len(i) or len(t) != len(v):
        raise ValueError("episode time, current and voltage must be non-empty and aligned")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(i)) and np.all(np.isfinite(v))):
        raise ValueError("episode measurements must be finite")
    if np.any(np.diff(t) <= 0):
        raise ValueError("episode time must be strictly increasing")
    return t, i, v


def _interval_current(ep):
    """Optional preceding-bin current, shared by EKF and coulomb estimators."""
    if "current_interval_a" not in ep:
        return None
    i = ep.current_interval_a.to_numpy(float)
    if i.ndim != 1 or len(i) != len(ep) or not np.all(np.isfinite(i)):
        raise ValueError("interval current must be finite and aligned")
    return i


def run_twin_tv(ep, ocv_model, param_model, cap_ah, cov, cfg: EKFConfig = EKFConfig(), z0=1.0):
    """Twin with a time-varying parameter covariate aligned to episode samples."""
    t, i, v = _validated_episode_arrays(ep)
    cov = np.asarray(cov, float)
    if cov.ndim != 1 or len(cov) != len(t) or not np.all(np.isfinite(cov)):
        raise ValueError("time-varying parameter covariate must be finite and aligned")
    if not np.isfinite(cap_ah) or cap_ah <= 0:
        raise ValueError("twin capacity must be finite and positive")
    return ekf_run_tv(t, i, v, float(cap_ah), float(z0), ocv_model.z, ocv_model.ocv, ocv_model.docv,
                      param_model.as_array(), cov, cfg.q_z, cfg.q_v, cfg.r_v, cfg.p0_z,
                      cfg.adaptive, cfg.forget_b, _interval_current(ep))


def run_twin(ep, ocv_model, param_model, cap_ah, fade, cfg: EKFConfig = EKFConfig(), z0=1.0):
    """Run the voltage-aided twin on one episode."""
    t, i, v = _validated_episode_arrays(ep)
    if not np.isfinite(cap_ah) or cap_ah <= 0:
        raise ValueError("twin capacity must be finite and positive")
    if not np.isfinite(fade):
        raise ValueError("capacity fade covariate must be finite")
    return ekf_run(t, i, v, float(cap_ah), float(z0), ocv_model.z, ocv_model.ocv, ocv_model.docv,
                   param_model.as_array(), float(fade), cfg.q_z, cfg.q_v, cfg.r_v, cfg.p0_z,
                   cfg.adaptive, cfg.forget_b, _interval_current(ep))


def coulomb_twin(ep, cap_ah, z0=1.0):
    """Open-loop coulomb-counting estimator (no voltage feedback)."""
    t, i, _ = _validated_episode_arrays(ep)
    if not np.isfinite(cap_ah) or cap_ah <= 0:
        raise ValueError("twin capacity must be finite and positive")
    dt = np.diff(t, prepend=t[0])
    interval = _interval_current(ep)
    if interval is None:
        interval = np.r_[i[0], i[:-1]]
    return z0 - np.cumsum(interval * dt) / (3600.0 * cap_ah)
