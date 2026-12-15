"""External validation data: Panasonic 18650PF (NCA) drive-cycle tests, University of Wisconsin-Madison
(P. Kollmeyer, Mendeley Data doi:10.17632/wykht8y7tg.1, CC BY 4.0).

One new 2.9 Ah cell tested at 25, 10, 0, -10 and -20 degC, plus "Trise" runs whose ambient temperature drifts
upward from -20 or 10 degC.  Before every drive cycle the cell is charged at 1C to 4.2 V with a 50 mA cut-off,
then rested, which is the same full-charge anchor rule (A1) used for the NASA data.

File layout: every .mat file holds a struct `meas` with TimeStamp, Voltage, Current (A, discharge < 0),
Ah, Wh, Power, Battery_Temp_degC, Time (s) and Chamber_Temp_degC.  This module returns current with the
study convention (discharge > 0).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import least_squares

from .ecm import _simulate_2rc

NOMINAL_AH = 2.9
T_REF_K = 298.15

# Regimes analysed: fixed ambient temperatures and the two temperature-drift ("Trise") series.
REGIME_OF_FOLDER = {
    "25degC": "T+25", "10degC": "T+10", "0degC": "T+0", "-10degC": "T-10", "-20degC": "T-20",
    "-20degC Trise": "Trise-20", "10degC Trise": "Trise+10",
}
REGIME_ORDER = ["T+25", "T+10", "T+0", "T-10", "T-20", "Trise-20", "Trise+10"]
REGIME_SETPOINT_C = {"T+25": 25, "T+10": 10, "T+0": 0, "T-10": -10, "T-20": -20, "Trise-20": -20, "Trise+10": 10}
HPPC_FOLDER_REGIME = {"25degC": "T+25", "10degC": "T+10", "0degC": "T+0", "-10degC": "T-10", "-20degC": "T-20"}
_DRIVE_TOKENS = ("Cycle_", "US06", "HWF", "UDDS", "LA92", "_NN_")
_MULTI = re.compile(r"(US06|HWFET|HWFT|UDDS|LA92|NN)_(HWFET|UDDS|LA92|NN)")


def arrhenius_x(temp_c):
    """Temperature covariate of the parameter model: x_T = 1000/T - 1000/298.15 (T in K)."""
    return 1000.0 / (np.asarray(temp_c, float) + 273.15) - 1000.0 / T_REF_K


@dataclass
class Meas:
    path: str
    t: np.ndarray
    v: np.ndarray
    i: np.ndarray          # discharge positive
    ah: np.ndarray
    temp: np.ndarray
    t0: datetime

    @property
    def t_end(self) -> datetime:
        return pd.Timestamp(self.t0) + pd.Timedelta(seconds=float(self.t[-1] - self.t[0]))


def load_meas(path) -> Meas:
    d = loadmat(str(path), squeeze_me=True, struct_as_record=False)["meas"]
    a = lambda x: np.atleast_1d(x).astype(float)  # noqa: E731
    t, v, i, ah = a(d.Time), a(d.Voltage), -a(d.Current), a(d.Ah)
    temp = a(d.Battery_Temp_degC)
    ts = np.atleast_1d(d.TimeStamp)
    t0 = pd.to_datetime(str(ts[0]), format="%m/%d/%Y %I:%M:%S %p").to_pydatetime()
    keep = np.r_[True, np.diff(t) > 1e-6]
    return Meas(str(path), t[keep], v[keep], i[keep], ah[keep], temp[keep], t0)


def _folder_regime(rel: str) -> str | None:
    parts = Path(rel).parts
    for p in parts:
        if p in REGIME_OF_FOLDER:
            return p
    return None


def _kind(desc: str) -> str:
    if "HPPC" in desc or "5Pulse" in desc or "5pulse" in desc:
        return "hppc"
    if "C20" in desc:
        return "c20"
    if "Charge" in desc or "PreChg" in desc:
        return "charge"
    if "Pause" in desc:
        return "pause"
    if any(k in desc for k in _DRIVE_TOKENS) and "Pan18650PF" in desc:
        if _MULTI.search(desc) or "w_pauses" in desc or "1to4" in desc:
            return "drive_multi"
        return "drive"
    return "other"


def catalog(raw_dir) -> pd.DataFrame:
    """One row per .mat file: kind, regime folder, real start/end time, end-of-file state."""
    raw_dir = Path(raw_dir)
    rows = []
    for p in sorted(raw_dir.rglob("*.mat")):
        rel = p.relative_to(raw_dir).as_posix()
        desc = re.sub(r"^\d\d-\d\d-\d\d_\d\d\.\d\d ", "", p.stem)
        try:
            m = load_meas(p)
        except Exception:  # pragma: no cover - unreadable file
            continue
        if len(m.t) < 2:
            continue
        on = np.flatnonzero(m.i < -0.005)          # charging samples (study sign: charge < 0)
        rows.append(dict(rel=rel, desc=desc, kind=_kind(desc), folder=_folder_regime(rel),
                         start=pd.Timestamp(m.t0), end=pd.Timestamp(m.t_end), n=len(m.t),
                         v_end=float(m.v[-1]), v_start=float(m.v[0]), v_min=float(m.v.min()),
                         taper_a=float(-m.i[on[-1]]) if len(on) else np.nan,
                         q_dis_ah=float(np.sum(np.maximum(m.i[:-1], 0) * np.diff(m.t)) / 3600),
                         q_chg_ah=float(np.sum(np.maximum(-m.i[:-1], 0) * np.diff(m.t)) / 3600)))
    cat = pd.DataFrame(rows).sort_values(["start", "desc"])
    return cat.drop_duplicates(["start", "desc"]).reset_index(drop=True)


# ------------------------------------------------------------------ capacity references
def reference_capacities(cat: pd.DataFrame) -> pd.DataFrame:
    """Reference capacity = 1C CC-CV charge capacity (25 degC) immediately after a 25 degC discharge to the
    2.5 V cut-off (the 1C capacity tests at the start and end of the campaign and the April 25 degC HPPC
    discharge).  The same charge protocol is used at every point, so the values are comparable."""
    c25 = cat[(cat.kind == "charge") & cat.rel.str.contains("25degC") & (cat.q_chg_ah > 2.0) & (cat.q_chg_ah < 3.2)
              & ~cat.desc.str.contains("Rp")]
    dis = cat[cat.desc.str.contains("Dis1C|dis5_10p") & ~cat.desc.str.contains("_Rp") & (cat.v_min <= 2.51)
              & cat.rel.str.contains("25degC")]
    rows = []
    for c in c25.itertuples():
        d = dis[(dis.start < c.start) & (dis.start > c.start - pd.Timedelta(days=3))]
        if len(d):
            rows.append(dict(time=c.start, available=c.end, cap_ah=c.q_chg_ah, desc=c.desc, after=d.iloc[-1].desc))
    ref = pd.DataFrame(rows).sort_values("time")
    grp = (ref.time.diff() > pd.Timedelta(days=2)).cumsum()       # average repeats within two days
    out = ref.groupby(grp).agg(time=("time", "mean"), available=("available", "max"), cap_ah=("cap_ah", "mean"), n=("cap_ah", "size"),
                               files=("desc", lambda s: ";".join(s))).reset_index(drop=True)
    return out


def _sec(x):
    return (pd.to_datetime(x) - pd.Timestamp("2017-01-01")) / pd.Timedelta(seconds=1)


def interp_capacity(ref: pd.DataFrame, when) -> float:
    """Label capacity: linear in time between reference measurements (held constant outside)."""
    return float(np.interp(_sec(when), _sec(ref.time).to_numpy(float), ref.cap_ah.to_numpy()))


def causal_capacity(ref: pd.DataFrame, when) -> float:
    past = ref[ref.available <= pd.Timestamp(when)].sort_values("available")
    return float(past.cap_ah.iloc[-1]) if len(past) else NOMINAL_AH


# ------------------------------------------------------------------ resampling
def resample_mean(t, i, v, temp, dt=10.0):
    """10-s grid with trapezoidal cumulative charge and preceding-bin mean current, voltage and temperature.

    Block A samples voltage at the grid instant, which is exact for the NASA random walk (current is
    piecewise constant over minutes).  Drive cycles change current every second, so the instantaneous
    voltage would not correspond to the bin-mean current; averaging both keeps V and I consistent
    (the ECM is linear in I for fixed parameters)."""
    q = np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))] / 3600.0
    grid = np.arange(t[0], t[-1] + 1e-9, dt)
    qg = np.interp(grid, t, q)
    ig = np.r_[i[0], np.diff(qg) * 3600.0 / dt]

    def bin_mean(x):
        cx = np.r_[0.0, np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(t))]
        cg = np.interp(grid, t, cx)
        return np.r_[x[0], np.diff(cg) / dt]

    return grid, ig, bin_mean(v), bin_mean(temp), qg


# ------------------------------------------------------------------ anchors and episodes
def anchor_check(cat: pd.DataFrame, max_gap_h: float = 8.0) -> pd.DataFrame:
    """Rule A1-P: the drive cycle follows a 1C CC-CV charge that ended at >= 4.17 V with a taper <= 0.10 A
    (50 mA cut-off logged at 60 s), with no discharge test in between and a gap <= max_gap_h.
    Fallback A1-V (charge file not in the archive): the file starts at rest with V >= 4.10 V, which under
    the documented protocol (charge after every test) identifies a full charge followed by a rest."""
    dr = cat[(cat.kind == "drive") & cat.folder.notna()].copy()
    rows = []
    for r in dr.itertuples():
        prev = cat[(cat.end <= r.start + pd.Timedelta(minutes=2)) & (cat.end >= r.start - pd.Timedelta(hours=max_gap_h))]
        chg = prev[prev.kind == "charge"]
        rule, ok = "none", False
        if len(chg):
            c = chg.iloc[-1]
            between = prev[(prev.start > c.start) & prev.kind.isin(["drive", "hppc", "other", "c20", "drive_multi"])]
            if c.v_end >= 4.17 and (np.isnan(c.taper_a) or c.taper_a <= 0.10) and between.empty:
                rule, ok = "A1-P", True
        if not ok and r.v_start >= 4.10:
            rule, ok = "A1-V", True
        rows.append(dict(rel=r.rel, desc=r.desc, regime=REGIME_OF_FOLDER[r.folder], start=r.start,
                         anchor_rule=rule, anchored=ok, v_start=r.v_start))
    return pd.DataFrame(rows)


def build_episodes(raw_dir, cat: pd.DataFrame, anchors: pd.DataFrame, ref: pd.DataFrame,
                   min_duration_s: float = 600.0):
    """Episode table and 10-s sample table with exact-charge resampling (same grid as Block A)."""
    c0 = float(ref.cap_ah.iloc[0])
    t_first = cat.start.min()
    rows, frames = [], []
    for a in anchors[anchors.anchored].sort_values("start").itertuples():
        m = load_meas(Path(raw_dir) / a.rel)
        if m.t[-1] - m.t[0] < min_duration_s:
            continue
        grid, ig, vg, tg, qg = resample_mean(m.t, m.i, m.v, m.temp)
        c_true = interp_capacity(ref, a.start)
        c_last = causal_capacity(ref, a.start)
        z_ref = 1.0 - qg / c_true
        eid = f"PAN_{a.regime}_{a.desc.replace('_Pan18650PF', '')}"
        rows.append(dict(cell=a.regime, episode_id=eid, profile=a.desc.replace("_Pan18650PF", ""),
                         t_start=a.start, age_days=(a.start - t_first).total_seconds() / 86400,
                         c_true_ah=c_true, c_last_ref_ah=c_last, soh=c_true / c0, soh_causal=c_last / c0,
                         anchor_rule=a.anchor_rule, duration_h=(grid[-1] - grid[0]) / 3600,
                         q_end_ah=float(qg[-1]), z_ref_end=float(z_ref[-1]), temp_mean_c=float(tg.mean()),
                         temp_min_c=float(tg.min()), temp_max_c=float(tg.max()), n_samples=len(grid),
                         setpoint_c=REGIME_SETPOINT_C[a.regime], archive="pana"))
        frames.append(pd.DataFrame(dict(cell=a.regime, episode_id=eid, k=np.arange(len(grid)),
                                        t_s=grid - grid[0], current_a=ig, current_interval_a=ig, voltage_v=vg, temp_c=tg,
                                        q_ah=qg, z_ref=z_ref)))
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------ OCV and HPPC
def ocv_from_c20(m: Meas, c_ref_ah: float, r_dc_ohm: float) -> pd.DataFrame:
    """Pseudo-OCV from the C/20 *discharge* branch plus an IR correction (r_dc * I), as for the NASA
    low-current discharge in Block A.  The C/20 charge branch is not used: the test charges at C/20 to
    4.2 V without a CV phase, so that branch never reaches full charge and cannot be aligned reliably."""
    dis = m.i > 0.05
    first = np.flatnonzero(dis)
    a = first[0]; b = a
    while b + 1 < len(m.i) and m.i[b + 1] > 0.05:
        b += 1
    t, i, v = m.t[a:b + 1], m.i[a:b + 1], m.v[a:b + 1]
    q = np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))] / 3600.0
    z = 1.0 - q / c_ref_ah
    ocv = v + r_dc_ohm * i
    bins = np.linspace(z.min(), z.max(), 170)
    idx = np.digitize(z, bins)
    zb = np.array([z[idx == k].mean() for k in np.unique(idx)])
    vb = np.array([ocv[idx == k].mean() for k in np.unique(idx)])
    o = np.argsort(zb)
    return pd.DataFrame(dict(z=zb[o], ocv=np.maximum.accumulate(vb[o]), c_ref_ah=c_ref_ah,
                             c_c20_ah=float(q[-1]), r_dc_ohm=r_dc_ohm))


def fit_hppc(m: Meas, regime: str, c_ref_ah: float, rest_s: float = 1200.0) -> pd.DataFrame:
    """Fit the 2-RC model to every 10-s discharge pulse plus the following rest (same model and bounds as
    Block A).  SOC at the pulse from the file's Ah counter (cumulative, includes inter-set discharges)."""
    t, i, v, ah, T = m.t, m.i, m.v, m.ah, m.temp
    on = i > 0.2
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    rows = []
    for s in starts:
        e = s
        while e + 1 < len(i) and on[e + 1]:
            e += 1
        if t[e] - t[s] < 5 or t[e] - t[s] > 15 or s < 2:
            continue
        r_end = np.searchsorted(t, t[e] + rest_s)
        if r_end - e < 30 or np.any(np.abs(i[e + 2:r_end]) > 0.05):
            continue
        tt = t[s - 1:r_end] - t[s - 1]
        ii = i[s - 1:r_end]; vv = v[s - 1:r_end]
        ocv0 = v[s - 1]
        n_p = e - s + 2
        dq = float(np.sum(i[s:e + 1] * np.diff(t[s:e + 2]) if e + 1 < len(t) else 0) / 3600)

        def resid(x):
            th = np.exp(x[:5]); ocv1 = ocv0 - x[5]
            ocv = np.r_[np.linspace(ocv0, ocv1, n_p), np.full(len(tt) - n_p, ocv1)]
            return _simulate_2rc(tt, ii, ocv, th) - vv

        x0 = np.r_[np.log([0.03, 0.01, 10.0, 0.01, 600.0]), 0.005]
        lo = np.r_[np.log([0.005, 0.001, 2.0, 0.001, 120.0]), 0.0]      # Block A bounds
        hi = np.r_[np.log([0.5, 0.5, 120.0, 0.5, 5000.0]), 0.2]
        try:
            sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=300)
        except Exception:  # pragma: no cover
            continue
        th = np.exp(sol.x[:5])
        z = 1.0 + ah[s] / c_ref_ah - dq / (2 * c_ref_ah)
        temp = float(T[s:e + 1].mean())
        rows.append(dict(cell=regime, t=float(t[s]), z=z, current_a=float(i[s:e + 1].mean()), temp_c=temp,
                         xT=float(arrhenius_x(temp)), fade=0.0, r0=th[0], r1=th[1], tau1=th[2], r2=th[3],
                         tau2=th[4], docv_drop=sol.x[5], rmse_v=float(np.sqrt(np.mean(sol.fun ** 2)))))
    return pd.DataFrame(rows)
