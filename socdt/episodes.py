"""Segmentation of random-walk (RW) discharges, protocol-based SOC anchors and capacity tracking.

Segment = one RW discharge episode: the maximal run of ``discharge (random walk)``
and ``rest (random walk)`` steps between two recharges (each episode runs from the
charged state down to the 3.2 V cut-off).

Anchor rule A1 (pre-declared): an episode is *anchor-eligible* iff the step immediately
before it is a recharge that terminated in constant-voltage mode at 4.2 V with the
taper current at the 10 mA termination threshold.  By the NASA protocol this is the
definition of full charge, so z(t0) = 1 exactly; no SOC value is inferred from the
target's own voltage or from later data.

Capacity: every reference discharge (1 A to 3.2 V after a full CC-CV charge) gives a
capacity C_m at time t_m.  The *label* uses C(t) linearly interpolated between
references (non-causal, used only to define truth).  Any *online* component (BMS
surrogate, digital twin) uses the last reference measured before the episode.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io_nasa import Step

RW_DISCHARGE = {"discharge (random walk)", "rest (random walk)"}
RECHARGE = {"charge (after random walk discharge)", "charge (random walk)"}
TAPER_END_A = 0.0105          # |i| at CV termination (protocol threshold 10 mA)
CV_VOLTAGE_V = 4.19
CUTOFF_V = 3.21
DT_GRID_S = 10.0              # analysis grid (RW set-points last 300 s)


def reference_capacities(steps: list[Step]) -> pd.DataFrame:
    rows = [dict(t=s.t[0], t_available=s.t[-1], cap_ah=s.ah, step=s.index) for s in steps
            if s.comment == "reference discharge" and s.ah > 0.3]
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)


def episode_index(steps: list[Step]) -> pd.DataFrame:
    """List all RW discharge episodes with their anchor-eligibility flags."""
    is_rw = np.array([s.comment in RW_DISCHARGE for s in steps])
    starts = np.flatnonzero(is_rw & ~np.r_[False, is_rw[:-1]])
    ends = np.flatnonzero(is_rw & ~np.r_[is_rw[1:], False])
    rows = []
    for e, (a, b) in enumerate(zip(starts, ends)):
        prev = steps[a - 1] if a > 0 else None
        full = bool(prev is not None and prev.comment in RECHARGE and prev.type == "C"
                    and abs(prev.i[-1]) <= TAPER_END_A and prev.v[-1] >= CV_VOLTAGE_V)
        last = steps[b]
        last_d = next((steps[k] for k in range(b, a - 1, -1) if steps[k].type == "D"), last)
        rows.append(dict(episode=e, first_step=int(a), last_step=int(b), t_start=steps[a].t[0],
                         t_end=last.t[-1], prev_comment=prev.comment if prev else "",
                         prev_i_end=prev.i[-1] if prev else np.nan,
                         prev_v_end=prev.v[-1] if prev else np.nan,
                         anchor_full_charge=full,
                         reaches_cutoff=bool(last_d.v[-1] <= CUTOFF_V)))
    return pd.DataFrame(rows)


def _resample(t, i, v, temp, dt=DT_GRID_S):
    """Offline grid: interpolated cumulative trapezoidal charge, preceding-bin mean current, V/T at grid time."""
    q = np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))] / 3600.0   # Ah, trapezoid
    grid = np.arange(t[0], t[-1] + 1e-9, dt)
    # Keep the post-transition observation at duplicate step boundaries, but
    # integrate both sides of the transition (the duplicate has zero duration).
    keep = np.r_[np.diff(t) > 0, True]
    qg = np.interp(grid, t[keep], q[keep])
    ig = np.r_[i[0], np.diff(qg) * 3600.0 / dt]          # mean current over each bin
    vg = np.interp(grid, t[keep], v[keep])
    tg = np.interp(grid, t[keep], temp[keep])
    return grid, ig, vg, tg, qg


def build_cell_episodes(cell: str, steps: list[Step], anchor_only: bool = True,
                        min_duration_s: float = 600.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (episode table, sample table) on the analysis grid for one cell."""
    ref = reference_capacities(steps)
    if len(ref) < 2:
        raise ValueError(f"{cell}: fewer than two reference capacities")
    c0 = float(ref.cap_ah.iloc[0])
    t_exp0 = steps[0].t[0]
    epi = episode_index(steps)
    # cumulative discharge throughput before each step (ageing coordinate)
    thr = np.cumsum([max(s.ah, 0.0) for s in steps])
    rows, frames = [], []
    for r in epi.itertuples():
        if anchor_only and not r.anchor_full_charge:
            continue
        seg = steps[r.first_step:r.last_step + 1]
        # Never silently discard samples to repair a backwards timestamp.
        # Equal boundary timestamps are expected and are deduplicated below.
        for j, step in enumerate(seg):
            if len(step.t) > 1 and np.any(np.diff(step.t) < -1e-6):
                raise ValueError(f"{cell}: non-monotonic time inside step {step.index}")
            if j and step.t[0] < seg[j - 1].t[-1] - 1e-6:
                raise ValueError(
                    f"{cell}: time moves backwards between steps "
                    f"{seg[j - 1].index} and {step.index}"
                )
        t = np.concatenate([s.t for s in seg]); i = np.concatenate([s.i for s in seg])
        v = np.concatenate([s.v for s in seg]); tp = np.concatenate([s.temp for s in seg])
        # Small floating-point reversals within the declared tolerance are
        # snapped to the preceding time. Equal timestamps retain both current
        # observations during integration; the last observation is used at the grid time.
        t = np.maximum.accumulate(t)
        if t[-1] - t[0] < min_duration_s:
            continue
        grid, ig, vg, tg, qg = _resample(t, i, v, tp)
        # Point current is used for the ohmic voltage term. Unlike the
        # interval average, it is not delayed by one grid bin.
        # Use the latest raw sample at or before the grid time.
        ipoint = i[np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t)-1)]
        c_true = float(np.interp(t[0], ref.t, ref.cap_ah))           # label capacity
        past = ref[ref.t_available <= t[0]]
        if past.empty:
            raise ValueError(
                f"{cell}: episode {r.episode} has no reference-capacity measurement "
                "at or before its full-charge anchor; a causal capacity cannot be assigned"
            )
        c_last = float(past.cap_ah.iloc[-1])                       # causal capacity
        n_ref_before = int(len(past))
        z_ref = 1.0 - qg / c_true
        eid = f"{cell}_e{r.episode:04d}"
        age_days = (t[0] - t_exp0) / 86400.0
        rows.append(dict(cell=cell, episode_id=eid, episode=r.episode, t_start=t[0],
                         age_days=age_days, throughput_ah=float(thr[r.first_step - 1]) if r.first_step else 0.0,
                         c_true_ah=c_true, c_last_ref_ah=c_last, soh=c_true / c0,
                         soh_causal=c_last / c0, n_ref_before=n_ref_before,
                         duration_h=(grid[-1] - grid[0]) / 3600.0, q_end_ah=float(qg[-1]),
                         z_ref_end=float(z_ref[-1]), reaches_cutoff=r.reaches_cutoff,
                         mean_current_a=float(ig.mean()), temp_mean_c=float(tg.mean()),
                         n_samples=len(grid)))
        frames.append(pd.DataFrame(dict(cell=cell, episode_id=eid, k=np.arange(len(grid)),
                                        t_s=grid - grid[0], current_a=ipoint, current_interval_a=ig, voltage_v=vg,
                                        temp_c=tg, q_ah=qg, z_ref=z_ref)))
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)
