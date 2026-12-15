"""Block 1 data-quality checks and the pre-declared cohort exclusion rules.

Every rule is evaluated *before* any detector is run and is written to
``results/block1/qa_report.csv`` so that exclusions cannot be tuned on outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io_nasa import Step

TEMP_SENTINEL_C = -100.0          # readings below this are logger sentinels (NASA uses -4094)
MAX_BAD_TEMP_FRACTION = 0.05      # rule E1: >5 % invalid temperature samples -> exclude cell
DISCHARGE_SIGN_MIN_A = 0.1        # rule Q2: discharge steps must average > +0.1 A


def qa_cell(cell: str, steps: list[Step]) -> dict:
    """Return the QA record for one cell (no data are modified)."""
    n_nonmono = 0
    n_relative_nonmono = 0
    n_backstep = 0
    prev_end = -np.inf
    temp_all, temp_bad = 0, 0
    dis_currents, chg_currents = [], []
    v_min, v_max = np.inf, -np.inf
    for s in steps:
        if len(s.t) > 1 and np.any(np.diff(s.t) < -1e-6):
            n_nonmono += 1
        if len(s.rt) > 1 and np.any(np.diff(s.rt) < -1e-6):
            n_relative_nonmono += 1
        if s.t[0] < prev_end - 1e-6:
            n_backstep += 1
        prev_end = s.t[-1]
        temp_all += len(s.temp)
        temp_bad += int(np.sum(s.temp < TEMP_SENTINEL_C))
        if s.type == "D":
            dis_currents.append(s.i.mean())
        elif s.type == "C":
            chg_currents.append(s.i.mean())
        v_min, v_max = min(v_min, s.v.min()), max(v_max, s.v.max())
    bad_frac = temp_bad / max(temp_all, 1)
    rec = dict(cell=cell, n_steps=len(steps), steps_nonmonotonic_time=n_nonmono,
               steps_relative_time_nonmonotonic=n_relative_nonmono,
               steps_time_goes_back=n_backstep, temp_invalid_fraction=round(bad_frac, 4),
               mean_discharge_current_a=round(float(np.mean(dis_currents)), 3),
               mean_charge_current_a=round(float(np.mean(chg_currents)), 3),
               voltage_min=round(v_min, 3), voltage_max=round(v_max, 3))
    # A cell is not time-valid if timestamps reverse either within a step or
    # across consecutive steps. The previous implementation recorded
    # cross-step reversals but did not use them in the eligibility decision.
    rec["Q1_time_monotonic"] = (
        n_nonmono == 0 and n_relative_nonmono == 0 and n_backstep == 0
    )
    rec["Q2_discharge_positive"] = rec["mean_discharge_current_a"] > DISCHARGE_SIGN_MIN_A and \
        rec["mean_charge_current_a"] < 0
    rec["Q3_voltage_window"] = 2.5 <= v_min and v_max <= 4.35
    rec["E1_temperature_valid"] = bad_frac <= MAX_BAD_TEMP_FRACTION
    rec["eligible"] = all(rec[k] for k in ("Q1_time_monotonic", "Q2_discharge_positive",
                                           "Q3_voltage_window", "E1_temperature_valid"))
    reasons = [k for k in ("Q1_time_monotonic", "Q2_discharge_positive", "Q3_voltage_window",
                           "E1_temperature_valid") if not rec[k]]
    rec["exclusion_reason"] = ";".join(reasons)
    return rec


def qa_table(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records)
