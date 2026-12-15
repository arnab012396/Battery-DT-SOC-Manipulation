"""Shared leave-one-cell-out digital-twin runner (used by Block 1 and the Block 4 ablations)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .bms import BMSErrorModel, reported_soc
from .common import cell_seed
from .ecm import OCVModel, ParamModel
from .twin import EKFConfig, coulomb_twin, run_twin


@dataclass(frozen=True)
class Perturbation:
    """Joint multiplicative/additive perturbations of the twin and the BMS surrogate."""
    r0: float = 1.0          # scale of R0
    rp: float = 1.0          # scale of R1 and R2 (polarisation resistances)
    tau: float = 1.0         # scale of tau1 and tau2
    ocv_mv: float = 0.0      # OCV offset (mV)
    cap: float = 1.0         # twin capacity scale (capacity-knowledge error)
    bms_gain_sd: float = 0.005
    bms_offset_sd: float = 0.005
    bms_quant: float = 0.001


def _perturbed(pmodel: ParamModel, ocv: OCVModel, p: Perturbation, one_rc: bool = False):
    coef = {k: v.copy() for k, v in pmodel.coef.items()}
    coef["r0"][0] += np.log(p.r0)
    coef["r1"][0] += np.log(p.rp); coef["r2"][0] += np.log(p.rp)
    coef["tau1"][0] += np.log(p.tau); coef["tau2"][0] += np.log(p.tau)
    if one_rc:                       # 1-RC ablation: lump R2 into R1, remove the slow branch
        coef["r1"][0] = np.log(np.exp(coef["r1"][0]) + np.exp(coef["r2"][0])); coef["r2"][0] = np.log(1e-6)
    pm = ParamModel(coef)
    oc = OCVModel(ocv.z, ocv.ocv + p.ocv_mv / 1000.0, ocv.docv)
    return pm, oc


def run_loco(eps: pd.DataFrame, smp: pd.DataFrame, ocvs: pd.DataFrame, pul: pd.DataFrame,
             eligible: list[str], seed: int, ekf: EKFConfig = EKFConfig(),
             p: Perturbation = Perturbation(), estimator: str = "ekf", *, training_cells=None) -> pd.DataFrame:
    """Return reported SOC, twin SOC and residual for every sample of every eligible cell.

    estimator: 'ekf' (2-RC EKF), 'aekf' (Sage-Husa adaptive R), 'ekf1rc' (1-RC), 'coulomb' (no voltage feedback)
    """
    frames = []
    smp_e = smp[smp.cell.isin(eligible)]
    for target in eligible:
        src = ([c for c in eligible if c != target] if training_cells is None
               else list(training_cells[target]))
        if not src or len(src) != len(set(src)):
            raise ValueError("Empty or duplicate source-cell list")
        if target in src or target not in eligible:
            raise RuntimeError("invalid leave-one-cell-out source/target partition")
        source_curves = []
        for source_cell in src:
            curve = ocvs[(ocvs.cell == source_cell) & (ocvs.test == 0)]
            if len(curve) < 2:
                raise ValueError(f"{source_cell}: missing source-only OCV curve for target {target}")
            source_curves.append(curve)
        source_pulses = pul[pul.cell.isin(src)].copy()
        usable_source_pulses = source_pulses.loc[
            (source_pulses.rmse_v < 0.01) & (source_pulses.z > 0.05) & (source_pulses.z < 1.0)
        ].replace([np.inf, -np.inf], np.nan).dropna(
            subset=["cell", "z", "fade_causal", "r0", "r1", "tau1", "r2", "tau2"]
        )
        represented = set(usable_source_pulses.cell.dropna().unique())
        missing_pulse_cells = sorted(set(src) - represented)
        if missing_pulse_cells:
            raise ValueError(
                f"target {target}: source cells have no usable pulse fits: {missing_pulse_cells}"
            )
        if target in represented:
            raise RuntimeError(f"target cell {target} leaked into its source pulse table")
        ocv_model = OCVModel.from_curves(source_curves)
        pmodel = ParamModel.fit(source_pulses)
        pm, oc = _perturbed(pmodel, ocv_model, p, one_rc=(estimator == "ekf1rc"))
        cfg = replace(ekf, adaptive=(estimator == "aekf"))
        e0 = BMSErrorModel.draw(cell_seed(target, seed), p.bms_gain_sd, p.bms_offset_sd)
        err = BMSErrorModel(e0.gain, e0.offset_a, p.bms_quant)
        E = eps[eps.cell == target].set_index("episode_id")
        for eid, ep in smp_e[smp_e.cell == target].groupby("episode_id", sort=False):
            ep = ep.sort_values("k")
            meta = E.loc[eid]
            cap = meta.c_last_ref_ah * p.cap
            if estimator == "coulomb":
                zt = coulomb_twin(ep, cap); vp = np.full(len(ep), np.nan); inn = vp; S = vp
            else:
                zt, vp, inn, S, _ = run_twin(ep, oc, pm, cap, 1 - meta.soh_causal, cfg)
            zr = reported_soc(ep.t_s.to_numpy(), ep.current_a.to_numpy(), meta.c_last_ref_ah, 1.0, err,
                              interval_current_a=ep.current_interval_a.to_numpy() if "current_interval_a" in ep else None)
            frames.append(pd.DataFrame(dict(cell=target, episode_id=eid, k=ep.k.to_numpy(), z_rep=zr,
                                            z_twin=zt, v_pred=vp, innov_v=inn, innov_var=S)))
    tw = pd.concat(frames, ignore_index=True)
    tw = smp_e.merge(tw, on=["cell", "episode_id", "k"], how="outer", validate="one_to_one", indicator=True)
    if not tw["_merge"].eq("both").all():
        raise ValueError("sample keys differ between measurements and twin outputs")
    tw = tw.drop(columns="_merge")
    tw["r_pp"] = 100 * (tw.z_rep - tw.z_twin)
    tw["e_twin_pp"] = 100 * (tw.z_twin - tw.z_ref)
    tw["e_rep_pp"] = 100 * (tw.z_rep - tw.z_ref)
    tw = tw.merge(
        eps[["cell", "episode_id", "soh", "soh_causal", "age_days", "throughput_ah",
             "archive", "c_last_ref_ah"]],
        on=["cell", "episode_id"], how="left", validate="many_to_one", indicator=True
    )
    if not tw["_merge"].eq("both").all():
        raise ValueError("missing episode metadata for twin output")
    return tw.drop(columns="_merge")
