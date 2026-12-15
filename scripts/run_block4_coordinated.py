"""BLOCK 4 (E) - Coordinated, physically consistent attack: the attacker scales the *current telemetry*
by (1+g) and reports the SOC that a BMS would compute from it.  The reported SOC and the current seen
by the twin are then mutually consistent; only the measured voltage still carries the truth.

For each estimator the static detector uses matched-FAR (oracle) bounds at alpha = 1 % on the
target cell's clean residual, so the comparison isolates *physical independence* from calibration.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from socdt.bms import BMSErrorModel, reported_soc
from socdt.common import cell_seed, load_config, out_dir, processed_dir, save, style, write_json
from socdt.ecm import OCVModel, ParamModel
from socdt.pipeline import Perturbation, _perturbed
from socdt.twin import EKFConfig, coulomb_twin, run_twin

ALPHA = 0.01
GAINS = (0.0, 0.02, 0.05, 0.10)          # 0 = clean (gives the oracle bounds)
EST = ("ekf", "aekf", "coulomb")


def main():
    cfg = load_config(); style(); out = out_dir(4); pdir = processed_dir()
    seed = cfg["study"]["seed"]
    eps, smp, ocvs, pul = [pd.read_parquet(pdir / f"{f}.parquet") for f in ("episodes", "samples", "ocv", "pulses")]
    eligible = sorted(pd.read_parquet(pdir / "twin_loco.parquet", columns=["cell"]).cell.unique())
    b = cfg["bms_surrogate"]
    rows = []
    for target in eligible:
        src = [c for c in eligible if c != target]
        ocv = OCVModel.from_curves([ocvs[(ocvs.cell == c) & (ocvs.test == 0)] for c in src])
        pm = ParamModel.fit(pul[pul.cell.isin(src)])
        e0 = BMSErrorModel.draw(cell_seed(target, seed), b["gain_sd"], b["offset_sd_a"])
        err = BMSErrorModel(e0.gain, e0.offset_a, b["quantisation"])
        E = eps[eps.cell == target].set_index("episode_id")
        for est in EST:
            pmx, ocx = _perturbed(pm, ocv, Perturbation(), one_rc=False)
            cfg_e = EKFConfig(**{**cfg["twin"]["ekf"], "adaptive": est == "aekf"})
            for eid, ep in smp[smp.cell == target].groupby("episode_id", sort=False):
                ep = ep.sort_values("k")
                meta = E.loc[eid]
                for g in GAINS:
                    epa = ep.copy(); epa["current_a"] = ep.current_a * (1 + g)
                    epa["current_interval_a"] = ep.current_interval_a * (1 + g)
                    zr = reported_soc(epa.t_s.to_numpy(), epa.current_a.to_numpy(),
                                      meta.c_last_ref_ah, 1.0, err,
                                      interval_current_a=epa.current_interval_a.to_numpy())
                    if est == "coulomb":
                        zt = coulomb_twin(epa, meta.c_last_ref_ah)
                    else:
                        zt = run_twin(epa, ocx, pmx, meta.c_last_ref_ah, 1 - meta.soh_causal, cfg_e)[0]
                    r = 100 * (zr - zt)
                    rows.append(dict(cell=target, est=est, gain=g, episode_id=eid, r=r,
                                     soc_error_pp=float(100 * np.max(np.abs(zr - ep.z_ref.to_numpy())))))
        print(target, "done")
    D = pd.DataFrame(rows)
    res = []
    for (c, est), g in D.groupby(["cell", "est"]):
        clean = np.concatenate(g[g.gain == 0].r.to_list())
        lo, hi = np.quantile(clean, ALPHA / 2), np.quantile(clean, 1 - ALPHA / 2)
        clean_by_ep = g[g.gain == 0].set_index("episode_id").r
        clean_ep = [bool(((x < lo) | (x > hi)).any()) for x in clean_by_ep]
        for gain, h in g.groupby("gain"):
            if h.episode_id.duplicated().any() or set(h.episode_id) != set(clean_by_ep.index):
                raise ValueError("Unpaired coordinated experiment")
            det, any_alarm = [], []
            for row in h.itertuples():
                x = row.r; xc = clean_by_ep.loc[row.episode_id]
                if x.shape != xc.shape:
                    raise ValueError("Unaligned paired residual traces")
                aa = (x < lo) | (x > hi)
                ac = (xc < lo) | (xc > hi)
                det.append(bool((aa & ~ac).any()))
                any_alarm.append(bool(aa.any()))
            res.append(dict(cell=c, est=est, gain=gain, episode_detect=np.mean(det),
                            any_episode_alarm=np.mean(any_alarm),
                            oracle_clean_far=np.mean((clean < lo) | (clean > hi)),
                            clean_episode_alarm=np.mean(clean_ep), max_reported_soc_error_pp=h.soc_error_pp.mean()))
    R = pd.DataFrame(res)
    T = R.groupby(["est", "gain"]).mean(numeric_only=True).reset_index()
    T.to_csv(out / "tables" / "T4_8_coordinated_attack.csv", index=False)
    print(T.round(3).to_string())
    write_json(T.to_dict("records"), out / "summary_coordinated.json")
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    lab = {"ekf": "2-RC EKF (voltage-aided)", "aekf": "AEKF", "coulomb": "Coulomb-only twin"}
    col = {"ekf": "#d95f02", "aekf": "#7570b3", "coulomb": "#666666"}
    for est in EST:
        q = T[T.est == est]
        ax.plot(100 * q.gain, q.episode_detect, "-o", ms=3, color=col[est], label=lab[est])
    ax.set(xlabel="Current-telemetry gain manipulation (%)", ylabel="New-alarm episode probability",
           title="Coordinated replay at target-clean oracle bounds")
    ax.legend(frameon=False, fontsize=7)
    save(fig, out / "figures" / "F4_6_coordinated_attack")


if __name__ == "__main__":
    main()
