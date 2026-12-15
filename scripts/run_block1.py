"""BLOCK 1 - Data ingestion & digital-twin synthesis.

Outputs
  data/processed/{episodes,samples,pulses,ocv,reference,closure}.parquet
  data/processed/twin_loco.parquet      reported SOC, twin SOC and residual for every sample
  results/block1/tables/*.csv, results/block1/figures/*.png|pdf, results/block1/summary.json
"""
from __future__ import annotations

import sys
import argparse
import hashlib
import platform
from importlib.metadata import version
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from socdt.bms import BMSErrorModel
from socdt.common import (CELL_COLORS, ROOT, cell_seed, load_config, out_dir, processed_dir, save,
                          style, write_json)
from socdt.ecm import OCVModel, ParamModel, fit_pulses, ocv_from_low_current
from socdt.episodes import RECHARGE, build_cell_episodes, episode_index, reference_capacities
from socdt.io_nasa import ARCHIVE_OF, find_cells, load_cell
from socdt.qa import qa_cell
from socdt.pipeline import Perturbation, run_loco
from socdt.twin import EKFConfig


def closure_check(cell, steps):
    """Coulomb closure of each recharge: SOC after (end-of-discharge SOC + charge Ah / C).
    A value of 1 means that the recharge exactly refills what the RW discharge removed."""
    ref = reference_capacities(steps)
    epi = episode_index(steps)
    rows = []
    for a, b in zip(epi.itertuples(), epi.iloc[1:].itertuples()):
        chg = steps[b.first_step - 1]
        if chg.comment not in RECHARGE:
            continue
        seg = steps[a.first_step:a.last_step + 1]
        q_dis = sum(max(s.ah, 0) for s in seg)
        c = float(np.interp(chg.t[0], ref.t, ref.cap_ah))
        rows.append(dict(cell=cell, episode=b.episode, start_full=a.anchor_full_charge,
                         end_full=b.anchor_full_charge,
                         closure=(1 - q_dis / c) + (-chg.ah) / c))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nested", action="store_true", help="generate outer-target-excluded source residuals for downstream LOCO calibration")
    args = parser.parse_args()
    cfg = load_config()
    style()
    # Keep the original frozen outputs and processed files untouched.
    out = out_dir(1, run_label="audit_v3")
    pdir = processed_dir(run_label="audit_v3")
    seed = cfg["study"]["seed"]
    cells = find_cells(ROOT / cfg["data"]["raw_dir"])
    expected = {c for a in cfg["data"]["archives"].values() for c in a["cells"]}
    if set(cells) != expected:
        raise ValueError(f"NASA cell inventory mismatch: expected {sorted(expected)}, got {sorted(cells)}")
    t0 = time.time()

    # ---------------------------------------------------------------- 1. QA + extraction
    qa, eps, smp, pul, ocvs, refs, clos = [], [], [], [], [], [], []
    for cell, path in cells.items():
        steps, meta = load_cell(path)
        rec = qa_cell(cell, steps)
        rec["archive"] = ARCHIVE_OF.get(cell)
        rec["procedure"] = meta["procedure"]
        if cell in cfg["exclusion_rules"]["predeclared_cells"]:
            rec["eligible"] = False
            rec["exclusion_reason"] = ";".join(filter(None, [rec["exclusion_reason"], "predeclared"]))
        all_epi = episode_index(steps)
        rec["rw_episodes_total"] = len(all_epi)
        rec["rw_episodes_full_charge"] = int(all_epi.anchor_full_charge.sum())
        # Do not extract episodes from a cell that has already failed predeclared
        # data-quality rules. This prevents a known time reversal from crashing
        # the run or being silently repaired downstream.
        if rec["eligible"]:
            E, S = build_cell_episodes(
                cell, steps, anchor_only=True,
                min_duration_s=cfg["exclusion_rules"]["min_episode_duration_s"]
            )
        else:
            E = pd.DataFrame(columns=["cell", "episode_id", "episode", "t_start"])
            S = pd.DataFrame(columns=["cell", "episode_id", "k", "t_s", "current_a",
                                      "voltage_v", "temp_c", "q_ah", "z_ref"])
        rec["episodes_used"] = len(E)
        if rec["eligible"] and len(E) < cfg["exclusion_rules"]["min_anchor_episodes_per_cell"]:
            rec["eligible"] = False
            rec["exclusion_reason"] += ";A1_too_few_anchor_episodes"
        R = reference_capacities(steps)
        rec["c_first_ah"], rec["c_last_ah"], rec["n_reference"] = R.cap_ah.iloc[0], R.cap_ah.iloc[-1], len(R)
        C = closure_check(cell, steps)
        full = C[C.start_full & C.end_full]        # closure is defined only between two full charges
        rec["closure_n_pairs"] = len(full)
        rec["closure_full_median"] = full.closure.median() if len(full) else np.nan
        rec["closure_full_p95_abs_err"] = np.quantile(np.abs(full.closure - 1), .95) if len(full) else np.nan
        qa.append(rec)
        refs.append(R.assign(cell=cell)); clos.append(C)
        eps.append(E.assign(archive=ARCHIVE_OF.get(cell), eligible=rec["eligible"]))
        smp.append(S)
        if rec["eligible"]:
            pul.append(fit_pulses(cell, steps))
            for w in range(2):
                try:
                    ocvs.append(ocv_from_low_current(steps, w).assign(cell=cell, test=w))
                except ValueError as exc:
                    if w == 0:
                        raise ValueError(f"{cell}: required first source OCV failed: {exc}") from exc
                    print(f"{cell}: optional second OCV unavailable: {exc}")
        print(f"{cell}: {len(E)} episodes, eligible={rec['eligible']} ({time.time()-t0:.0f}s)")

    qa = pd.DataFrame(qa)
    eps = pd.concat(eps, ignore_index=True); smp = pd.concat(smp, ignore_index=True)
    pul = pd.concat(pul, ignore_index=True); ocvs = pd.concat(ocvs, ignore_index=True)
    refs = pd.concat(refs, ignore_index=True); clos = pd.concat(clos, ignore_index=True)
    for name, df in dict(episodes=eps, samples=smp, pulses=pul, ocv=ocvs, reference=refs,
                         closure=clos).items():
        df.to_parquet(pdir / f"{name}.parquet", index=False)
    qa.to_csv(out / "tables" / "T1_qa_report.csv", index=False)
    eligible = qa.loc[qa.eligible, "cell"].tolist()
    print("eligible cohort:", eligible)

    # ---------------------------------------------------------------- 2. LOCO digital twin
    ekf = EKFConfig(**cfg["twin"]["ekf"])
    bcfg = cfg["bms_surrogate"]
    pert = Perturbation(bms_gain_sd=bcfg["gain_sd"], bms_offset_sd=bcfg["offset_sd_a"], bms_quant=bcfg["quantisation"])
    tw = run_loco(eps, smp, ocvs, pul, eligible, seed, ekf, pert, estimator="ekf")
    params_rows, bms_rows = [], []
    for target in eligible:
        src = [c for c in eligible if c != target]
        pmodel = ParamModel.fit(pul[pul.cell.isin(src)])
        params_rows.append(dict(target=target, sources=",".join(src),
                                **{f"{k}_coef": np.round(v, 4).tolist() for k, v in pmodel.coef.items()}))
        err = BMSErrorModel.draw(cell_seed(target, seed), bcfg["gain_sd"], bcfg["offset_sd_a"])
        bms_rows.append(dict(cell=target, gain=err.gain, offset_a=err.offset_a))
    tw.to_parquet(pdir / "twin_loco.parquet", index=False)
    pd.DataFrame(params_rows).to_csv(out / "tables" / "T3_loco_param_models.csv", index=False)
    pd.DataFrame(bms_rows).to_csv(out / "tables" / "T4_bms_sensor_errors.csv", index=False)

    if args.nested:
        nested_dir = pdir / "nested_loco"
        nested_dir.mkdir(exist_ok=True)
        folds = []
        for outer in eligible:
            sources = [c for c in eligible if c != outer]
            inner = run_loco(eps, smp, ocvs, pul, sources, seed, ekf, pert, estimator="ekf")
            assert outer not in set(inner.cell)
            inner.to_parquet(nested_dir / f"source_excluding_{outer}.parquet", index=False)
            folds.append({"outer_target": outer, "inner_targets": sources,
                          "inner_training_cells": {c:[s for s in sources if s != c] for c in sources},
                          "n_samples":len(inner)})
            print(f"Nested LOCO outer={outer}: {len(inner)} source samples")
        write_json(folds, nested_dir / "folds.json")

    # ---------------------------------------------------------------- 3. accuracy tables
    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))
    acc = tw.groupby("cell").agg(n_episodes=("episode_id", "nunique"), n_samples=("k", "size"),
                                 twin_rmse_pp=("e_twin_pp", rmse), twin_mae_pp=("e_twin_pp", lambda x: np.mean(np.abs(x))),
                                 rep_rmse_pp=("e_rep_pp", rmse), resid_mean_pp=("r_pp", "mean"),
                                 resid_sd_pp=("r_pp", "std"),
                                 voltage_rmse_mv=("innov_v", lambda x: 1000 * rmse(x))).reset_index()
    acc.to_csv(out / "tables" / "T2_twin_accuracy_loco.csv", index=False)
    tw["soh_band"] = pd.cut(tw.soh, [0, .7, .8, .9, 1.01], labels=["<0.70", "0.70-0.80", "0.80-0.90", ">0.90"])
    acc_age = tw.groupby(["soh_band"], observed=True).agg(
        twin_rmse_pp=("e_twin_pp", rmse), rep_rmse_pp=("e_rep_pp", rmse),
        resid_mean_pp=("r_pp", "mean"), resid_sd_pp=("r_pp", "std"), n=("k", "size")).reset_index()
    acc_age.to_csv(out / "tables" / "T5_accuracy_by_soh.csv", index=False)
    # Retain the retrospective evaluation table; distinguish the deployable SOH grouping.
    tw["soh_causal_band"] = pd.cut(tw.soh_causal, [-np.inf, .7, .8, .9, np.inf],
                                    labels=["<=0.70", "0.70-0.80", "0.80-0.90", ">0.90"])
    causal = tw.groupby(["cell", "soh_causal_band"], observed=True).agg(
        twin_rmse_pp=("e_twin_pp", rmse), rep_rmse_pp=("e_rep_pp", rmse),
        resid_mean_pp=("r_pp", "mean"), n=("k", "size")).reset_index()
    causal.to_csv(out / "tables" / "T6_accuracy_by_causal_soh_and_cell.csv", index=False)
    by_ep = tw.groupby(["cell", "episode_id"]).agg(
        n=("k", "size"), twin_rmse_pp=("e_twin_pp", rmse),
        rep_rmse_pp=("e_rep_pp", rmse), resid_mean_pp=("r_pp", "mean"))
    by_ep.to_csv(out / "tables" / "T7_episode_accuracy.csv")
    print(acc.round(3).to_string()); print(acc_age.round(3).to_string())

    # ---------------------------------------------------------------- 4. figures
    figs(qa, eps, refs, ocvs, pul, tw, out, eligible)
    summary = dict(eligible_cells=eligible, excluded=qa.loc[~qa.eligible, ["cell", "exclusion_reason"]].to_dict("records"),
                   n_episodes=int(tw.episode_id.nunique()), n_samples=int(len(tw)),
                   twin_rmse_pp_overall=rmse(tw.e_twin_pp), rep_rmse_pp_overall=rmse(tw.e_rep_pp),
                   resid_mean_pp=float(tw.r_pp.mean()), resid_sd_pp=float(tw.r_pp.std()),
                   twin_rmse_pp_macro_cell=float(acc.twin_rmse_pp.mean()),
                   rep_rmse_pp_macro_cell=float(acc.rep_rmse_pp.mean()),
                   twin_rmse_pp_worst_cell=float(acc.twin_rmse_pp.max()),
                   rep_rmse_pp_worst_cell=float(acc.rep_rmse_pp.max()),
                   resid_mean_pp_macro_cell=float(acc.resid_mean_pp.mean()),
                   twin_rmse_pp_macro_episode=float(by_ep.twin_rmse_pp.mean()),
                   rep_rmse_pp_macro_episode=float(by_ep.rep_rmse_pp.mean()),
                   residual_definition="100*(z_rep-z_twin)",
                    current_convention="point current for voltage; preceding-bin mean for state propagation",
                    ocv_normalization="offline source-cell retrospective reference capacity; target capacity remains causal",
                    ecm_pulse_covariate="fade_causal",
                   runtime_s=round(time.time() - t0, 1))
    summary["nested_loco_generated"] = bool(args.nested)
    write_json(summary, out / "summary.json")
    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1024*1024), b""):
                h.update(block)
        return h.hexdigest()
    inputs = {c: sha(path) for c, path in cells.items()}
    artifacts = {str(p.relative_to(ROOT)): sha(p) for p in sorted(list(out.rglob("*")) + list(pdir.glob("*.parquet")) + (list((pdir / "nested_loco").glob("*")) if args.nested else [])) if p.is_file() and p.name != "run_manifest.json"}
    write_json(dict(seed=seed, python=platform.python_version(),
                    packages={k:version(k) for k in ("numpy","pandas","scipy","numba","pyarrow","matplotlib")},
                    raw_sha256=inputs, config_sha256=sha(ROOT / "configs" / "study.yaml"),
                    source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(list((ROOT / "socdt").glob("*.py"))+[Path(__file__).resolve()])},
                    nested_loco_generated=bool(args.nested), artifact_sha256=artifacts), out / "run_manifest.json")
    print(summary)


def figs(qa, eps, refs, ocvs, pul, tw, out, eligible):
    F = out / "figures"
    # F1.1 capacity fade
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for cell, R in refs.groupby("cell"):
        ok = cell in eligible
        days = (R.t - R.t.iloc[0]) / 86400
        ax[0].plot(days, R.cap_ah, "o-" if ok else "x--", ms=2.5, color=CELL_COLORS[cell],
                   label=cell + ("" if ok else " (excl.)"), alpha=1 if ok else .6)
    ax[0].set(xlabel="Days since start", ylabel="Reference capacity (Ah)", title="(a) Capacity fade (1 A reference)")
    ax[0].legend(ncol=2, frameon=False)
    E = eps[eps.cell.isin(eligible)]
    for cell, g in E.groupby("cell"):
        ax[1].scatter(g.soh, g.mean_current_a, s=3, color=CELL_COLORS[cell], label=cell, alpha=.6)
    ax[1].set(xlabel="State of health (C/C$_0$)", ylabel="Episode mean current (A)",
              title="(b) Anchored RW episodes used")
    ax[1].invert_xaxis()
    save(fig, F / "F1_1_capacity_fade_and_cohort")

    # F1.2 example episode
    cell = eligible[0]
    sub = tw[tw.cell == cell]
    mid = sub.episode_id.unique()[len(sub.episode_id.unique()) // 2]
    ep = sub[sub.episode_id == mid]
    fig, ax = plt.subplots(3, 1, figsize=(6.6, 5.6), sharex=True)
    m = ep.t_s / 60
    ax[0].step(m, ep.current_a, where="post", color="k"); ax[0].set(ylabel="Current (A)",
               title=f"(a) {cell}, episode {mid.split('_e')[1]} (SOH = {ep.soh.iloc[0]:.2f})")
    ax[1].plot(m, ep.voltage_v, color="k", label="measured"); ax[1].plot(m, ep.v_pred, "--", color="#d95f02", label="twin (EKF prior)")
    ax[1].set(ylabel="Voltage (V)"); ax[1].legend(frameon=False)
    ax[2].plot(m, 100 * ep.z_ref, color="k", label="reference (label)")
    ax[2].plot(m, 100 * ep.z_rep, color="#1b9e77", label="reported (BMS surrogate)")
    ax[2].plot(m, 100 * ep.z_twin, "--", color="#7570b3", label="digital twin (EKF)")
    ax[2].set(xlabel="Time (min)", ylabel="SOC (%)"); ax[2].legend(frameon=False)
    save(fig, F / "F1_2_example_episode")

    # F1.3 OCV curves
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for (cell, test), g in ocvs[ocvs.cell.isin(eligible)].groupby(["cell", "test"]):
        ax[0].plot(100 * g.z, g.ocv, "-" if test == 0 else ":", color=CELL_COLORS[cell],
                   label=f"{cell} {'fresh' if test == 0 else 'mid-life'}")
    ax[0].set(xlabel="SOC (% of 1 A reference capacity)", ylabel="Pseudo-OCV (V)", title="(a) 0.04 A pseudo-OCV")
    ax[0].legend(ncol=2, frameon=False, fontsize=6)
    model = OCVModel.from_curves([ocvs[(ocvs.cell == c) & (ocvs.test == 0)] for c in eligible])
    ax[1].plot(100 * model.z, model.docv, color="k")
    ax[1].set(xlabel="SOC (%)", ylabel="dOCV/dz (V per unit SOC)", title="(b) Observability: OCV slope")
    ax[1].set_ylim(0, 3)
    save(fig, F / "F1_3_ocv_curves")

    # F1.4 ECM parameters vs fade
    p = pul[pul.cell.isin(eligible) & (pul.rmse_v < 0.01)]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for cell, g in p.groupby("cell"):
        ax[0].scatter(g.fade, 1000 * g.r0, s=3, color=CELL_COLORS[cell], label=cell)
        ax[1].scatter(g.fade, 1000 * (g.r1 + g.r2), s=3, color=CELL_COLORS[cell])
        ax[2].scatter(100 * g.z, g.tau1, s=3, color=CELL_COLORS[cell])
    ax[0].set(xlabel="Capacity fade f", ylabel="R$_0$ (mΩ)", title="(a) Ohmic resistance")
    ax[1].set(xlabel="Capacity fade f", ylabel="R$_1$+R$_2$ (mΩ)", title="(b) Polarisation resistance")
    ax[2].set(xlabel="SOC (%)", ylabel="τ$_1$ (s)", title="(c) Fast time constant")
    ax[0].legend(frameon=False, markerscale=3)
    save(fig, F / "F1_4_ecm_parameters")

    # F1.5 twin accuracy vs age
    per_ep = tw.groupby(["cell", "episode_id"]).agg(soh=("soh", "first"),
            twin=("e_twin_pp", lambda x: np.sqrt(np.mean(x ** 2))),
            rep=("e_rep_pp", lambda x: np.sqrt(np.mean(x ** 2))),
            rbar=("r_pp", "mean")).reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
    for cell, g in per_ep.groupby("cell"):
        ax[0].scatter(g.soh, g.twin, s=3, color=CELL_COLORS[cell], label=cell)
        ax[1].scatter(g.soh, g.rep, s=3, color=CELL_COLORS[cell])
        ax[2].scatter(g.soh, g.rbar, s=3, color=CELL_COLORS[cell])
    ax[0].set(xlabel="SOH", ylabel="RMSE (pp)", title="(a) Twin SOC error (LOCO)")
    ax[1].set(xlabel="SOH", ylabel="RMSE (pp)", title="(b) Reported-SOC error")
    ax[2].axhline(0, color="k", lw=.6)
    ax[2].set(xlabel="SOH", ylabel="Mean residual r̄ (pp)", title="(c) Clean residual bias")
    for a in ax:
        a.invert_xaxis()
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False,
               markerscale=3, bbox_to_anchor=(0.5, 1.08))
    save(fig, F / "F1_5_twin_accuracy_vs_age")

    # F1.6 residual structure vs SOC by SOH band
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    tw["zb"] = (np.clip(tw.z_twin, 0, .999) * 10).astype(int) * 10 + 5
    for band, g in tw.groupby("soh_band", observed=True):
        s = g.groupby("zb").r_pp.agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], capsize=2, marker="o", ms=3, label=f"SOH {band}")
    ax.axhline(0, color="k", lw=.6)
    ax.set(xlabel="Twin SOC (%)", ylabel="Clean residual r (pp), mean ± sd",
           title="Clean residual depends on SOC and age")
    ax.legend(frameon=False)
    save(fig, F / "F1_6_residual_vs_soc_by_age")


if __name__ == "__main__":
    main()
