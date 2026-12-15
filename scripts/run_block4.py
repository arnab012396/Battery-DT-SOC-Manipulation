"""BLOCK 4 - Results, consequences, sensitivity & ablation.

A  Consequence analysis: an energy-management system (EMS) enforces a reserve floor on the *reported*
   SOC.  A persistent manipulation that goes undetected causes
     + attacks: reserve violation  -> energy drawn while true SOC < floor   (deep-discharge exposure)
     - attacks: early curtailment  -> energy withheld while true SOC >= floor (lost service)
   After the first new alarm the operator falls back to the twin, so exposure stops at detection.
   Reported per attack event as kWh per MWh of installed capacity, against the false-alarm burden.
B  Estimator ablation: 2-RC EKF (primary), Sage-Husa AEKF, 1-RC EKF, coulomb-only twin.
C  Global sensitivity (Latin hypercube, N=40) of the clean bias and of transfer FAR to joint
   perturbations of twin parameters and BMS sensor errors; standardised regression coefficients.
D  Stratification of FAR and detection by state of health.
"""
from __future__ import annotations

import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc

from socdt.calibration import Calibrator, add_features, as_method
from socdt.common import load_config, out_dir, processed_dir, save, style, write_json
from socdt.pipeline import Perturbation, run_loco
from socdt.twin import EKFConfig

ALPHA = 0.01
FLOOR = 0.35
MAGS = (1.0, 2.0, 3.0, 5.0)
V_NOM = 3.6
METHODS = ("GQ", "BC", "BC+OBT", "BC+ACQ")
M_COL = {"none": "#000000", "GQ": "#666666", "BC": "#d95f02", "BC+OBT": "#1b9e77", "BC+ACQ": "#0072b2"}


def segments(ep_ids):
    starts = np.flatnonzero(np.r_[True, ep_ids[1:] != ep_ids[:-1]])
    return starts, np.r_[starts[1:], len(ep_ids)]


def calibrate_loco(tw, methods, seed, source_for):
    """Yield (target, method, prepared target frame) for leave-one-cell-out."""
    for target in sorted(tw.cell.unique()):
        keys = ["cell", "episode_id", "k"]
        src = source_for(target)
        expected = tw.loc[tw.cell != target, keys]
        if (len(src) != len(expected) or src.duplicated(keys).any()
                or set(src.cell) != set(expected.cell)
                or not np.isfinite(src.r_pp).all()
                or len(expected.merge(src[keys], on=keys, validate="one_to_one")) != len(expected)):
            raise ValueError(f"Invalid nested calibration rows for {target}")
        src = add_features(src.sort_values(keys).reset_index(drop=True))
        tgt = tw[tw.cell == target].reset_index(drop=True)
        base = {}
        if "GQ" in methods:
            base["GQ"] = Calibrator("GQ", ALPHA, seed=seed).fit(src)
        if any(m.startswith("BC") for m in methods):
            bc = Calibrator("BC", ALPHA, seed=seed).fit(src)
            for m in methods:
                if m.startswith("BC"):
                    base[m] = bc if m == "BC" else as_method(bc, m)
        for m in methods:
            yield target, m, base[m].prepare_target(tgt)


def quick_eval(tw, methods, seed, source_for, mags=(2.0,)):
    """LOCO achieved FAR and matched-FAR (oracle) power for +/- step attacks, 60-sample window."""
    rows = []
    for target, m, P in calibrate_loco(tw, methods, seed, source_for):
        r = P.r_pp.to_numpy(); u = ((P.r_pp - P.c) / P.sc).to_numpy()
        al = (r < P.lo.to_numpy()) | (r > P.hi.to_numpy())
        olo, ohi = np.quantile(u, ALPHA / 2), np.quantile(u, 1 - ALPHA / 2)
        alo = (u < olo) | (u > ohi)
        st, en = segments(P.episode_id.to_numpy())
        hits = {(mg, s): [] for mg in mags for s in (-1, 1)}
        for a, b in zip(st, en):
            n = b - a
            if n < 72:
                continue
            k0 = int(np.random.default_rng(zlib.crc32(f"{target}|{a}".encode())).integers(6, n - 60))
            w = slice(a + k0, a + k0 + 60)
            for mg in mags:
                for s in (-1, 1):
                    ua = u[w] + s * mg / P.sc.to_numpy()[w]
                    hits[(mg, s)].append(bool((((ua < olo) | (ua > ohi)) & ~alo[w]).any()))
        rows.append(dict(cell=target, method=m, far=al.mean(), oracle_far=alo.mean(),
                         **{f"oracle_power_{'p' if s > 0 else 'm'}{mg:g}": np.mean(v) for (mg, s), v in hits.items()}))
    return pd.DataFrame(rows)


def main():
    cfg = load_config(); style()
    out = out_dir(4); pdir = processed_dir()
    seed = cfg["study"]["seed"] + 4
    t0 = time.time()
    tw = pd.read_parquet(pdir / "twin_loco.parquet").sort_values(["cell", "episode_id", "k"]).reset_index(drop=True)
    tw = add_features(tw)
    eps = pd.read_parquet(pdir / "episodes.parquet")
    c0 = eps.groupby("cell").apply(lambda d: d.sort_values("t_start").c_true_ah.iloc[0] / d.sort_values("t_start").soh.iloc[0],
                                   include_groups=False)

    # ---------------------------------------------------------------- A. consequences
    cons_rows, burden_rows, strat_rows = [], [], []
    def baseline_source(target):
        return pd.read_parquet(pdir / "nested_loco" / f"source_excluding_{target}.parquet")
    for target, m, P in calibrate_loco(tw, METHODS, seed, baseline_source):
        r = P.r_pp.to_numpy(); lo = P.lo.to_numpy(); hi = P.hi.to_numpy()
        al = (r < lo) | (r > hi)
        zref = P.z_ref.to_numpy(); zrep = P.z_rep.to_numpy()
        # Approximate discharge energy in the preceding interval; no energy at episode start.
        dt = P.groupby("episode_id", sort=False).t_s.diff().fillna(0).to_numpy()
        vp = P.groupby("episode_id", sort=False).voltage_v.shift().fillna(P.voltage_v).to_numpy()
        pw = (0.5 * (vp + P.voltage_v.to_numpy()) *
              np.maximum(P.current_interval_a.to_numpy(), 0.0) * dt / 3600.0)
        e_nom = c0[target] * V_NOM                                                  # Wh, nominal cell energy
        st, en = segments(P.episode_id.to_numpy())
        ep_alarm = [al[a:b].any() for a, b in zip(st, en)]
        burden_rows.append(dict(cell=target, method=m, far=al.mean(), alarms_per_hour=al.mean() * 360,
                                episode_false_alarm_prob=np.mean(ep_alarm)))
        for band, idx in P.groupby(pd.cut(P.soh, [0, .7, .8, .9, 1.01]), observed=True).indices.items():
            strat_rows.append(dict(cell=target, method=m, soh_band=str(band), far=al[idx].mean(), n=len(idx)))
        for a, b in zip(st, en):
            n = b - a
            if n < 30:
                continue
            k0 = int(np.random.default_rng(zlib.crc32(f"{target}|c|{a}".encode())).integers(6, max(7, int(0.4 * n))))
            soh = P.soh.iat[a]
            for mg in MAGS:
                for s in (-1, 1):
                    att = np.zeros(n); att[k0:] = s * mg
                    ra = r[a:b] + att
                    nov = (((ra < lo[a:b]) | (ra > hi[a:b])) & ~al[a:b])
                    nov[:k0] = False
                    hit = np.flatnonzero(nov)
                    t_det = int(hit[0]) if len(hit) else n
                    zr_att = zrep[a:b] + att / 100.0
                    if s > 0:
                        harm = (zref[a:b] < FLOOR) & (zr_att >= FLOOR)
                    else:
                        harm = (zr_att < FLOOR) & (zref[a:b] >= FLOOR)
                    harm[:k0] = False
                    e_none = pw[a:b][harm].sum()
                    e_mon = pw[a:b][harm & (np.arange(n) < t_det)].sum()
                    cons_rows.append(dict(cell=target, method=m, episode=a, sign=s, mag=mg, soh=soh,
                                          detected=int(len(hit) > 0), delay_min=(t_det - k0) / 6 if len(hit) else np.nan,
                                          det60=int(len(hit) > 0 and t_det - k0 < 60),
                                          exposure_none_kwh_per_mwh=1000 * e_none / e_nom,
                                          exposure_mon_kwh_per_mwh=1000 * e_mon / e_nom))
        print(f"A {target}/{m} ({time.time()-t0:.0f}s)")
    cons = pd.DataFrame(cons_rows); burden = pd.DataFrame(burden_rows); strat = pd.DataFrame(strat_rows)
    cons.to_parquet(pdir / "block4_consequences.parquet", index=False)
    burden.to_csv(out / "tables" / "T4_1_false_alarm_burden.csv", index=False)
    ctab = (cons.groupby(["method", "sign", "mag", "cell"])[["exposure_none_kwh_per_mwh", "exposure_mon_kwh_per_mwh", "detected", "det60"]]
            .mean().groupby(["method", "sign", "mag"]).mean().reset_index())
    ctab["exposure_reduction_pct"] = 100 * (1 - ctab.exposure_mon_kwh_per_mwh / ctab.exposure_none_kwh_per_mwh)
    ctab.to_csv(out / "tables" / "T4_2_consequences.csv", index=False)
    soh_det = cons.assign(soh_band=pd.cut(cons.soh, [0, .7, .8, .9, 1.01]).astype(str)).groupby(
        ["method", "soh_band", "sign"]).det60.mean().unstack()
    soh_det.to_csv(out / "tables" / "T4_3_detection_by_soh.csv")
    strat.groupby(["method", "soh_band"]).apply(lambda d: np.average(d.far, weights=d.n), include_groups=False).unstack().to_csv(
        out / "tables" / "T4_4_far_by_soh.csv")

    # ---------------------------------------------------------------- B. estimator ablation
    smp, ocv, pul = [pd.read_parquet(pdir / f"{f}.parquet") for f in ("samples", "ocv", "pulses")]
    eligible = sorted(tw.cell.unique())
    ekf = EKFConfig(**cfg["twin"]["ekf"])
    bcfg = cfg["bms_surrogate"]
    nominal = Perturbation(bms_gain_sd=bcfg["gain_sd"],
                           bms_offset_sd=bcfg["offset_sd_a"], bms_quant=bcfg["quantisation"])
    def nested_source(target, pert, est):
        sources = [c for c in eligible if c != target]
        return run_loco(eps, smp, ocv, pul, sources, cfg["study"]["seed"], ekf, pert, est)
    abl_rows = []
    for est in ("ekf", "aekf", "ekf1rc", "coulomb"):
        twe = tw if est == "ekf" else add_features(run_loco(
            eps, smp, ocv, pul, eligible, cfg["study"]["seed"], ekf, nominal, est)
            .sort_values(["cell", "episode_id", "k"]).reset_index(drop=True))
        cm = twe.groupby("cell").r_pp.mean()
        q = quick_eval(twe, ("GQ", "BC"), seed,
                       baseline_source if est == "ekf" else lambda target: nested_source(target, nominal, est))
        for m, g in q.groupby("method"):
            abl_rows.append(dict(estimator=est, method=m,
                                 twin_rmse_pp=float(np.sqrt(np.mean(twe.e_twin_pp ** 2))),
                                 resid_mean_pp=twe.r_pp.mean(), resid_sd_pp=twe.r_pp.std(),
                                 between_cell_bias_sd=cm.std(), mean_far=g.far.mean(), worst_far=g.far.max(),
                                 oracle_far=g.oracle_far.mean(),
                                 oracle_power_2pp_plus=g.oracle_power_p2.mean(), oracle_power_2pp_minus=g.oracle_power_m2.mean()))
        print(f"B {est} ({time.time()-t0:.0f}s)")
    abl = pd.DataFrame(abl_rows); abl.to_csv(out / "tables" / "T4_5_estimator_ablation.csv", index=False)

    # ---------------------------------------------------------------- C. global sensitivity (LHS)
    names = ["r0", "rp", "tau", "ocv_mv", "cap", "bms_gain_sd", "bms_offset_sd"]
    lo_b = np.array([0.8, 0.7, 0.7, -15.0, 0.97, 0.0, 0.0]); hi_b = np.array([1.2, 1.3, 1.3, 15.0, 1.03, 0.01, 0.02])
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=seed).random(40), lo_b, hi_b)
    gsa_rows = []
    for i, x in enumerate(X):
        pert = Perturbation(bms_quant=bcfg["quantisation"], **dict(zip(names, x)))
        tws = add_features(run_loco(eps, smp, ocv, pul, eligible, cfg["study"]["seed"], ekf, pert, "ekf")
                           .sort_values(["cell", "episode_id", "k"]).reset_index(drop=True))
        q = quick_eval(tws, ("GQ",), seed,
                       lambda target: nested_source(target, pert, "ekf"), mags=(2.0,))
        cm = tws.groupby("cell").r_pp.mean()
        gsa_rows.append(dict(zip(names, x), abs_pooled_bias=abs(tws.r_pp.mean()), between_cell_bias_sd=cm.std(),
                             within_sd=tws.groupby("episode_id").r_pp.std().mean(),
                             twin_rmse_pp=float(np.sqrt(np.mean(tws.e_twin_pp ** 2))),
                             gq_mean_far=q.far.mean(), gq_worst_far=q.far.max()))
        if i % 10 == 9:
            print(f"C {i+1}/40 ({time.time()-t0:.0f}s)")
    gsa = pd.DataFrame(gsa_rows); gsa.to_csv(out / "tables" / "T4_6_lhs_samples.csv", index=False)
    Z = (gsa[names] - gsa[names].mean()) / gsa[names].std()
    src_rows = []
    for y in ("abs_pooled_bias", "between_cell_bias_sd", "twin_rmse_pp", "gq_mean_far", "gq_worst_far"):
        yy = (gsa[y] - gsa[y].mean()) / gsa[y].std()
        beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z.to_numpy()], yy.to_numpy(), rcond=None)
        r2 = 1 - np.sum((yy - np.c_[np.ones(len(Z)), Z.to_numpy()] @ beta) ** 2) / np.sum(yy ** 2)
        src_rows.append(dict(output=y, r2=r2, **dict(zip(names, beta[1:]))))
    src = pd.DataFrame(src_rows); src.to_csv(out / "tables" / "T4_7_standardised_regression_coefficients.csv", index=False)

    summary = dict(calibration_protocol="nested_loco", eligible_cells=eligible,
                   energy_accounting="preceding-bin discharge current times endpoint-average voltage; modeled exposure",
                   oracle_note="target-clean quantiles; diagnostic only; ties can change realised FAR",
                   one_rc_note="approximate one-RC ablation; slow-branch resistance suppressed",
                   consequences=ctab.to_dict("records"), burden=burden.groupby("method")[["far", "alarms_per_hour", "episode_false_alarm_prob"]].mean().to_dict(),
                   ablation=abl.to_dict("records"), sensitivity_src=src.to_dict("records"), runtime_s=round(time.time() - t0))
    write_json(summary, out / "summary.json")
    print(ctab.round(3).to_string()); print(burden.groupby("method").mean(numeric_only=True).round(4))
    print(abl.round(3).to_string()); print(src.round(3).to_string())
    figs(ctab, burden, cons, abl, gsa, src, soh_det, out, names)


def figs(ctab, burden, cons, abl, gsa, src, soh_det, out, names):
    F = out / "figures"
    # F4.1 exposure vs magnitude
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=False)
    for j, s in enumerate((1, -1)):
        q0 = ctab[(ctab.method == "GQ") & (ctab.sign == s)].sort_values("mag")
        ax[j].plot(q0.mag, q0.exposure_none_kwh_per_mwh, "k-o", ms=3, label="no monitor")
        for m in METHODS:
            q = ctab[(ctab.method == m) & (ctab.sign == s)].sort_values("mag")
            ax[j].plot(q.mag, q.exposure_mon_kwh_per_mwh, "-o", ms=3, color=M_COL[m], label=m)
        ax[j].set(xlabel="Persistent manipulation (pp)", title=["(a) + attack: reserve-floor violation",
                                                                 "(b) − attack: curtailed energy"][j])
    ax[0].set_ylabel("Energy at risk per event\n(kWh per MWh installed)"); ax[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); save(fig, F / "F4_1_consequence_exposure")

    # F4.2 risk-burden trade-off
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    risk = ctab.groupby("method").exposure_mon_kwh_per_mwh.mean()
    none = ctab.groupby("method").exposure_none_kwh_per_mwh.mean().mean()
    bur = burden.groupby("method").alarms_per_hour.mean()
    worst = burden.groupby("method").alarms_per_hour.max()
    for m in METHODS:
        ax.errorbar(bur[m], risk[m], xerr=[[0], [worst[m] - bur[m]]], fmt="o", color=M_COL[m], capsize=3, label=m)
    ax.axhline(none, color="k", ls="--", lw=.8, label="no monitor")
    ax.set(xlabel="Clean alarm samples per hour (mean; bar to worst cell)", ylabel="Mean energy at risk (kWh/MWh per event)",
           title="Security–nuisance trade-off")
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, F / "F4_2_risk_burden_tradeoff")

    # F4.3 estimator ablation
    fig, ax = plt.subplots(1, 3, figsize=(8.2, 2.7))
    est = ["ekf", "aekf", "ekf1rc", "coulomb"]; lab = ["2-RC EKF", "AEKF", "1-RC EKF", "Coulomb only"]
    for j, (col, t) in enumerate((("between_cell_bias_sd", "(a) Between-cell bias sd (pp)"),
                                  ("mean_far", "(b) Mean held-out FAR (%)"), ("oracle_power_2pp_plus", "(c) Matched-FAR power, ±2 pp"))):
        for k, m in enumerate(("GQ", "BC")):
            q = abl[abl.method == m].set_index("estimator").reindex(est)
            v = q[col] * (100 if col == "mean_far" else 1)
            if col == "oracle_power_2pp_plus":
                v = 0.5 * (q.oracle_power_2pp_plus + q.oracle_power_2pp_minus)
            ax[j].bar(np.arange(4) + (k - .5) * .38, v, .38, color=["#666666", "#d95f02"][k], label=m)
        ax[j].set_xticks(range(4)); ax[j].set_xticklabels(lab, rotation=25, fontsize=7); ax[j].set_title(t)
    ax[1].axhline(100 * ALPHA, color="r", ls="--", lw=.8); ax[0].legend(frameon=False)
    fig.tight_layout(); save(fig, F / "F4_3_estimator_ablation")

    # F4.4 global sensitivity: SRC heat map
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    M = src.set_index("output")[names]
    im = ax.imshow(M.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(["R0", "R1,R2", "τ", "OCV offset", "capacity", "BMS gain", "BMS offset"], rotation=30)
    ax.set_yticks(range(len(M))); ax.set_yticklabels([f"{o} (R²={r:.2f})" for o, r in zip(M.index, src.r2)], fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.iat[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=.8, label="Standardised regression coefficient")
    ax.set_title("Global sensitivity (Latin hypercube, N = 40)")
    save(fig, F / "F4_4_global_sensitivity")

    # F4.5 detection by SOH
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    bands = sorted(soh_det.index.get_level_values(1).unique())
    for m in ("GQ", "BC", "BC+ACQ"):
        q = soh_det.loc[m].reindex(bands)
        ax.plot(range(len(bands)), q[1], "-o", ms=3, color=M_COL[m], label=f"{m} +")
        ax.plot(range(len(bands)), q[-1], "--o", ms=3, color=M_COL[m], label=f"{m} −")
    ax.set_xticks(range(len(bands))); ax.set_xticklabels(bands, fontsize=7)
    ax.set(xlabel="SOH band", ylabel="Detection within 10 min", title="Ageing changes detectability (pooled 1–5 pp)")
    ax.legend(frameon=False, ncol=2, fontsize=6)
    save(fig, F / "F4_5_detection_by_soh")


def figs_only():
    style(); out = out_dir(4); T = out / "tables"
    ctab = pd.read_csv(T / "T4_2_consequences.csv"); burden = pd.read_csv(T / "T4_1_false_alarm_burden.csv")
    abl = pd.read_csv(T / "T4_5_estimator_ablation.csv"); gsa = pd.read_csv(T / "T4_6_lhs_samples.csv")
    src = pd.read_csv(T / "T4_7_standardised_regression_coefficients.csv")
    soh_det = pd.read_csv(T / "T4_3_detection_by_soh.csv").set_index(["method", "soh_band"])
    soh_det.columns = [int(c) for c in soh_det.columns]
    names = ["r0", "rp", "tau", "ocv_mv", "cap", "bms_gain_sd", "bms_offset_sd"]
    figs(ctab, burden, None, abl, gsa, src, soh_det, out, names)


if __name__ == "__main__":
    figs_only() if "--figs-only" in sys.argv else main()
