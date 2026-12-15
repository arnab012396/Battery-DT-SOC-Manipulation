"""BLOCK E (block5 in code) - External validation on a different chemistry, temperature range and lab.

Data   Panasonic 18650PF (NCA), UW-Madison (Kollmeyer), 5 fixed temperatures (25 to -20 degC) + 2 drifting-
       temperature series; drive cycles (US06, HWFET, UDDS, LA92, NN and four mixes), each after a 1C CC-CV
       full charge.  One cell, so the unit of replication is the *temperature regime* (7 regimes).
Twin   same 2-RC ECM + EKF as Block A, parameters log-linear in SOC and an Arrhenius temperature term,
       fitted leave-one-temperature-out (the target temperature's HPPC data are never used).
Tests  E1 benchmark and twin accuracy; E2 residual structure; E3 detectability theory (eq. 4) and
       bias-dependence; E4 calibration transfer (leave-one-regime-out, NASA -> Panasonic, Panasonic -> NASA);
       E5 matched-FAR information limit; E6 twin-design ablation (EKF vs coulomb twin).

    python scripts/run_block5_external.py            # ~6 min (needs Block A output for the cross-dataset tests)
    python scripts/run_block5_external.py --figs-only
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
import statsmodels.api as sm
import statsmodels.formula.api as smf

from socdt import diagnostics as dg
from socdt import panasonic as pz
from socdt.attacks import make_attack
from socdt.bms import BMSErrorModel, reported_soc
from socdt.calibration import FEATURES, Calibrator, add_features, as_method
from socdt.common import ROOT, cell_seed, load_config, out_dir, processed_dir, save, style, write_json
from socdt.detectability import p_detect
from socdt.detectors import cusum_stat
from socdt.ecm import OCVModel, ParamModel
from socdt.stats import cell_bootstrap_ci, holm, signflip_test
from socdt.twin import EKFConfig, coulomb_twin, run_twin_tv

ALPHA = 0.01
DUR = 60                      # 10 min attack window (same as Block C)
N_ONSETS = 8                  # onsets per episode (episodes are long: 1-6 h)
K_CUSUM = 0.5
ATTACKS = [(k, m, s) for k in ("step", "ramp", "slow_drift") for m in (1.0, 2.0, 3.0, 5.0) for s in (-1, 1)]
THEORY_MAGS = (1.0, 2.0, 3.0, 5.0)
METHODS = ("GQ", "CW", "MCP", "SHRINK", "BC", "BC+OBT", "BC+ACQ")
REG_COL = {"T+25": "#b2182b", "T+10": "#ef8a62", "T+0": "#999999", "T-10": "#67a9cf", "T-20": "#2166ac",
           "Trise-20": "#5aae61", "Trise+10": "#9970ab"}
M_COL = {"GQ": "#666666", "CW": "#a6761d", "MCP": "#7570b3", "SHRINK": "#e7298a", "BC": "#d95f02",
         "BC+OBT": "#1b9e77", "BC+ACQ": "#0072b2"}


# ====================================================================== E1: data and twin
def build(cfg, pdir, out):
    ecfg = cfg["external"]; seed = cfg["study"]["seed"]; b = cfg["bms_surrogate"]
    raw = ROOT / ecfg["raw_dir"]
    if not raw.exists():
        raise SystemExit(f"{raw} not found: run  python scripts/get_data.py --panasonic")
    cat = pz.catalog(raw)
    ref = pz.reference_capacities(cat)
    anc = pz.anchor_check(cat)
    eps, smp = pz.build_episodes(raw, cat, anc, ref, min_duration_s=cfg["exclusion_rules"]["min_episode_duration_s"])

    # OCV (25 degC C/20 discharge) and HPPC pulse fits at every fixed temperature
    pulses = []
    for r in cat[cat.kind == "hppc"].itertuples():
        reg = pz.HPPC_FOLDER_REGIME[r.folder]
        pulses.append(pz.fit_hppc(pz.load_meas(raw / r.rel), reg, pz.interp_capacity(ref, r.start)))
    pulses = pd.concat(pulses, ignore_index=True)
    # Common offline C/20 characterization; fixed IR correction (same 0.08-ohm
    # assumption as NASA), not estimated from any held-out HPPC regime.
    c20 = cat[cat.kind == "c20"].iloc[0]
    ocv_df = pz.ocv_from_c20(pz.load_meas(raw / c20.rel), pz.interp_capacity(ref, c20.start), 0.08)
    ocv = OCVModel.from_curves([ocv_df])
    ekf = EKFConfig(**cfg["twin"]["ekf"])
    E = eps.set_index("episode_id")
    regs = [r for r in pz.REGIME_ORDER if r in set(smp.cell)]
    keys = ["cell", "episode_id", "k"]
    # One physical cell: use one fixed simulated sensor error throughout.
    d0 = BMSErrorModel.draw(cell_seed("PAN_18650PF", seed), b["gain_sd"], b["offset_sd_a"])
    err = BMSErrorModel(d0.gain, d0.offset_a, b["quantisation"])
    coefs = []

    def replay(targets, excluded, record=False):
        frames = []
        for reg in targets:
            source = pulses[~pulses.cell.isin(set(excluded) | {reg})]
            pm = ParamModel.fit(source, max_rmse_v=0.01, cov="xT")
            if record:
                coefs.extend(dict(target=reg, param=k, a=v[0], b_xT=v[1], c_z=v[2], d_z2=v[3])
                             for k, v in pm.coef.items())
            for eid, ep in smp[smp.cell == reg].groupby("episode_id", sort=False):
                ep = ep.sort_values("k")
                meta = E.loc[eid]
                zt, vp, inn, S, _ = run_twin_tv(ep, ocv, pm, meta.c_last_ref_ah, pz.arrhenius_x(ep.temp_c.to_numpy()), ekf)
                zc = coulomb_twin(ep, meta.c_last_ref_ah)
                zr = reported_soc(ep.t_s.to_numpy(), ep.current_a.to_numpy(), meta.c_last_ref_ah, 1.0, err,
                                  interval_current_a=ep.current_interval_a.to_numpy())
                frames.append(pd.DataFrame(dict(cell=reg, episode_id=eid, k=ep.k.to_numpy(), z_rep=zr, z_twin=zt,
                                                z_coul=zc, v_pred=vp, innov_v=inn, innov_var=S)))
        target_samples = smp[smp.cell.isin(targets)]
        t = target_samples.merge(pd.concat(frames, ignore_index=True), on=keys, validate="one_to_one")
        if len(t) != len(target_samples):
            raise ValueError("Panasonic replay sample mismatch")
        t["r_pp"] = 100 * (t.z_rep - t.z_twin)
        t["r_coul_pp"] = 100 * (t.z_rep - t.z_coul)
        t["e_twin_pp"] = 100 * (t.z_twin - t.z_ref)
        t["e_rep_pp"] = 100 * (t.z_rep - t.z_ref)
        t = t.merge(eps[["episode_id", "soh", "soh_causal", "age_days", "archive", "c_last_ref_ah", "profile",
                         "setpoint_c", "t_start"]], on="episode_id", validate="many_to_one")
        t["regime"] = t.cell
        if not np.isfinite(t.r_pp).all():
            raise ValueError("Non-finite Panasonic residual")
        return t.sort_values(["cell", "t_start", "episode_id", "k"]).reset_index(drop=True)

    tw = replay(regs, [], record=True)
    nested_dir = pdir / "ext_nested_loro"
    nested_dir.mkdir(exist_ok=True)
    folds = []
    for outer in regs:
        sources = [r for r in regs if r != outer]
        nested = replay(sources, [outer])
        expected = tw[tw.cell != outer][keys]
        if len(nested) != len(expected) or len(expected.merge(nested[keys], on=keys, validate="one_to_one")) != len(expected):
            raise ValueError(f"Invalid external nested source rows: {outer}")
        nested.to_parquet(nested_dir / f"source_excluding_{outer}.parquet", index=False)
        folds.append(dict(outer_target=outer, inner_targets=sources,
                          inner_hppc_regimes={r: sorted(set(pulses.cell) - {outer, r}) for r in sources},
                          n_samples=len(nested)))
        print(f"Nested Panasonic calibration {outer}: {len(nested)} source samples", flush=True)
    write_json(folds, nested_dir / "folds.json")

    cat.to_csv(out / "tables" / "T5_0_file_catalog.csv", index=False)
    ref.to_csv(out / "tables" / "T5_2_reference_capacities.csv", index=False)
    pulses.to_parquet(pdir / "ext_pulses.parquet", index=False)
    ocv_df.to_parquet(pdir / "ext_ocv.parquet", index=False)
    eps.to_parquet(pdir / "ext_episodes.parquet", index=False)
    tw.to_parquet(pdir / "ext_twin.parquet", index=False)
    pd.DataFrame(coefs).to_csv(out / "tables" / "T5_3b_param_model_coefficients.csv", index=False)
    hp = pulses.groupby("cell")[["temp_c", "r0", "r1", "tau1", "r2", "tau2", "rmse_v"]].median()
    hp["n_pulses"] = pulses.groupby("cell").size()
    hp.reindex([r for r in pz.REGIME_ORDER if r in hp.index]).to_csv(out / "tables" / "T5_3_hppc_parameters.csv")
    return cat, ref, anc, eps, tw, pulses, ocv_df


def benchmark_tables(anc, eps, tw, out):
    a = anc.groupby(["regime", "anchor_rule"]).size().unstack(fill_value=0)
    e = eps.groupby("cell").agg(episodes=("episode_id", "size"), hours=("duration_h", "sum"),
                                temp_min=("temp_min_c", "min"), temp_max=("temp_max_c", "max"),
                                soh=("soh", "mean"), soh_causal=("soh_causal", "mean"), z_end=("z_ref_end", "mean"))
    t1 = e.join(a, how="left").reindex(pz.REGIME_ORDER)
    t1.to_csv(out / "tables" / "T5_1_benchmark_by_regime.csv")
    acc = tw.groupby("regime").apply(lambda g: pd.Series(dict(
        rmse_twin_pp=np.sqrt(np.mean(g.e_twin_pp ** 2)), rmse_rep_pp=np.sqrt(np.mean(g.e_rep_pp ** 2)),
        rmse_v_mv=1000 * np.sqrt(np.mean(g.innov_v ** 2)), mean_r_pp=g.r_pp.mean(), sd_r_pp=g.r_pp.std(),
        n=len(g))), include_groups=False).reindex(pz.REGIME_ORDER)
    acc.to_csv(out / "tables" / "T5_4_twin_accuracy_by_regime.csv")
    return t1, acc


# ====================================================================== E2: residual structure
def residual_structure(tw, out):
    vc = dg.variance_components(tw)
    tot = vc["between_cell"] + vc["between_episode_within_cell"] + vc["within_episode"]
    vc.update(share_between_unit=vc["between_cell"] / tot, share_between_episode=vc["between_episode_within_cell"] / tot,
              share_within_episode=vc["within_episode"] / tot)
    acf = dg.acf_by_episode(tw, max_lag=30)
    lb = dg.ljung_box_episode(tw)
    cm = tw.groupby(["regime", "zb"]).r_pp.agg(mu="mean", sigma="std", n="size").reset_index()
    cm.to_csv(out / "tables" / "T5_5b_conditional_moments_regime_soc.csv", index=False)
    cm_ep = tw.groupby(["episode_id", "zb"]).r_pp.agg(mu="mean", sigma="std", n="size").reset_index()
    cmv = cm[cm.n >= 30]
    diag = dict(**vc, acf_lag1=float(acf[1]), acf_lag6=float(acf[6]), **lb,
                n_effective_ar1=dg.effective_n(acf[1], len(tw)), n_samples=len(tw),
                bias_range_regime_soc=[float(cmv.mu.min()), float(cmv.mu.max())],
                bias_by_regime={r: float(g.r_pp.mean()) for r, g in tw.groupby("regime")})
    pd.DataFrame([{k: v for k, v in diag.items() if not isinstance(v, (list, dict))}]).to_csv(
        out / "tables" / "T5_5_residual_diagnostics.csv", index=False)
    return diag, cm, cm_ep


# ====================================================================== E3 + E4 + E5: calibration and detection
def fit_methods(src, seed):
    cals = {m: Calibrator(m, ALPHA, seed=seed).fit(src) for m in ("GQ", "CW", "MCP", "SHRINK", "BC")}
    cals["BC+OBT"] = as_method(cals["BC"], "BC+OBT")
    cals["BC+ACQ"] = as_method(cals["BC"], "BC+ACQ")
    return cals


def cusum_threshold(cal, src):
    u = cal.source_u(src)
    ep = src.episode_id.to_numpy()
    st = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]); en = np.r_[st[1:], len(ep)]
    g = np.concatenate([cusum_stat(u[a:b], K_CUSUM, 1e9) for a, b in zip(st, en)])
    return float(np.quantile(g, 1 - ALPHA))


def evaluate(pname, fold, src, tgt, seed, trials=True, theory=False):
    """Clean FAR for every method on the target; optionally attack trials (paired across methods) with the
    matched-FAR oracle, and per-sample outcomes for the theory check (GQ signed bounds)."""
    cals = fit_methods(src, seed)
    clean, trial, ps = [], [], []
    for m, cal in cals.items():
        P = cal.prepare_target(tgt)
        lo, hi = P.lo.to_numpy(), P.hi.to_numpy()
        r_all = P.r_pp.to_numpy(); c_all = P.c.to_numpy(); sc = P.sc.to_numpy()
        al_s = (r_all < lo) | (r_all > hi)
        u_all = (r_all - c_all) / sc
        h_c = cusum_threshold(cal, src)
        ep = P.episode_id.to_numpy()
        st = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]); en = np.r_[st[1:], len(ep)]
        al_c = np.concatenate([cusum_stat(u_all[a:b], K_CUSUM, 1e9) for a, b in zip(st, en)]) > h_c
        for c, idx in P.groupby("cell").indices.items():
            clean.append(dict(protocol=pname, fold=fold, method=m, target=c, far_signed=al_s[idx].mean(),
                              far_cusum=al_c[idx].mean(), n=len(idx)))
        if not trials:
            continue
        o_lo = np.empty(len(P)); o_hi = np.empty(len(P))
        for c, idx in P.groupby("cell").indices.items():
            o_lo[idx] = np.quantile(u_all[idx], ALPHA / 2); o_hi[idx] = np.quantile(u_all[idx], 1 - ALPHA / 2)
        al_o = (u_all < o_lo) | (u_all > o_hi)
        zr_all = P.z_rep.to_numpy(); zb_all = P.zb.to_numpy()
        for a, b in zip(st, en):
            n = b - a
            if n < DUR + 12:
                continue
            er = np.random.default_rng(zlib.crc32(f"{pname}|{fold}|{P.episode_id.iat[a]}".encode()))
            for o in range(N_ONSETS):
                k0 = int(er.integers(6, n - DUR)); win = slice(k0, k0 + DUR)
                r = r_all[a:b]
                mu_win = float(r[win].mean())
                for kind, mag, sign in ATTACKS:
                    att = make_attack(kind, n, k0, DUR, mag, sign, z_rep=zr_all[a:b])
                    ra = r + att
                    s_al = (ra < lo[a:b]) | (ra > hi[a:b])
                    ua = (ra - c_all[a:b]) / sc[a:b]
                    c_al = cusum_stat(ua, K_CUSUM, 1e9) > h_c
                    o_al = (ua < o_lo[a:b]) | (ua > o_hi[a:b])
                    nov_s = s_al[win] & ~al_s[a:b][win]; nov_c = c_al[win] & ~al_c[a:b][win]
                    nov_o = o_al[win] & ~al_o[a:b][win]
                    trial.append((pname, fold, m, P.cell.iat[a], P.episode_id.iat[a], o, kind, mag, sign,
                                  int(nov_s.any()), int(nov_c.any()), int(nov_o.any()), mu_win))
                if theory and m == "GQ" and o < 2:
                    for mag in THEORY_MAGS:
                        for sign in (-1, 1):
                            ra = r[win] + sign * mag
                            alw = (ra < lo[a:b][win]) | (ra > hi[a:b][win])
                            zbw = zb_all[a:b][win]
                            for bb in np.unique(zbw):
                                sel = zbw == bb
                                ps.append((P.cell.iat[a], P.episode_id.iat[a], int(bb), mag, sign, int(alw[sel].sum()), int(sel.sum())))
    return clean, trial, ps, cals["GQ"]


def run_calibration(tw_e, tw_n, seed, out, pdir):
    clean, trial, ps, gq_bounds = [], [], [], {}
    regs = [r for r in pz.REGIME_ORDER if r in set(tw_e.cell)]
    t0 = time.time()
    for reg in regs:                                                     # leave-one-regime-out
        src = read_nested(tw_e, reg, pdir / "ext_nested_loro")
        tgt = tw_e[tw_e.cell == reg].reset_index(drop=True)
        c, t, p, gq = evaluate("LORO-T", reg, src, tgt, seed, trials=True, theory=True)
        clean += c; trial += t; ps += p; gq_bounds[reg] = (gq.glo, gq.ghi)
        print(f"  LORO-T {reg}: {time.time()-t0:.0f}s", flush=True)
    if tw_n is not None:                                                 # cross-dataset, both directions
        c, t, _, _ = evaluate("NASA->PAN", "all", tw_n, tw_e, seed, trials=True)
        clean += c; trial += t
        print(f"  NASA->PAN: {time.time()-t0:.0f}s", flush=True)
        c, _, _, _ = evaluate("PAN->NASA", "all", tw_e, tw_n, seed, trials=False)
        clean += c
        print(f"  PAN->NASA: {time.time()-t0:.0f}s", flush=True)
    clean = pd.DataFrame(clean)
    trial = pd.DataFrame(trial, columns=["protocol", "fold", "method", "target", "episode_id", "onset", "kind",
                                         "mag", "sign", "det_signed", "det_cusum", "det_oracle", "mu_win"])
    ps = pd.DataFrame(ps, columns=["target", "episode_id", "zb", "mag", "sign", "alarms", "n"])
    clean.to_csv(out / "tables" / "T5_8_clean_far_by_target.csv", index=False)
    return clean, trial, ps, gq_bounds


def summarise(clean, trial, ps, cm, cm_ep, gq_bounds, out):
    summ = []
    for (p, m), g in clean.groupby(["protocol", "method"]):
        v = g.far_signed.to_numpy()
        lo_ci, hi_ci = cell_bootstrap_ci(v) if len(v) > 2 else (np.nan, np.nan)
        summ.append(dict(protocol=p, method=m, n_targets=len(v), mean_far=v.mean(), worst_far=v.max(),
                         ci_low=lo_ci, ci_high=hi_ci, mean_far_cusum=g.far_cusum.mean(),
                         worst_far_cusum=g.far_cusum.max()))
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "tables" / "T5_9_far_summary.csv", index=False)

    # E3: theory vs empirical (GQ signed bounds, leave-one-regime-out), weighted R^2 as in Block B.
    # primary: moments per (regime, SOC decile), as Block B used (cell, SOC decile);
    # secondary: moments per (episode, SOC decile), because here each regime has only 4-10 episodes
    # whose biases differ, so the (regime, SOC) distribution is a mixture rather than one normal.
    def theory(keys, mom_tab, mkey):
        rows = []
        agg = ps.groupby(keys + ["zb", "mag", "sign"]).sum(numeric_only=True).reset_index()
        M = mom_tab.set_index([mkey, "zb"])
        for row in agg.itertuples():
            k = (getattr(row, keys[-1]), row.zb)
            if k not in M.index or row.n < 20:
                continue
            mu, sg = M.loc[k, "mu"], M.loc[k, "sigma"]
            lo, hi = gq_bounds[row.target]
            pred = float(p_detect(row.sign * row.mag, mu, sg, lo, hi))
            rows.append(dict(target=row.target, unit=k[0], zb=row.zb, mag=row.mag, sign=row.sign, n=row.n,
                             observed=row.alarms / row.n, predicted=pred, mu=mu, sigma=sg))
        t = pd.DataFrame(rows); w = t.n
        r2 = 1 - np.sum(w * (t.observed - t.predicted) ** 2) / np.sum(w * (t.observed - np.average(t.observed, weights=w)) ** 2)
        return t, float(r2), float(np.average(np.abs(t.observed - t.predicted), weights=w))

    th, r2, mae = theory(["target"], cm.rename(columns={"regime": "target"}), "target")
    th.to_csv(out / "tables" / "T5_6_theory_vs_empirical.csv", index=False)
    th_e, r2_e, mae_e = theory(["target", "episode_id"], cm_ep, "episode_id")
    th_e.to_csv(out / "tables" / "T5_6b_theory_vs_empirical_episode.csv", index=False)

    # E3: bias dependence (GQ, leave-one-regime-out), clustered by regime
    lr = trial[(trial.protocol == "LORO-T") & (trial.method == "GQ") & (trial.kind == "step")].copy()
    lr["aligned_bias"] = lr.sign * lr.mu_win
    bias_rows = []
    for det in ("det_signed", "det_cusum"):
        for mag in (1.0, 2.0, 3.0):
            sub = lr[lr.mag == mag]
            try:
                fit = smf.glm(f"{det} ~ aligned_bias", sub, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.target)[0]})
                ci = np.exp(fit.conf_int().loc["aligned_bias"])
                per = []
                for c, g in sub.groupby("target"):
                    if g[det].nunique() > 1:
                        try:
                            per.append(float(np.exp(smf.glm(f"{det} ~ aligned_bias", g,
                                                             family=sm.families.Binomial()).fit().params["aligned_bias"])))
                        except Exception:  # pragma: no cover
                            pass
                bias_rows.append(dict(detector=det.replace("det_", ""), mag=mag,
                                      odds_ratio_per_pp=float(np.exp(fit.params["aligned_bias"])),
                                      ci_low=float(ci[0]), ci_high=float(ci[1]),
                                      p_value_cluster=float(fit.pvalues["aligned_bias"]),
                                      regimes_or_gt1=int(np.sum(np.array(per) > 1)), regimes_fitted=len(per), n=len(sub)))
            except Exception as ex:  # pragma: no cover
                print("glm failed", det, mag, ex)
    bias = pd.DataFrame(bias_rows); bias.to_csv(out / "tables" / "T5_7_bias_dependence_logit.csv", index=False)

    # E4/E5: detection, matched-FAR oracle, sign asymmetry (regime = unit)
    det = (trial.groupby(["protocol", "method", "kind", "mag", "sign", "target"])[["det_signed", "det_cusum", "det_oracle"]]
           .mean().groupby(["protocol", "method", "kind", "mag", "sign"]).mean().reset_index())
    det.to_csv(out / "tables" / "T5_10_detection.csv", index=False)
    asym = det[(det.kind == "step")].pivot_table(index=["protocol", "method", "mag"], columns="sign", values="det_signed")
    asym["abs_asymmetry"] = (asym[1] - asym[-1]).abs()
    asym.to_csv(out / "tables" / "T5_11_sign_asymmetry.csv")

    lo_ = clean[clean.protocol == "LORO-T"].pivot(index="target", columns="method", values="far_signed")
    calerr = np.abs(np.log(np.maximum(lo_, 1e-4) / ALPHA))
    t2 = trial[(trial.protocol == "LORO-T") & (trial.mag == 2.0)]
    d2 = t2.groupby(["method", "target"]).det_signed.mean().unstack(0)
    do2 = t2.groupby(["method", "target"]).det_oracle.mean().unstack(0)
    tests = []
    for m in METHODS:
        if m == "GQ":
            continue
        for name, tab, better in (("calibration_error_|log(FAR/alpha)|", calerr, "lower"),
                                  ("detection_2pp_signed", d2, "higher"), ("matched_far_power_2pp", do2, "higher")):
            diff = (tab[m] - tab["GQ"]).to_numpy()
            tests.append(dict(method=m, endpoint=name, mean_diff=diff.mean(),
                              units_improved=int(np.sum(diff < 0) if better == "lower" else np.sum(diff > 0)),
                              n_units=len(diff), p_signflip=signflip_test(diff)))
    tests = pd.DataFrame(tests); tests["p_holm"] = holm(tests.p_signflip.tolist())
    tests.to_csv(out / "tables" / "T5_12_paired_tests_vs_GQ.csv", index=False)
    return summ, th, r2, mae, (r2_e, mae_e, len(th_e)), bias, det, asym, tests


# ====================================================================== E5b: how much of the clean bias is predictable?
def read_nested(tw, target, folder):
    keys = ["cell", "episode_id", "k"]
    d = pd.read_parquet(folder / f"source_excluding_{target}.parquet")
    expected = tw.loc[tw.cell != target, keys]
    if (len(d) != len(expected) or d.duplicated(keys).any() or not np.isfinite(d.r_pp).all()
            or len(expected.merge(d[keys], on=keys, validate="one_to_one")) != len(expected)):
        raise ValueError(f"Invalid nested source residuals for {target}")
    order = ["cell", "t_start", "episode_id", "k"] if "t_start" in d else keys
    return add_features(d.sort_values(order).reset_index(drop=True))


def predictable_bias(tw, seed, label, nested_dir):
    """Out-of-unit R^2 of the BC centre model mu_hat(x): fitted on all other units, evaluated on the held-out
    unit.  If mu_hat explains part of the target's residual, BC can add discriminability at matched FAR;
    if the bias is unit-specific (not a function of x), it cannot (Block C information limit)."""
    rows = []
    for u in sorted(tw.cell.unique()):
        src = read_nested(tw, u, nested_dir); tgt = tw[tw.cell == u]
        cal = Calibrator("BC", ALPHA, seed=seed).fit(src)
        mu = cal.mu_model.predict(tgt[FEATURES])
        r = tgt.r_pp.to_numpy()
        ep_mean = tgt.groupby("episode_id").r_pp.transform("mean").to_numpy()
        rows.append(dict(dataset=label, unit=u, r2_mu_oos=1 - np.mean((r - mu)**2) / max(np.var(r), 1e-12),
                         r2_between_episode=1 - np.mean((ep_mean - pd.Series(mu).groupby(tgt.episode_id.to_numpy()).transform("mean").to_numpy())**2)
                         / max(np.var(ep_mean), 1e-12),
                         n=len(r)))
    return pd.DataFrame(rows)


# ====================================================================== E6: twin design (EKF vs coulomb)
def twin_design(tw, out):
    rows = []
    for name, col in (("2-RC EKF", "r_pp"), ("coulomb twin", "r_coul_pp")):
        reg_mu = tw.groupby("regime")[col].mean()
        ep_mu = tw.groupby("episode_id")[col].mean()
        within = tw[col] - tw.groupby("episode_id")[col].transform("mean")
        rows.append(dict(estimator=name, between_regime_sd=float(reg_mu.std()), between_episode_sd=float(ep_mu.std()),
                         within_episode_sd=float(within.std()), total_sd=float(tw[col].std()),
                         mean=float(tw[col].mean())))
    t = pd.DataFrame(rows); t.to_csv(out / "tables" / "T5_13_twin_design.csv", index=False)
    return t


# ====================================================================== figures
def figs(out, pdir):
    style()
    tw = pd.read_parquet(pdir / "ext_twin.parquet"); eps = pd.read_parquet(pdir / "ext_episodes.parquet")
    ref = pd.read_csv(out / "tables" / "T5_2_reference_capacities.csv", parse_dates=["time"])
    pul = pd.read_parquet(pdir / "ext_pulses.parquet")
    acc = pd.read_csv(out / "tables" / "T5_4_twin_accuracy_by_regime.csv", index_col=0)
    cm = pd.read_csv(out / "tables" / "T5_5b_conditional_moments_regime_soc.csv")
    th = pd.read_csv(out / "tables" / "T5_6_theory_vs_empirical.csv")
    summ = pd.read_csv(out / "tables" / "T5_9_far_summary.csv")
    clean = pd.read_csv(out / "tables" / "T5_8_clean_far_by_target.csv")
    det = pd.read_csv(out / "tables" / "T5_10_detection.csv")
    design = pd.read_csv(out / "tables" / "T5_13_twin_design.csv")
    regs = [r for r in pz.REGIME_ORDER if r in set(tw.regime)]

    # F5_1 benchmark: capacity timeline, temperature ranges, HPPC resistance vs temperature
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(ref.time, ref.cap_ah, "ko-", ms=5, label="reference capacity (1C CC-CV, 25 °C)")
    for r in regs:
        e = eps[eps.cell == r]
        ax[0].scatter(e.t_start, e.c_true_ah, s=14, color=REG_COL[r], label=r, zorder=3)
    ax[0].set_ylabel("capacity (Ah)"); ax[0].set_title("(a) Campaign timeline and fade"); ax[0].legend(fontsize=6.5, ncol=2)
    ax[0].tick_params(axis="x", rotation=30)
    for j, r in enumerate(regs):
        e = eps[eps.cell == r]
        ax[1].plot([j, j], [e.temp_min_c.min(), e.temp_max_c.max()], color=REG_COL[r], lw=6, alpha=.5)
        ax[1].plot(np.full(len(e), j), e.temp_mean_c, "o", color=REG_COL[r], ms=4)
    ax[1].set_xticks(range(len(regs))); ax[1].set_xticklabels(regs, rotation=30, fontsize=8)
    ax[1].set_ylabel("battery temperature (°C)"); ax[1].set_title("(b) Temperature per regime (bar: range)")
    g = pul[pul.rmse_v < 0.01]
    for r, gg in g.groupby("cell"):
        ax[2].scatter(gg.z, 1000 * (gg.r0 + gg.r1), s=9, color=REG_COL[r], label=r)
    ax[2].set_xlabel("SOC"); ax[2].set_ylabel("R0 + R1 (mΩ)"); ax[2].set_title("(c) HPPC resistance vs SOC and T")
    ax[2].legend(fontsize=7)
    save(fig, out / "figures" / "F5_1_external_benchmark")

    # F5_2 example episodes
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 5.8), sharex="col", gridspec_kw=dict(wspace=0.42))
    for j, r in enumerate(("T+25", "T-20")):
        e = tw[tw.regime == r]
        eid = e.groupby("episode_id").size().idxmax() if r == "T-20" else e[e.profile.str.contains("Cycle_1")].episode_id.iat[0]
        g = e[e.episode_id == eid]; th_ = g.t_s / 3600
        ax[0, j].plot(th_, g.voltage_v, color="k", lw=.7, label="measured V (10-s mean)")
        ax[0, j].plot(th_, g.v_pred, color="#d95f02", lw=.7, alpha=.8, label="twin prediction")
        ax2 = ax[0, j].twinx(); ax2.plot(th_, g.current_a, color="#999999", lw=.4, alpha=.6); ax2.set_ylabel("current (A)")
        ax[0, j].set_ylabel("voltage (V)"); ax[0, j].set_title(f"{r}: {g.profile.iat[0]}"); ax[0, j].legend(fontsize=7, loc="lower left")
        ax[1, j].plot(th_, 100 * g.z_ref, "k", label="reference")
        ax[1, j].plot(th_, 100 * g.z_rep, color="#1b9e77", label="reported (BMS)")
        ax[1, j].plot(th_, 100 * g.z_twin, color="#d95f02", label="twin (LOTO)")
        ax[1, j].set_xlabel("time (h)"); ax[1, j].set_ylabel("SOC (%)"); ax[1, j].legend(fontsize=7)
    save(fig, out / "figures" / "F5_2_example_episodes")

    # F5_3 residual structure: accuracy by regime, bias heatmap regime x SOC, variance comparison
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=[1, 1.3, 1], wspace=0.45))
    x = np.arange(len(regs))
    ax[0].bar(x - .2, acc.loc[regs, "rmse_twin_pp"], .4, color="#d95f02", label="twin")
    ax[0].bar(x + .2, acc.loc[regs, "rmse_rep_pp"], .4, color="#1b9e77", label="reported")
    ax[0].set_xticks(x); ax[0].set_xticklabels(regs, rotation=30, fontsize=8); ax[0].set_ylabel("SOC RMSE (pp)")
    ax[0].set_title("(a) Accuracy by regime"); ax[0].legend(fontsize=7)
    H = cm[cm.n >= 30].pivot(index="regime", columns="zb", values="mu").reindex(regs)
    vmax = np.nanmax(np.abs(H.values))
    im = ax[1].imshow(H.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax[1].set_yticks(range(len(regs))); ax[1].set_yticklabels(regs, fontsize=8)
    ax[1].set_xticks(range(H.shape[1])); ax[1].set_xticklabels([f"{int(c)/10:.1f}" for c in H.columns], fontsize=7)
    ax[1].set_xlabel("twin SOC decile"); ax[1].set_title("(b) Clean residual bias μ (pp)")
    plt.colorbar(im, ax=ax[1], fraction=.04)
    nasa = out_dir(2) / "tables" / "T2_2_residual_diagnostics.csv"
    diag_e = pd.read_csv(out / "tables" / "T5_5_residual_diagnostics.csv").iloc[0]
    labels = ["between\nunit", "between\nepisode", "within\nepisode"]
    ve = [diag_e.share_between_unit, diag_e.share_between_episode, diag_e.share_within_episode]
    ax[2].bar(np.arange(3) + .2, ve, .4, color="#5aae61", label="Panasonic (unit = regime)")
    if nasa.exists():
        dn = pd.read_csv(nasa).iloc[0]
        vn = np.array([dn.between_cell, dn.between_episode_within_cell, dn.within_episode])
        ax[2].bar(np.arange(3) - .2, vn / vn.sum(), .4,
                  color="#3a6ea5", label="NASA (unit = cell)")
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(labels, fontsize=8); ax[2].set_ylabel("share of residual variance")
    ax[2].set_title("(c) Variance components"); ax[2].legend(fontsize=7)
    save(fig, out / "figures" / "F5_3_residual_structure")

    # F5_4 theory vs empirical: (regime, SOC) moments as in Block B, and (episode, SOC) moments
    th_e = pd.read_csv(out / "tables" / "T5_6b_theory_vs_empirical_episode.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for k, (t, ttl) in enumerate(((th, "moments per (regime, SOC decile)"), (th_e, "moments per (episode, SOC decile)"))):
        for r, g in t.groupby("target"):
            ax[k].scatter(g.predicted, g.observed, s=6 + g.n / t.n.max() * 40, color=REG_COL[r], alpha=.6, label=r)
        ax[k].plot([0, 1], [0, 1], "k--", lw=.8)
        w = t.n
        r2 = 1 - np.sum(w * (t.observed - t.predicted) ** 2) / np.sum(w * (t.observed - np.average(t.observed, weights=w)) ** 2)
        ax[k].set_xlabel("predicted P_D (eq. 4)"); ax[k].set_title(f"({'ab'[k]}) {ttl}\nweighted R² = {r2:.3f}", fontsize=9)
    ax[0].set_ylabel("observed per-sample detection"); ax[0].legend(fontsize=6.5)
    save(fig, out / "figures" / "F5_4_theory_vs_empirical_external")

    # F5_5 calibration transfer
    prots = [p for p in ("LORO-T", "NASA->PAN", "PAN->NASA") if p in set(clean.protocol)]
    fig, ax = plt.subplots(1, len(prots), figsize=(4.4 * len(prots), 3.8), sharey=True)
    ax = np.atleast_1d(ax)
    for k, p in enumerate(prots):
        c = clean[clean.protocol == p]
        for j, m in enumerate(METHODS):
            v = c[c.method == m].far_signed.to_numpy() * 100
            xj = np.full(len(v), j) + np.random.default_rng(j).uniform(-.15, .15, len(v))
            pos = v > 0
            ax[k].scatter(xj[pos], v[pos], s=12, color=M_COL[m], alpha=.7)
            ax[k].scatter(xj[~pos], np.full((~pos).sum(), 0.01), s=16, marker="v", facecolor="none",
                          edgecolor=M_COL[m])
            ax[k].plot([j - .3, j + .3], [max(v.mean(), .01)] * 2, color="k", lw=2)
        ax[k].axhline(100 * ALPHA, color="r", ls="--", lw=1)
        ax[k].set_yscale("log"); ax[k].set_ylim(0.006, 200); ax[k].set_xticks(range(len(METHODS))); ax[k].set_xticklabels(METHODS, rotation=40, fontsize=8)
        ax[k].set_title(p)
        ax[k].text(len(METHODS) - .6, 150, "▽ = no false alarm (plotted at 0.01 %)", ha="right", va="top", fontsize=7)
    ax[0].set_ylabel("achieved clean FAR (%), nominal 1 %")
    save(fig, out / "figures" / "F5_5_calibration_transfer_external")

    # F5_6 detection, information limit, predictable bias, twin design
    pb = pd.read_csv(out / "tables" / "T5_14_predictable_bias.csv")
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.0), gridspec_kw=dict(wspace=0.32))
    d = det[(det.protocol == "LORO-T") & (det.mag == 2.0)].groupby("method")[["det_signed", "det_oracle"]].mean().reindex(METHODS)
    f = summ[summ.protocol == "LORO-T"].set_index("method").reindex(METHODS)
    for m in METHODS:
        ax[0].scatter(100 * max(f.loc[m, "mean_far"], 1e-3), d.loc[m, "det_signed"], color=M_COL[m], s=40, label=m)
        ax[0].scatter(100 * ALPHA, d.loc[m, "det_oracle"], color=M_COL[m], s=60, marker="*")
    ax[0].set_xscale("log"); ax[0].set_xlabel("achieved FAR (%)"); ax[0].set_ylabel("detection, 2 pp attacks")
    ax[0].set_xticks([0.3, 0.5, 1, 2, 5]); ax[0].set_xticklabels(["0.3", "0.5", "1", "2", "5"]); ax[0].minorticks_off()
    ax[0].set_title("(a) Operating point (●) vs matched FAR (★)"); ax[0].legend(fontsize=6.5, ncol=2)
    dd = det[(det.protocol == "LORO-T")].groupby(["method", "mag"])[["det_signed", "det_oracle"]].mean().reset_index()
    for m, ls in (("GQ", "-"), ("MCP", ":"), ("BC", "-"), ("BC+ACQ", "--")):
        g = dd[dd.method == m]
        ax[1].plot(g.mag, g.det_signed, ls, marker="o", color=M_COL[m], label=f"{m}")
        ax[1].plot(g.mag, g.det_oracle, ls, marker="*", color=M_COL[m], alpha=.45)
    ax[1].set_xlabel("attack magnitude (pp)"); ax[1].set_ylabel("detection (mean over kinds, signs)")
    ax[1].set_title("(b) Power vs magnitude (★ faded: matched FAR)"); ax[1].legend(fontsize=7)
    for j, (ds, g) in enumerate(pb.groupby("dataset", sort=False)):
        ax[2].scatter(np.full(len(g), j) + np.random.default_rng(j).uniform(-.12, .12, len(g)), g.r2_mu_oos,
                      color=["#3a6ea5", "#5aae61"][j % 2], s=30)
        ax[2].plot([j - .25, j + .25], [g.r2_mu_oos.mean()] * 2, "k", lw=2)
    ax[2].axhline(0, color="grey", lw=.8)
    ax[2].set_xticks(range(pb.dataset.nunique())); ax[2].set_xticklabels([x.split(" (")[0] for x in pb.dataset.unique()])
    ax[2].set_ylabel("out-of-unit R² of μ̂(x)"); ax[2].set_title("(c) Share of clean bias predictable from x")
    xs = np.arange(3)
    for j, (_, r) in enumerate(design.iterrows()):
        ax[3].bar(xs + (j - .5) * .4, [r.between_regime_sd, r.between_episode_sd, r.within_episode_sd], .4,
                  label=r.estimator, color=["#d95f02", "#666666"][j])
    ax[3].set_xticks(xs); ax[3].set_xticklabels(["between\nregime", "between\nepisode", "within\nepisode"], fontsize=8)
    ax[3].set_ylabel("residual sd (pp)"); ax[3].set_title("(d) Twin design: residual sharpness"); ax[3].legend(fontsize=7)
    save(fig, out / "figures" / "F5_6_detection_and_design_external")
    plt.close("all")


# ====================================================================== main
def main():
    if "--figs-only" in sys.argv:
        figs(out_dir(5), processed_dir()); return
    cfg = load_config(); style()
    out = out_dir(5); pdir = processed_dir()
    if pdir.name != "processed_audit_v3":
        raise SystemExit("Set BESS_RUN_LABEL=audit_v3 before executing Block E")
    seed = cfg["study"]["seed"] + 5
    t0 = time.time()
    cat, ref, anc, eps, tw, pulses, ocv_df = build(cfg, pdir, out)
    print(f"E1 build: {len(eps)} episodes, {len(tw)} samples ({time.time()-t0:.0f}s)", flush=True)
    tw = add_features(tw.sort_values(["cell", "t_start", "episode_id", "k"]).reset_index(drop=True))
    t1, acc = benchmark_tables(anc, eps, tw, out)
    diag, cm, cm_ep = residual_structure(tw, out)
    design = twin_design(tw, out)
    nasa_path = pdir / "twin_loco.parquet"
    tw_n = None
    if nasa_path.exists():
        tw_n = add_features(pd.read_parquet(nasa_path).sort_values(["cell", "episode_id", "k"]).reset_index(drop=True))
    else:
        raise FileNotFoundError(f"Corrected NASA data not found: {nasa_path}")
    clean, trial, ps, gq_bounds = run_calibration(tw, tw_n, seed, out, pdir)
    trial.to_parquet(pdir / "block5_trials.parquet", index=False)
    summ, th, r2, mae, th_ep, bias, det, asym, tests = summarise(clean, trial, ps, cm, cm_ep, gq_bounds, out)
    pb = predictable_bias(tw, seed, "Panasonic (unit = regime)", pdir / "ext_nested_loro")
    if tw_n is not None:
        pb = pd.concat([predictable_bias(tw_n, seed, "NASA (unit = cell)", pdir / "nested_loco"), pb], ignore_index=True)
    pb.to_csv(out / "tables" / "T5_14_predictable_bias.csv", index=False)
    print(pb.round(3).to_string())

    d2 = det[(det.mag == 2.0)].groupby(["protocol", "method"])[["det_signed", "det_oracle"]].mean()
    summary = dict(
        calibration_protocol="nested LORO-T HPPC fits; common offline C/20 OCV and capacity characterization; cross-dataset calibration transfer",
        physical_panasonic_cells=1, bms_sensor_error_scope="fixed per physical cell",
        current_convention="preceding-bin mean for propagation and approximate bin-mean voltage measurement",
        capacity_convention="latest completed reference group, nominal 2.9 Ah fallback; retrospective label only",
        ocv_ir_correction_ohm=0.08,
        reverse_transfer="clean FAR only; no attack power inference",
        predictable_bias_metric="out-of-unit squared-error R2, including mean prediction error",
        n_episodes=int(len(eps)), n_samples=int(len(tw)), hours=float(eps.duration_h.sum()),
        regimes=pz.REGIME_ORDER, anchor_rules=anc.anchor_rule.value_counts().to_dict(),
        reference_capacity_ah=ref.cap_ah.round(4).tolist(),
        twin_rmse_pp_overall=float(np.sqrt(np.mean(tw.e_twin_pp ** 2))),
        rep_rmse_pp_overall=float(np.sqrt(np.mean(tw.e_rep_pp ** 2))),
        twin_rmse_pp_by_regime=acc.rmse_twin_pp.round(3).to_dict(), rep_rmse_pp_by_regime=acc.rmse_rep_pp.round(3).to_dict(),
        residual=diag, theory_fit=dict(weighted_r2=r2, weighted_mae=mae, n_bins=int(len(th)),
                                       episode_conditional_r2=th_ep[0], episode_conditional_mae=th_ep[1],
                                       episode_conditional_n_bins=int(th_ep[2])),
        predictable_bias=pb.groupby("dataset")[["r2_mu_oos", "r2_between_episode"]].mean().to_dict("index"),
        bias_logit=bias.to_dict("records"), far_summary=summ.to_dict("records"),
        detection_2pp={f"{p}|{m}": v for (p, m), v in d2.round(4).to_dict("index").items()},
        asymmetry_2pp={f"{p}|{m}": float(v) for (p, m), v in
                       asym.xs(2.0, level="mag").abs_asymmetry.round(4).items()},
        paired_tests=tests.to_dict("records"), twin_design=design.to_dict("records"),
        runtime_s=round(time.time() - t0))
    write_json(summary, out / "summary.json")
    print(acc.round(2).to_string()); print(summ.round(4).to_string()); print(bias.round(3).to_string())
    print("theory R2", round(r2, 3), "MAE", round(mae, 3)); print(tests.round(4).to_string())
    figs(out, pdir)
    print(f"Block E done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
