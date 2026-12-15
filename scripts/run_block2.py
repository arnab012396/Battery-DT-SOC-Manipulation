"""BLOCK 2 - Attack simulation & residual-based detection.

Leave-one-cell-out throughout: for each target cell the detector centre/scale and thresholds
are calibrated on the *other* cells' clean residuals at a per-sample false-alarm rate alpha.

Outputs: results/block2/{tables,figures}, data/processed/block2_trials.parquet
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from socdt import diagnostics as dg
from socdt.attacks import KINDS_MAG, informed_attack, make_attack
from socdt.common import CELL_COLORS, load_config, out_dir, processed_dir, save, style, write_json
from socdt.detectability import asymmetry_index, mda, p_detect
from socdt.detectors import DEFAULT_PARAMS, DETECTORS, alarms, statistic

ALPHA = 0.01        # per-sample source false-alarm rate
DUR = 60            # attack duration, samples (10 min)
N_ONSETS = 2
MAGS = (0.5, 1.0, 2.0, 3.0, 5.0)
DET_LABEL = {"abs": "|r| (legacy)", "signed": "Signed bounds", "chi2": "χ² (NIS)", "cusum": "CUSUM",
             "ewma": "EWMA", "glr": "GLR", "sprt": "SPRT", "ph": "Page–Hinkley"}


def zbin(z):
    return np.clip((np.asarray(z) * 10).astype(int), 0, 9)


def attack_catalogue():
    cat = []
    for k in KINDS_MAG:
        if k == "noise":
            for m in (1.0, 2.0, 3.0):
                cat.append((k, m, 0))
        else:
            for m in MAGS:
                for s in (-1, 1):
                    cat.append((k, m, s))
    cat += [("replay", 0.0, 0), ("freeze", 0.0, 0), ("delay", 6, 0), ("delay", 18, 0), ("delay", 30, 0),
            ("informed", 0.0, -1), ("informed", 0.0, 1)]
    return cat


def calibrate(src_eps, m, s):
    """Source thresholds at per-sample FAR ALPHA for every detector."""
    thr = {}
    r_all = np.concatenate(src_eps)
    thr["abs"] = float(np.quantile(np.abs(r_all), 1 - ALPHA))
    thr["signed"] = (float(np.quantile(r_all, ALPHA / 2)), float(np.quantile(r_all, 1 - ALPHA / 2)))
    for d in DETECTORS:
        if d in ("abs", "signed"):
            continue
        g = np.concatenate([statistic(d, r, m, s, DEFAULT_PARAMS.get(d, {})) for r in src_eps])
        thr[d] = float(np.quantile(g, 1 - ALPHA))
    return thr


def main():
    cfg = load_config(); style()
    out = out_dir(2); pdir = processed_dir()
    rng = np.random.default_rng(cfg["study"]["seed"] + 2)
    t0 = time.time()
    tw = pd.read_parquet(pdir / "twin_loco.parquet")
    tw = tw.sort_values(["cell", "episode_id", "k"]).reset_index(drop=True)
    tw["zb"] = zbin(tw.z_twin)
    tw["soh_band"] = pd.cut(tw.soh, [0, .7, .8, .9, 1.01], labels=["<0.70", "0.70-0.80", "0.80-0.90", ">0.90"])
    cells = sorted(tw.cell.unique())

    # ------------------------------------------------------------ 1. residual diagnostics
    rows = [dict(cell="pooled", **dg.moments(tw.r_pp))] + [dict(cell=c, **dg.moments(g.r_pp)) for c, g in tw.groupby("cell")]
    mom = pd.DataFrame(rows); mom.to_csv(out / "tables" / "T2_1_residual_moments.csv", index=False)
    acf = dg.acf_by_episode(tw, max_lag=60)
    lb = dg.ljung_box_episode(tw)
    bp = dg.breusch_pagan(tw.sample(min(len(tw), 150000), random_state=0))
    vc = dg.variance_components(tw)
    neff = dg.effective_n(acf[1], len(tw))
    diag = dict(acf_lag1=acf[1], acf_lag6=acf[6], acf_lag30=acf[30], **lb, **bp, **vc,
                n_samples=len(tw), n_effective_ar1=neff)
    pd.DataFrame([diag]).to_csv(out / "tables" / "T2_2_residual_diagnostics.csv", index=False)
    cm_soc = tw.groupby(["cell", "zb"]).r_pp.agg(mu="mean", sigma="std", n="size").reset_index()
    cm_soc.to_csv(out / "tables" / "T2_3_conditional_moments_soc_cell.csv", index=False)
    cm_soh = tw.groupby(["soh_band", "zb"], observed=True).r_pp.agg(mu="mean", sigma="std", n="size").reset_index()
    cm_soh.to_csv(out / "tables" / "T2_3b_conditional_moments_soc_soh.csv", index=False)
    print("diagnostics done", round(time.time() - t0), "s")

    # ------------------------------------------------------------ 2. LOCO calibration + trials
    cat = attack_catalogue()
    eps_by_cell = {c: [(e, g) for e, g in tw[tw.cell == c].groupby("episode_id", sort=False)] for c in cells}
    clean_rows, trial_rows, persample_rows, calib_rows = [], [], [], []
    for target in cells:
        nested = pd.read_parquet(pdir / "nested_loco" / f"source_excluding_{target}.parquet")
        keys = ["cell", "episode_id", "k"]
        expected = tw.loc[tw.cell != target, keys]
        if (nested.duplicated(keys).any() or len(nested) != len(expected)
                or set(nested.cell) != set(cells) - {target}
                or not np.isfinite(nested.r_pp).all()):
            raise ValueError(f"Invalid nested source residuals for {target}")
        if len(expected.merge(nested[keys], on=keys, validate="one_to_one")) != len(expected):
            raise ValueError(f"Nested source keys do not match for {target}")
        nested = nested.sort_values(keys)
        src = [g.r_pp.to_numpy() for _, g in nested.groupby(["cell", "episode_id"], sort=False)]
        print(f"Nested calibration target={target}: {len(nested)} source samples")
        r_src = np.concatenate(src); m, s = float(r_src.mean()), float(r_src.std())
        thr = calibrate(src, m, s)
        calib_rows.append(dict(target=target, m_src=m, s_src=s, **{f"thr_{k}": v for k, v in thr.items()}))
        # target conditional mean by SOC decile (oracle knowledge for the informed attacker)
        mu_t = tw[tw.cell == target].groupby("zb").r_pp.mean().reindex(range(10)).fillna(0).to_numpy()
        lo, hi = thr["signed"]
        for ei, (eid, g) in enumerate(eps_by_cell[target]):
            r = g.r_pp.to_numpy(); zr = g.z_rep.to_numpy(); zt = g.z_twin.to_numpy(); n = len(r)
            clean = {}
            for d in DETECTORS:
                st = statistic(d, r, m, s, DEFAULT_PARAMS.get(d, {}))
                clean[d] = alarms(d, st, thr[d])
                clean_rows.append((target, ei, d, n, int(clean[d].sum())))
            if n < DUR + 12:
                continue
            for o in range(N_ONSETS):
                k0 = int(rng.integers(6, n - DUR))
                win = slice(k0, k0 + DUR)
                mu_win = float(r[win].mean()); z_win = float(zt[win].mean())
                for ai, (kind, mag, sign) in enumerate(cat):
                    if kind == "informed":
                        a = informed_attack(mu_t[zbin(zt)], hi if sign > 0 else -lo, sign, k0, DUR, margin=0.25)
                    elif kind == "delay":
                        a = make_attack("delay", n, k0, DUR, 0, 0, z_rep=zr, delay=int(mag))
                    else:
                        a = make_attack(kind, n, k0, DUR, mag, sign, z_rep=zr, rng=rng)
                    ra = r + a
                    a_mean = float(a[win].mean())
                    for di, d in enumerate(DETECTORS):
                        st = statistic(d, ra, m, s, DEFAULT_PARAMS.get(d, {}))
                        al = alarms(d, st, thr[d])
                        novel = al[win] & ~clean[d][win]
                        hit = np.flatnonzero(novel)
                        trial_rows.append((target, ei, o, ai, di, k0, int(len(hit) > 0),
                                           int(hit[0]) if len(hit) else -1, float(novel.mean()),
                                           mu_win, z_win, a_mean))
                    # per-sample static-detector outcome by SOC bin, for theory validation
                    if kind == "step" and o == 0:
                        alw = alarms("signed", ra, thr["signed"])[win]
                        zbw = zbin(zt[win])
                        for b in np.unique(zbw):
                            sel = zbw == b
                            persample_rows.append((target, b, mag, sign, int(alw[sel].sum()), int(sel.sum())))
        print(f"{target} done ({time.time()-t0:.0f}s)")

    calib = pd.DataFrame(calib_rows); calib.to_csv(out / "tables" / "T2_4_loco_calibration.csv", index=False)
    clean = pd.DataFrame(clean_rows, columns=["cell", "ep", "detector", "n", "alarms"])
    far = clean.groupby(["cell", "detector"]).apply(lambda d: d.alarms.sum() / d.n.sum(), include_groups=False).rename("clean_far").reset_index()
    far_w = far.pivot(index="cell", columns="detector", values="clean_far")[list(DETECTORS)]
    far_w.to_csv(out / "tables" / "T2_5_achieved_clean_far_loco.csv")
    cat_df = pd.DataFrame(cat, columns=["kind", "mag", "sign"]).reset_index(names="ai")
    tr = pd.DataFrame(trial_rows, columns=["cell", "ep", "onset_id", "ai", "di", "k0", "detected", "delay",
                                           "novel_frac", "mu_win", "z_win", "a_mean"])
    tr = tr.merge(cat_df, on="ai")
    tr["detector"] = np.array(DETECTORS)[tr.di]
    tr.to_parquet(pdir / "block2_trials.parquet", index=False)
    ps = pd.DataFrame(persample_rows, columns=["cell", "zb", "mag", "sign", "alarms", "n"])
    print("trials:", len(tr), f"({time.time()-t0:.0f}s)")

    # ------------------------------------------------------------ 3. summaries
    # detection rate: per cell first, then mean over cells (cell = inference unit)
    det = (tr.groupby(["detector", "kind", "mag", "sign", "cell"]).detected.mean()
             .groupby(["detector", "kind", "mag", "sign"]).agg(["mean", "min", "max"]).reset_index())
    det.columns = ["detector", "kind", "mag", "sign", "p_detect_cellmean", "p_detect_min_cell", "p_detect_max_cell"]
    det.to_csv(out / "tables" / "T2_6_detection_by_attack.csv", index=False)
    dly = tr[(tr.detected == 1) & (tr.kind == "step") & (tr.mag == 3.0)].groupby(["detector", "sign"]).delay.median().unstack()
    dly.to_csv(out / "tables" / "T2_7_median_delay_step3pp.csv")

    # theory vs empirical (signed static detector, per-sample)
    th = []
    for _, row in ps.groupby(["cell", "zb", "mag", "sign"]).sum(numeric_only=True).reset_index().iterrows():
        c = calib.set_index("target").loc[row.cell]
        lo, hi = c.thr_signed
        mom_c = cm_soc[(cm_soc.cell == row.cell) & (cm_soc.zb == row.zb)]
        if mom_c.empty or row.n < 20:
            continue
        pred = float(p_detect(row.sign * row.mag, mom_c.mu.iloc[0], mom_c.sigma.iloc[0], lo, hi))
        th.append(dict(cell=row.cell, zb=row.zb, mag=row.mag, sign=row.sign, n=row.n,
                       observed=row.alarms / row.n, predicted=pred, mu=mom_c.mu.iloc[0], sigma=mom_c.sigma.iloc[0]))
    th = pd.DataFrame(th)
    w = th.n
    r2 = 1 - np.sum(w * (th.observed - th.predicted) ** 2) / np.sum(w * (th.observed - np.average(th.observed, weights=w)) ** 2)
    mae = float(np.average(np.abs(th.observed - th.predicted), weights=w))
    th.to_csv(out / "tables" / "T2_8_theory_vs_empirical.csv", index=False)

    # bias-dependence: logistic regression of detection on sign*mu_win (step, signed and cusum)
    import statsmodels.formula.api as smf
    bias_rows = []
    for d in ("signed", "cusum", "abs"):
        for mag in (1.0, 2.0, 3.0):
            sub = tr[(tr.kind == "step") & (tr.mag == mag) & (tr.detector == d)].copy()
            sub["aligned_bias"] = sub.sign * sub.mu_win            # >0: clean bias pushes toward the attacked side
            try:
                fit = smf.glm("detected ~ aligned_bias", sub, family=__import__("statsmodels").api.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.cell)[0]})
                bias_rows.append(dict(detector=d, mag=mag, coef_per_pp=fit.params["aligned_bias"],
                                      odds_ratio_per_pp=float(np.exp(fit.params["aligned_bias"])),
                                      ci_low=float(np.exp(fit.conf_int().loc["aligned_bias", 0])),
                                      ci_high=float(np.exp(fit.conf_int().loc["aligned_bias", 1])),
                                      p_value_cluster=float(fit.pvalues["aligned_bias"]), n=len(sub)))
            except Exception as ex:  # pragma: no cover
                print("glm failed", d, mag, ex)
    bias_tab = pd.DataFrame(bias_rows); bias_tab.to_csv(out / "tables" / "T2_9_bias_dependence_logit.csv", index=False)

    # informed attacker
    inf = tr[tr.kind == "informed"].groupby(["detector", "sign"]).agg(p_detect=("detected", "mean"),
                                                                      mean_manipulation_pp=("a_mean", "mean")).reset_index()
    inf.to_csv(out / "tables" / "T2_10_informed_attacker.csv", index=False)

    summary = dict(calibration_protocol="nested_loco", eligible_cells=cells, diagnostics=diag, theory_fit=dict(weighted_r2=float(r2), weighted_mae=mae, n_bins=len(th)),
                   mean_clean_far_by_detector=far_w.mean().to_dict(),
                   worst_cell_far_by_detector=far_w.max().to_dict(),
                   step2pp_detection=det[(det.kind == "step") & (det.mag == 2.0)].set_index(["detector", "sign"]).p_detect_cellmean.unstack().to_dict(),
                   bias_logit=bias_tab.to_dict("records"), n_trials=int(len(tr)), runtime_s=round(time.time() - t0))
    write_json(summary, out / "summary.json")
    print(far_w.round(4).to_string()); print(bias_tab.round(3).to_string()); print("theory R2", r2, "MAE", mae)
    figs(tw, mom, acf, cm_soc, cm_soh, calib, det, tr, th, inf, far_w, out)


def figs(tw, mom, acf, cm_soc, cm_soh, calib, det, tr, th, inf, far_w, out):
    F = out / "figures"
    cells = sorted(tw.cell.unique())
    # F2.1 diagnostics
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.2))
    x = np.linspace(-6, 6, 300)
    ax[0, 0].hist(tw.r_pp, bins=120, range=(-6, 6), density=True, color="#bbbbbb", label="pooled")
    ax[0, 0].plot(x, norm.pdf(x, tw.r_pp.mean(), tw.r_pp.std()), "k--", lw=1, label="Gaussian fit")
    for c in cells:
        g = tw[tw.cell == c].r_pp
        ax[0, 0].plot(x, norm.pdf(x, g.mean(), g.std()), color=CELL_COLORS[c], lw=.9, label=c)
    ax[0, 0].set(xlabel="Clean residual r (pp)", ylabel="Density", title="(a) Clean residual: cell-specific bias")
    ax[0, 0].legend(frameon=False, ncol=2, fontsize=6)
    ax[0, 1].plot(np.arange(len(acf)) * 10 / 60, acf, color="k")
    ax[0, 1].set(xlabel="Lag (min)", ylabel="ACF", title="(b) Strong serial correlation"); ax[0, 1].axhline(0, color="k", lw=.5)
    for c in cells:
        s = cm_soc[cm_soc.cell == c]
        ax[1, 0].plot(10 * s.zb + 5, s.mu, "o-", ms=3, color=CELL_COLORS[c], label=c)
        ax[1, 1].plot(10 * s.zb + 5, s.sigma, "o-", ms=3, color=CELL_COLORS[c])
    ax[1, 0].axhline(0, color="k", lw=.5)
    ax[1, 0].set(xlabel="Twin SOC (%)", ylabel="μ(z) (pp)", title="(c) Conditional bias μ(SOC)")
    ax[1, 1].set(xlabel="Twin SOC (%)", ylabel="σ(z) (pp)", title="(d) Conditional spread σ(SOC)")
    fig.tight_layout(); save(fig, F / "F2_1_residual_diagnostics")

    # F2.2 attack library illustration
    g = tw[tw.episode_id == tw.episode_id.unique()[400]]
    n = len(g); k0 = n // 3; zr = g.z_rep.to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(g.t_s / 60, 100 * zr, color="k", lw=1.6, label="clean reported SOC")
    rng = np.random.default_rng(1)
    for kind, col in [("step", "#d95f02"), ("ramp", "#7570b3"), ("slow_drift", "#e7298a"),
                      ("pulse", "#66a61e"), ("noise", "#e6ab02"), ("freeze", "#1b9e77"), ("replay", "#a6761d")]:
        a = make_attack(kind, n, k0, DUR, 5.0 if kind != "noise" else 2.0, 1, z_rep=zr, rng=rng)
        ax.plot(g.t_s / 60, 100 * zr + a, lw=.9, color=col, label=kind)
    ax.axvspan(g.t_s.iloc[k0] / 60, g.t_s.iloc[min(n - 1, k0 + DUR)] / 60, color="k", alpha=.06)
    ax.set(xlabel="Time (min)", ylabel="Reported SOC (%)", title="Attack library on the reported-SOC channel (5 pp)")
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    save(fig, F / "F2_2_attack_library")

    # F2.3 detection vs magnitude, step and ramp, + vs -
    fig, axs = plt.subplots(2, 4, figsize=(8.2, 4.4), sharex=True, sharey=True)
    for ax, d in zip(axs.ravel(), DETECTORS):
        for kind, ls in (("step", "-"), ("ramp", ":")):
            for s, col in ((1, "#d95f02"), (-1, "#1b9e77")):
                q = det[(det.detector == d) & (det.kind == kind) & (det.sign == s)].sort_values("mag")
                ax.plot(q.mag, q.p_detect_cellmean, ls, marker="o", ms=2.5, color=col,
                        label=f"{kind} {'+' if s > 0 else '−'}")
        ax.set_title(DET_LABEL[d]); ax.set_ylim(-.02, 1.02)
    for a in axs[1]:
        a.set_xlabel("Attack magnitude (pp)")
    for a in axs[:, 0]:
        a.set_ylabel("Event detection probability")
    axs[0, 0].legend(frameon=False, fontsize=6)
    fig.suptitle("Detection is sign-asymmetric (LOCO, source FAR = 1 %/sample, mean over 5 cells)", y=1.0, fontsize=9)
    fig.tight_layout(); save(fig, F / "F2_3_detection_vs_magnitude")

    # F2.4 theory vs empirical
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    sc = ax.scatter(th.predicted, th.observed, s=np.clip(th.n / 40, 2, 30), c=th.sign * th.mu, cmap="coolwarm", vmin=-3, vmax=3, alpha=.7)
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set(xlabel="Predicted P$_D$ (eq. 4)", ylabel="Observed per-sample detection",
           title="Analytical model vs data (signed detector)")
    cb = fig.colorbar(sc, ax=ax, shrink=.8); cb.set_label("sign × μ(z) (pp)")
    save(fig, F / "F2_4_theory_vs_empirical")

    # F2.5 MDA map vs SOC x SOH using mean LOCO bounds
    lo = np.mean([t[0] for t in calib.thr_signed]); hi = np.mean([t[1] for t in calib.thr_signed])
    piv_mu = cm_soh.pivot(index="soh_band", columns="zb", values="mu")
    piv_sd = cm_soh.pivot(index="soh_band", columns="zb", values="sigma")
    ap, am = mda(piv_mu.to_numpy(), piv_sd.to_numpy(), lo, hi, beta=0.5)
    ai = asymmetry_index(piv_mu.to_numpy(), piv_sd.to_numpy(), lo, hi)
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.6))
    for ax, M, title, cmap in ((axs[0], ap, "(a) MDA for + attacks (pp)", "viridis"),
                               (axs[1], am, "(b) MDA for − attacks (pp)", "viridis"),
                               (axs[2], ai, "(c) Asymmetry index AI", "coolwarm")):
        im = ax.imshow(M, aspect="auto", cmap=cmap, origin="lower",
                       vmin=(-1 if cmap == "coolwarm" else 0), vmax=(1 if cmap == "coolwarm" else np.nanmax([ap, am])))
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"{10*z+5}" for z in piv_mu.columns], fontsize=6)
        ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(piv_mu.index, fontsize=6.5)
        ax.set(xlabel="SOC (%)", title=title); ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=.85)
    axs[0].set_ylabel("SOH band")
    fig.tight_layout(); save(fig, F / "F2_5_minimum_detectable_attack_map")

    # F2.6 empirical bias dependence: detection vs aligned local bias
    fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.7), sharey=True)
    bins = np.linspace(-4, 4, 11)
    for ax, d in zip(axs, ("abs", "signed", "cusum")):
        for mag, col in ((1.0, "#7570b3"), (2.0, "#d95f02"), (3.0, "#1b9e77")):
            sub = tr[(tr.kind == "step") & (tr.mag == mag) & (tr.detector == d)]
            ab = sub.sign * sub.mu_win
            idx = np.digitize(ab, bins)
            s = sub.groupby(idx).detected.agg(["mean", "size"])
            s = s[s["size"] >= 15]
            ctr = [(bins[i - 1] + bins[i]) / 2 if 0 < i < len(bins) else np.nan for i in s.index]
            ax.plot(ctr, s["mean"], "o-", ms=3, color=col, label=f"{mag:g} pp step")
        ax.set(title=DET_LABEL[d], xlabel="Aligned clean bias  sign·μ$_{win}$ (pp)")
        ax.axvline(0, color="k", lw=.5)
    axs[0].set_ylabel("Event detection probability"); axs[0].legend(frameon=False)
    fig.tight_layout(); save(fig, F / "F2_6_detection_vs_local_bias")

    # F2.7 attack-type x detector heatmap (2 pp, both signs averaged; state attacks as-is)
    sel = det[((det.mag == 2.0) | (det.kind.isin(["replay", "freeze", "delay", "informed"])))]
    sel = sel.assign(label=np.where(sel.kind == "delay", "delay " + (sel.mag * 10 / 60).round(0).astype(int).astype(str) + " min", sel.kind))
    piv = sel.groupby(["label", "detector"]).p_detect_cellmean.mean().unstack()[list(DETECTORS)]
    order = ["step", "ramp", "slow_drift", "pulse", "scale", "noise", "replay", "freeze", "delay 1 min",
             "delay 3 min", "delay 5 min", "informed"]
    piv = piv.reindex([o for o in order if o in piv.index])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    im = ax.imshow(piv.to_numpy(), cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([DET_LABEL[c] for c in piv.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="w" if v < .6 else "k")
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=.8, label="Detection probability")
    ax.set_title("Detection by attack type (2 pp where applicable)")
    save(fig, F / "F2_7_attack_detector_heatmap")

    # F2.8 achieved clean FAR per cell vs nominal
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    xs = np.arange(len(far_w.columns))
    for i, c in enumerate(far_w.index):
        v = 100 * far_w.loc[c].to_numpy()
        ax.scatter(xs + (i - 2.5) * 0.08, np.maximum(v, 3e-3), s=12, color=CELL_COLORS[c], label=c,
                   marker="o")
        z = v < 3e-3
        ax.scatter((xs + (i - 2.5) * 0.08)[z], np.full(z.sum(), 3e-3), s=22, facecolors="none",
                   edgecolors=CELL_COLORS[c], marker="v")
    ax.axhline(100 * ALPHA, color="k", ls="--", lw=.8, label="nominal 1 %")
    ax.set_xticks(xs); ax.set_xticklabels([DET_LABEL[c] for c in far_w.columns], rotation=30, ha="right")
    ax.set_yscale("log"); ax.set_ylabel("Achieved clean FAR (%)  [▽ = zero alarms]")
    ax.set_title("Source-calibrated thresholds do not transfer to held-out cells")
    ax.legend(frameon=False, ncol=4, fontsize=6.5)
    save(fig, F / "F2_8_achieved_clean_far")


if __name__ == "__main__":
    main()
