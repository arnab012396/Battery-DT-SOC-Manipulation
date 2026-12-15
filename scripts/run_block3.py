"""BLOCK 3 - Calibration transfer & robustness evaluation.

Protocols
  LOCO  leave-one-cell-out (5 audit_v3 folds)              primary
  LORO  leave-one-usage-regime-out (archive 2 <-> 3)        group transfer
  COMM  commissioning: calibrate on the first 40 % of every cell's life, test on the last 40 %
Methods  GQ, CW, MCP, SHRINK, BC, BC+OBT   (socdt/calibration.py)
Detectors signed static bounds; two-sided CUSUM on the method's standardised score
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

from socdt.attacks import make_attack
from socdt.calibration import METHODS, Calibrator, add_features, as_method, with_alpha
from socdt.common import CELL_COLORS, load_config, out_dir, processed_dir, save, style, write_json
from socdt.detectors import cusum_stat
from socdt.pipeline import Perturbation, run_loco
from socdt.twin import EKFConfig
from socdt.stats import cell_bootstrap_ci, gee_logit, holm, signflip_test

ALPHA = 0.01
ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.10)
DUR = 60
K_CUSUM = 0.5
ATTACKS = [(k, m, s) for k in ("step", "ramp", "slow_drift") for m in (1.0, 2.0, 3.0) for s in (-1, 1)]
M_COL = {"GQ": "#666666", "CW": "#a6761d", "MCP": "#7570b3", "SHRINK": "#e7298a", "BC": "#d95f02",
         "BC+OBT": "#1b9e77", "BC+ACQ": "#0072b2"}


def protocols(tw):
    cells = sorted(tw.cell.unique())
    out = {"LOCO": [(c, tw.cell != c, tw.cell == c) for c in cells]}
    out["LORO"] = [(f"archive{a}", tw.archive != a, tw.archive == a) for a in (2, 3)]
    frac = tw.groupby("cell").episode_id.transform(lambda s: pd.factorize(s)[0] / max(s.nunique() - 1, 1))
    out["COMM"] = [("early->late", frac <= 0.4, frac >= 0.6)]
    return out


def fit_all(src, seed):
    cals = {}
    for m in ("GQ", "CW", "MCP", "SHRINK", "BC"):
        cals[m] = Calibrator(m, ALPHA, seed=seed).fit(src)
    cals["BC+OBT"] = as_method(cals["BC"], "BC+OBT")
    cals["BC+ACQ"] = as_method(cals["BC"], "BC+ACQ")
    return cals


def cusum_threshold(cal, src):
    u = cal.source_u(src)
    ep = src.episode_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]); ends = np.r_[starts[1:], len(ep)]
    g = np.concatenate([cusum_stat(u[a:b], K_CUSUM, 1e9) for a, b in zip(starts, ends)])
    return float(np.quantile(g, 1 - ALPHA))


def main():
    cfg = load_config(); style()
    out = out_dir(3); pdir = processed_dir()
    seed = cfg["study"]["seed"] + 3
    t0 = time.time()
    tw = pd.read_parquet(pdir / "twin_loco.parquet").sort_values(["cell", "episode_id", "k"]).reset_index(drop=True)
    tw = add_features(tw)

    keys = ["cell", "episode_id", "k"]
    E, S, O, U = [pd.read_parquet(pdir / f"{n}.parquet") for n in
                  ("episodes", "samples", "ocv", "pulses")]
    bcfg = cfg["bms_surrogate"]
    perturb = Perturbation(bms_gain_sd=bcfg["gain_sd"],
                           bms_offset_sd=bcfg["offset_sd_a"],
                           bms_quant=bcfg["quantisation"])
    ekf = EKFConfig(**cfg["twin"]["ekf"])
    def features(df):
        return add_features(df.sort_values(keys).reset_index(drop=True))
    def check(df, expected):
        if (df.duplicated(keys).any() or len(df) != len(expected)
                or not np.isfinite(df.r_pp).all()
                or len(df[keys].merge(expected[keys], on=keys,
                                      validate="one_to_one")) != len(expected)):
            raise ValueError("Calibration replay sample keys or residuals invalid")
    clean_rows, sweep_rows, trial_rows, bias_rows, poison_rows = [], [], [], [], []
    for pname, folds in protocols(tw).items():
        for fold, smask, tmask in folds:
            src = tw[smask.to_numpy()].reset_index(drop=True)
            tgt = tw[tmask.to_numpy()].reset_index(drop=True)
            if pname == "LOCO":
                replay = pd.read_parquet(pdir / "nested_loco" / f"source_excluding_{fold}.parquet")
                check(replay, src)
                src = features(replay)
            elif pname == "LORO":
                sc = sorted(src.cell.unique())
                tc = sorted(tgt.cell.unique())
                if set(sc) & set(tc) or len(sc) < 2:
                    raise ValueError("Invalid regime partition")
                base = cfg["study"]["seed"]
                rs = run_loco(E, S, O, U, sc, base, ekf, perturb)
                rt = run_loco(E, S, O, U, tc, base, ekf, perturb,
                              training_cells={c: sc for c in tc})
                check(rs, src); check(rt, tgt)
                src, tgt = features(rs), features(rt)
            print(f"Calibration {pname}/{fold}: {len(src)} source, {len(tgt)} target samples")
            cals = fit_all(src, seed)
            print(f"{pname}/{fold}: fitted ({time.time()-t0:.0f}s)")
            for m, cal in cals.items():
                P = cal.prepare_target(tgt)
                u = ((P.r_pp - P.c) / P.sc).to_numpy()
                h_c = cusum_threshold(cal, src)
                al_s = ((P.r_pp < P.lo) | (P.r_pp > P.hi)).to_numpy()
                ep = P.episode_id.to_numpy()
                starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]); ends = np.r_[starts[1:], len(ep)]
                g_c = np.concatenate([cusum_stat(u[a:b], K_CUSUM, 1e9) for a, b in zip(starts, ends)])
                al_c = g_c > h_c
                for c, idx in P.groupby("cell").indices.items():
                    clean_rows.append(dict(protocol=pname, fold=fold, method=m, cell=c,
                                           far_signed=al_s[idx].mean(), far_cusum=al_c[idx].mean(), n=len(idx)))
                # residual bias left after calibration centre, by SOC decile (LOCO only)
                if pname == "LOCO":
                    B = pd.DataFrame(dict(cell=P.cell, zb=P.zb, e=P.r_pp - P.c))
                    for (c, b), g in B.groupby(["cell", "zb"]):
                        bias_rows.append(dict(method=m, cell=c, zb=b, mean_centred=g.e.mean(), n=len(g)))
                    # alpha sweep (signed static)
                    for a in ALPHAS:
                        ca = with_alpha(cal, src, a)
                        Pa = ca.prepare_target(tgt)
                        ala = ((Pa.r_pp < Pa.lo) | (Pa.r_pp > Pa.hi)).to_numpy()
                        for c, idx in Pa.groupby("cell").indices.items():
                            sweep_rows.append(dict(method=m, alpha=a, cell=c, far=ala[idx].mean()))
                    # attacks with paired onsets (same onsets for every method: seeded by episode)
                    r_all = P.r_pp.to_numpy(); lo = P.lo.to_numpy(); hi = P.hi.to_numpy()
                    # oracle: thresholds on the method's standardised score set on the target cell's own
                    # clean data at exactly alpha -> compares detectors at matched achieved FAR
                    u_all = (r_all - P.c.to_numpy()) / P.sc.to_numpy()
                    olo = P.groupby("cell").indices
                    o_lo = np.empty(len(P)); o_hi = np.empty(len(P))
                    for c, idx in olo.items():
                        o_lo[idx] = np.quantile(u_all[idx], ALPHA / 2); o_hi[idx] = np.quantile(u_all[idx], 1 - ALPHA / 2)
                    al_o = (u_all < o_lo) | (u_all > o_hi)
                    c_all = P.c.to_numpy(); sc = P.sc.to_numpy()
                    zr_all = P.z_rep.to_numpy()
                    for a, b in zip(starts, ends):
                        n = b - a
                        if n < DUR + 12:
                            continue
                        er = np.random.default_rng(zlib.crc32(f"{fold}|{int(a)}".encode()))   # paired across methods
                        k0 = int(er.integers(6, n - DUR)); win = slice(k0, k0 + DUR)
                        r = r_all[a:b]; ul = (r - c_all[a:b]) / sc[a:b]
                        cl_s = al_s[a:b]; cl_c = al_c[a:b]
                        # oracle (matched achieved FAR) thresholds on the target-cell clean score
                        for kind, mag, sign in ATTACKS:
                            att = make_attack(kind, n, k0, DUR, mag, sign, z_rep=zr_all[a:b])
                            ra = r + att
                            s_al = (ra < lo[a:b]) | (ra > hi[a:b])
                            ua = (ra - c_all[a:b]) / sc[a:b]
                            c_al = cusum_stat(ua, K_CUSUM, 1e9) > h_c
                            o_al = (ua < o_lo[a:b]) | (ua > o_hi[a:b])
                            nov_s = s_al[win] & ~cl_s[win]; nov_c = c_al[win] & ~cl_c[win]
                            nov_o = o_al[win] & ~al_o[a:b][win]
                            trial_rows.append((m, P.cell.iat[a], P.episode_id.iat[a], kind, mag, sign,
                                               int(nov_s.any()), int(nov_c.any()), int(nov_o.any()),
                                               float(ul[win].mean()), float(ua[win].mean())))
                    # poisoning stress: persistent campaign from 30 % of the cell's episodes onward
                    if m in ("BC", "BC+OBT", "BC+ACQ"):
                        for sign in (-1, 1):
                            Tp = tgt.copy()
                            ep_order = Tp.drop_duplicates("episode_id").groupby("cell").episode_id.apply(list)
                            for c, eps_c in ep_order.items():
                                j0 = int(0.3 * len(eps_c))
                                attacked = set(eps_c[j0:])
                                sel = Tp.episode_id.isin(attacked).to_numpy()
                                Tp.loc[sel, "r_pp"] += 2.0 * sign
                                Pp = cal.prepare_target(Tp[Tp.cell == c])
                                alp = ((Pp.r_pp < Pp.lo) | (Pp.r_pp > Pp.hi)).to_numpy()
                                det = pd.Series(alp).groupby(Pp.episode_id.to_numpy(), sort=False).any()
                                for i, e in enumerate(eps_c[j0:j0 + 40]):
                                    poison_rows.append(dict(method=m, sign=sign, cell=c, ep_since=i,
                                                            detected=int(det[e])))
            print(f"{pname}/{fold}: evaluated ({time.time()-t0:.0f}s)")

    clean = pd.DataFrame(clean_rows); clean.to_csv(out / "tables" / "T3_1_clean_far_by_cell.csv", index=False)
    sweep = pd.DataFrame(sweep_rows); sweep.to_csv(out / "tables" / "T3_2_alpha_sweep.csv", index=False)
    tr = pd.DataFrame(trial_rows, columns=["method", "cell", "episode_id", "kind", "mag", "sign",
                                           "det_signed", "det_cusum", "det_oracle", "u_clean_win", "u_att_win"])
    tr.to_parquet(pdir / "block3_trials.parquet", index=False)
    bias = pd.DataFrame(bias_rows); bias.to_csv(out / "tables" / "T3_3_residual_bias_after_centring.csv", index=False)
    poison = pd.DataFrame(poison_rows); poison.to_csv(out / "tables" / "T3_4_poisoning_stress.csv", index=False)

    # ------------------------------------------------------------ summaries & statistics
    summ = []
    for (p, m), g in clean.groupby(["protocol", "method"]):
        v = g.far_signed.to_numpy()
        lo_ci, hi_ci = cell_bootstrap_ci(v) if len(v) > 2 else (np.nan, np.nan)
        summ.append(dict(protocol=p, method=m, n_targets=len(v), mean_far=v.mean(), worst_far=v.max(),
                         mean_abs_log_ratio=np.mean(np.abs(np.log(np.maximum(v, 1e-4) / ALPHA))),
                         ci_low=lo_ci, ci_high=hi_ci, mean_far_cusum=g.far_cusum.mean(), worst_far_cusum=g.far_cusum.max()))
    summ = pd.DataFrame(summ); summ.to_csv(out / "tables" / "T3_5_far_summary.csv", index=False)

    det = (tr.groupby(["method", "kind", "mag", "sign", "cell"])[["det_signed", "det_cusum", "det_oracle"]].mean()
             .groupby(["method", "kind", "mag", "sign"]).mean().reset_index())
    det.to_csv(out / "tables" / "T3_6_detection_loco.csv", index=False)
    asym = det[det.kind == "step"].pivot_table(index=["method", "mag"], columns="sign", values="det_signed")
    asym["abs_asymmetry"] = (asym[1] - asym[-1]).abs()
    asym.to_csv(out / "tables" / "T3_7_sign_asymmetry.csv")

    # paired cell-level tests vs GQ (LOCO): calibration error and 2 pp detection
    loco = clean[clean.protocol == "LOCO"].pivot(index="cell", columns="method", values="far_signed")
    calerr = np.abs(np.log(np.maximum(loco, 1e-4) / ALPHA))
    d2 = tr[(tr.mag == 2.0)].groupby(["method", "cell"]).det_signed.mean().unstack(0)
    dc2 = tr[(tr.mag == 2.0)].groupby(["method", "cell"]).det_cusum.mean().unstack(0)
    do2 = tr[(tr.mag == 2.0)].groupby(["method", "cell"]).det_oracle.mean().unstack(0)
    tests = []
    for m in METHODS:
        if m == "GQ":
            continue
        for name, tab, better in (("calibration_error_|log(FAR/alpha)|", calerr, "lower"),
                                  ("detection_2pp_signed", d2, "higher"), ("detection_2pp_cusum", dc2, "higher"),
                                  ("matched_far_power_2pp", do2, "higher")):
            diff = (tab[m] - tab["GQ"]).to_numpy()
            tests.append(dict(method=m, endpoint=name, mean_diff=diff.mean(), cells_improved=int(
                np.sum(diff < 0) if better == "lower" else np.sum(diff > 0)), p_signflip=signflip_test(diff)))
    tests = pd.DataFrame(tests); tests["p_holm"] = holm(tests.p_signflip.tolist())
    tests.to_csv(out / "tables" / "T3_8_paired_tests_vs_GQ.csv", index=False)

    # GEE: detection ~ method x sign (+ magnitude), exchangeable within cell
    g = tr[(tr.kind == "step")].copy()
    g["pos"] = (g.sign > 0).astype(int)
    try:
        fit = gee_logit(g.sample(min(len(g), 60000), random_state=0),
                        "det_signed ~ C(method, Treatment('GQ')) * pos + mag")
        gee = fit.summary2().tables[1]; gee.to_csv(out / "tables" / "T3_9_gee_detection.csv")
    except Exception as ex:  # pragma: no cover
        print("GEE failed", ex)

    summary = dict(calibration_protocols={"LOCO": "outer-excluded nested residuals",
                   "LORO": "source-regime-only twin fits and source cross-fitting",
                   "COMM": "early-to-late threshold transfer on fixed LOCO twins"},
                   eligible_cells=sorted(tw.cell.unique()), far_summary=summ.to_dict("records"), paired_tests=tests.to_dict("records"),
                   asymmetry_2pp=asym.xs(2.0, level="mag").abs_asymmetry.to_dict(),
                   runtime_s=round(time.time() - t0))
    write_json(summary, out / "summary.json")
    print(summ.round(4).to_string()); print(tests.round(4).to_string())
    print(asym.round(3).to_string())
    figs(clean, sweep, summ, det, asym, bias, poison, out)


def figs(clean, sweep, summ, det, asym, bias, poison, out):
    F = out / "figures"
    # F3.1 achieved FAR per cell (LOCO)
    L = clean[clean.protocol == "LOCO"]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for j, col in enumerate(("far_signed", "far_cusum")):
        for i, m in enumerate(METHODS):
            g = L[L.method == m]
            for c, v in zip(g.cell, g[col]):
                ax[j].scatter(i + (sorted(L.cell.unique()).index(c) - 2.5) * 0.07, max(100 * v, 3e-3), s=12, color=CELL_COLORS[c],
                              label=c if i == 0 else None)
            ax[j].hlines(100 * g[col].max(), i - .3, i + .3, color="k", lw=.8)
        ax[j].axhline(100 * ALPHA, color="r", ls="--", lw=.8)
        ax[j].set_xticks(range(len(METHODS))); ax[j].set_xticklabels(METHODS, rotation=30)
        ax[j].set_yscale("log"); ax[j].set_title(["(a) Signed static detector", "(b) CUSUM on standardised score"][j])
    ax[0].set_ylabel("Achieved clean FAR on held-out cell (%)")
    ax[0].legend(frameon=False, ncol=3, fontsize=6, loc="lower left")
    save(fig, F / "F3_1_far_by_method_loco")

    # F3.2 reliability: achieved vs nominal
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for m in METHODS:
        s = sweep[sweep.method == m].groupby("alpha").far.agg(["mean", "max"])
        ax[0].plot(100 * s.index, 100 * s["mean"], "o-", ms=3, color=M_COL[m], label=m)
        ax[1].plot(100 * s.index, 100 * s["max"], "o-", ms=3, color=M_COL[m])
    for a in ax:
        a.plot([0.5, 10], [0.5, 10], "k--", lw=.7); a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("Nominal FAR α (%)")
    ax[0].set(ylabel="Achieved FAR (%)", title="(a) Mean over held-out cells")
    ax[1].set(title="(b) Worst held-out cell"); ax[0].legend(frameon=False, fontsize=6.5)
    save(fig, F / "F3_2_reliability_curves")

    # F3.3 protocols
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
    prots = ["LOCO", "LORO", "COMM"]
    w = 0.13
    for i, m in enumerate(METHODS):
        s = summ[summ.method == m].set_index("protocol").reindex(prots)
        ax[0].bar(np.arange(3) + (i - 2.5) * w, 100 * s.mean_far, w, color=M_COL[m], label=m)
        ax[1].bar(np.arange(3) + (i - 2.5) * w, 100 * s.worst_far, w, color=M_COL[m])
    for a, t in zip(ax, ("(a) Mean achieved FAR", "(b) Worst target FAR")):
        a.axhline(100 * ALPHA, color="r", ls="--", lw=.8); a.set_xticks(range(3)); a.set_xticklabels(
            ["Leave-cell-out", "Leave-regime-out", "Commissioning→late life"], fontsize=7); a.set_title(t)
        a.set_yscale("log")
    ax[0].set_ylabel("FAR (%)"); ax[0].legend(frameon=False, ncol=2, fontsize=6)
    save(fig, F / "F3_3_transfer_protocols")

    # F3.4 detection & asymmetry
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.8))
    for m in METHODS:
        for s, ls in ((1, "-"), (-1, "--")):
            q = det[(det.method == m) & (det.kind == "step") & (det.sign == s)].sort_values("mag")
            ax[0].plot(q.mag, q.det_signed, ls, marker="o", ms=2.5, color=M_COL[m], label=m if s == 1 else None)
            ax[1].plot(q.mag, q.det_cusum, ls, marker="o", ms=2.5, color=M_COL[m])
    ax[0].set(xlabel="Step magnitude (pp)", ylabel="Detection probability", title="(a) Signed static (— +, - - −)")
    ax[1].set(xlabel="Step magnitude (pp)", title="(b) CUSUM")
    ax[0].legend(frameon=False, fontsize=6)
    a2 = asym.xs(2.0, level="mag").reindex(METHODS)
    ax[2].bar(range(len(METHODS)), a2.abs_asymmetry, color=[M_COL[m] for m in METHODS])
    ax[2].set_xticks(range(len(METHODS))); ax[2].set_xticklabels(METHODS, rotation=30)
    ax[2].set(ylabel="|P(+) − P(−)|", title="(c) Sign asymmetry, 2 pp step")
    fig.tight_layout(w_pad=1.5)
    save(fig, F / "F3_4_detection_and_asymmetry")

    # F3.5 residual bias after centring
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for a, m in zip(ax, ("GQ", "BC")):
        for c, g in bias[bias.method == m].groupby("cell"):
            a.plot(10 * g.zb + 5, g.mean_centred, "o-", ms=2.5, color=CELL_COLORS[c], label=c)
        a.axhline(0, color="k", lw=.6); a.set(xlabel="Twin SOC (%)", title=f"({'a' if m=='GQ' else 'b'}) {m}: r − centre")
    ax[0].set_ylabel("Mean centred residual (pp)"); ax[0].legend(frameon=False, ncol=2, fontsize=6)
    save(fig, F / "F3_5_bias_removed_by_bc")

    # F3.6 poisoning
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for m in ("BC", "BC+OBT", "BC+ACQ"):
        for s, ls in ((1, "-"), (-1, "--")):
            pq = poison[(poison.method == m) & (poison.sign == s)]
            edges = [-1, 0, 2, 5, 10, 20, 40]; mids = [0, 1.5, 4, 8, 15.5, 30.5]
            q = pq.groupby(pd.cut(pq.ep_since, edges), observed=False).detected.mean()
            ax.plot(mids, q.values, ls, marker="o", ms=3, color=M_COL[m], label=f"{m} ({'+' if s > 0 else '−'}2 pp)")
    ax.set(xlabel="Episodes since persistent attack began", ylabel="Episode detection probability",
           title="Online bias tracking learns a persistent attack")
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, F / "F3_6_poisoning_stress")


def figs_only():
    style(); out = out_dir(3); T = out / "tables"
    clean = pd.read_csv(T / "T3_1_clean_far_by_cell.csv"); sweep = pd.read_csv(T / "T3_2_alpha_sweep.csv")
    summ = pd.read_csv(T / "T3_5_far_summary.csv"); det = pd.read_csv(T / "T3_6_detection_loco.csv")
    asym = pd.read_csv(T / "T3_7_sign_asymmetry.csv").set_index(["method", "mag"])
    asym.columns = [int(c) if c.lstrip("-").isdigit() else c for c in asym.columns]
    bias = pd.read_csv(T / "T3_3_residual_bias_after_centring.csv"); poison = pd.read_csv(T / "T3_4_poisoning_stress.csv")
    figs(clean, sweep, summ, det, asym, bias, poison, out)


if __name__ == "__main__":
    figs_only() if "--figs-only" in sys.argv else main()
