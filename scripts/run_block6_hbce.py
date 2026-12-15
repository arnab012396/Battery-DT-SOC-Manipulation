"""BLOCK F (block6 in code) - Hierarchical bias-corrected e-detector (HBC-e): conditional-validity sequential
detection with a theoretical ARL reference under conditional e-validity; empirical transfer is not guaranteed.

Methods compared (all on the same 10-s residual streams, all fitted on source units only, except the
commissioning offset which uses the first 2 h of the *target* unit, excluded from every evaluation):
    GQ-CUSUM    two-sided CUSUM on (r - m_src)/s_src, threshold fitted on source to a false-alarm event rate
    BC-CUSUM    the same on the BC score u = (r - mu_hat(x))/s_hat(x)
    HBC-CUSUM   the same on u - b_hat (hierarchical commissioning offset)
    BC-e        e-detector on BC block statistics (no offset)
    HBC-e       e-detector on u - b_hat  (proposed)
    HBC-e+T     HBC-e with the capped offset tracker (poisoning study only)
Protocols   LOCO (NASA, 5 cells), LORO-T (Panasonic, 7 regimes), NASA->PAN, PAN->NASA.

    python scripts/run_block6_hbce.py              # ~10 min (needs Blocks A and E outputs)
    python scripts/run_block6_hbce.py --figs-only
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

from socdt import edetect as ed
from socdt.attacks import make_attack
from socdt.calibration import FEATURES, Calibrator, add_features
from socdt.common import load_config, out_dir, processed_dir, save, style, write_json

ALPHA = 0.01
C_GRID = (10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
C_MAIN = 100.0
DUR = 120                       # 20-min attacks
MAGS = (1.0, 2.0, 3.0, 5.0)
KINDS = ("step", "ramp")
N_EP_TRIAL = 40
N_ONSET = 2
K_CUSUM = 0.5
TRACKERS = {"HBC-e+T(0.2,0.10)": (0.2, 0.10), "HBC-e+T(0.05,0.02)": (0.05, 0.02)}
SLOPES_PP_H = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
CONST_PP = (0.5, 1.0, 2.0)
M_COL = {"GQ-CUSUM": "#666666", "BC-CUSUM": "#d95f02", "HBC-CUSUM": "#e6ab02", "BC-e": "#7570b3",
         "HBC-e": "#1b9e77"}
SEQ_METHODS = ("GQ-CUSUM", "BC-CUSUM", "HBC-CUSUM", "BC-e", "HBC-e")


# ====================================================================== data
def sorted_features(d):
    # Sort before constructing the EWMA; use chronological episode metadata.
    time_col = "t_start" if "t_start" in d else "age_days"
    d = d.sort_values(["cell", time_col, "episode_id", "k"]).reset_index(drop=True)
    if d.duplicated(["cell", "episode_id", "k"]).any() or not np.isfinite(d.r_pp).all():
        raise ValueError("Duplicate keys or non-finite residuals")
    return add_features(d)


def load(pdir):
    n = sorted_features(pd.read_parquet(pdir / "twin_loco.parquet"))
    e = sorted_features(pd.read_parquet(pdir / "ext_twin.parquet"))
    if set(n.cell) != {"RW1", "RW4", "RW5", "RW6", "RW8"} or len(n) != 341978:
        raise ValueError("Unexpected NASA V3 cohort")
    if e.cell.nunique() != 7 or len(e) != 53178:
        raise ValueError("Unexpected Panasonic V3 cohort")
    return n, e


def nested_source(tw, target, folder):
    keys = ["cell", "episode_id", "k"]
    expected = tw.loc[tw.cell != target, keys]
    d = pd.read_parquet(folder / f"source_excluding_{target}.parquet")
    if (len(d) != len(expected) or d.duplicated(keys).any()
            or set(d.cell) != set(tw.cell) - {target}
            or len(expected.merge(d[keys], on=keys, validate="one_to_one")) != len(expected)):
        raise ValueError(f"Invalid nested source residuals for {target}")
    return sorted_features(d)


def ordered(d):
    """Units in sorted-name order (the order Calibrator's cross-fitted u_src follows), chronological within."""
    return pd.concat([d[d.cell == c] for c in sorted(d.cell.unique())], ignore_index=True)


class Unit:
    """Per-unit episode structure, commissioning split and block means for one score stream."""

    def __init__(self, df_unit, u, sc):
        self.name = df_unit.cell.iat[0]
        st, en = ed.episode_slices(df_unit.episode_id.to_numpy())
        self.st, self.en = st, en
        self.eps = df_unit.episode_id.to_numpy()[st]
        comm = ed.commissioning_mask(self.eps, en - st)
        self.is_comm = np.array([e in comm for e in self.eps])
        self.u, self.sc = u, sc
        self.z_rep = df_unit.z_rep.to_numpy()

    def ep_means_comm(self):
        return np.array([self.u[a:b].mean() for a, b, c in zip(self.st, self.en, self.is_comm) if c])

    def eval_idx(self):
        return [i for i in range(len(self.st)) if not self.is_comm[i]]

    def hours_eval(self):
        return sum(self.en[i] - self.st[i] for i in self.eval_idx()) * ed.DT_S / 3600

    def blocks(self, u=None, i=None):
        u = self.u if u is None else u
        idx = self.eval_idx() if i is None else [i]
        return [ed.block_means(u, self.st[j], self.en[j]) for j in idx]


def units_of(df, u, sc):
    """One Unit per cell/regime, in the (sorted-name) order of `df`."""
    out = []
    for c in pd.unique(df.cell):
        idx = np.flatnonzero((df.cell == c).to_numpy())
        out.append(Unit(df.iloc[idx], u[idx], sc[idx]))
    return out


# ====================================================================== per-protocol preparation
def prepare(src, tgt, seed):
    src = ordered(src); tgt = ordered(tgt)
    cal = Calibrator("BC", ALPHA, seed=seed).fit(src)
    u_bc_s = cal.u_src
    sd_s = np.maximum(cal.sd_model.predict(src[FEATURES]), 0.05)
    mu_t = cal.mu_model.predict(tgt[FEATURES]); sd_t = np.maximum(cal.sd_model.predict(tgt[FEATURES]), 0.05)
    u_bc_t = (tgt.r_pp.to_numpy() - mu_t) / sd_t
    m, s = float(src.r_pp.mean()), float(src.r_pp.std())
    S = dict(bc=units_of(src, u_bc_s, sd_s), gq=units_of(src, (src.r_pp.to_numpy() - m) / s, np.full(len(src), s)))
    T = dict(bc=units_of(tgt, u_bc_t, sd_t), gq=units_of(tgt, (tgt.r_pp.to_numpy() - m) / s, np.full(len(tgt), s)))
    tau2, sig2 = ed.shrinkage_prior(u_bc_s, src.cell.to_numpy(), src.episode_id.to_numpy())
    for U in S["bc"] + T["bc"]:
        U.b_hat, U.w = ed.shrunk_offset(U.ep_means_comm(), tau2, sig2)
    # references (source, evaluation episodes, same pipeline as the target)
    ref = {}
    for name, off in (("BC-e", False), ("HBC-e", True)):
        blocks, segs = [], []
        for U in S["bc"]:
            for bm, _ in U.blocks():
                x = bm - (U.b_hat if off else 0.0)
                blocks.append(x)
                segs += [x[j:j + ed.N0_SEG] for j in range(0, len(x), ed.N0_SEG) if len(x[j:j + ed.N0_SEG]) == ed.N0_SEG]
        ref[name] = (np.sort(np.concatenate(blocks)), segs)
    return dict(S=S, T=T, ref=ref, tau2=tau2, sig2=sig2)


def cusum_stream(units, offset=False):
    us, st, en, owner = [], [], [], []
    pos = 0
    for k, U in enumerate(units):
        for i in U.eval_idx():
            a, b = U.st[i], U.en[i]
            us.append(U.u[a:b] - (U.b_hat if offset else 0.0)); st.append(pos); pos += b - a; en.append(pos); owner.append(k)
    return np.concatenate(us), np.array(st), np.array(en), np.array(owner)


def seg_per_hour(units):
    n_seg = sum(sum(int(np.ceil(len(bm) / ed.N0_SEG)) for bm, _ in U.blocks()) for U in units)
    return n_seg / sum(U.hours_eval() for U in units)


# ====================================================================== evaluation
def evaluate(pname, fold, P, seed):
    S, T, ref = P["S"], P["T"], P["ref"]
    clean_rows, trial_rows, diag_rows = [], [], []
    sph_src = seg_per_hour(S["bc"])
    # ---------- CUSUM baselines: thresholds per design rate, fitted on source
    cus = {}
    for meth, key, off in (("GQ-CUSUM", "gq", False), ("BC-CUSUM", "bc", False), ("HBC-CUSUM", "bc", True)):
        us, st, en, _ = cusum_stream(S[key], off)
        hs = {c: ed.fit_cusum_rate(us, st, en, 2 * sph_src / c, K_CUSUM) for c in C_GRID}
        cus[meth] = (key, off, hs)
    # ---------- clean runs on the target
    clean_state = {}
    for k, (Ub, Ug) in enumerate(zip(T["bc"], T["gq"])):
        hrs = Ub.hours_eval()
        sph = seg_per_hour([Ub])
        for meth, (key, off, hs) in cus.items():
            U = Ub if key == "bc" else Ug
            us, st, en, _ = cusum_stream([U], off)
            for c, h in hs.items():
                n_al = int(ed.cusum_events(us, st, en, K_CUSUM, h).sum())
                clean_rows.append(dict(protocol=pname, fold=fold, method=meth, c=c, target=U.name, events=n_al,
                                       hours=hrs, rate_100h=100 * n_al / hrs, bound_100h=100 * 2 * sph_src / c))
        for meth in ("BC-e", "HBC-e"):
            R = ref[meth][0]; b0 = Ub.b_hat if meth == "HBC-e" else 0.0
            raw = [bm for bm, _ in Ub.blocks()]
            for c in C_GRID:
                al, states = ed.run_unit(raw, R, c, b0=b0)
                n_al = int(sum(a.sum() for a in al))
                clean_rows.append(dict(protocol=pname, fold=fold, method=meth, c=c, target=Ub.name, events=n_al,
                                       hours=hrs, rate_100h=100 * n_al / hrs, bound_100h=100 * 2 * sph / c))
                clean_state[(meth, k, c)] = (al, states)
            # dependence diagnostic: lag-1 correlation of successive segment log-e (upper side), c irrelevant
            loge = []
            for bm in raw:
                pu, _ = ed.conformal_p(bm - b0, R)
                e = ed.mixture_e(pu)
                loge += [np.log(e[j:j + ed.N0_SEG].sum() / ed.N0_SEG) for j in range(0, len(e), ed.N0_SEG)]
            loge = np.array(loge)
            diag_rows.append(dict(protocol=pname, fold=fold, method=meth, target=Ub.name, n_segments=len(loge),
                                  lag1_corr_log_e=float(np.corrcoef(loge[:-1], loge[1:])[0, 1]) if len(loge) > 3 else np.nan,
                                  mean_log_e=float(loge.mean()), b_hat=Ub.b_hat if meth == "HBC-e" else 0.0,
                                  shrink_w=Ub.w if meth == "HBC-e" else 0.0))
    # ---------- attack trials (paired across methods and thresholds)
    for k, (Ub, Ug) in enumerate(zip(T["bc"], T["gq"])):
        ev = Ub.eval_idx()
        rng = np.random.default_rng(zlib.crc32(f"{pname}|{fold}|{Ub.name}".encode()))
        long_ = [j for j, i in enumerate(ev) if Ub.en[i] - Ub.st[i] >= DUR + 2 * ed.W_BLOCK]
        pick = rng.choice(long_, size=min(N_EP_TRIAL, len(long_)), replace=False) if long_ else []
        for j in pick:
            i = ev[j]; a, b = Ub.st[i], Ub.en[i]; n = b - a
            for o in range(N_ONSET):
                k0 = int(rng.integers(ed.W_BLOCK, n - DUR))
                win = (k0, k0 + DUR + ed.W_BLOCK)
                for kind in KINDS:
                    for mag in MAGS:
                        for sign in (-1, 1):
                            att = make_attack(kind, n, k0, DUR, mag, sign, z_rep=Ub.z_rep[a:b])
                            # CUSUM methods (reset per episode)
                            for meth, (key, off, hs) in cus.items():
                                U = Ub if key == "bc" else Ug
                                u0 = U.u[a:b] - (U.b_hat if off else 0.0)
                                ua = u0 + att / U.sc[a:b]
                                st0, en0 = np.array([0]), np.array([n])
                                for c, h in hs.items():
                                    c_cl = ed.cusum_events(u0, st0, en0, K_CUSUM, h)
                                    c_at = ed.cusum_events(ua, st0, en0, K_CUSUM, h)
                                    hit = np.flatnonzero(c_at[win[0]:win[1]] & ~c_cl[win[0]:win[1]])
                                    trial_rows.append((pname, fold, meth, c, Ub.name, kind, mag, sign, int(len(hit) > 0),
                                                       float(hit[0] * ed.DT_S / 60) if len(hit) else np.nan))
                            # e-detectors (start from the clean state at this episode)
                            ua = Ub.u[a:b] + att / Ub.sc[a:b]
                            bm_a, ends_rel = ed.block_means(ua, 0, n)
                            for meth in ("BC-e", "HBC-e"):
                                R = ref[meth][0]; b0 = Ub.b_hat if meth == "HBC-e" else 0.0
                                for c in C_GRID:
                                    al_c, states = clean_state[(meth, k, c)]
                                    al_a, _ = ed.run_unit([bm_a], R, c, b0=b0, state=states[j])
                                    inwin = (ends_rel >= win[0]) & (ends_rel < win[1])
                                    hit = np.flatnonzero(al_a[0] & ~al_c[j] & inwin)
                                    trial_rows.append((pname, fold, meth, c, Ub.name, kind, mag, sign, int(len(hit) > 0),
                                                       float((ends_rel[hit[0]] - k0) * ed.DT_S / 60) if len(hit) else np.nan))
    return clean_rows, trial_rows, diag_rows, cus


def _first_alarm_h(al_eps, lens, j0):
    """Hours from the start of episode j0 to the first alarm at or after it (inf if none)."""
    hrs = 0.0
    for jj in range(j0, len(al_eps)):
        a = al_eps[jj]
        hit = np.flatnonzero(a)
        if len(hit):
            return hrs + (hit[0] + 1) / len(a) * lens[jj] * ed.DT_S / 3600
        hrs += lens[jj] * ed.DT_S / 3600
    return np.inf


def campaigns(pname, fold, P, cus, units_to_run):
    """Persistent campaigns from 30 % of each target unit's evaluation hours onward.
    ramp:  r += slope * t  (t = hours of operation since the start; tests the poisoning-budget proposition)
    const: r += m          (tests cross-episode accumulation against per-episode CUSUM)
    A campaign counts as detected only if the first alarm after its start precedes the clean run's first alarm
    after the same start (so shifted ordinary false alarms are not credited as detections)."""
    R, segs = P["ref"]["HBC-e"]
    d_star = ed.detectable_offset(segs, R)
    rows = []
    for Ub, Ug in zip(P["T"]["bc"], P["T"]["gq"]):
        if Ub.name not in units_to_run:
            continue
        ev = Ub.eval_idx()
        lens = np.array([Ub.en[i] - Ub.st[i] for i in ev])
        cum = np.cumsum(lens); j0 = int(np.searchsorted(cum, 0.3 * cum[-1]))
        horizon = float(lens[j0:].sum() * ed.DT_S / 3600)
        sc_med = float(np.median(Ub.sc)); sph = seg_per_hour([Ub])
        specs = [("ramp", v) for v in SLOPES_PP_H] + [("const", v) for v in CONST_PP]
        for kind, val in specs:
            add = {}
            t_c = 0.0
            for jj, i in enumerate(ev):
                if jj >= j0:
                    n = Ub.en[i] - Ub.st[i]
                    tt = t_c + np.arange(n) * ed.DT_S / 3600
                    add[i] = val * tt if kind == "ramp" else np.full(n, val)
                    t_c = tt[-1] + ed.DT_S / 3600
            methods = [("HBC-e", None, "bc", True), ("BC-e", None, "bc", False)]
            if kind == "ramp":
                methods += [(m, trk, "bc", True) for m, trk in TRACKERS.items()]
            methods += [(m, None, key, off) for m, (key, off, hs) in cus.items()]
            for meth, trk, key, off in methods:
                U = Ub if key == "bc" else Ug
                if meth in cus:
                    h = cus[meth][2][C_MAIN]
                    res = []
                    for attacked in (False, True):
                        al = []
                        for jj, i in enumerate(ev):
                            a, b = U.st[i], U.en[i]
                            x = U.u[a:b] - (U.b_hat if off else 0.0)
                            if attacked and i in add:
                                x = x + add[i] / U.sc[a:b]
                            al.append(ed.cusum_events(x, np.array([0]), np.array([b - a]), K_CUSUM, h))
                        res.append(_first_alarm_h(al, lens, j0))
                else:
                    Rm = P["ref"][meth.split("+")[0] if meth.startswith("HBC-e") else meth][0]
                    b0 = U.b_hat if off else 0.0
                    res = []
                    for attacked in (False, True):
                        raw = []
                        for i in ev:
                            a, b = U.st[i], U.en[i]
                            x = U.u[a:b] + (add[i] / U.sc[a:b] if attacked and i in add else 0.0)
                            raw.append(ed.block_means(x, 0, b - a)[0])
                        al, _ = ed.run_unit(raw, Rm, C_MAIN, b0=b0, track=trk)
                        res.append(_first_alarm_h(al, lens, j0))
                t_cl, t_at = res
                lam, gam = trk if trk else (0.0, 0.0)
                s_star = ed.poisoning_budget(d_star, lam, gam)
                rows.append(dict(protocol=pname, fold=fold, target=Ub.name, method=meth, kind=kind, value=val,
                                 detected=int(t_at < t_cl and np.isfinite(t_at)), hours_to_alarm=t_at,
                                 hours_to_clean_alarm=t_cl, horizon_h=horizon, delta_star_u=d_star,
                                 sc_median_pp=sc_med, seg_per_h=sph, s_star_u_per_seg=s_star,
                                 s_star_pp_h=s_star * sc_med * sph if trk else np.nan,
                                 predicted_static_h=(d_star * sc_med / val) if kind == "ramp" else np.nan))
    return rows


# ====================================================================== synthetic check of Proposition F2
def synthetic_budget(seed, n_seg=400, reps=60, c=1000.0):
    """Controlled check where the proposition's assumptions hold (iid null blocks, exact reference):
    ramp of slope s (score units per segment) on top of N(0,1) blocks; detection within n_seg segments."""
    rng = np.random.default_rng(seed)
    ref = np.sort(rng.normal(size=40000))
    segs = [rng.normal(size=ed.N0_SEG) for _ in range(2000)]
    d_star = ed.detectable_offset(segs, ref)
    rows = []
    for name, trk in [("static (no tracking)", None)] + list(TRACKERS.items()):
        lam, gam = trk if trk else (0.0, 0.0)
        s_star = ed.poisoning_budget(d_star, lam, gam)
        ref_s = s_star if trk else 0.02
        for ratio in (0.25, 0.5, 0.8, 1.25, 2.0, 4.0):
            s = ratio * ref_s
            det = []
            for r in range(reps):
                eps = [rng.normal(size=ed.N0_SEG) + s * (j + np.arange(ed.N0_SEG) / ed.N0_SEG) for j in range(n_seg)]
                al, _ = ed.run_unit(eps, ref, c, b0=0.0, track=trk)
                det.append(int(any(a.any() for a in al)))
            rows.append(dict(detector=name, lam=lam, gamma=gam, delta_star=d_star, s_star=s_star,
                             slope_per_seg=s, ratio_to_s_star=ratio if trk else np.nan, detected=float(np.mean(det))))
    return pd.DataFrame(rows)


# ====================================================================== figures
def figs(out, pdir):
    style()
    clean = pd.read_csv(out / "tables" / "T6_1_clean_false_alarms.csv")
    trials = pd.read_parquet(pdir / "block6_trials.parquet")
    pois = pd.read_csv(out / "tables" / "T6_4_campaigns.csv")
    diag = pd.read_csv(out / "tables" / "T6_5_dependence_diagnostics.csv")
    prots = [p for p in ("LOCO", "LORO-T", "NASA->PAN", "PAN->NASA") if p in set(clean.protocol)]

    # F6_1 null calibration: realised vs conditional reference / design false-alarm rate
    fig, ax = plt.subplots(1, len(prots), figsize=(4.3 * len(prots), 4), sharey=True)
    for k, p in enumerate(prots):
        g = clean[clean.protocol == p].groupby(["method", "c"]).agg(rate=("events", "sum"), hrs=("hours", "sum"),
                                                                   bound=("bound_100h", "mean")).reset_index()
        g["rate"] = 100 * g.rate / g.hrs
        for m in SEQ_METHODS:
            h = g[g.method == m].sort_values("c")
            ax[k].plot(h.bound, np.maximum(h.rate, 0.05), "o-", color=M_COL[m], label=m, ms=4)
        lim = [g.bound.min() * .5, g.bound.max() * 2]
        ax[k].plot(lim, lim, "k--", lw=.8)
        ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].set_title(p)
        ax[k].set_xlabel("design / conditional reference rate (per 100 h)")
    ax[0].set_ylabel("realised false-alarm events per 100 h (target)"); ax[0].legend(fontsize=7)
    save(fig, out / "figures" / "F6_1_null_calibration")

    # F6_2 power vs realised false-alarm rate (2 and 3 pp)
    fig, ax = plt.subplots(2, len(prots), figsize=(4.3 * len(prots), 7), sharex="col")
    for k, p in enumerate(prots):
        g = clean[clean.protocol == p].groupby(["method", "c"]).agg(ev=("events", "sum"), hrs=("hours", "sum")).reset_index()
        g["rate"] = 100 * g.ev / g.hrs
        for r, mag in enumerate((2.0, 3.0)):
            d = trials[(trials.protocol == p) & (trials.mag == mag)].groupby(["method", "c"]).detected.mean().reset_index()
            d = d.merge(g, on=["method", "c"])
            for m in SEQ_METHODS:
                h = d[d.method == m].sort_values("rate")
                ax[r, k].plot(np.maximum(h.rate, 0.05), h.detected, "o-", color=M_COL[m], label=m, ms=4)
            ax[r, k].set_xscale("log"); ax[r, k].set_title(f"{p}: {mag:g} pp, 20 min")
            ax[r, k].set_ylim(-.02, 1.02)
        ax[1, k].set_xlabel("realised false-alarm events per 100 h")
    ax[0, 0].set_ylabel("detection probability"); ax[1, 0].set_ylabel("detection probability")
    ax[0, 0].legend(fontsize=7)
    save(fig, out / "figures" / "F6_2_power_vs_false_alarms")

    # F6_3 persistent campaigns: (a) ramps vs the poisoning budget, (b) constant offsets vs per-episode CUSUM
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    rp = pois[pois.kind == "ramp"]
    cols = {"HBC-e": "#1b9e77", "HBC-e+T(0.2,0.10)": "#d95f02", "HBC-e+T(0.05,0.02)": "#7570b3"}
    for k, p in enumerate(("LOCO", "LORO-T")):
        g = rp[(rp.protocol == p) & rp.method.isin(cols)].groupby(["method", "value"]).agg(
            det=("detected", "mean"), sstar=("s_star_pp_h", "median")).reset_index()
        for m, h in g.groupby("method"):
            ax[k].plot(h.value, h.det, "o-", color=cols[m], label=m)
            if m != "HBC-e":
                ax[k].axvline(h.sstar.iloc[0], color=cols[m], ls=":", lw=1.2)
        ax[k].set_xscale("log"); ax[k].set_ylim(-.03, 1.03)
        ax[k].set_xlabel("ramp slope (pp per hour of operation)"); ax[k].set_title(f"({'ab'[k]}) {p}: ramps (dotted: predicted s*)")
    ax[0].set_ylabel("campaign detected before a clean alarm"); ax[0].legend(fontsize=7)
    cp = pois[pois.kind == "const"].groupby(["protocol", "method", "value"]).detected.mean().reset_index()
    meths = [m for m in SEQ_METHODS if m in set(cp.method)]
    x = np.arange(len(CONST_PP) * 2)
    wdt = 0.8 / len(meths)
    for j, m in enumerate(meths):
        v = [cp[(cp.protocol == p) & (cp.method == m) & (cp.value == c_)].detected.mean() for p in ("LOCO", "LORO-T") for c_ in CONST_PP]
        ax[2].bar(x + (j - len(meths) / 2 + .5) * wdt, v, wdt, color=M_COL[m], label=m)
    ax[2].set_xticks(x); ax[2].set_xticklabels([f"{p}\n{c_:g} pp" for p in ("LOCO", "LORO-T") for c_ in CONST_PP], fontsize=7)
    ax[2].set_ylabel("detected"); ax[2].set_title("(c) Constant-offset campaigns (c = 100)"); ax[2].legend(fontsize=6.5)
    save(fig, out / "figures" / "F6_3_campaigns_and_poisoning_budget")

    # F6_5 synthetic check of the poisoning budget
    syn = pd.read_csv(out / "tables" / "T6_7_synthetic_budget_check.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for m, g in syn[syn.detector != "static (no tracking)"].groupby("detector"):
        ax.plot(g.ratio_to_s_star, g.detected, "o-", label=f"{m}  (s* = {g.s_star.iloc[0]:.3f})")
    st_ = syn[syn.detector == "static (no tracking)"]
    ax.axvline(1, color="k", ls="--", lw=.8)
    ax.set_xscale("log"); ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"]); ax.minorticks_off()
    ax.set_xlabel("ramp slope / predicted budget s*"); ax.set_ylabel("detected within 400 segments")
    ax.set_title(f"Proposition F2 (iid null); static detector: {st_.detected.min():.2f}–{st_.detected.max():.2f}", fontsize=9)
    ax.legend(fontsize=7)
    save(fig, out / "figures" / "F6_5_synthetic_budget_check")

    # F6_4 dependence diagnostics and shrinkage
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    d = diag[diag.method == "HBC-e"]
    for j, p in enumerate(prots):
        v = d[d.protocol == p].lag1_corr_log_e.dropna()
        ax[0].scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-.12, .12, len(v)), v, s=18, color="#1b9e77")
        ax[0].plot([j - .25, j + .25], [v.mean()] * 2, "k", lw=2)
    ax[0].axhline(0, color="grey", lw=.8)
    ax[0].set_xticks(range(len(prots))); ax[0].set_xticklabels(prots, fontsize=8)
    ax[0].set_ylabel("lag-1 corr. of segment log-e (clean)"); ax[0].set_title("(a) Residual dependence between segments")
    for j, p in enumerate(prots):
        v = d[d.protocol == p]
        ax[1].scatter(v.shrink_w, v.b_hat, s=22, label=p)
    ax[1].axhline(0, color="grey", lw=.8)
    ax[1].set_xlabel("shrinkage weight w"); ax[1].set_ylabel("commissioning offset b̂ (score units)")
    ax[1].set_title("(b) Hierarchical offsets"); ax[1].legend(fontsize=7)
    save(fig, out / "figures" / "F6_4_dependence_and_offsets")
    plt.close("all")


# ====================================================================== main
def main():
    if "--figs-only" in sys.argv:
        figs(out_dir(6), processed_dir()); return
    cfg = load_config(); style()
    out = out_dir(6); pdir = processed_dir()
    if pdir.name != "processed_audit_v3":
        raise SystemExit("Set BESS_RUN_LABEL=audit_v3 before running Block F")
    seed = cfg["study"]["seed"] + 6
    t0 = time.time()
    nasa, pan = load(pdir)
    folds = [("LOCO", c, None, nasa[nasa.cell == c]) for c in sorted(nasa.cell.unique())]
    folds += [("LORO-T", r, None, pan[pan.cell == r]) for r in sorted(pan.cell.unique())]
    folds += [("NASA->PAN", "all", nasa, pan), ("PAN->NASA", "all", pan, nasa)]
    clean, trials, diag, pois, prior = [], [], [], [], []
    for pname, fold, src, tgt in folds:
        if pname == "LOCO":
            src = nested_source(nasa, fold, pdir / "nested_loco")
        elif pname == "LORO-T":
            src = nested_source(pan, fold, pdir / "ext_nested_loro")
        print(f"Starting {pname}/{fold}: {len(src)} source, {len(tgt)} target samples", flush=True)
        P = prepare(src, tgt, seed)
        prior.append(dict(protocol=pname, fold=fold, tau2=P["tau2"], sig2=P["sig2"],
                          delta_star_u=ed.detectable_offset(P["ref"]["HBC-e"][1], P["ref"]["HBC-e"][0])))
        c, t, d, cus = evaluate(pname, fold, P, seed)
        clean += c; trials += t; diag += d
        if pname in ("LOCO", "LORO-T"):
            pois += campaigns(pname, fold, P, cus, units_to_run={"RW4", "RW5", "RW6"} | set(pan.cell.unique()))
        print(f"{pname}/{fold}: {time.time()-t0:.0f}s", flush=True)

    clean = pd.DataFrame(clean); clean.to_csv(out / "tables" / "T6_1_clean_false_alarms.csv", index=False)
    trials = pd.DataFrame(trials, columns=["protocol", "fold", "method", "c", "target", "kind", "mag", "sign",
                                           "detected", "delay_min"])
    trials.to_parquet(pdir / "block6_trials.parquet", index=False)
    pois = pd.DataFrame(pois); pois.to_csv(out / "tables" / "T6_4_campaigns.csv", index=False)
    diag = pd.DataFrame(diag); diag.to_csv(out / "tables" / "T6_5_dependence_diagnostics.csv", index=False)
    prior = pd.DataFrame(prior); prior.to_csv(out / "tables" / "T6_6_priors_and_detectable_offset.csv", index=False)
    syn = synthetic_budget(seed); syn.to_csv(out / "tables" / "T6_7_synthetic_budget_check.csv", index=False)
    print(syn.round(3).to_string())

    # ---------- summaries at the main threshold
    cm = clean[clean.c == C_MAIN].copy()
    cal = (cm.groupby(["protocol", "method"])
             .apply(lambda g: pd.Series(dict(rate_100h_pooled=100 * g.events.sum() / g.hours.sum(),
                                             worst_target_100h=g.rate_100h.max(),
                                             bound_100h=np.average(g.bound_100h, weights=g.hours),
                                             targets_within_bound=int((g.rate_100h <= g.bound_100h + 1e-9).sum()),
                                             n_targets=len(g))), include_groups=False).reset_index())
    cal.to_csv(out / "tables" / "T6_2_null_calibration_main.csv", index=False)
    tm = trials[trials.c == C_MAIN]
    det = (tm.groupby(["protocol", "method", "mag", "target"]).agg(p=("detected", "mean"), d=("delay_min", "median"))
             .groupby(["protocol", "method", "mag"]).agg(detection=("p", "mean"), median_delay_min=("d", "median"))
             .reset_index())
    det.to_csv(out / "tables" / "T6_3_detection_main.csv", index=False)
    summary = dict(
                   calibration_protocol="nested LOCO and nested LORO-T; cross-dataset frozen source calibration with target commissioning where specified",
                   eligible_cells=sorted(nasa.cell.unique()), physical_panasonic_cells=1,
                   validity_note="Marginal source-rank validity and conditional segment e-validity are assumptions, not established by this replay. The legacy bound_100h field is a nominal conditional/design reference, not an unconditional finite-horizon guarantee. Repeated alarm resets and partial segments are empirical implementation choices.",
                   poisoning_note="Source-estimated growth crossing and capped-tracker drift budget are conditional long-run approximations, not deterministic finite-horizon bounds.",
                   c_main=C_MAIN, null_calibration=cal.to_dict("records"),
                   detection=det.to_dict("records"), priors=prior.to_dict("records"),
                   dependence=diag.groupby(["protocol", "method"]).lag1_corr_log_e.mean().round(4)
                   .reset_index().to_dict("records"),
                   campaigns=pois.groupby(["protocol", "method", "kind", "value"])[["detected", "s_star_pp_h"]].mean()
                   .reset_index().to_dict("records"),
                   synthetic_budget=syn.to_dict("records"), runtime_s=round(time.time() - t0))
    write_json(summary, out / "summary.json")
    print(cal.round(3).to_string()); print(det[det.mag.isin([2.0, 3.0])].round(3).to_string())
    figs(out, pdir)
    print(f"Block F done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
