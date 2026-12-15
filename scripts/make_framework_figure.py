"""Draw the four-block methodology framework (Figure 1 of the paper) from what is implemented.

Every module listed here exists in the code: Block A = run_block1.py, B = run_block2.py,
C = run_block3.py, D = run_block4.py + run_block4_coordinated.py, E = run_block5_external.py,
F = run_block6_hbce.py.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from socdt.common import ROOT, save

SERIF = next((f for f in ("Liberation Serif", "Times New Roman", "TeX Gyre Termes", "DejaVu Serif")
              if any(f == x.name for x in font_manager.fontManager.ttflist)), "serif")
plt.rcParams.update({"font.family": SERIF, "mathtext.fontset": "stix"})

W, H = 1640, 960                       # canvas units (1 unit = 0.01 in)
TITLE = "Framework of the Study: Bias-Dependent Detectability and Calibration Transfer of Reported-SOC Manipulation"
FOOT = ("Scope: five eligible NASA randomized-usage LCO cells after corrected time QA (RW1, RW4, RW5, RW6, RW8) "
        "+ one external Panasonic NCA physical cell across seven regimes; audit_v3 replay results; simulated SOC reports and attacks.")

# (badge, title, light, mid, dark, goal, modules); a module is (title, bullets, ncols, tinted)
BLOCKS = [
    ("A", "Data Ingestion &\nDigital-Twin Synthesis", "#eaf2fc", "#cfe0f5", "#3a6ea5",
     "build retrospective reference, reported\nand twin SOC streams from real,\nageing cells.",
     [("NASA randomized-usage data", ["archives 2 & 3; five eligible cells", "RW7 excluded: cross-step time reversal",
                                      "10 s grid, integrated charge retained"], 1, False),
      ("Data QA & anchor validation", ["within- and cross-step time order", "temperature", "current sign", "CC-CV anchor (A1)",
                                       "voltage window", "per-cell closure audit"], 2, False),
      ("Capacity & ageing", ["reference capacity tests", "capacity available only after test completion",
                             "causal ageing covariate; offline source OCV"], 1, False),
      ("Reported-SOC surrogate (BMS)", ["gain error", "stale capacity", "offset error",
                                        "0.1 % quantisation"], 2, False),
      ("Battery model & state estimators", ["pseudo-OCV (0.04 A)", "EKF", "2-RC ECM, θ(f, z)", "Sage–Husa AEKF",
                                            "leave-one-cell-out", "1-RC, coulomb"], 2, False),
      ("Outputs", ["reported SOC  z_rep", "twin SOC  z_twin", "residual  r = 100(z_rep − z_twin)",
                   "episodes, SOH, features"], 1, True)]),
    ("B", "Attack Simulation &\nResidual-Based Detection", "#f4eefa", "#e2d4f0", "#6a4c93",
     "inject reported-SOC manipulation and\nquantify how the clean residual bias\nshapes its detectability.",
     [("Attack library (12)", ["step bias", "noise", "ramp", "replay", "slow drift", "freeze",
                               "pulse", "delay", "scale", "informed attacker"], 2, False),
      ("Residual diagnostics", ["bias μ(x), spread σ(x)", "ACF / Ljung–Box whiteness",
                                "Breusch–Pagan heteroskedasticity", "variance components, effective N"], 1, False),
      ("Detection methods (8)", ["|r| threshold", "EWMA", "signed bounds", "GLR", "χ² / NIS", "SPRT",
                                 "CUSUM", "Page–Hinkley"], 2, False),
      ("Detectability theory", ["P_D(a | x)  (eq. 4)", "MDA a±(x)  (eq. 5)", "asymmetry index AI  (eq. 6)",
                                "a_eff = a + Δμ  (eq. 7)"], 1, False),
      ("Detection outputs", ["alarms & scores", "first-alarm delay", "detection maps",
                             "theory vs data (R²)"], 2, True)]),
    ("C", "Calibration Transfer &\nRobustness Evaluation", "#edf7ed", "#d3ebd3", "#2e7d32",
     "test whether thresholds calibrated on\nsource cells keep their false-alarm rate\non a held-out target.",
     [("Evaluation protocols", ["leave-one-cell-out (LOCO)", "leave-regime-out (LORO)",
                                "commissioning → late life (COMM)", "source-only calibration"], 1, False),
      ("Calibration methods (7)", ["global quantile", "bias-corrected BC", "cell-weighted", "BC + online tracking",
                                   "Mondrian conformal", "BC + adaptive conformal", "shrinkage"], 2, False, 0.44),
      ("Transfer-aware controls", ["cross-fitted μ̂(x), ŝ(x)", "reported SOC never a feature",
                                   "α-sweep reliability", "poisoning stress test"], 1, False),
      ("Statistical analysis", ["matched-FAR oracle", "Holm correction", "cell bootstrap", "GEE logit",
                                "exact sign-flip test"], 2, False),
      ("Key transfer question", ["Does a threshold learned on source cells, regimes",
                                 "or early life keep its nominal false-alarm rate",
                                 "on a held-out target?"], 0, True)]),
    ("D", "Consequences, Sensitivity &\nReproducibility", "#fdf3e7", "#f6dfc2", "#c26a12",
     "translate detection into operational\nrisk, test twin design choices, and\npackage the study.",
     [("Performance metrics", ["achieved vs nominal FAR", "sign asymmetry", "worst-cell FAR", "detection delay",
                               "detection probability"], 2, False, 0.6),
      ("Consequence analysis", ["EMS reserve floor  z_min = 0.35", "energy at risk (kWh / MWh)",
                                "security–nuisance trade-off"], 1, False),
      ("Sensitivity & ablation", ["estimator ablation (EKF, AEKF, 1-RC, coulomb)", "coordinated current + SOC attack",
                                  "Latin hypercube GSA (N = 40), SRC ranking", "detection & FAR across SOH"], 1, False),
      ("Reproducibility package", ["YAML study config", "unit tests and nested calibration", "audit_v3 replay completed",
                                   "SHA-256 results manifest"], 2, False, 0.43),
      ("Research outputs", ["historical runs kept separate", "audit_v3 tables and figures",
                            "limitations & external validation"], 1, True)]),
]

LINE = 17          # bullet line height
HEAD = 27          # module title strip
PAD = 9


def module_height(bullets, ncols):
    rows = len(bullets) if ncols in (0, 1) else -(-len(bullets) // 2)
    return HEAD + PAD + rows * LINE + PAD - 2


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=8, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, p, q, lw=1.3, color="#222", style="-|>", ls="-", ms=10, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 linestyle=ls, zorder=z, shrinkA=0, shrinkB=0))


def main():
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # title band
    rbox(ax, 40, 14, W - 80, 46, "#e6e4f2", "none", r=10)
    ax.text(W / 2, 37, TITLE, ha="center", va="center", fontsize=19, fontweight="bold")

    x0, colw, gap = 40, 352, 44
    top, head_h, goal_h = 82, 64, 74
    mods_top = top + head_h + goal_h + 12
    # column height from the tallest stack
    min_gap = 22
    stack = [sum(module_height(m[1], m[2]) for m in mods) + min_gap * (len(mods) - 1)
             for *_, mods in BLOCKS]
    col_h = head_h + goal_h + 12 + max(stack) + 14
    anchors = {}

    for i, (badge, title, light, mid, dark, goal, mods) in enumerate(BLOCKS):
        x = x0 + i * (colw + gap)
        rbox(ax, x, top, colw, col_h, "white", dark, lw=1.8, r=6, z=1)
        # header
        rbox(ax, x, top, colw, head_h, mid, dark, lw=1.8, r=6, z=2)
        ax.add_patch(plt.Circle((x + 34, top + head_h / 2), 16, fc=dark, ec="white", lw=1.5, zorder=3))
        ax.text(x + 34, top + head_h / 2 + 1, badge, ha="center", va="center", color="white",
                fontsize=15, fontweight="bold", zorder=4)
        ax.text(x + colw / 2 + 20, top + head_h / 2, title, ha="center", va="center",
                fontsize=14, fontweight="bold", linespacing=1.05, zorder=4)
        # goal
        ax.add_patch(plt.Rectangle((x + 1, top + head_h), colw - 2, goal_h, fc=light, ec="none", zorder=2))
        ax.text(x + 14, top + head_h + goal_h / 2, "Goal: ", ha="left", va="center", fontsize=11,
                fontstyle="italic", fontweight="bold", zorder=3)
        ax.text(x + 60, top + head_h + goal_h / 2, goal, ha="left", va="center", fontsize=11,
                fontstyle="italic", linespacing=1.15, zorder=3)

        # modules, spread to fill the column
        hs = [module_height(m[1], m[2]) for m in mods]
        avail = top + col_h - 14 - mods_top
        g = (avail - sum(hs)) / (len(mods) - 1)
        mx, mw = x + 16, colw - 32
        y = mods_top
        for k, (m, h) in enumerate(zip(mods, hs)):
            mt, bullets, ncols, tint = m[:4]
            split = m[4] if len(m) > 4 else 0.5
            rbox(ax, mx, y, mw, h, mid if tint else "white", dark, lw=1.0, r=6, z=2)
            if not tint:
                ax.add_patch(FancyBboxPatch((mx + 0.6, y + 0.6), mw - 1.2, HEAD - 3,
                                            boxstyle="round,pad=0,rounding_size=6", fc=light, ec="none", zorder=2))
            ax.text(mx + 12, y + HEAD / 2 + 1, mt, ha="left", va="center", fontsize=12, fontweight="bold",
                    fontstyle="italic" if ncols == 0 else "normal", zorder=3)
            by = y + HEAD + PAD + LINE / 2 - 3
            if ncols == 0:
                for j, t in enumerate(bullets):
                    ax.text(mx + mw / 2, by + j * LINE, t, ha="center", va="center", fontsize=10,
                            fontstyle="italic", zorder=3)
            else:
                for j, t in enumerate(bullets):
                    c, r = (0, j) if ncols == 1 else (j % 2, j // 2)
                    bx = mx + 16 + c * (mw * split + 2)
                    ax.text(bx, by + r * LINE, "•", ha="left", va="center", fontsize=10, zorder=3)
                    ax.text(bx + 11, by + r * LINE, t, ha="left", va="center", fontsize=10, zorder=3)
            anchors[(badge, k)] = (mx, y, mw, h)
            if k < len(mods) - 1:
                arrow(ax, (mx + mw / 2, y + h + 2), (mx + mw / 2, y + h + g - 2), lw=1.4, ms=11)
            y += h + g

        # thick flow arrow to next block
        if i < 3:
            ax_ = x + colw + 6
            cy = top + head_h + goal_h / 2
            ax.add_patch(Polygon([(ax_, cy - 7), (ax_ + 16, cy - 7), (ax_ + 16, cy - 15), (ax_ + gap - 12, cy),
                                  (ax_ + 16, cy + 15), (ax_ + 16, cy + 7), (ax_, cy + 7)],
                                 closed=True, fc="black", ec="black", zorder=6))

    dot = dict(lw=1.6, color="#333", ls=(0, (1.5, 2.2)), ms=12)
    lab = dict(fontsize=10.5, fontstyle="italic", fontweight="bold", ha="center", va="center", zorder=7,
               bbox=dict(fc="white", ec="none", pad=1.5))

    # A outputs -> B residual diagnostics: residual evidence
    ox, oy, ow, oh = anchors[("A", 5)]
    rx, ry, rw, rh = anchors[("B", 1)]
    gx = x0 + colw + gap / 2
    arrow(ax, (ox + ow, oy + oh / 2), (gx, oy + oh / 2), style="-", **dot)
    arrow(ax, (gx, oy + oh / 2), (gx, ry + rh / 2), style="-", **dot)
    arrow(ax, (gx, ry + rh / 2), (rx, ry + rh / 2), **dot)
    ax.text(gx, (oy + ry + rh) / 2 + 40, "residual\nevidence", linespacing=1.0, **lab)

    # C calibration methods -> B detection outputs: threshold update
    cx, cy, cw, ch = anchors[("C", 1)]
    dx, dy, dw, dh = anchors[("B", 4)]
    gx2 = x0 + 2 * colw + gap * 1.5
    arrow(ax, (cx, cy + ch / 2), (gx2, cy + ch / 2), style="-", **dot)
    arrow(ax, (gx2, cy + ch / 2), (gx2, dy + dh / 2), style="-", **dot)
    arrow(ax, (gx2, dy + dh / 2), (dx + dw, dy + dh / 2), **dot)
    ax.text(gx2, dy - 26, "threshold update /\nrobustness feedback", linespacing=1.0, **lab)

    # D research outputs -> A: model refinement loop under the columns
    bot = top + col_h
    loop_y = bot + 30
    ux, uy, uw, uh = anchors[("D", 4)]
    sx = ux + uw / 2
    ax_a = x0 + 60
    arrow(ax, (sx, bot), (sx, loop_y), style="-", **dot)
    arrow(ax, (sx, loop_y), (ax_a, loop_y), style="-", **dot)
    arrow(ax, (ax_a, loop_y), (ax_a, bot + 2), **dot)
    ax.text(W / 2 - 120, loop_y - 1,
            "model refinement / parameter update  (GSA ranks OCV, RC dynamics, capacity, BMS gain)", **lab)

    # Blocks E and F: bands below the four columns
    def band(y0, letter, title, items, note, dark, mid, light):
        eh = 74
        rbox(ax, x0, y0, W - 2 * x0, eh, light, dark, lw=1.6, r=6, z=2)
        rbox(ax, x0, y0, 300, eh, mid, dark, lw=1.6, r=6, z=2)
        ax.add_patch(plt.Circle((x0 + 30, y0 + eh / 2), 16, fc=dark, ec="white", lw=1.5, zorder=3))
        ax.text(x0 + 30, y0 + eh / 2 + 1, letter, ha="center", va="center", color="white", fontsize=15,
                fontweight="bold", zorder=4)
        ax.text(x0 + 172, y0 + eh / 2, title, ha="center", va="center", fontsize=12.5, fontweight="bold",
                linespacing=1.05, zorder=4)
        cw_ = (W - 2 * x0 - 320) / 4
        for j, (l1, l2) in enumerate(items):
            bx = x0 + 318 + j * cw_
            for r_, t in enumerate((l1, l2)):
                ax.text(bx, y0 + eh / 2 - 10 + r_ * 20, "•", ha="left", va="center", fontsize=10, zorder=3)
                ax.text(bx + 11, y0 + eh / 2 - 10 + r_ * 20, t, ha="left", va="center", fontsize=10, zorder=3)
        ax.text(W - x0 - 8, y0 + 10, note, ha="right", va="center", fontsize=9, fontstyle="italic", color="#444",
                zorder=3)
        return y0 + eh

    ey = loop_y + 26
    ey_end = band(ey, "E", "External validation\n(other lab & chemistry)",
                  [["Panasonic 18650PF (NCA), UW-Madison", "5 temperatures (25 → −20 °C) + 2 drifting-T series"],
                   ["55 anchored drive cycles (US06, UDDS, ...)", "leave-one-temperature-out twin, θ(T, z)"],
                   ["replicates B–C: residual bias, eq. (4),", "transfer failure, BC calibration"],
                   ["cross-dataset transfer NASA ↔ Panasonic", "predictable-bias share of the clean residual"]],
                  "same code path as Blocks A–C", "#5b5b5b", "#e4e4e4", "#f3f3f3")
    fy_end = band(ey_end + 12, "F", "Sequential detection\n(HBC-e)",
                  [["BC score − hierarchical offset b̂", "5-min blocks → conformal p-values"],
                   ["mixture calibrator → e-values", "segment mean e-value (conditional validity)"],
                   ["e-CUSUM, conditional ARL reference", "no source-fitted threshold"],
                   ["null calibration vs CUSUM (4 protocols)", "conditional drift reference s* = min(γ, λδ*)"]],
                  "on NASA and Panasonic", "#8c510a", "#f0dfc4", "#fbf4ea")

    # legend
    ly = fy_end + 16
    lx, lw_, lh = 255, 1130, 46
    rbox(ax, lx, ly, lw_, lh, "white", "#555", lw=1.0, r=6, z=2)
    ax.add_patch(plt.Rectangle((lx + 1, ly + 1), 120, lh - 2, fc="#eeeeee", ec="none", zorder=2))
    ax.text(lx + 60, ly + lh / 2, "Legend", ha="center", va="center", fontsize=15, fontweight="bold", zorder=3)
    cyl = ly + lh / 2
    arrow(ax, (lx + 150, cyl), (lx + 210, cyl), lw=3, ms=18)
    ax.text(lx + 220, cyl, "= data / processing flow", va="center", fontsize=11)
    arrow(ax, (lx + 410, cyl), (lx + 470, cyl), **dot)
    ax.text(lx + 480, cyl, "= feedback / recalibration", va="center", fontsize=11)
    rbox(ax, lx + 680, cyl - 11, 58, 22, "white", "#888", lw=1.0, r=5, z=3)
    ax.text(lx + 746, cyl, "= module / function", va="center", fontsize=11)
    rbox(ax, lx + 900, cyl - 11, 58, 22, "#d7e5f6", "#888", lw=1.0, r=5, z=3)
    ax.text(lx + 966, cyl, "= evaluation or output", va="center", fontsize=11)

    # footer
    fy = ly + lh + 14
    rbox(ax, 40, fy, W - 80, 30, "#e6e4f2", "none", r=8)
    ax.text(W / 2, fy + 15, FOOT, ha="center", va="center", fontsize=11, fontstyle="italic")

    ax.set_ylim(fy + 40, 0)
    fig.set_size_inches(W / 100, (fy + 40) / 100)
    label = os.environ.get("BESS_RUN_LABEL", "audit_v3")
    figure_dir = ROOT / "results" / f"figures_{label}"
    figure_dir.mkdir(parents=True, exist_ok=True)
    save(fig, figure_dir / "F0_framework")
    plt.close(fig)


if __name__ == "__main__":
    main()
