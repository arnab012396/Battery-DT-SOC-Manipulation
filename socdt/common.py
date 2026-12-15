"""Shared paths, configuration and figure style."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "configs" / "study.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _effective_label(run_label: str | None) -> str | None:
    return run_label if run_label is not None else os.environ.get("BESS_RUN_LABEL")


def out_dir(block: int, run_label: str | None = None) -> Path:
    run_label = _effective_label(run_label)
    folder = f"block{block}" if not run_label else f"block{block}_{run_label}"
    d = ROOT / "results" / folder
    (d / "figures").mkdir(parents=True, exist_ok=True)
    (d / "tables").mkdir(parents=True, exist_ok=True)
    return d


def processed_dir(run_label: str | None = None) -> Path:
    run_label = _effective_label(run_label)
    folder = "processed" if not run_label else f"processed_{run_label}"
    d = ROOT / "data" / folder
    d.mkdir(parents=True, exist_ok=True)
    return d


def cell_seed(cell: str, base: int) -> int:
    return base + int(hashlib.sha256(cell.encode()).hexdigest()[:6], 16) % 100000


def write_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


# One consistent, colour-blind-safe palette for cells and methods across all figures.
CELL_COLORS = {"RW1": "#1b9e77", "RW2": "#999999", "RW3": "#bbbbbb", "RW4": "#d95f02",
               "RW5": "#7570b3", "RW6": "#e7298a", "RW7": "#66a61e", "RW8": "#e6ab02"}


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 9.5,
        "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
        "font.family": "DejaVu Sans", "savefig.bbox": "tight"})


def save(fig, path: Path):
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
