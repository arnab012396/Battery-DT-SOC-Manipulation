"""Reader for the NASA PCoE Randomized Battery Usage data set (MATLAB files).

Each file holds a struct ``data`` with a ``step`` array.  Every step has
``comment``, ``type`` (C charge, D discharge, R rest), ``relativeTime``, ``time``
(s since experiment start), ``voltage`` (V), ``current`` (A, discharge positive),
``temperature`` (degC) and ``date``.  See Bole, Kulkarni & Daigle (PHM 2014).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


@dataclass
class Step:
    index: int
    comment: str
    type: str
    t: np.ndarray       # experiment time, s
    rt: np.ndarray      # step-relative time, s
    v: np.ndarray
    i: np.ndarray
    temp: np.ndarray
    date: str

    @property
    def ah(self) -> float:
        """Signed charge throughput of the step (Ah, discharge positive)."""
        return float(np.trapezoid(self.i, self.rt) / 3600.0) if len(self.rt) > 1 else 0.0


def _vec(x) -> np.ndarray:
    return np.atleast_1d(np.asarray(x, dtype=float)).ravel()


def load_cell(path: str | Path) -> tuple[list[Step], dict]:
    """Load one RW*.mat file and return its steps and top-level metadata."""
    data = loadmat(str(path), squeeze_me=True, struct_as_record=False)["data"]
    steps = []
    for k, s in enumerate(np.atleast_1d(data.step)):
        step = Step(k, str(s.comment).strip(), str(s.type).strip().upper(), _vec(s.time),
                    _vec(s.relativeTime), _vec(s.voltage), _vec(s.current),
                    _vec(s.temperature), str(s.date))
        lengths = {len(step.t), len(step.rt), len(step.v), len(step.i), len(step.temp)}
        if len(lengths) != 1 or not step.t.size:
            raise ValueError(f"{Path(path).name}: step {k} has empty or misaligned channels")
        if not (np.all(np.isfinite(step.t)) and np.all(np.isfinite(step.rt))
                and np.all(np.isfinite(step.v)) and np.all(np.isfinite(step.i))
                and np.all(np.isfinite(step.temp))):
            raise ValueError(f"{Path(path).name}: step {k} contains non-finite measurements")
        steps.append(step)
    meta = {"procedure": str(data.procedure), "description": str(getattr(data, "description", "")),
            "n_steps": len(steps), "file": Path(path).name}
    return steps, meta


def step_table(steps: list[Step]) -> pd.DataFrame:
    """One row per step: the inventory used for QA and segmentation."""
    rows = []
    for s in steps:
        rows.append(dict(step=s.index, comment=s.comment, type=s.type, n=len(s.t),
                         t0=s.t[0], t1=s.t[-1], ah=s.ah, v_start=s.v[0], v_end=s.v[-1],
                         i_mean=float(s.i.mean()), i_end=s.i[-1],
                         temp_min=float(s.temp.min()), temp_max=float(s.temp.max()), date=s.date))
    return pd.DataFrame(rows)


def find_cells(raw_dir: str | Path) -> dict[str, Path]:
    """Map cell id (e.g. 'RW4') to its .mat path below ``raw_dir``."""
    import os
    out = {}
    for root, _, files in os.walk(raw_dir, followlinks=True):
        for f in sorted(files):
            if f.upper().startswith("RW") and f.lower().endswith(".mat"):
                cell = Path(f).stem.upper()
                candidate = Path(root) / f
                if cell in out and out[cell].resolve() != candidate.resolve():
                    raise ValueError(
                        f"duplicate NASA cell identifier {cell}: {out[cell]} and {candidate}"
                    )
                out[cell] = candidate
    return dict(sorted(out.items()))


ARCHIVE_OF = {  # archive number on the Zenodo record -> usage regime
    "RW3": 2, "RW4": 2, "RW5": 2, "RW6": 2,
    "RW1": 3, "RW2": 3, "RW7": 3, "RW8": 3,
}
REGIME_OF = {2: "full-recharge RW (room temp)", 3: "variable-recharge RW (room temp)"}
