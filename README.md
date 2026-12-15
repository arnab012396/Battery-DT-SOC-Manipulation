# Bias-Dependent Detectability and Calibration Transfer of Reported-SOC Manipulation in Battery Digital-Twin Monitoring

A reproducible research framework for a question in battery security monitoring: **when a digital twin flags a manipulated state-of-charge (SOC) report, how much of that decision depends on the twin's own error?**

A battery management system (BMS) reports an SOC it cannot measure directly. A digital twin running alongside it can check that report, but the twin is biased too, and its bias changes with operating conditions. This framework derives how far that bias limits detection, then tests whether detection thresholds calibrated on one set of cells still work on cells, temperature regimes and chemistries they were never calibrated on.

Everything runs on public data (NASA PCoE and Panasonic 18650PF), with pre-declared exclusion rules, a fixed configuration file, unit tests and run manifests.

---

## Framework

Six blocks, each with its own entry-point script:

| Block | Script | What it does |
|---|---|---|
| 1 | `run_block1.py` | Ingests NASA randomized-usage data, applies the exclusion rules, and builds a 2-RC equivalent-circuit EKF digital twin, fitted leave-one-cell-out |
| 2 | `run_block2.py` | Simulates attacks on the reported-SOC channel (step, ramp, slow drift and others), runs residual detectors (ABS, SIGNED, CHI2, CUSUM, EWMA), and tests the analytical detectability model |
| 3 | `run_block3.py` | Compares calibration methods under transfer: global quantile, cell-weighted conformal, Mondrian, shrinkage, and a bias-corrected locally scaled score |
| 4 | `run_block4.py`, `run_block4_coordinated.py` | Consequences and sensitivity analysis, including coordinated attacks |
| 5 | `run_block5_external.py` | External validation on Panasonic 18650PF (NCA) cells across seven temperature regimes, twin fitted leave-one-temperature-out |
| 6 | `run_block6_hbce.py` | HBC-e, a hierarchical bias-corrected sequential e-detector with a proven false-alarm bound |

### Detectability model

For a clean residual `r ~ N(mu(x), sigma(x)^2)` at operating condition `x` and a two-sided detector with bounds `L < 0 < U`, an additive manipulation `a` is detected with probability

```
P_D(a | x) = Phi((mu(x) + a - U) / sigma(x)) + Phi((L - mu(x) - a) / sigma(x))
```

Solving for a target detection rate gives the **minimum detectable attack**. Because `mu(x)` is the twin's own bias, a manipulation smaller than that bias is indistinguishable from ordinary modeling error.

---

## Data

Neither dataset is committed. `scripts/get_data.py` downloads and verifies both against checksums recorded in `configs/`.

| Dataset | Chemistry | Source | Used in |
|---|---|---|---|
| NASA PCoE Randomized Battery Usage, archives 2 and 3 | LCO | Zenodo, DOI [10.5281/zenodo.15277374](https://doi.org/10.5281/zenodo.15277374), MD5-verified | Blocks 1–4, 6 |
| Panasonic 18650PF drive cycles | NCA | Mendeley Data, DOI [10.17632/wykht8y7tg.1](https://doi.org/10.17632/wykht8y7tg.1), CC BY 4.0, via a commit-pinned mirror, SHA-256 per file | Block 5 |

```bash
python scripts/get_data.py                 # NASA: download, verify, extract
python scripts/get_data.py --panasonic     # Panasonic: clone the pinned mirror and verify
python scripts/get_data.py --local DIR     # use archives downloaded manually
```

---

## Installation and use

Requires Python 3.11 or later.

```bash
git clone https://github.com/arnab012396/Battery-DT-SOC-Manipulation.git
cd Battery-DT-SOC-Manipulation
pip install -r requirements.txt
pip install -e .

python -m pytest                           # 50 tests
python scripts/get_data.py                 # fetch and verify the data
python scripts/run_block1.py               # then run_block2.py ... run_block6_hbce.py in order
```

Each script writes tables, figures and a `summary.json` to `results/block<N>/`, and processed data to `data/processed/`.

---

## Layout

```
socdt/            library: data ingestion (io_nasa, qa, episodes), twin (ecm, bms, twin,
                  pipeline), attacks and detection (attacks, diagnostics, detectors,
                  detectability), transfer (calibration, stats), sequential (edetect),
                  external validation (panasonic)
scripts/          get_data.py and one entry point per block
tests/            50 unit tests
configs/          study.yaml (every rule fixed before the detectors were run) and the
                  data manifests
results/          block outputs; run_manifest.json records seeds, package versions and
                  raw-data hashes
```

---

## Reproducibility

- Every exclusion rule, model choice and detector parameter is declared in `configs/study.yaml` and was fixed before any detector was run on the NASA data.
- `results/run_manifest.json` records the seed (20261208), the exact package versions, the SHA-256 of each raw cell file and the SHA-256 of the configuration.
- Reruns from a clean checkout reproduce the result tables and figures bit for bit.

### Block 1 results, as committed

From `results/block1/summary.json`: five eligible cells (RW1, RW4, RW5, RW6, RW8) after the pre-declared exclusions, 1,758 episodes and 341,978 samples. The twin's SOC error is 2.66 percentage points RMSE overall, with a residual mean of −1.58 pp and standard deviation of 1.25 pp. That non-zero mean is the bias the rest of the study is about.

Results for Blocks 2 to 6 are written to `results/` when the blocks are run; they are not committed, because they depend on data that cannot be redistributed here.

---

## Status

Active research. The analysis is complete and a manuscript is in preparation. Issues and questions are welcome.

## License

MIT. See [LICENSE](LICENSE).

## Citation

```bibtex
@software{azad_socdt,
  author = {Azad, A M Almas Shahriyar},
  title  = {Bias-Dependent Detectability and Calibration Transfer of
            Reported-SOC Manipulation in Battery Digital-Twin Monitoring},
  year   = {2026},
  url    = {https://github.com/arnab012396/Battery-DT-SOC-Manipulation}
}
```
