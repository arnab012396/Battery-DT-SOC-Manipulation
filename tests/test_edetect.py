"""Block F: validity properties of the e-detector components (no data needed)."""
import numpy as np
from scipy.integrate import quad

from socdt.edetect import (conformal_p, cusum_events, detectable_offset, mixture_e, poisoning_budget, run_unit,
                           shrunk_offset)


def test_mixture_calibrator_is_valid():
    # with x = -ln p:  e(p) p = (1 - p - p x) / x^2 =: g(x), and int_0^1 e(p) dp = int_0^inf g(x) dx = 1
    x = np.linspace(0.01, 50, 500); p = np.exp(-x)
    assert np.allclose(mixture_e(p) * p, (1 - p - p * x) / x ** 2)
    val, _ = quad(lambda x: (1 - np.exp(-x) - np.exp(-x) * x) / x ** 2, 0, np.inf, limit=400)
    assert abs(val - 1.0) < 1e-6
    assert mixture_e(np.array([1e-4]))[0] > 100            # small p -> large evidence


def test_conformal_p_superuniform_under_exchangeability():
    rng = np.random.default_rng(0)
    ref = np.sort(rng.normal(size=2000))
    pu, pl = conformal_p(rng.normal(size=20000), ref)
    for a in (0.01, 0.05, 0.2):
        tol = 4 * np.sqrt(a * (1 - a) / len(ref))               # reference-sampling variation dominates
        assert np.mean(pu <= a) <= a + tol and np.mean(pl <= a) <= a + tol


def test_e_cusum_average_run_length_under_iid_null():
    rng = np.random.default_rng(1)
    ref = np.sort(rng.normal(size=5000))
    eps = [rng.normal(size=6) for _ in range(4000)]          # 4000 segments of iid null blocks
    al, _ = run_unit(eps, ref, c=50.0)
    n_alarms = sum(a.sum() for a in al)
    # ARL >= c segments per side  ->  at most ~2 * 4000 / 50 = 160 alarms in expectation (two sides)
    assert n_alarms <= 160


def test_e_cusum_detects_persistent_shift():
    rng = np.random.default_rng(2)
    ref = np.sort(rng.normal(size=5000))
    eps = [rng.normal(size=6) + 1.5 for _ in range(50)]
    al, _ = run_unit(eps, ref, c=50.0)
    assert any(a.any() for a in al)


def test_shrinkage_and_budget():
    b, w = shrunk_offset(np.array([1.0, 1.0, 1.0]), tau2=1.0, sig2=3.0)
    assert abs(w - 0.5) < 1e-12 and abs(b - 0.5) < 1e-12
    assert poisoning_budget(0.8, 0.0, 0.1) == 0.0
    assert abs(poisoning_budget(0.8, 0.2, 0.1) - 0.1) < 1e-12 and abs(poisoning_budget(0.8, 0.1, 0.5) - 0.08) < 1e-12


def test_detectable_offset_finite_and_positive():
    rng = np.random.default_rng(3)
    ref = np.sort(rng.normal(size=3000))
    segs = [rng.normal(size=6) for _ in range(300)]
    d = detectable_offset(segs, ref)
    assert 0 < d < 3


def test_cusum_events_resets():
    u = np.r_[np.zeros(50), np.full(50, 3.0)]
    al = cusum_events(u, np.array([0]), np.array([100]), 0.5, 5.0)
    assert al.sum() >= 2                                     # repeated alarms after reset under a sustained shift
