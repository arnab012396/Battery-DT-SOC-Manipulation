"""Behavioural tests: detectors must respond to the *right* things, not just return arrays."""
import numpy as np

from socdt.detectors import cusum_stat, ewma_stat, glr_stat, ph_stat, sprt_stat

RNG = np.random.default_rng(0)
CLEAN = RNG.normal(0, 1, 20000)


def test_sprt_does_not_alarm_on_clean_data():
    # Wald upper boundary for alpha=1%, beta=10%: log(0.9/0.01) = 4.5
    g = sprt_stat(CLEAN, 2.0, -2.2)
    assert np.mean(g > 4.5) < 0.02          # the old implementation flagged ~99 % of clean samples


def test_sprt_and_cusum_detect_both_signs():
    for s in (-1, 1):
        x = CLEAN[:400].copy(); x[200:] += s * 2.0
        assert sprt_stat(x, 2.0, -2.2)[250:].max() > 4.5
        assert cusum_stat(x, 0.5, 1e9)[250:].max() > 8


def test_page_hinkley_is_two_sided():
    for s in (-1, 1):
        x = CLEAN[:400].copy(); x[200:] += s * 3.0
        g = ph_stat(x, 0.25)
        assert g[300:].max() > 3 * g[:200].max()


def test_page_hinkley_ignores_constant_bias():
    # self-centring: a bias present from the start does not raise the statistic
    assert ph_stat(CLEAN[:400] + 3.0, 0.25).max() < ph_stat(np.r_[CLEAN[:200], CLEAN[200:400] + 3.0], 0.25).max()


def test_ewma_and_glr_respond_to_mean_shift():
    x = CLEAN[:400].copy(); x[200:] += 1.5
    assert ewma_stat(x, 0.1)[300:].mean() > 3 * ewma_stat(x, 0.1)[:200].mean()
    assert glr_stat(x, 30)[300:].mean() > 3 * glr_stat(x, 30)[:200].mean()
