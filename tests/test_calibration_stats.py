import numpy as np
import pandas as pd

from socdt.calibration import FEATURES, Calibrator
from socdt.stats import holm, signflip_test


def test_reported_soc_is_never_a_calibration_feature():
    # the attacked channel must not enter mu_hat / s_hat, otherwise attacks leak into the centre
    assert not any(f in FEATURES for f in ("z_rep", "r_pp", "e_rep_pp", "z_ref"))


def test_global_quantile_achieves_alpha_in_distribution():
    rng = np.random.default_rng(1)
    src = pd.DataFrame(dict(r_pp=rng.normal(-0.5, 1, 50000), cell=np.repeat(list("abcde"), 10000)))
    cal = Calibrator("GQ", 0.01).fit(src)
    x = rng.normal(-0.5, 1, 200000)
    far = np.mean((x < cal.glo) | (x > cal.ghi))
    assert abs(far - 0.01) < 0.002


def test_signflip_minimum_p_and_holm():
    assert np.isclose(signflip_test(np.ones(6)), 2 / 64)
    adj = holm([0.01, 0.04, 0.03])
    assert adj == sorted(adj) or max(adj) <= 1
    assert np.isclose(adj[0], 0.03)


class _ConstantModel:
    def __init__(self, value):
        self.value = value
    def predict(self, x):
        return np.full(len(x), self.value)


def test_adaptive_history_is_cell_local():
    from socdt.calibration import add_features
    df = pd.DataFrame(dict(cell=np.repeat(["A", "B"], 12),
        episode_id=np.tile(np.repeat(np.arange(6), 2), 2),
        t_s=np.tile([0, 10], 12), z_twin=.5, current_a=1.,
        soh_causal=.8, soh=.5, temp_c=25., r_pp=np.repeat([10., -2.], 12)))
    df = add_features(df)
    for method in ("BC+OBT", "BC+ACQ"):
        cal = Calibrator(method, .01)
        cal.mu_model = _ConstantModel(0.)
        cal.sd_model = _ConstantModel(1.)
        cal.ulo, cal.uhi = -3., 3.
        whole = cal.prepare_target(df)
        for cell in ("A", "B"):
            alone = cal.prepare_target(df[df.cell == cell])
            np.testing.assert_allclose(whole[whole.cell == cell][["lo", "hi", "c"]], alone[["lo", "hi", "c"]])


def test_soh_bins_do_not_use_future_label():
    from socdt.calibration import add_features
    df = pd.DataFrame(dict(cell=["A", "B"], episode_id=["e", "e"],
        t_s=[0., 0.], z_twin=[.5, .5], current_a=[1., 10.],
        soh_causal=[.8, .8], soh=[.5, 1.], temp_c=[25., 25.]))
    x = add_features(df)
    assert x.hb.nunique() == 1
    np.testing.assert_allclose(x.i_ewma, df.current_a)
