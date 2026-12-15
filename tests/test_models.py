import numpy as np
import pandas as pd

from socdt.bms import BMSErrorModel, reported_soc
from socdt.ecm import OCVModel, ParamModel, Z_GRID
from socdt.twin import EKFConfig, run_twin


def _ocv():
    z = Z_GRID
    v = 3.2 + 0.9 * np.clip(z, -0.2, 1.1) + 0.1 * np.clip(z, 0, 1) ** 2
    return OCVModel(z, v, np.gradient(v, z))


def _params():
    c = {k: np.array([np.log(v), 0, 0, 0]) for k, v in dict(r0=0.08, r1=0.03, tau1=40, r2=0.03, tau2=500).items()}
    return ParamModel(c)


def _simulate(n=1500, cap=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 10.0
    i = np.repeat(rng.choice([0.5, 1, 2, 3, 4], n // 30 + 1), 30)[:n]
    ocv, p = _ocv(), _params().at(0.5, 0)
    z = 1 - np.r_[0, np.cumsum(i[:-1] * 10)] / (3600 * cap)
    v1 = v2 = 0.0; v = np.empty(n)
    for k in range(n):
        if k:
            a1, a2 = np.exp(-10 / p["tau1"]), np.exp(-10 / p["tau2"])
            v1 = a1 * v1 + p["r1"] * (1 - a1) * i[k - 1]; v2 = a2 * v2 + p["r2"] * (1 - a2) * i[k - 1]
        v[k] = ocv(z[k]) - p["r0"] * i[k] - v1 - v2 + rng.normal(0, 0.005)
    return pd.DataFrame(dict(t_s=t, current_a=i, voltage_v=v)), z


def test_ekf_recovers_soc_from_wrong_start():
    ep, z = _simulate()
    zt = run_twin(ep, _ocv(), _params(), 2.0, 0.0, EKFConfig(p0_z=0.02), z0=0.85)[0]
    assert np.abs(zt[300:] - z[300:]).max() < 0.02


def test_bms_without_error_is_exact_coulomb_count():
    ep, z = _simulate()
    zr = reported_soc(ep.t_s.to_numpy(), ep.current_a.to_numpy(), 2.0, 1.0, BMSErrorModel(0, 0, 1e-9))
    assert np.abs(zr - z).max() < 1e-8


def test_bms_gain_error_is_soc_proportional():
    ep, z = _simulate()
    zr = reported_soc(ep.t_s.to_numpy(), ep.current_a.to_numpy(), 2.0, 1.0, BMSErrorModel(0.01, 0, 1e-9))
    assert np.allclose(1 - zr, 1.01 * (1 - z))
