"""Block E building blocks (no data needed)."""
import numpy as np
import pandas as pd

from socdt.ecm import OCVModel, ParamModel
from socdt.panasonic import _kind, arrhenius_x, resample_mean
from socdt.twin import EKFConfig, ekf_run, ekf_run_tv


def test_arrhenius_reference_and_sign():
    assert abs(arrhenius_x(25.0)) < 1e-12
    assert arrhenius_x(-20.0) > 0 > arrhenius_x(40.0)        # colder -> larger 1/T -> higher resistance


def test_resample_mean_keeps_charge_and_averages_voltage():
    t = np.arange(0, 100.01, 0.1)
    i = 2.0 + np.sin(t)                                       # fast-varying current
    v = 3.7 - 0.05 * i
    grid, ig, vg, tg, qg = resample_mean(t, i, v, np.full_like(t, 25.0), dt=10.0)
    q_exact = np.trapezoid(i, t) / 3600.0
    assert abs(qg[-1] - q_exact) < 1e-9
    # bin-mean V and bin-mean I stay on the same linear relation
    assert np.allclose(vg[1:], 3.7 - 0.05 * ig[1:], atol=1e-6)


def test_time_varying_twin_matches_constant_covariate_twin():
    z = np.linspace(-0.15, 1.02, 50)
    ocv = OCVModel.from_curves([pd.DataFrame(dict(z=z, ocv=3.0 + 1.2 * np.clip(z, 0, 1)))])
    pul = pd.DataFrame(dict(cell=["synthetic"] * 18,
                            z=np.tile(np.linspace(.1, .9, 9), 2), xT=np.r_[np.zeros(9), np.ones(9) * .5],
                            r0=.03, r1=.01, tau1=10., r2=.02, tau2=300., rmse_v=.001))
    pm = ParamModel.fit(pul, cov="xT")
    t = np.arange(0, 3600, 10.0); i = np.full_like(t, 1.5); v = 3.9 - 0.0002 * t
    cfg = EKFConfig()
    a = ekf_run(t, i, v, 2.9, 1.0, ocv.z, ocv.ocv, ocv.docv, pm.as_array(), 0.2,
                cfg.q_z, cfg.q_v, cfg.r_v, cfg.p0_z, False, cfg.forget_b)[0]
    b = ekf_run_tv(t, i, v, 2.9, 1.0, ocv.z, ocv.ocv, ocv.docv, pm.as_array(), np.full_like(t, 0.2),
                   cfg.q_z, cfg.q_v, cfg.r_v, cfg.p0_z, False, cfg.forget_b)[0]
    assert np.allclose(a, b)


def test_file_kinds():
    assert _kind("25degC_Cycle_1_Pan18650PF") == "drive"
    assert _kind("10degC_US06_HWFET_UDDS_LA92_NN_Pan18650PF") == "drive_multi"
    assert _kind("3406_Charge1") == "charge"
    assert _kind("25degC_5Pulse_HPPC_Pan18650PF") == "hppc"
