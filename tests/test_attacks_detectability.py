import numpy as np

from socdt.attacks import informed_attack, make_attack
from socdt.detectability import asymmetry_index, mda, p_detect

Z = np.linspace(1, 0.2, 200)


def test_attack_shapes():
    a = make_attack("step", 200, 50, 60, 3, -1); assert a[49] == 0 and np.all(a[50:110] == -3) and a[110] == 0
    r = make_attack("ramp", 200, 50, 60, 3, 1); assert r[50] == 0 and abs(r[109] - 3 * 59 / 60) < 1e-12
    d = make_attack("slow_drift", 200, 50, 60, 3, 1); assert d[80] < r[80]          # convex, below the ramp
    f = make_attack("freeze", 200, 50, 60, 0, 0, z_rep=Z)
    assert np.allclose(Z[50:110] + f[50:110] / 100, Z[50])                               # reported value is held
    rp = make_attack("replay", 200, 100, 30, 0, 0, z_rep=Z)
    assert np.allclose(Z[100:130] + rp[100:130] / 100, Z[70:100])                        # previous 30 samples re-sent


def test_detection_probability_and_mda_are_consistent():
    mu, sd, lo, hi = -1.0, 1.0, -4.0, 3.0
    ap, am = mda(mu, sd, lo, hi, beta=0.9)
    assert abs(p_detect(ap, mu, sd, lo, hi) - 0.9) < 0.01
    assert abs(p_detect(-am, mu, sd, lo, hi) - 0.9) < 0.01
    assert abs(p_detect(0, 0, 1, -2.576, 2.576) - 0.01) < 1e-3


def test_bias_moves_mdas_in_opposite_directions():
    ap0, am0 = mda(0.0, 1.0, -3, 3); ap1, am1 = mda(1.0, 1.0, -3, 3)
    assert np.isclose(ap0 - ap1, 1.0) and np.isclose(am1 - am0, 1.0)
    assert asymmetry_index(1.0, 1.0, -3, 3) > 0 > asymmetry_index(-1.0, 1.0, -3, 3)


def test_informed_attack_stays_inside_bound():
    mu = np.full(200, -1.0)
    a = informed_attack(mu, 3.0, 1, 50, 60, margin=0.25)
    assert np.allclose(mu[50:110] + a[50:110], 2.75)
