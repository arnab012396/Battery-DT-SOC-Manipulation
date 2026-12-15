import numpy as np

from socdt.episodes import episode_index
from socdt.io_nasa import Step


def _step(k, comment, typ, t0, n, i, v_end):
    t = t0 + np.arange(n, dtype=float)
    v = np.linspace(4.0, v_end, n)
    return Step(k, comment, typ, t, t - t0, v, np.r_[np.full(n - 1, i), i if typ != "C" else -0.010], np.full(n, 25.0), "")


def test_anchor_requires_completed_cv_charge():
    steps = [_step(0, "charge (after random walk discharge)", "C", 0, 10, -1.0, 4.2),
             _step(1, "discharge (random walk)", "D", 10, 300, 2.0, 3.2),
             _step(2, "charge (after random walk discharge)", "C", 310, 10, -1.0, 4.05),   # stopped early: not full
             _step(3, "discharge (random walk)", "D", 320, 300, 2.0, 3.2)]
    epi = episode_index(steps)
    assert list(epi.anchor_full_charge) == [True, False]


def test_recharge_comment_does_not_merge_episodes():
    # 'charge (after random walk discharge)' contains 'random walk' but must split episodes
    steps = [_step(0, "charge (after random walk discharge)", "C", 0, 10, -1.0, 4.2),
             _step(1, "discharge (random walk)", "D", 10, 300, 2.0, 3.2),
             _step(2, "charge (after random walk discharge)", "C", 310, 10, -1.0, 4.2),
             _step(3, "discharge (random walk)", "D", 320, 300, 2.0, 3.2)]
    assert len(episode_index(steps)) == 2
