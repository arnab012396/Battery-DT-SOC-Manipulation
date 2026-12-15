import numpy as np
import pandas as pd
import pytest
import zipfile

from socdt.ecm import PARAMS, ParamModel
from socdt.io_nasa import Step, find_cells
from socdt.qa import qa_cell
from socdt.episodes import build_cell_episodes
from socdt.twin import _params_with_grad, _validated_episode_arrays


def _step(index, t, rt=None, current=1.0, voltage=3.7, temp=25.0,
          comment="discharge (random walk)", typ="D"):
    t = np.asarray(t, dtype=float)
    rt = t.copy() if rt is None else np.asarray(rt, dtype=float)
    return Step(index, comment, typ, t, rt, np.full(len(t), voltage),
                np.full(len(t), current), np.full(len(t), temp), "")


def test_cross_step_time_reversal_fails_qa():
    steps = [
        _step(0, [0, 1, 2], current=1.0),
        _step(1, [1.5, 2.5, 3.5], current=1.0),
        _step(2, [4.0, 5.0, 6.0], current=-1.0, comment="charge", typ="C"),
    ]
    record = qa_cell("RW_TEST", steps)
    assert record["steps_time_goes_back"] == 1
    assert record["Q1_time_monotonic"] is False
    assert record["eligible"] is False


def test_relative_time_reversal_fails_qa():
    steps = [
        _step(0, [0, 1, 2], rt=[0, 2, 1], current=1.0),
        _step(1, [3, 4, 5], current=-1.0, comment="charge", typ="C"),
    ]
    record = qa_cell("RW_TEST", steps)
    assert record["steps_relative_time_nonmonotonic"] == 1
    assert record["Q1_time_monotonic"] is False


def test_param_model_requires_cell_balanced_source_schema():
    rows = []
    rng = np.random.default_rng(4)
    for cell, n, offset in [("A", 80, 0.0), ("B", 8, 0.35), ("C", 8, -0.2)]:
        z = np.linspace(0.1, 0.95, n)
        fade = rng.uniform(0.0, 0.4, n)
        for j in range(n):
            row = {"cell": cell, "z": z[j], "fade": fade[j], "fade_causal": fade[j], "rmse_v": 0.002}
            for k, name in enumerate(PARAMS):
                row[name] = np.exp(-2.0 + 0.3 * fade[j] + 0.2 * z[j] + 0.1 * z[j] ** 2
                                   + offset + 0.01 * k + rng.normal(0, 0.001))
            rows.append(row)
    p = pd.DataFrame(rows)
    balanced = ParamModel.fit(p, cell_balanced=True)
    unbalanced = ParamModel.fit(p, cell_balanced=False)
    assert set(balanced.coef) == set(PARAMS)
    assert any(np.linalg.norm(balanced.coef[k] - unbalanced.coef[k]) > 1e-5 for k in PARAMS)


def test_param_model_rejects_rank_deficient_design():
    p = pd.DataFrame({
        "cell": ["A"] * 8, "z": np.full(8, 0.5), "fade": np.full(8, 0.2), "fade_causal": np.full(8, 0.2),
        "rmse_v": np.full(8, 0.001),
        **{name: np.full(8, 0.1) for name in PARAMS},
    })
    with pytest.raises(ValueError, match="rank deficient"):
        ParamModel.fit(p)


def test_parameter_soc_gradient_matches_finite_difference():
    coef = np.array([
        [-2.5, 0.2, 0.3, -0.1],
        [-3.0, 0.1, 0.2, -0.05],
        [3.0, -0.1, 0.15, -0.02],
        [-3.5, 0.3, 0.1, -0.03],
        [4.0, -0.2, 0.08, -0.01],
    ], dtype=float)
    z, fade, h = 0.55, 0.25, 1e-6
    values, grad = _params_with_grad(z, fade, coef)
    plus = _params_with_grad(z + h, fade, coef)[0]
    minus = _params_with_grad(z - h, fade, coef)[0]
    numerical = (plus - minus) / (2 * h)
    assert np.allclose(grad, numerical, rtol=1e-5, atol=1e-7)


def test_twin_wrapper_rejects_non_increasing_time():
    ep = pd.DataFrame({
        "t_s": [0.0, 10.0, 10.0],
        "current_a": [1.0, 1.0, 1.0],
        "voltage_v": [3.8, 3.7, 3.6],
    })
    with pytest.raises(ValueError, match="strictly increasing"):
        _validated_episode_arrays(ep)


def test_episode_builder_rejects_backwards_timestamp_inside_episode():
    # Two future reference discharges satisfy the basic capacity-table requirement;
    # the episode itself has a backwards timestamp and must not be silently repaired.
    def mk(index, comment, typ, t, current, voltage):
        t = np.asarray(t, dtype=float)
        return Step(index, comment, typ, t, t - t[0], np.full(len(t), voltage),
                    np.full(len(t), current), np.full(len(t), 25.0), "")

    steps = [
        mk(0, "charge (after random walk discharge)", "C", [0, 1, 2], -0.005, 4.2),
        mk(1, "discharge (random walk)", "D", [3, 4, 5], 1.0, 3.7),
        mk(2, "rest (random walk)", "R", [4.5, 6, 7], 0.0, 3.6),
        mk(3, "reference discharge", "D", [8, 9, 10, 11], 400.0, 3.4),
        mk(4, "reference discharge", "D", [12, 13, 14, 15], 400.0, 3.4),
    ]
    with pytest.raises(ValueError, match="time moves backwards"):
        build_cell_episodes("RW_TEST", steps, anchor_only=True, min_duration_s=0)


def test_episode_builder_rejects_future_only_capacity_reference():
    def mk(index, comment, typ, t, current, voltage):
        t = np.asarray(t, dtype=float)
        return Step(index, comment, typ, t, t - t[0], np.full(len(t), voltage),
                    np.full(len(t), current), np.full(len(t), 25.0), "")

    steps = [
        mk(0, "charge (after random walk discharge)", "C", [0, 1, 2], -0.005, 4.2),
        mk(1, "discharge (random walk)", "D", [3, 4, 5], 1.0, 3.7),
        mk(2, "rest (random walk)", "R", [6, 7, 8], 0.0, 3.6),
        mk(3, "reference discharge", "D", [9, 10, 11, 12], 400.0, 3.4),
        mk(4, "reference discharge", "D", [13, 14, 15, 16], 400.0, 3.4),
    ]
    with pytest.raises(ValueError, match="no reference-capacity measurement"):
        build_cell_episodes("RW_TEST", steps, anchor_only=True, min_duration_s=0)


def test_safe_zip_extraction_rejects_parent_traversal(tmp_path):
    from scripts.get_data import safe_extract_zip

    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape.txt", "not allowed")
    destination = tmp_path / "out"
    destination.mkdir()
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="parent traversal"):
            safe_extract_zip(archive, destination)
    assert not (tmp_path / "escape.txt").exists()


def test_find_cells_rejects_duplicate_cell_identifiers(tmp_path):
    a = tmp_path / "archive_a"
    b = tmp_path / "archive_b"
    a.mkdir(); b.mkdir()
    (a / "RW4.mat").write_bytes(b"a")
    (b / "RW4.mat").write_bytes(b"b")
    with pytest.raises(ValueError, match="duplicate NASA cell identifier"):
        find_cells(tmp_path)


def test_pulse_parameter_covariates_use_only_completed_reference_capacity(monkeypatch):
    from types import SimpleNamespace
    from socdt import ecm

    def make_step(index, comment, typ, start, duration, current, voltage=3.7, n=61):
        rt = np.linspace(0.0, duration, n)
        t = start + rt
        return Step(index, comment, typ, t, rt, np.full(n, voltage),
                    np.full(n, current), np.full(n, 25.0), "")

    steps = [
        make_step(0, "reference discharge", "D", 0, 7200, 1.0),  # 2 Ah, available at 7200 s
        make_step(1, "pulsed load (rest)", "R", 7300, 60, 0.0),
        make_step(2, "pulsed load (discharge)", "D", 7360, 360, 1.0),
        make_step(3, "pulsed load (rest)", "R", 7720, 60, 0.0),
        make_step(4, "reference discharge", "D", 9000, 3600, 1.0),  # 1 Ah, not yet available
    ]

    def successful_fit(fun, x0, **kwargs):
        return SimpleNamespace(success=True, x=x0, fun=np.zeros(4), nfev=1, optimality=0.0)

    monkeypatch.setattr(ecm, "least_squares", successful_fit)
    out = ecm.fit_pulses("RW_TEST", steps)
    row = out.iloc[0]
    assert row.c_causal_ah == pytest.approx(2.0)
    assert row.c_label_ah < row.c_causal_ah
    assert row.fade_causal == pytest.approx(0.0)
    assert row.fade > 0.0
    assert row.z == pytest.approx(1.0 - 0.1 / (2.0 * 2.0))


def test_pseudo_ocv_uses_offline_source_reference_capacity():
    from socdt.ecm import ocv_from_low_current

    def make_step(index, comment, typ, start, duration, current, voltage, n=61):
        rt = np.linspace(0.0, duration, n)
        t = start + rt
        v = np.linspace(voltage, voltage - 0.2, n)
        return Step(index, comment, typ, t, rt, v, np.full(n, current), np.full(n, 25.0), "")

    steps = [
        make_step(0, "reference discharge", "D", 0, 7200, 1.0, 4.1),
        make_step(1, "low current discharge at 0.04A", "D", 7300, 3600, 0.04, 4.0),
        make_step(2, "reference discharge", "D", 12000, 3600, 1.0, 3.8),
    ]
    out = ocv_from_low_current(steps)
    expected = np.interp(7300, [0, 12000], [2.0, 1.0])
    assert np.allclose(out.c_ref_ah, expected)
    assert np.allclose(out.c_label_ah, expected)
    assert np.allclose(out.c_prior_ah, 2.0)
    assert set(out.normalization) == {"offline_source_reference"}

    # NASA fresh OCV can occur before the first completed 1 A reference.
    early = [
        make_step(0, "low current discharge at 0.04A", "D", 0, 3600, 0.04, 4.0),
        make_step(1, "reference discharge", "D", 4000, 7200, 1.0, 4.1),
    ]
    first = ocv_from_low_current(early)
    assert len(first) >= 2
    assert np.allclose(first.c_ref_ah, 2.0)
    assert first.c_prior_ah.isna().all()
    with pytest.raises(ValueError, match="requires valid measured reference"):
        ocv_from_low_current(early[:1])
