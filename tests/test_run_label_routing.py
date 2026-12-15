from pathlib import Path


def test_run_label_routes_processed_and_result_paths(monkeypatch, tmp_path):
    from socdt import common

    monkeypatch.setenv("BESS_RUN_LABEL", "audit_v3")
    assert common.processed_dir() == common.ROOT / "data" / "processed_audit_v3"
    assert common.out_dir(2) == common.ROOT / "results" / "block2_audit_v3"
    assert common.out_dir(1, run_label="audit_v2") == common.ROOT / "results" / "block1_audit_v2"
