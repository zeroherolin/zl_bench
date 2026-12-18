import run_pytest


def test_baseline_env_points_at_a_shipped_recording(tmp_path):
    baseline = tmp_path / "benchmark" / "base_data" / "fused_norm_rope_h100.json"
    baseline.parent.mkdir(parents=True)
    baseline.write_text("{}\n")
    env = {}
    run_pytest._baseline_env(tmp_path, env)
    assert env == {"FLAGGEMS_FNR_BASE_DATA": str(baseline)}
    # a caller's override wins
    env = {"FLAGGEMS_FNR_BASE_DATA": "/custom.json"}
    run_pytest._baseline_env(tmp_path, env)
    assert env == {"FLAGGEMS_FNR_BASE_DATA": "/custom.json"}


def test_baseline_env_ignores_a_checkout_without_the_recording(tmp_path):
    env = {}
    run_pytest._baseline_env(tmp_path, env)
    assert env == {}


def test_baseline_env_keeps_a_missing_value_unset(tmp_path):
    baseline = tmp_path / "benchmark" / "base_data" / "fused_norm_rope_h100.json"
    baseline.parent.mkdir(parents=True)
    baseline.write_text("{}\n")
    env = {"FLAGGEMS_FNR_BASE_DATA": ""}
    run_pytest._baseline_env(tmp_path, env)
    assert env == {"FLAGGEMS_FNR_BASE_DATA": str(baseline)}
