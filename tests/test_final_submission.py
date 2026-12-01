"""
Final submission (2026-12-01): regression tests for the submission fixes.

Covers, one group per fix:

  * the canonical experiment configuration, including the key that reconciled
    the decision-replay disagreement (adaptive_floor_lower 15 -> 30) and the
    anomaly minimum interval that config.yaml was missing (audit B4);
  * model-bundle selection: an explicitly requested bundle that is absent must
    raise, not silently serve the 10-reading legacy model (audit F6/A5);
  * check_feature_ranges over all FIVE v4 channels, including the two Prophet
    channels the old three-name loop never inspected (audit B1/F4);
  * the eval_dump metadata that reported window_size 10 for a 30-reading
    bundle dump (audit B9);
  * the derived delta-calibrated dump used to score the DEPLOYED predictor
    (audit F1/B3).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

import predict  # noqa: E402

CONFIG_PATH = ROOT / "config.yaml"

# config.json's "inputs" order for the served v4 bundle.
V4_INPUTS = ["cpu_percent", "memory_percent", "request_rate", "yhat", "yhat_f3"]


def _config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


class _Scaler:
    """The only scaler surface check_feature_ranges() uses."""

    def __init__(self, lo, hi):
        self.data_min_ = np.asarray(lo, dtype=float)
        self.data_max_ = np.asarray(hi, dtype=float)


# ---------------------------------------------------------------------------
# Canonical configuration
# ---------------------------------------------------------------------------

def test_config_is_the_reproducible_experiment():
    """The values the canonical replay was produced with, and nothing else."""
    cfg = _config()
    # R1: the validated floor. 15 stops most scale-downs, the fleet reaches
    # max_containers and only 24/36 (or 29/36) spikes are anticipated.
    assert cfg["adaptive_floor_lower"] == 30.0
    # The reactive floor was evaluated on validation and rejected.
    assert cfg["scale_up_on_current_cpu"] is False
    assert cfg["use_anomaly_bypass"] is False
    assert cfg["use_upper_bound_risk"] is False
    assert cfg["min_containers"] == 1
    assert cfg["cooldown_seconds"] == 180
    assert cfg["adaptive_floor_upper"] == 60.0


def test_config_declares_the_anomaly_minimum_interval():
    """B4: without this key the anomaly branch bypassed the cooldown entirely."""
    cfg = _config()
    assert "anomaly_min_interval_seconds" in cfg
    assert cfg["anomaly_min_interval_seconds"] == 180


def test_config_thresholds_still_validate():
    """The engine's own validator must accept the canonical file."""
    from decision.engine import DecisionEngine

    class _Actuator:
        def scale_up(self):
            return False

        def scale_down(self):
            return False

        def replica_count(self):
            return 1

    DecisionEngine(config=_config(), actuator=_Actuator())   # must not raise


def test_demo_config_is_not_the_research_config():
    """Demo and research configurations must stay distinguishable."""
    demo = yaml.safe_load((ROOT / "config_demo.yaml").read_text(encoding="utf-8"))
    assert demo["min_containers"] != _config()["min_containers"]
    assert demo["cooldown_seconds"] != _config()["cooldown_seconds"]


# ---------------------------------------------------------------------------
# Bundle selection (audit F6 / A5)
# ---------------------------------------------------------------------------

def test_default_bundle_is_v4():
    assert predict.resolve_bundle_dir(None).name == "proximascale_v4"
    assert predict.resolve_bundle_dir("").name == "proximascale_v4"
    assert predict.BUNDLE_WINDOW == 30
    assert predict.HISTORY_SIZE == 30


def test_explicit_v4_is_accepted():
    assert predict.resolve_bundle_dir("v4").name == "proximascale_v4"
    assert predict.resolve_bundle_dir("V4").name == "proximascale_v4"


def test_legacy_selection_returns_none():
    assert predict.resolve_bundle_dir("legacy") is None


@pytest.mark.parametrize("requested", ["v2", "v3"])
def test_missing_bundle_raises_instead_of_degrading(requested):
    """The v2/v3 bundles are absent; requesting one must not fall back."""
    with pytest.raises(FileNotFoundError) as excinfo:
        predict.resolve_bundle_dir(requested)
    message = str(excinfo.value)
    assert requested in message
    assert "not present" in message
    # The message has to tell the operator how to proceed.
    assert "PROXIMASCALE_MODEL" in message


def test_unknown_bundle_name_raises():
    with pytest.raises(ValueError) as excinfo:
        predict.resolve_bundle_dir("v9")
    assert "not a known model bundle" in str(excinfo.value)


def test_bundle_without_config_json_raises(tmp_path):
    (tmp_path / "proximascale_v4").mkdir()
    with pytest.raises(FileNotFoundError):
        predict.resolve_bundle_dir("v4", saved_dir=tmp_path)


# ---------------------------------------------------------------------------
# check_feature_ranges: all five v4 channels (audit B1 / F4)
# ---------------------------------------------------------------------------

def _five_channel_frame(**overrides):
    row = {"cpu_percent": 40.0, "memory_percent": 50.0, "request_rate": 500.0,
           "yhat": 40.0, "yhat_f3": 41.0}
    row.update(overrides)
    return pd.DataFrame([row, row])


TRAIN_LO = [5.0, 22.0, 0.0, 10.758, 10.758]
TRAIN_HI = [97.0, 81.99, 1446.0, 62.915, 62.915]


def test_in_range_values_produce_no_notes():
    notes = predict.check_feature_ranges(_five_channel_frame(), _Scaler(TRAIN_LO, TRAIN_HI),
                                        V4_INPUTS)
    assert notes == []


@pytest.mark.parametrize("name,bad_value,train_edge", [
    ("cpu_percent", 100.0, "97.00"),
    ("memory_percent", 0.3, "22.00"),
    ("request_rate", -1.0, "0.00"),
    ("yhat", 80.0, "62.91"),        # the Prophet channel the old loop skipped
    ("yhat_f3", 5.0, "10.76"),      # ...and the other one
])
def test_every_channel_is_checked(name, bad_value, train_edge):
    notes = predict.check_feature_ranges(
        _five_channel_frame(**{name: bad_value}), _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS)
    assert len(notes) == 1, notes
    note = notes[0]
    assert f"'{name}'" in note
    assert train_edge in note          # the training bound it violated
    assert "outside the training range" in note


def test_prophet_channels_are_reported_under_the_old_three_name_loop():
    """Regression: the previous implementation could never report these two."""
    old_names = ["cpu_percent", "memory_percent", "request_rate"]
    frame = _five_channel_frame(yhat=80.0)
    assert predict.check_feature_ranges(frame, _Scaler(TRAIN_LO, TRAIN_HI), old_names) == []
    assert predict.check_feature_ranges(frame, _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS)


def test_extrapolation_magnitude_is_reported():
    notes = predict.check_feature_ranges(
        _five_channel_frame(cpu_percent=110.0), _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS)
    assert len(notes) == 1
    assert "by 13.00" in notes[0]          # 110 - 97


def test_below_range_is_reported():
    notes = predict.check_feature_ranges(
        _five_channel_frame(request_rate=0.0, memory_percent=10.0),
        _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS)
    assert len(notes) == 1
    assert "'memory_percent'" in notes[0]


def test_non_finite_values_are_reported():
    frame = _five_channel_frame()
    frame.loc[0, "yhat"] = np.nan
    notes = predict.check_feature_ranges(frame, _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS)
    assert len(notes) == 1
    assert "missing or non-finite" in notes[0]
    assert "'yhat'" in notes[0]


def test_all_non_finite_channel_is_reported_not_silently_skipped():
    frame = _five_channel_frame()
    frame["request_rate"] = np.nan
    notes = predict.check_feature_ranges(frame, _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS)
    assert len(notes) == 1
    assert "'request_rate'" in notes[0]


def test_missing_column_is_skipped_without_raising():
    frame = _five_channel_frame().drop(columns=["yhat_f3"])
    assert predict.check_feature_ranges(frame, _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS) == []


def test_inputs_are_never_clipped_by_the_diagnostic():
    """Reporting must not mutate the caller's frame (clipping would hide the shift)."""
    frame = _five_channel_frame(cpu_percent=110.0)
    predict.check_feature_ranges(frame, _Scaler(TRAIN_LO, TRAIN_HI), V4_INPUTS)
    assert frame["cpu_percent"].iloc[0] == 110.0


# ---------------------------------------------------------------------------
# eval_dump metadata (audit B9)
# ---------------------------------------------------------------------------

def test_dump_metadata_uses_the_bundle_window():
    import eval_dump

    assert eval_dump._bundle_window(None) == eval_dump.WINDOW_SIZE
    assert eval_dump._bundle_window(ROOT / "model" / "saved" / "proximascale_v4") == 30


# ---------------------------------------------------------------------------
# The deployed (delta-calibrated) prediction path (audit F1 / B3)
# ---------------------------------------------------------------------------

def _calibration_frame():
    return pd.DataFrame({
        "current_cpu": [10.0, 40.0, 90.0],
        "hybrid_mean_t1": [50.0, 50.0, 50.0],
        "hybrid_mean_t2": [51.0, 51.0, 51.0],
        "hybrid_mean_t3": [52.0, 52.0, 52.0],
        "hybrid_upper_t3": [58.0, 58.0, 58.0],
        "predicted_load": [52.0, 52.0, 52.0],
        "upper_bound": [58.0, 58.0, 58.0],
    })


def test_delta_calibration_reanchors_on_the_measured_cpu():
    """offset = current_cpu - model_now, applied to mean and upper bound alike."""
    import delta_calibrated_eval as D

    out = D.calibrate_frame(_calibration_frame())
    offsets = out["calibration_offset"].to_numpy()
    assert np.allclose(offsets, [-40.0, -10.0, 40.0])
    # 52 + offset, clipped to 0-100
    assert np.allclose(out["predicted_load"], [12.0, 42.0, 92.0])
    # The bound keeps its width: the offset shifts mean and bound together.
    assert np.allclose(out["upper_bound"] - out["predicted_load"],
                       _calibration_frame()["upper_bound"] - _calibration_frame()["predicted_load"])


def test_delta_calibration_matches_the_deployed_function():
    """The offline derivation must use predict's own calibration, not a copy."""
    import delta_calibrated_eval as D

    predict.reset_live_calibration()
    expected = []
    for current in (10.0, 40.0, 90.0):
        _, _, offset = predict._apply_live_calibration(0.0, 0.0, 50.0, current)
        expected.append(offset)
    out = D.calibrate_frame(_calibration_frame())
    assert np.allclose(out["calibration_offset"].to_numpy(), expected)


def test_derived_delta_dump_is_labelled_as_derived():
    """If the derived dump exists, its provenance must say so."""
    meta_path = ROOT / "results" / "eval_dump" / "v4_verify_delta" / "meta.json"
    if not meta_path.is_file():
        pytest.skip("derived delta dump not generated in this checkout")
    import json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["settings"]["live_calibration"] == "delta_calibrated"
    assert "derived_from" in meta
    assert "No model was reloaded" in meta["derivation"]
