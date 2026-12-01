"""Regression tests for the 2026-11-25 recovery audit (docs/recovery/).

Each test names the fix it guards (R1-R11 in docs/recovery/REPORT.md). The
Docker tests here use stand-in actuators and say so: they are MOCKED and
prove the control-loop contract only. Real-Docker checks live in
tests/test_docker_e2e.py and are skipped when no daemon answers.
"""
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decision.engine import DecisionEngine  # noqa: E402

CONFIG = ROOT / "config.yaml"
DEMO_CONFIG = ROOT / "config_demo.yaml"


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Counter:
    """MOCK actuator: a replica counter with DockerActuator's contract."""

    def __init__(self, replicas=3, max_replicas=10, min_replicas=1):
        self.replicas, self.max_replicas, self.min_replicas = replicas, max_replicas, min_replicas
        self.last_error = None

    def replica_count(self):
        return self.replicas

    def scale_up(self):
        if self.replicas >= self.max_replicas:
            return False
        self.replicas += 1
        return True

    def scale_down(self):
        if self.replicas <= self.min_replicas:
            return False
        self.replicas -= 1
        return True


def _engine(actuator=None, **cfg):
    base = {"cooldown_seconds": 0, "adaptive_min_samples": 10 ** 9,
            "use_anomaly_bypass": False, "use_upper_bound_risk": False}
    return DecisionEngine(config={**base, **cfg}, actuator=actuator or Counter())


def _shipped_engine(path, actuator=None):
    return DecisionEngine(config=_load(path), actuator=actuator or Counter())


# ── R1: one documented configuration; the harness and the live loop agree ──
VALIDATED = {                       # model/tune_decisions.py, results/tuning/v4/meta.json
    "use_anomaly_bypass": False,
    "use_upper_bound_risk": False,
    "scale_up_on_current_cpu": False,   # reactive floor: rejected on validation
    "scale_down_max_current_cpu": 75.0,
    "adaptive_floor_lower": 30.0,       # = the lower floor the engine was tuned with
    "cpu_upper_threshold": 75.0,
    "cpu_lower_threshold": 30.0,
    "cooldown_seconds": 180,
    "adaptive_window": 30,
    "adaptive_k": 1.5,
    "adaptive_min_samples": 10,
    "adaptive_floor_upper": 60.0,
    "adaptive_ceil_upper": 90.0,
    "adaptive_ceil_lower": 45.0,
    "min_containers": 1,
    "max_containers": 10,
}


@pytest.mark.parametrize("key,value", sorted(VALIDATED.items()))
def test_config_yaml_is_the_validated_configuration(key, value):
    assert _load(CONFIG).get(key) == value, (
        f"config.yaml {key} differs from the configuration validated in "
        "results/tuning/v4 and replayed in results/recovery; re-validate before changing it")


def test_tuning_meta_records_the_chosen_switches():
    meta = json.loads((ROOT / "results" / "tuning" / "v4" / "meta.json").read_text(encoding="utf-8"))
    chosen = meta["chosen"]
    assert chosen["bound"] == "none" and chosen["anomaly_z"] is None
    assert chosen["guard"] == VALIDATED["scale_down_max_current_cpu"]
    assert not chosen["floor"] and not VALIDATED["scale_up_on_current_cpu"]


def test_replay_harness_and_live_loop_read_the_same_file():
    sys.path.insert(0, str(ROOT / "model"))
    import decision_replay as R
    import main
    assert Path(R.DEFAULT_CONFIG).resolve() == Path(main.DEFAULT_CONFIG_PATH).resolve()
    p9 = [p for p in R.POLICIES if p.name.startswith("P9")][0]
    assert p9.overrides == {} and p9.current == "current_cpu"   # config.yaml as is


def test_replay_p9_engine_equals_live_engine_config():
    """The replay builds P9's engine from config.yaml plus no overrides; the
    live loop from config.yaml. Every decision key must be identical."""
    cfg = _load(CONFIG)
    live = DecisionEngine(config_path=str(CONFIG), actuator=Counter())
    replay = DecisionEngine(config={**cfg}, actuator=Counter())
    keys = [k for k in VALIDATED]
    assert {k: live.cfg.get(k) for k in keys} == {k: replay.cfg.get(k) for k in keys}
    assert live.thresholds.describe() == replay.thresholds.describe()


DUMP = ROOT / "results" / "eval_dump" / "v4_tuned"


@pytest.mark.skipif(not (DUMP / "dump_seed0.csv").exists(),
                    reason="frozen v4 test dump not present (results/eval_dump is git-ignored)")
def test_replay_with_shipped_config_reproduces_published_p9():
    """Integration: the real engine, config.yaml as shipped, the frozen v4
    test-split forecasts (seed 0): 36/36 spikes anticipated, 0 false
    scale-ups, 0 reversals (results/d1_replay, paper Table III)."""
    sys.path.insert(0, str(ROOT / "model"))
    import decision_replay as R
    from preprocessing import chronological_split, load_csv
    meta = json.loads((DUMP / "meta.json").read_text(encoding="utf-8"))
    settings = meta["settings"]
    _, test_df = chronological_split(load_csv(R.DATA_CSV), settings["train_frac"])
    cpu = test_df["cpu_percent"].to_numpy(dtype=float)
    onsets = [i for i in range(1, len(cpu))
              if cpu[i] > R.SPIKE_THRESHOLD and cpu[i - 1] <= R.SPIKE_THRESHOLD]
    dump = pd.read_csv(DUMP / "dump_seed0.csv", usecols=R.DUMP_COLUMNS)
    p9 = [p for p in R.POLICIES if p.name.startswith("P9")][0]
    base = _load(CONFIG)
    result = R.replay(p9, dump, base)
    metrics, _ = R.score(result["signals"], result["reasons"], result["replicas"],
                         dump["t"].to_numpy(dtype=int), cpu, onsets,
                         settings["sampling_interval_seconds"], settings["horizon"],
                         base.get("max_containers", 10))
    assert len(onsets) == 36
    assert metrics["anticipated"] == 36
    assert metrics["false_ups"] == 0
    assert metrics["reversals_5min"] == 0


def test_demo_config_is_marked_demo_only():
    first_line = DEMO_CONFIG.read_text(encoding="utf-8").splitlines()[0].lower()
    assert "demo only" in first_line and "never quote numbers" in first_line


# ── R2: invalid forecasts never cause scaling ──────────────────────────────
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), None])
def test_invalid_forecast_holds(bad):
    engine = _engine(scale_down_max_current_cpu=75.0)
    before = engine.actuator.replicas
    assert engine.evaluate(bad, upper_bound=99.0, current_cpu=50.0) == "hold"
    assert engine.last_reason == "invalid_forecast"
    assert engine.actuator.replicas == before


def test_invalid_forecast_does_not_enter_the_adaptive_band():
    engine = _engine(adaptive_min_samples=1)
    engine.evaluate(float("nan"))
    engine.evaluate(float("inf"))
    assert len(engine.thresholds.window) == 0


def test_nan_upper_bound_is_ignored_not_acted_on():
    engine = _engine(use_upper_bound_risk=True)
    assert engine.evaluate(50.0, upper_bound=float("nan")) == "hold"
    assert engine.last_reason == "in_band"


def test_unknown_current_reading_blocks_scale_down_when_guarded():
    engine = _engine(scale_down_max_current_cpu=75.0)
    assert engine.evaluate(5.0, current_cpu=float("nan")) == "hold"
    assert engine.last_reason == "scale_down_guard_no_reading"
    assert engine.actuator.replicas == 3


@pytest.mark.parametrize("config_path", [CONFIG, DEMO_CONFIG])
def test_no_scale_down_while_cpu_is_high_in_shipped_configs(config_path):
    """However low the forecast, a container at or above the upper threshold
    keeps its capacity, in both shipped configurations."""
    cfg = _load(config_path)
    guard = cfg.get("scale_down_max_current_cpu")
    assert guard is not None and guard <= cfg.get("cpu_upper_threshold", 75.0)
    for current in (cfg.get("cpu_upper_threshold", 75.0) + 1, 90.0, 100.0):
        engine = _shipped_engine(config_path, Counter(replicas=3))
        engine.hysteresis.last_action_time = 0.0          # cooldown long over
        signal = engine.evaluate(0.0, upper_bound=0.0, current_cpu=current)
        assert signal != "scale_down" and engine.actuator.replicas >= 3
        if cfg.get("scale_up_on_current_cpu"):            # demo: the reactive floor adds one
            assert signal == "scale_up" and engine.last_reason == "current_cpu_high"
        else:                                             # config.yaml: the guard holds
            assert signal == "hold" and engine.last_reason == "scale_down_guard"


def test_nan_forecast_from_the_model_falls_back_explicitly(monkeypatch):
    """Real v4 bundle: a NaN input channel makes the network output NaN.
    predict_load() must fall back (mode 'fallback', cpu x 1.15), never 0.0."""
    import model.predict as P
    from preprocessing import load_csv
    df = load_csv(ROOT / "data" / "collected" / "metrics.csv").iloc[80000:80030].copy()
    df["memory_percent"] = np.nan
    window = [{"timestamp": r.timestamp.isoformat(), "cpu_percent": float(r.cpu_percent),
               "memory_percent": float(r.memory_percent), "request_rate": float(r.request_rate),
               "post_scaling": bool(r.post_scaling)} for r in df.itertuples()]
    P.reset_live_calibration()
    predicted, upper, anomaly = P.predict_load(window)
    assert P.get_forecast_mode() == "fallback"
    assert predicted == pytest.approx(min(100.0, window[-1]["cpu_percent"] * 1.15))
    assert upper == pytest.approx(min(100.0, window[-1]["cpu_percent"] * 1.3))
    assert anomaly is False


def test_no_reading_at_all_is_reported_unknown_not_zero():
    import model.predict as P
    P.reset_live_calibration()
    window = [{"timestamp": f"2026-11-25T10:{i:02d}:00", "cpu_percent": float("nan"),
               "memory_percent": 10.0, "request_rate": 0.0} for i in range(12)]
    predicted, upper, anomaly = P.predict_load(window)
    assert math.isnan(predicted) and math.isnan(upper) and anomaly is False
    assert P.get_forecast_mode() == "unavailable"
    engine = _engine(scale_down_max_current_cpu=75.0)
    assert engine.evaluate(predicted, upper, current_cpu=float("nan")) == "hold"


def test_finite_pct_refuses_nan_and_clamps_the_rest():
    import model.predict as P
    with pytest.raises(ValueError):
        P._finite_pct(float("nan"), "forecast")
    with pytest.raises(ValueError):
        P._finite_pct(float("inf"), "forecast")
    assert P._finite_pct(150.0, "x") == 100.0 and P._finite_pct(-3.0, "x") == 0.0


# ── R5: the request-rate sentinel never reaches the model ──────────────────
def test_request_rate_sentinel_is_replaced_by_last_valid_value():
    import model.predict as P
    window = [{"request_rate": 4}, {"request_rate": -1}, {"request_rate": "x"},
              {"request_rate": 7}, {"request_rate": -1}]
    out = P._sanitize_readings(window)
    assert [r["request_rate"] for r in out] == [4.0, 4.0, 4.0, 7.0, 7.0]
    assert window[1]["request_rate"] == -1                  # caller's list untouched
    assert P._sanitize_readings([{"request_rate": -1}])[0]["request_rate"] == 0.0


def test_cold_start_model_is_labelled_separately():
    import model.predict as P
    from preprocessing import load_csv
    df = load_csv(ROOT / "data" / "collected" / "metrics.csv").iloc[80000:80012]
    window = [{"timestamp": r.timestamp.isoformat(), "cpu_percent": float(r.cpu_percent),
               "memory_percent": float(r.memory_percent), "request_rate": float(r.request_rate)}
              for r in df.itertuples()]
    P.reset_live_calibration()
    P.predict_load(window)
    assert P.get_forecast_mode().startswith(("legacy_", "fallback"))


# ── R3: Docker failures are reported as failures (MOCKED actuators) ─────────
class FailingDocker(Counter):
    """MOCK: DockerActuator after a failed create/remove (returns False and
    sets last_error, as actuator/docker_scaler.py does)."""

    def scale_up(self):
        self.last_error = "500 Server Error: daemon unavailable"
        return False

    scale_down = scale_up


class RaisingDocker(Counter):
    """MOCK: the SDK raises (daemon down before any container call)."""

    def scale_up(self):
        raise ConnectionError("Error while fetching server API version")

    scale_down = scale_up


def test_docker_create_failure_is_an_error_not_max_reached():
    engine = _engine(FailingDocker())
    assert engine.evaluate(95.0) == "hold"
    assert engine.last_reason == "cpu_high_error"
    assert engine.hysteresis.last_action_time is None or engine.hysteresis.last_action_time == 0


def test_docker_exception_is_an_error_and_arms_no_cooldown():
    engine = _engine(RaisingDocker(), cooldown_seconds=180)
    assert engine.evaluate(95.0) == "hold"
    assert engine.last_reason == "cpu_high_error"
    assert not engine.hysteresis.is_cooling_down()


def test_capacity_limit_without_error_is_still_max_reached():
    engine = _engine(Counter(replicas=10, max_replicas=10))
    assert engine.evaluate(95.0) == "hold"
    assert engine.last_reason == "max_reached"


def test_actuator_resets_last_error_each_call(monkeypatch):
    from actuator.docker_scaler import DockerActuator
    act = DockerActuator({"max_containers": 0, "min_containers": 0})
    act.last_error = "stale error from an earlier call"
    monkeypatch.setattr(act, "_ensure_image_pulled", lambda: None)
    monkeypatch.setattr(act, "_workers", lambda: [])
    assert act.scale_up() is False and act.last_error is None     # capacity, not error
    act.last_error = "stale"
    assert act.scale_down() is False and act.last_error is None


def test_check_docker_reports_an_unreachable_daemon():
    import main

    class Client:
        def ping(self):
            raise ConnectionError("daemon not running")

    assert "daemon not running" in main.check_docker(SimpleNamespace(actuator=SimpleNamespace(client=Client())))
    assert main.check_docker(SimpleNamespace(actuator=None)) != ""

    class Up:
        def ping(self):
            return True

    assert main.check_docker(SimpleNamespace(actuator=SimpleNamespace(client=Up()))) == ""


def test_unknown_replica_count_is_not_zero():
    import main

    class Broken:
        def replica_count(self):
            raise ConnectionError("down")

    assert main._replica_count(SimpleNamespace(actuator=Broken())) is None
    assert main._replica_count(SimpleNamespace(actuator=None)) is None
    assert main._replica_count(SimpleNamespace(actuator=Counter(replicas=2))) == 2


# ── R7: workers are not capacity unless healthy AND serving ────────────────
def test_pool_mode_never_reports_traffic_serving_workers():
    from actuator.docker_scaler import DockerActuator

    class C:
        def __init__(self, name, health):
            self.name, self.id, self.short_id = name, name, name
            self.attrs = {"State": {"Status": "running", "Health": {"Status": health}},
                          "Created": name}

        def reload(self):
            pass

    act = DockerActuator({})
    workers = [C("w1", "healthy"), C("w2", "starting"), C("w3", "unhealthy")]
    act._workers = lambda: workers
    status = act.worker_status()
    assert all(r["traffic_serving"] is False for r in status)
    assert act.healthy_replica_count() == 1
    mode = act.describe_mode()
    assert mode["has_load_balancer"] is False and mode["traffic_serving_verified"] is False


# ── R4: stale or previous-session data is never treated as live ───────────
def _rec(ts):
    return SimpleNamespace(timestamp=ts, cpu_percent=10.0)


def test_window_is_cut_at_a_session_gap():
    import main
    old = [_rec(f"2026-11-24T10:00:{s:02d}") for s in range(0, 60, 30)]      # yesterday
    new = [_rec(f"2026-11-25T09:{m:02d}:00") for m in range(0, 5)]            # 60 s spacing
    trimmed = main._current_session(old + new, 90.0)
    assert [r.timestamp for r in trimmed] == [r.timestamp for r in new]
    assert main._current_session(new, 90.0) == new


def test_session_gap_follows_the_slower_poller(monkeypatch):
    import main
    monkeypatch.delenv("PROXIMASCALE_POLL_INTERVAL", raising=False)
    assert main._session_gap_seconds(5) == main.STALE_AFTER_POLLS * 30
    assert main._session_gap_seconds(60) == main.STALE_AFTER_POLLS * 60


def test_unparseable_timestamp_cuts_the_window():
    import main
    rows = [_rec("2026-11-25T09:00:00"), _rec("garbage"), _rec("2026-11-25T09:00:30")]
    assert [r.timestamp for r in main._current_session(rows, 90.0)] == ["2026-11-25T09:00:30"]


def test_stale_newest_record_is_detected():
    import main
    old = SimpleNamespace(timestamp=(pd.Timestamp.now() - pd.Timedelta(minutes=10)).isoformat())
    fresh = SimpleNamespace(timestamp=pd.Timestamp.now().isoformat())
    assert main._is_stale(old, 90) is True and main._is_stale(fresh, 90) is False


def test_previous_event_log_is_archived_not_deleted(tmp_path):
    import main
    events = tmp_path / "logs" / "events.csv"
    events.parent.mkdir()
    events.write_text("timestamp,actual_cpu\n2026-11-24T10:00:00,50\n", encoding="utf-8")
    target = main.archive_events_file(str(events))
    assert not events.exists()
    assert Path(target).read_text(encoding="utf-8").startswith("timestamp,actual_cpu")
    assert Path(target).parent.name == "archive"
    assert main.archive_events_file(str(events)) == ""         # nothing to move


# ── cooldown is applied consistently to both directions ────────────────────
def test_cooldown_gates_both_directions(monkeypatch):
    import decision.engine as engine_mod
    import decision.hysteresis as hysteresis_mod
    clock = SimpleNamespace(now=1000.0)
    fake_time = SimpleNamespace(time=lambda: clock.now)
    monkeypatch.setattr(engine_mod, "time", fake_time)
    monkeypatch.setattr(hysteresis_mod, "time", fake_time)
    monkeypatch.setattr(engine_mod, "log_scaling_event", lambda e: None)
    engine = _engine(cooldown_seconds=180)
    assert engine.evaluate(95.0) == "scale_up"
    clock.now += 60
    assert engine.evaluate(95.0) == "hold" and engine.last_reason == "cooldown"
    assert engine.evaluate(5.0) == "hold" and engine.last_reason == "cooldown"
    clock.now += 121
    assert engine.evaluate(5.0) == "scale_down"
    clock.now += 10
    assert engine.evaluate(95.0) == "hold" and engine.last_reason == "cooldown"


# ── R9: eval_dump --no-counterfactual reaches the --bundle (v4) path ────────
def test_bundle_cf_off_frame_clears_every_flag_and_leaves_the_input_alone():
    sys.path.insert(0, str(ROOT / "model"))
    import eval_dump
    df = pd.DataFrame({"cpu_percent": [10.0, 50.0, 60.0, 20.0],
                       "post_scaling": [False, True, True, False]})
    off = eval_dump.bundle_history_frame(df, counterfactual=False)
    assert not off["post_scaling"].any()
    assert df["post_scaling"].tolist() == [False, True, True, False]   # input not mutated
    assert eval_dump.bundle_history_frame(df, counterfactual=True) is df


def test_bundle_cf_off_frame_switches_the_correction_off():
    """corrected_window_cpu() is what StackedForecaster.history_inputs()
    applies to the frame it is given; on the cleared frame it is the identity."""
    sys.path.insert(0, str(ROOT / "model"))
    import eval_dump
    from forecast_metrics import corrected_window_cpu
    cpu = np.array([40.0, 40.0, 90.0, 90.0, 40.0, 40.0])
    df = pd.DataFrame({"cpu_percent": cpu,
                       "post_scaling": [False, False, True, True, False, False]})
    t_rows, w = np.array([5]), 6
    on = corrected_window_cpu(cpu, df["post_scaling"].to_numpy(bool), t_rows, w)[0]
    off_df = eval_dump.bundle_history_frame(df, counterfactual=False)
    off = corrected_window_cpu(cpu, off_df["post_scaling"].to_numpy(bool), t_rows, w)[0]
    assert np.allclose(off, cpu)
    assert np.allclose(on[2:4], 0.6 * 90.0 + 0.4 * 40.0)       # 70 on the flagged rows


def test_eval_dump_bundle_path_reads_the_cf_frame():
    """STATIC wiring check (source inspection, not a run): main() must hand
    history_inputs() the bundle_history_frame, or the flag is ignored again."""
    import inspect
    import re
    sys.path.insert(0, str(ROOT / "model"))
    import eval_dump
    src = inspect.getsource(eval_dump.main)
    assert re.search(r"history_inputs\(\s*bundle_history_frame\(full_df,\s*"
                     r"counterfactual=not args\.no_counterfactual\)", src)
    assert not re.search(r"history_inputs\(\s*full_df\s*,", src)


# ── R10: a missing worker image is reported at start-up (MOCKED client) ─────
def test_check_docker_reports_a_missing_worker_image():
    import main

    class Images:
        def __init__(self, local=(), pullable=()):
            self.local, self.pullable, self.pulled = set(local), set(pullable), []

        def get(self, name):
            if name not in self.local:
                raise LookupError(f"No such image: {name}")
            return name

        def pull(self, name):
            self.pulled.append(name)
            if name not in self.pullable:
                raise PermissionError("pull access denied")
            return name

    class Client:
        def __init__(self, images):
            self.images = images

        def ping(self):
            return True

    def engine(images, image="proximascale-worker:latest"):
        return SimpleNamespace(actuator=SimpleNamespace(client=Client(images), image=image))

    problem = main.check_docker(engine(Images()))
    assert "proximascale-worker:latest" in problem and "docker build" in problem
    assert "-t proximascale-worker:latest" in problem
    assert main.check_docker(engine(Images(local={"proximascale-worker:latest"}))) == ""
    pullable = Images(pullable={"proximascale-worker:latest"})
    assert main.check_docker(engine(pullable)) == ""
    assert pullable.pulled == ["proximascale-worker:latest"]


# ── R11: the dashboard's lead time is signed and never shows lag as lead ────
def _events(rows):
    t0 = pd.Timestamp("2026-11-25 22:00:27")
    return pd.DataFrame([{"timestamp": t0 + pd.Timedelta(seconds=s), "actual_cpu": cpu,
                          "signal": sig} for s, cpu, sig in rows])


def test_dashboard_lead_is_zero_for_the_rehearsal_step_spike():
    """results/recovery/e2e_live_run2/events.csv: the load jumped 0 -> 100 %
    within one poll and the first scale-up came in the row that saw it, then two
    more during the breach. The old metric showed 39 s for this run."""
    from dashboard.live_plot import lead_time
    rows = [(0, 0.03, "hold"), (32, 0.02, "hold"), (75, 100.0, "scale_up"),
            (107, 100.0, "hold"), (146, 100.0, "scale_up"), (178, 100.0, "hold"),
            (217, 100.0, "scale_up"), (249, 0.02, "hold"), (287, 0.02, "scale_down")]
    assert lead_time(_events(rows), 75.0) == 0.0


def test_dashboard_lead_is_negative_when_the_scale_up_came_late():
    from dashboard.live_plot import lead_time
    rows = [(0, 20.0, "hold"), (30, 90.0, "hold"), (60, 90.0, "scale_up"), (90, 30.0, "hold")]
    assert lead_time(_events(rows), 75.0) == -30.0


def test_dashboard_lead_is_positive_for_an_anticipating_scale_up():
    from dashboard.live_plot import lead_time
    rows = [(0, 30.0, "hold"), (30, 50.0, "scale_up"), (60, 65.0, "hold"),
            (90, 85.0, "hold"), (120, 90.0, "scale_up")]
    assert lead_time(_events(rows), 75.0) == 60.0


def test_dashboard_lead_ignores_scale_ups_of_an_earlier_breach_and_old_ones():
    from dashboard.live_plot import lead_time
    earlier = [(0, 30.0, "hold"), (30, 90.0, "scale_up"), (60, 30.0, "hold"),
               (90, 30.0, "hold"), (120, 90.0, "hold")]
    assert lead_time(_events(earlier), 75.0) is None      # nothing since the first breach
    stale = [(0, 30.0, "scale_up")] + [(30 * k, 30.0, "hold") for k in range(1, 12)] + [(360, 90.0, "hold")]
    assert lead_time(_events(stale), 75.0) is None        # 360 s before: not credited


def test_dashboard_lead_needs_a_visible_onset():
    from dashboard.live_plot import lead_time
    mid_breach = [(0, 90.0, "hold"), (30, 95.0, "scale_up"), (60, 40.0, "hold")]
    assert lead_time(_events(mid_breach), 75.0) is None
    unknown_before = [(0, float("nan"), "hold"), (30, 90.0, "scale_up")]
    assert lead_time(_events(unknown_before), 75.0) is None
    assert lead_time(pd.DataFrame(), 75.0) is None
