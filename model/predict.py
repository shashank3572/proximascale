"""
ProximaScale - Phase 9/12: Shared Interface (Residual-Stacking)
----------------------------------------------------------------
THE HANDOFF TO PERSON D. predict_load(window) is the one function the rest
of the system calls.

REWORKED for Phase 12's residual-stacking architecture:
    Counterfactual correction (Phase 7) -> Preprocess/scale (Phase 1)
    -> Prophet forecast for the window's OWN future timestamps (Phase 3/12)
    -> LSTM predicts the RESIDUAL + MC Dropout uncertainty (Phase 2, 5, 12)
    -> final = Prophet forecast + LSTM residual (ADDITION, not a weighted
       average -- ensemble.py's weighted blend is no longer used here)
    -> Anomaly check (Phase 6) -> Return

BREAKING CONTRACT CHANGE: every window dict now REQUIRES a 'timestamp' key
(datetime or ISO string), in addition to cpu_percent/memory_percent/
request_rate. Prophet needs real calendar timestamps to forecast against --
this is a genuine interface change Person D's live monitoring loop must
supply. Missing timestamps will trip the safe fallback path below, not crash.

Also fixes a real bug from the old version: predict_prophet(periods=3) used
to forecast forward from wherever Prophet's OWN training data ended, not
from the live window's actual current time. get_prophet_fitted() with
explicit future timestamps (computed from the window's own last reading)
anchors the forecast correctly regardless of how long ago Prophet was
trained relative to now.

NOTE (model loading): load_model() comes from tensorflow.keras.models. An
earlier tf_keras / TF_USE_LEGACY_KERAS approach was reverted because it
cannot read Keras-3-saved models. MODEL_PATH (model/lstm_model.py) must point
at the residual-stacking LSTM artifact; see model/saved/README.md.
"""

import json
import logging
import math
import os
import sys
import pickle
from pathlib import Path

import pandas as pd

# Bare imports below match the rest of model/*.py -- resolve them relative
# to this file regardless of what cwd the caller is running from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ORDER MATTERS on Windows: lstm_model (TensorFlow) must load BEFORE
# preprocessing (scikit-learn). scikit-learn's vendored vcomp140.dll and
# TensorFlow's libiomp5md.dll clash if the OpenMP runtime is initialised by
# scikit-learn first -- the process dies with an access violation/segfault on
# `import tensorflow`, before any of our code runs. Importing TensorFlow first
# is enough; no environment variable suppresses it. tools/sitecustomize.py
# enforces the same order for every other entry point (pytest, main.py,
# streamlit); this block keeps THIS module correct on its own too.
from lstm_model import MODEL_PATH, HORIZON
from preprocessing import FEATURE_COLS, scale_features, load_scaler, WINDOW_SIZE
from prophet_model import load_prophet_model, get_prophet_fitted
from uncertainty import predict_with_uncertainty
from anomaly import is_anomaly
from counterfactual import apply_counterfactual_correction

logger = logging.getLogger(__name__)

THIS_DIR = Path(__file__).parent
SAVED_DIR = THIS_DIR / "saved"
RESIDUAL_SCALER_PATH = SAVED_DIR / "scaler_residual.pkl"   # must match train.py exactly

# Frozen 90k synthetic training dataset the saved artifacts were fit on.
# Exported as a hint so main.py's SHAP background can sample the TRAINING
# distribution instead of inventing ad-hoc reference points.
TRAINING_DATA_HINT_PATH = THIS_DIR.parent / "data" / "collected" / "metrics.csv"

SAMPLING_INTERVAL_SECONDS = 30   # must match prophet_model.py's DEFAULT_FREQ ("30s")

# Bundle model (evaluation model search winner, see model/forecaster.py):
# Prophet + residual LSTM over 30 readings with Prophet's forecast as input.
# Used when the window holds at least BUNDLE_WINDOW readings; shorter windows
# (the first 15 minutes after a cold start) use the original 10-reading model
# above.
#
# The served bundle is v4: hx3_drop10 (dropout 0.1, 30-reading window, five
# input channels) trained on the original data plus data with varied spike
# shapes. model/saved/proximascale_v4/ is the ONLY bundle in this repository;
# proximascale_v2/ and proximascale_v3/ are absent, so requesting one is a hard
# error rather than a silent fallback to the 10-reading model (audit F6/A5).
# PROXIMASCALE_MODEL=legacy serves the original 10-reading model only.
_BUNDLES = {"v2": "proximascale_v2", "v3": "proximascale_v3", "v4": "proximascale_v4"}
DEFAULT_BUNDLE = "v4"


def resolve_bundle_dir(requested, saved_dir=None):
    """Map PROXIMASCALE_MODEL to a bundle folder, or None for the legacy model.

    unset / ''      -> the default bundle (v4)
    'legacy'        -> None (the original 10-reading model)
    'v2'/'v3'/'v4'  -> that bundle, which MUST exist and have a config.json
    anything else   -> ValueError

    Silently serving a different model from the one requested makes every
    downstream number unattributable, so a missing or unknown bundle raises.
    """
    saved_dir = Path(saved_dir) if saved_dir is not None else SAVED_DIR
    name = (requested or "").strip().lower()
    if not name:
        name = DEFAULT_BUNDLE
    if name == "legacy":
        return None
    if name not in _BUNDLES:
        raise ValueError(
            f"PROXIMASCALE_MODEL={requested!r} is not a known model bundle; use one "
            f"of {sorted(_BUNDLES)}, or 'legacy' for the original 10-reading model.")
    folder = saved_dir / _BUNDLES[name]
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(
            f"PROXIMASCALE_MODEL={requested!r} requests the {_BUNDLES[name]} bundle, "
            f"but {folder} is not present in this checkout. Refusing to fall back to "
            f"a different model; unset PROXIMASCALE_MODEL to serve "
            f"{_BUNDLES[DEFAULT_BUNDLE]}, or set it to 'legacy' for the original "
            "10-reading model.")
    return folder


BUNDLE_DIR = resolve_bundle_dir(os.environ.get("PROXIMASCALE_MODEL"))


def _bundle_config():
    if BUNDLE_DIR is None:
        return None
    try:
        return json.loads((BUNDLE_DIR / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_BUNDLE_CONFIG = _bundle_config()
BUNDLE_WINDOW = int(_BUNDLE_CONFIG["window"]) if _BUNDLE_CONFIG else None
V2_WINDOW = BUNDLE_WINDOW          # historical name, kept for existing callers
# Readings a caller should pass: enough for the bundle model when installed.
HISTORY_SIZE = max(WINDOW_SIZE, BUNDLE_WINDOW or 0)

# ---------------------------------------------------------------------------
# Live calibration (C2/C5)
# ---------------------------------------------------------------------------
# The saved Prophet model was fit on the frozen 90k SYNTHETIC dataset, whose
# diurnal baseline sits at ~50-57% CPU. A real container idles at 0.02-1%, so
# Prophet's ABSOLUTE level is meaningless live: every window inherited a ~52%
# offset and predictions never fell below ~49 even with the container idle.
#
# The residual LSTM was trained on `cpu(t+k) - prophet(t+k)`, so the *change*
# in (prophet + residual) over the 90 s horizon is the transferable part, while
# the LEVEL is not. Delta calibration re-anchors the forecast on the measured
# current CPU:
#
#   model_now  = prophet(now) + residual(t+1)     # model's implied level now
#   offset     = current_cpu - model_now
#   predicted  = (prophet(t+k) + residual(t+k)) + offset
#              = current_cpu + [forecast_k - model_now]
#
# i.e. exactly `live_prediction = current_cpu + predicted_cpu_delta`, where the
# delta keeps the model's learned trend/uncertainty and the absolute level is
# supplied by the live measurement. The residual(t+1) term is used as the proxy
# for residual(now): the model emits no t+0 step, and over one 30 s interval
# the residual is close to persistent.
#
# PROXIMASCALE_LIVE_CALIBRATION=off restores the old absolute (uncalibrated)
# behaviour, e.g. to reproduce historical numbers.
# A change smaller than CALIBRATION_DEADBAND (CPU percentage points) keeps the
# previous offset (no jitter), but a real workload change is applied at once --
# smoothing away a genuine 0->100% jump would be worse than a visible step.
CALIBRATION_DEADBAND = 1.0
_live_offset = None
FORECAST_MODE = "unknown"

# One warning per feature per process: a distribution shift is worth reporting
# once, not on every 30 s poll.
_range_warned = set()


def calibration_enabled() -> bool:
    """True unless PROXIMASCALE_LIVE_CALIBRATION=off/0/false/no."""
    return os.environ.get("PROXIMASCALE_LIVE_CALIBRATION", "delta").strip().lower() \
        not in {"off", "0", "false", "no", "none", "raw"}


def get_forecast_mode() -> str:
    """How the last predict_load() call produced its numbers.

    "delta_calibrated" -- anchored on the live CPU (default)
    "absolute"         -- raw model output (PROXIMASCALE_LIVE_CALIBRATION=off)
    "fallback"         -- predict_load()'s safe degraded path
    "unknown"          -- nothing predicted yet in this process
    """
    return FORECAST_MODE


def reset_live_calibration() -> None:
    """Forget the remembered offset (tests, or after a long monitoring gap)."""
    global _live_offset, FORECAST_MODE
    _live_offset = None
    FORECAST_MODE = "unknown"


def _apply_live_calibration(predicted, upper, model_now, current_cpu):
    """Re-anchor an absolute forecast on the live CPU level. Returns
    (predicted, upper, offset)."""
    global _live_offset
    if not calibration_enabled():
        return predicted, upper, 0.0

    raw_offset = float(current_cpu) - float(model_now)
    if _live_offset is None:
        offset = raw_offset
    elif abs(raw_offset - _live_offset) < CALIBRATION_DEADBAND:
        offset = _live_offset                      # deadband: ignore jitter
    else:
        offset = raw_offset                        # real change: apply at once
    _live_offset = offset
    return predicted + offset, upper + offset, offset


def _warn_once(key: str, message: str) -> None:
    if key not in _range_warned:
        _range_warned.add(key)
        logger.warning(message)
        print(f"[ProximaScale] WARNING: {message}")


def check_feature_ranges(df, scaler, names=None) -> list:
    """Detect live inputs outside the TRAINING scaler's fitted range (M5).

    A MinMaxScaler extrapolates: a memory reading of 0.7% against a fitted
    range of [22.0, 82.0] maps below 0, and a request rate of 3 against
    [0, 1446] maps to ~0.002. The model then sees a feature channel that is
    almost constant near the bottom of its training distribution. That is a
    distribution shift, not a bug in the scaler -- the honest response is to
    report it once and let the caller decide (retraining is the real fix).

    Audit B1: every channel the scaler was fitted on is checked, in the
    bundle's own feature order. For v4 that is all FIVE channels
    (cpu_percent, memory_percent, request_rate, yhat, yhat_f3). The two
    Prophet channels used to be skipped, and they are the most extrapolated
    inputs the live loop produces (Prophet is evaluated far past its fit end),
    so the old check could not report the worst offender.

    Inputs are reported, never silently clipped: clipping would hide the
    distribution shift from the operator and from the research record.

    Non-fatal by design: returns a list of human-readable notes.
    """
    notes = []
    try:
        lo = getattr(scaler, "data_min_", None)
        hi = getattr(scaler, "data_max_", None)
        if lo is None or hi is None:
            return notes
        if names is None:
            # No explicit order given: fall back to the legacy three-channel
            # order, and only when the scaler has that many channels.
            names = list(FEATURE_COLS) if len(lo) <= len(FEATURE_COLS) else []
        non_finite = (float("inf"), float("-inf"))
        for i, name in enumerate(names):
            if i >= len(lo) or name not in df.columns:
                continue
            raw = pd.to_numeric(df[name], errors="coerce")
            invalid = int(raw.isna().sum() + raw.isin(non_finite).sum())
            values = raw[raw.notna() & ~raw.isin(non_finite)]
            if invalid:
                note = (f"feature '{name}' has {invalid} missing or non-finite "
                        f"value(s) in the live window; the model sees an "
                        f"extrapolated channel.")
                notes.append(note)
                _warn_once(f"range:{name}:invalid", note)
            if values.empty:
                continue
            vmin, vmax = float(values.min()), float(values.max())
            low, high = float(lo[i]), float(hi[i])
            if vmin < low or vmax > high:
                overshoot = max(low - vmin, vmax - high)
                note = (f"feature '{name}' live range [{vmin:.2f}, {vmax:.2f}] is "
                        f"outside the training range [{low:.2f}, {high:.2f}] by "
                        f"{overshoot:.2f}; the model sees an extrapolated input "
                        f"channel. Consider retraining on live-scale data.")
                notes.append(note)
                _warn_once(f"range:{name}", note)
    except Exception as e:                      # diagnostics must never break a forecast
        logger.debug("feature-range check skipped: %s", e)
    return notes

# Lazy-loaded, module-level cache -- populated on first call, reused after.
_model = None
_scaler = None
_residual_scaler = None
_prophet_model = None
_forecaster = None


def _load_forecaster():
    """The v2 bundle (3 LSTMs + scalers), loaded once, sharing Prophet."""
    global _forecaster, _prophet_model
    if _forecaster is None:
        from forecaster import StackedForecaster
        if _prophet_model is None:
            _prophet_model = load_prophet_model()
        _forecaster = StackedForecaster(BUNDLE_DIR, _prophet_model)
        print(f"[ProximaScale] v2 model loaded from {BUNDLE_DIR} "
              f"({len(_forecaster.members)} members, {_forecaster.window}-reading window)")
    return _forecaster


def _uses_v2(window):
    return V2_WINDOW is not None and len(window) >= V2_WINDOW


def _to_dicts(window):
    if window and hasattr(window[0], "to_dict"):
        return [record.to_dict() for record in window]
    return list(window)


def _sanitize_readings(window):
    """Recovery fix R5: the collector writes request_rate = -1 when the app's
    request counter is unreachable (a visible sentinel in the CSV). A negative
    rate is not a measurement and is outside every scaler's fitted range, so
    it never reaches the model: it is replaced by the newest valid rate
    before it in the window (0.0 if there is none). Non-numeric values are
    treated the same way. Returns new dicts; the caller's list is untouched."""
    out, last_valid = [], None
    for reading in window:
        reading = dict(reading)
        try:
            rate = float(reading.get("request_rate", 0.0))
        except (TypeError, ValueError):
            rate = float("nan")
        if not math.isfinite(rate) or rate < 0:
            _warn_once("request_rate_sentinel",
                       "request_rate unavailable (sentinel/negative) in the live window; "
                       "using the last valid rate instead")
            rate = last_valid if last_valid is not None else 0.0
        else:
            last_valid = rate
        reading["request_rate"] = rate
        out.append(reading)
    return out


def _finite_pct(value, name):
    """Recovery fix R2: clamp a CPU % into 0-100, but REFUSE a non-finite
    value. min(100, max(0, nan)) is 0.0 in Python, so a NaN forecast used to
    reach the engine as "0 % CPU", i.e. a scale-down signal. Raising here
    sends predict_load() to its explicit fallback instead."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite {name}: {value!r}")
    return min(100.0, max(0.0, value))


def _load_artifacts():
    """Loads the trained LSTM, feature scaler, residual scaler, and Prophet
    model ONCE. The .h5 file is tens of MB and must never be reloaded from
    disk on every call."""
    global _model, _scaler, _residual_scaler, _prophet_model
    if _model is None:
        from tensorflow.keras.models import load_model
        _model = load_model(MODEL_PATH, compile=False)
        print(f"[ProximaScale] LSTM model loaded from {MODEL_PATH}")
    if _scaler is None:
        _scaler = load_scaler()
        print("[ProximaScale] Feature scaler loaded")
    if _residual_scaler is None:
        with open(RESIDUAL_SCALER_PATH, "rb") as f:
            _residual_scaler = pickle.load(f)
        print("[ProximaScale] Residual scaler loaded")
    if _prophet_model is None:
        _prophet_model = load_prophet_model()
        print("[ProximaScale] Prophet model loaded")


def prepare_scaled_window(window):
    """Shared window preprocessing: counterfactual correction (cpu_percent
    only) + feature scaling with the trained scaler. predict_load() uses this
    to build its LSTM input, and main.py's SHAP wiring uses it to rebuild the
    EXACT same input for attribution -- one source of truth for both.

    window: dicts (or MetricRecord objects with .to_dict()), oldest -> newest,
    length == WINDOW_SIZE. Returns (scaled, corrected_cpu):
        scaled        : np.ndarray shape (WINDOW_SIZE, 3) -- the LSTM input
        corrected_cpu : np.ndarray of the counterfactual-corrected cpu series
                        (predict_load's anomaly check consumes this)
    Requires _load_artifacts() to have run (needs the fitted feature scaler).
    """
    window = _to_dicts(window)
    if _uses_v2(window):
        # v2: the newest V2_WINDOW readings, scaled for the first member
        # (the one main.py's SHAP attribution explains).
        fc = _load_forecaster()
        df = pd.DataFrame(window[-V2_WINDOW:])
        raw, _, corrected = fc.window_inputs(df)
        return fc.scale(raw[None])[0], corrected
    window = window[-WINDOW_SIZE:]

    df = pd.DataFrame(window)
    if "timestamp" not in df.columns:
        raise ValueError("window dicts must include 'timestamp' for Phase 12's Prophet lookup")
    if "post_scaling" not in df.columns:
        df["post_scaling"] = False

    # Counterfactual correction FIRST (cpu_percent only), matching how
    # the model was trained.
    df = apply_counterfactual_correction(df)
    df["cpu_percent"] = df["cpu_percent_corrected"]

    # Preprocess with the SAME feature scaler fit during training.
    return scale_features(df, _scaler), df["cpu_percent"].values


def get_shap_artifacts():
    """(keras_model, feature_scaler) after ensuring artifacts are loaded.
    Lets main.py's SHAP wiring reuse the cached model instead of loading the
    .h5 a second time."""
    _load_artifacts()
    return _model, _scaler


V2_FEATURE_NAMES = {"cpu_percent": "CPU%", "memory_percent": "Memory%",
                    "request_rate": "Request Rate", "yhat": "Prophet (now)",
                    "yhat_f3": "Prophet (+90 s)", "resid": "CPU - Prophet"}


def get_bundle_shap_artifacts():
    """(keras_model, feature_names) of the v2 member that SHAP explains,
    matching prepare_scaled_window()'s v2 input."""
    fc = _load_forecaster()
    return fc.members[0][0], [V2_FEATURE_NAMES.get(n, n) for n in fc.inputs]


def predict_load(window, n_passes=None):
    """
    window: list of dicts, oldest -> newest, at least WINDOW_SIZE (10) long;
    pass HISTORY_SIZE readings. With V2_WINDOW (30) or more the v2 model
    serves the forecast; with 10-29 the original 10-reading model does.
    Each dict needs 'timestamp', 'cpu_percent', 'memory_percent',
    'request_rate'; an optional 'post_scaling' bool defaults to False.

    Returns (predicted_load, upper_bound, is_anomaly_flag):
        predicted_load : float, forecast CPU % ~90s ahead
                         (= Prophet's forecast + LSTM's residual forecast)
        upper_bound    : float, (Prophet forecast + LSTM residual mean)
                         + 2*std of the LSTM's residual uncertainty, for
                         that same step
        is_anomaly_flag: bool, whether the latest (corrected) reading is a spike

    Both load values are clamped to the physical 0–100 CPU% range.

    Never raises -- on any internal failure it falls back to
    (current_cpu * 1.15, current_cpu * 1.3, False): the degraded forecast is a
    small conservative overshoot of the last measured CPU, and is_anomaly is
    False because a failed model run has NOT detected anything. A fallback
    that reported True would let a broken artifact masquerade as a real spike
    and force scale-ups on every poll. Person D's main loop still never dies
    because of us.

    The returned level is calibrated onto the observed CPU (see
    _apply_live_calibration); get_forecast_mode() reports which path ran.
    """
    global FORECAST_MODE, _live_offset
    # Accept MetricRecord objects from monitoring.storage
    # and dictionaries from tests/direct callers.
    window = _sanitize_readings(_to_dicts(window))

    try:
        current_cpu = float(window[-1].get("cpu_percent", 0.0)) if window else 0.0
    except (TypeError, ValueError):
        current_cpu = float("nan")

    try:
        if len(window) < WINDOW_SIZE:
            raise ValueError(f"window must have at least {WINDOW_SIZE} readings, got {len(window)}")

        if _uses_v2(window):
            return _predict_v2(window, n_passes)
        window = window[-WINDOW_SIZE:]

        _load_artifacts()

        # Prophet forecast, anchored to THIS window's own last timestamp --
        # not to wherever Prophet's training data happened to end.
        last_ts = pd.Timestamp(window[-1]["timestamp"])
        step = pd.Timedelta(seconds=SAMPLING_INTERVAL_SECONDS)
        future_timestamps = [last_ts + step * i for i in range(1, HORIZON + 1)]
        prophet_forecast = get_prophet_fitted(_prophet_model, future_timestamps)
        # Prophet's value AT the window's last reading -- the anchor the live
        # calibration re-bases onto the measured CPU.
        prophet_now = get_prophet_fitted(_prophet_model, [last_ts])[0]

        # Counterfactual correction + feature scaling (shared helper so the
        # SHAP attribution in main.py sees the identical LSTM input).
        scaled, corrected_cpu = prepare_scaled_window(window)
        window_scaled = scaled.reshape(1, WINDOW_SIZE, -1)

        # LSTM forecast of the RESIDUAL + MC Dropout uncertainty (Phase 5),
        # inverse-transformed with the residual scaler (1 column, no padding
        # trick needed -- unlike the old 3-feature cpu_percent scaler).
        uncertainty_kwargs = {"n_passes": n_passes} if n_passes is not None else {}
        uncertainty = predict_with_uncertainty(
            _model, window_scaled, _residual_scaler,
            inverse_transform_fn=lambda values: _residual_scaler.inverse_transform(
                values.reshape(-1, 1)
            ).flatten(),
            **uncertainty_kwargs,
        )

        # Final = Prophet's forecast + LSTM's residual forecast (ADDITION,
        # per the reference paper's architecture -- not a weighted average).
        final_mean = [p + r for p, r in zip(prophet_forecast, uncertainty["mean"])]
        final_upper_bound = [p + r for p, r in zip(prophet_forecast, uncertainty["upper_bound"])]

        predicted_load = final_mean[-1]            # farthest step, ~90s ahead
        upper_bound = final_upper_bound[-1]

        # C2/C5: re-anchor the absolute level on the live measurement.
        model_now = prophet_now + uncertainty["mean"][0]
        predicted_load, upper_bound, offset = _apply_live_calibration(
            predicted_load, upper_bound, model_now, current_cpu)
        # The 10-reading cold-start model is NOT the evaluated v4 bundle: its
        # mode is labelled so logs and the dashboard can tell them apart.
        FORECAST_MODE = "legacy_" + ("delta_calibrated" if calibration_enabled() else "absolute")
        if offset:
            logger.debug("live calibration offset %+.2f (model_now=%.2f, live=%.2f)",
                         offset, model_now, current_cpu)

        # CPU% is physically bounded at 0–100. Prophet + residual + 2σ can
        # overshoot (observed live: upper bounds of 102–156 while the
        # container was pegged at 100); clamping keeps the decision engine's
        # thresholds meaningful. The clamp preserves ORDER, so a bound above
        # 100 still reads as "very high risk" to the engine.
        predicted_load = _finite_pct(predicted_load, "forecast")
        upper_bound = _finite_pct(upper_bound, "upper bound")

        # Sanity check against the TRAINING scaler's fitted range: a MinMax
        # scaler projects anything outside [min, max] outside [0, 1] too, so
        # a fully-saturated input window (min==max) quietly degrades to all
        # zeros and the LSTM's "forecast" is whatever the bias terms give.
        # Observed live: real ~100% CPU fed into a scaler fit on data capped
        # at 93.5% produced predicted=upper=100.0 with no spread at all.
        try:
            lo, hi = float(_scaler.data_min_[0]), float(_scaler.data_max_[0])
            if lo >= hi:
                logger.warning(
                    "Feature scaler has a degenerate CPU range "
                    f"[{lo}, {hi}] -- saturated windows will produce flat, "
                    "uninformative forecasts. Retrain on data that includes "
                    "saturated samples."
                )
        except Exception:
            pass

        # M5: report live/training distribution shifts once per process.
        check_feature_ranges(pd.DataFrame(window), _scaler, FEATURE_COLS)

        anomaly_flag = is_anomaly(corrected_cpu)

        return float(predicted_load), float(upper_bound), bool(anomaly_flag)

    except Exception as e:
        # Loud on purpose: a broken artifact/dependency makes EVERY call fall
        # back. The fallback reports is_anomaly=False so a degraded model can
        # not masquerade as a real spike and force scale-ups (C4).
        logger.error("predict_load FALLBACK (%s): %s", type(e).__name__, e)
        print(f"[ProximaScale] ERROR in predict_load, using fallback: {e}")
        FORECAST_MODE = "fallback"
        # The degraded path re-anchors too, so it cannot inherit a stale
        # absolute baseline either.
        _live_offset = None
        if not math.isfinite(current_cpu):
            # No usable reading either: report "unknown" (NaN), which the
            # engine turns into a hold (reason invalid_forecast), instead of
            # a 0 % forecast that would read as a scale-down signal.
            FORECAST_MODE = "unavailable"
            return float("nan"), float("nan"), False
        fallback_mean = min(100.0, max(0.0, current_cpu * 1.15))
        fallback_upper = min(100.0, max(0.0, current_cpu * 1.3))
        return float(fallback_mean), float(fallback_upper), False


def _predict_v2(window, n_passes=None):
    """predict_load() with the v2/v4 bundle. The anomaly flag is computed
    exactly as before, on the newest WINDOW_SIZE readings.

    Live calibration uses the bundle's own Prophet channel at the window's last
    reading plus the model's first-horizon residual as its estimate of "now".
    """
    global FORECAST_MODE
    fc = _load_forecaster()
    df = pd.DataFrame(window[-V2_WINDOW:])
    raw, prophet_future, _ = fc.window_inputs(df)
    out = fc.forecast(raw[None], prophet_future[None],
                      n_passes=n_passes or int(_BUNDLE_CONFIG.get("default_passes", 30)))
    mean = float(out["mean"][0, -1])
    upper = float(out["upper"][0, -1])

    # Prophet's value at the window's last timestamp and the model's residual
    # for t+1 (the model emits no t+0 step; over one 30 s interval the residual
    # is close enough to persistent to stand in as "now").
    last_ts = pd.to_datetime(df["timestamp"].iloc[-1])
    prophet_now = float(get_prophet_fitted(fc.prophet_model, [last_ts])[0])
    resid_t1 = float(out["mean"][0, 0]) - float(prophet_future[0])
    model_now = prophet_now + resid_t1

    current_cpu = float(df["cpu_percent"].iloc[-1])
    calibrated, calibrated_upper, _ = _apply_live_calibration(
        mean, upper, model_now, current_cpu)
    FORECAST_MODE = "delta_calibrated" if calibration_enabled() else "absolute"

    check_feature_ranges(df, fc.members[0][1], fc.inputs)

    predicted_load = _finite_pct(calibrated, "forecast")
    upper_bound = _finite_pct(calibrated_upper, "upper bound")
    recent = pd.DataFrame(window[-WINDOW_SIZE:])
    if "post_scaling" not in recent.columns:
        recent["post_scaling"] = False
    corrected = apply_counterfactual_correction(recent)["cpu_percent_corrected"].values
    return predicted_load, upper_bound, bool(is_anomaly(corrected))


if __name__ == "__main__":
    from preprocessing import load_csv

    csv_path = THIS_DIR.parent / "data" / "collected" / "metrics.csv"
    df = load_csv(csv_path)

    last_10 = df.tail(WINDOW_SIZE)[["timestamp", "cpu_percent", "memory_percent", "request_rate"]]
    window = last_10.to_dict("records")

    predicted_load, upper_bound, anomaly_flag = predict_load(window)
    print(f"[ProximaScale] predict_load() -> predicted_load={predicted_load:.2f}, "
          f"upper_bound={upper_bound:.2f}, is_anomaly={anomaly_flag}")

    assert isinstance(predicted_load, float), "predicted_load must be a native float"
    assert isinstance(upper_bound, float), "upper_bound must be a native float"
    assert isinstance(anomaly_flag, bool), "is_anomaly must be a native bool"

    print("[ProximaScale] Type checks passed.")

    fallback_result = predict_load(window[:5])
    print(f"[ProximaScale] Fallback test (short window): {fallback_result}")
    # The fallback is a degraded forecast, not a detection: it must NOT claim
    # an anomaly, otherwise a broken artifact forces scale-ups every poll.
    assert fallback_result[2] is False, "Fallback must report is_anomaly=False"
    assert 0.0 <= fallback_result[0] <= 100.0
    assert 0.0 <= fallback_result[1] <= 100.0

    # ---- The SERVED path: HISTORY_SIZE readings -> the v4 bundle ----------
    # The block above exercises the 10-reading cold-start model. That is not
    # what the system serves once 30 readings exist, so it is checked here:
    # window 30, five input channels, 90 s horizon, delta-calibrated output.
    if HISTORY_SIZE > WINDOW_SIZE:
        history = df.tail(HISTORY_SIZE)[["timestamp", "cpu_percent", "memory_percent",
                                        "request_rate"]].to_dict("records")
        forecaster = _load_forecaster()
        assert forecaster.window == HISTORY_SIZE, (
            f"bundle window {forecaster.window} != HISTORY_SIZE {HISTORY_SIZE}")
        assert len(forecaster.inputs) == 5, (
            f"the v4 bundle takes 5 channels, got {forecaster.inputs}")
        v4_pred, v4_upper, v4_flag = predict_load(history)
        assert math.isfinite(v4_pred) and math.isfinite(v4_upper), "non-finite v4 output"
        assert 0.0 <= v4_pred <= 100.0 and 0.0 <= v4_upper <= 100.0, "v4 output out of range"
        assert v4_upper >= v4_pred - 1e-6, "upper bound sits below the mean"
        assert isinstance(v4_flag, bool)
        assert get_forecast_mode() == "delta_calibrated", get_forecast_mode()
        print(f"[ProximaScale] v4 path: {forecaster.window} readings, "
              f"{len(forecaster.inputs)} channels, mode={get_forecast_mode()}, "
              f"predicted={v4_pred:.2f}, upper={v4_upper:.2f}, anomaly={v4_flag}")

    print("[ProximaScale] predict_load() self-test PASSED.")
