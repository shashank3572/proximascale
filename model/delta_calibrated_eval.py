"""
ProximaScale - Final submission: the DEPLOYED prediction path, scored
----------------------------------------------------------------------
Audit F1/B3. Every published forecasting number (RMSE 4.347, MAE 2.679, lead
58.17 s, calibrated coverage 94.85 %) scores the bundle's ABSOLUTE output --
``StackedForecaster.forecast()``, i.e. Prophet + residual. The live control
loop does not serve that number: ``model/predict.py::_predict_v2`` passes the
forecast through ``_apply_live_calibration`` first, which re-anchors it on the
measured CPU:

    model_now = prophet(now) + residual(t+1)
    offset    = current_cpu - model_now
    served    = forecast + offset          (both mean and upper bound)

So the number the engine acts on is ``current_cpu + forecast_delta``. On
synthetic data Prophet's level is nearly right and the two almost coincide; on
live data they do not. This script measures the difference on the frozen test
split instead of asserting it.

WHAT IT DOES
  1. Reads an existing eval_dump.py folder (default results/eval_dump/v4_verify)
     -- it does NOT reload the model, retrain anything, or touch a scaler.
  2. Applies the DEPLOYED calibration function itself, sequentially, in
     timestamp order, exactly as the 30 s control loop would (including the
     1.0 pp deadband, which is stateful).
  3. Writes a derived dump whose predicted_load/upper_bound columns are the
     calibrated values, so model/decision_replay.py can score the deployed
     decision path unchanged.
  4. Scores absolute vs calibrated with evaluate.py's own metric definitions
     (RMSE, MAE, lead time, spike anticipation) plus interval coverage.

The derived dump is clearly labelled as derived in its meta.json: it is a
re-scoring of the committed dump, not an independent model run.

Usage (from the repo root):
    python model/delta_calibrated_eval.py
    python model/delta_calibrated_eval.py --dump results/eval_dump/v4_verify \
        --out-dump results/eval_dump/v4_verify_delta \
        --out-dir results/forecast_metrics/final_submission_2026
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

import evaluate as ev                      # noqa: E402  (metric definitions only)
import predict as predict_mod              # noqa: E402  (the deployed calibration)
from preprocessing import chronological_split, load_csv   # noqa: E402

DATA_CSV = REPO_ROOT / "data" / "collected" / "metrics.csv"
DEFAULT_DUMP = REPO_ROOT / "results" / "eval_dump" / "v4_verify"
DEFAULT_OUT_DUMP = REPO_ROOT / "results" / "eval_dump" / "v4_verify_delta"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "forecast_metrics" / "final_submission_2026"

# The dump columns that carry the served forecast, and their uncalibrated twins.
CALIBRATED_COLUMNS = {
    "predicted_load": "hybrid_mean_t3",
    "upper_bound": "hybrid_upper_t3",
    "hybrid_mean_t1": "hybrid_mean_t1",
    "hybrid_mean_t2": "hybrid_mean_t2",
    "hybrid_mean_t3": "hybrid_mean_t3",
    "hybrid_upper_t3": "hybrid_upper_t3",
}


def _log(message):
    print(f"[ProximaScale] {message}", flush=True)


def _display(path):
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def calibrate_frame(df):
    """Apply predict._apply_live_calibration() to one seed's dump, in order.

    model_now is prophet(now) + residual(t+1). The dump already stores that
    sum as hybrid_mean_t1 (= prophet_t1 + residual_t1), so no model call is
    needed. Offsets are accumulated by the real function, so the 1.0 pp
    deadband behaves exactly as it does live.
    """
    predict_mod.reset_live_calibration()
    offsets = np.empty(len(df), dtype=float)
    for i, row in enumerate(df.itertuples(index=False)):
        current_cpu = float(row.current_cpu)
        model_now = float(row.hybrid_mean_t1)
        _, _, offset = predict_mod._apply_live_calibration(
            0.0, 0.0, model_now, current_cpu)
        offsets[i] = offset
    out = df.copy()
    for target, source in CALIBRATED_COLUMNS.items():
        out[target] = np.clip(df[source].to_numpy(dtype=float) + offsets, 0.0, 100.0)
    out["calibration_offset"] = offsets
    return out


def score(pred_by_t, target_by_t, actual, onsets, threshold):
    """evaluate.py's Table II scoring for one prediction series."""
    leads = [ev._lead_time_for_method(pred_by_t, target_by_t, onset, threshold)
             for onset in onsets]
    pred = np.asarray([pred_by_t[t] for t in sorted(pred_by_t)], dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))),
        "mae": float(np.mean(np.abs(pred - actual))),
        "bias": float(np.mean(pred - actual)),
        "lead_mean_s": float(np.mean(leads)) if leads else float("nan"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score the deployed delta-calibrated prediction path on the test split.")
    parser.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    parser.add_argument("--out-dump", type=Path, default=DEFAULT_OUT_DUMP)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    started = datetime.now()
    with open(args.dump / "meta.json", encoding="utf-8") as f:
        source_meta = json.load(f)
    settings = source_meta["settings"]
    threshold = float(settings["table_ii_scale_threshold"])

    _, test_df = chronological_split(load_csv(DATA_CSV), settings["train_frac"])
    cpu = test_df["cpu_percent"].to_numpy(dtype=float)
    onsets = ev._detect_spike_onsets(cpu, threshold)
    _log(f"dump {_display(args.dump)} | {len(onsets)} spike onsets @ {threshold:g}% | "
         f"counterfactual at inference: {settings.get('counterfactual_at_inference')}")

    files = sorted(args.dump.glob("dump_seed*.csv"))
    if not files:
        raise FileNotFoundError(f"no dump_seed*.csv in {args.dump}")

    args.out_dump.mkdir(parents=True, exist_ok=True)
    rows, per_seed = [], []
    for path in files:
        df = pd.read_csv(path)
        seed = int(df["seed"].iloc[0])
        calibrated = calibrate_frame(df)

        t_values = df["t"].tolist()
        target_by_t = dict(zip(t_values, df["target"].tolist()))
        actual = df["actual_t3"].to_numpy(dtype=float)

        absolute = score(dict(zip(t_values, df["predicted_load"].to_numpy())),
                         target_by_t, actual, onsets, threshold)
        delta = score(dict(zip(t_values, calibrated["predicted_load"].to_numpy())),
                      target_by_t, actual, onsets, threshold)

        abs_cover = float(np.mean(actual <= df["upper_bound"].to_numpy(dtype=float)))
        delta_cover = float(np.mean(actual <= calibrated["upper_bound"].to_numpy(dtype=float)))
        abs_width = float(np.mean(df["upper_bound"] - df["predicted_load"]))
        delta_width = float(np.mean(calibrated["upper_bound"] - calibrated["predicted_load"]))
        spike = actual > threshold

        per_seed.append({
            "seed": seed,
            "absolute_rmse": absolute["rmse"], "delta_rmse": delta["rmse"],
            "absolute_mae": absolute["mae"], "delta_mae": delta["mae"],
            "absolute_bias": absolute["bias"], "delta_bias": delta["bias"],
            "absolute_lead_s": absolute["lead_mean_s"], "delta_lead_s": delta["lead_mean_s"],
            "absolute_coverage": abs_cover, "delta_coverage": delta_cover,
            "absolute_coverage_above_75": float(np.mean(actual[spike] <=
                                                        df["upper_bound"].to_numpy(float)[spike])),
            "delta_coverage_above_75": float(np.mean(actual[spike] <=
                                                      calibrated["upper_bound"].to_numpy(float)[spike])),
            "absolute_width": abs_width, "delta_width": delta_width,
            "offset_mean": float(calibrated["calibration_offset"].mean()),
            "offset_abs_mean": float(calibrated["calibration_offset"].abs().mean()),
            "offset_min": float(calibrated["calibration_offset"].min()),
            "offset_max": float(calibrated["calibration_offset"].max()),
        })

        calibrated.to_csv(args.out_dump / path.name, index=False, float_format="%.6f")
        _log(f"  seed {seed}: RMSE {absolute['rmse']:.4f} -> {delta['rmse']:.4f} | "
             f"MAE {absolute['mae']:.4f} -> {delta['mae']:.4f} | "
             f"coverage {abs_cover:.4f} -> {delta_cover:.4f} | "
             f"mean |offset| {calibrated['calibration_offset'].abs().mean():.2f} pp")

    frame = pd.DataFrame(per_seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / "absolute_vs_delta_per_seed.csv", index=False,
                 float_format="%.6g")

    summary = {"metric": [], "absolute": [], "delta_calibrated": [], "delta_minus_absolute": []}
    for key, label in [("rmse", "RMSE"), ("mae", "MAE"), ("bias", "mean bias"),
                       ("lead_s", "mean lead time (s)"),
                       ("coverage", "95% upper-bound coverage"),
                       ("coverage_above_75", "coverage above 75% CPU"),
                       ("width", "mean bound width (pp)")]:
        a = float(frame[f"absolute_{key}"].mean())
        d = float(frame[f"delta_{key}"].mean())
        summary["metric"].append(label)
        summary["absolute"].append(a)
        summary["delta_calibrated"].append(d)
        summary["delta_minus_absolute"].append(d - a)
    table = pd.DataFrame(summary)
    table.to_csv(args.out_dir / "absolute_vs_delta.csv", index=False, float_format="%.6g")

    derived_meta = dict(source_meta)
    derived_meta.update({
        "derived_from": _display(args.dump),
        "derived_at": started.isoformat(timespec="seconds"),
        "derivation": ("predicted_load/upper_bound/hybrid_* re-anchored with "
                       "model/predict.py::_apply_live_calibration (offset = current_cpu - "
                       "hybrid_mean_t1, 1.0 pp deadband, sequential in timestamp order). "
                       "No model was reloaded, retrained, or rescaled; the absolute columns "
                       "of the source dump are unchanged there."),
        "settings": {**settings, "live_calibration": "delta_calibrated"},
    })
    with open(args.out_dump / "meta.json", "w", encoding="utf-8") as f:
        json.dump(derived_meta, f, indent=2, default=str)

    meta = {
        "created": started.isoformat(timespec="seconds"),
        "source_dump": _display(args.dump),
        "derived_dump": _display(args.out_dump),
        "n_seeds": len(files),
        "n_windows": int(len(pd.read_csv(files[0]))),
        "spike_onsets": len(onsets),
        "spike_threshold": threshold,
        "definitions": {
            "absolute": "predict_load = clip(hybrid_mean_t3, 0, 100): the bundle's "
                        "Prophet + residual output (what Table II scores)",
            "delta_calibrated": "predict_load = clip(hybrid_mean_t3 + offset, 0, 100) with "
                                "offset = current_cpu - hybrid_mean_t1, i.e. the value the "
                                "live control loop serves (model/predict.py::_predict_v2)",
            "lead_time": "evaluate.py::_lead_time_for_method on the t+3 series at the "
                         "75% threshold (same definition as Table II)",
        },
        "summary": table.to_dict(orient="records"),
    }
    with open(args.out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    _log(f"Wrote {_display(args.out_dump)} and {_display(args.out_dir)}")
    return table


if __name__ == "__main__":
    main()
