"""
ProximaScale - Recovery experiment R1: live delta calibration on the frozen test split
-------------------------------------------------------------------------------------
model/predict.py (since the 2026-11-24 audit merge) re-anchors every live
forecast on the measured CPU ("delta calibration", on by default):

    model_now = prophet(t) + (mean(t+1) - prophet(t+1))
    offset    = current_cpu - model_now      (kept if it moved < 1 pp: deadband)
    predicted = clamp(mean(t+3) + offset),  upper = clamp(upper(t+3) + offset)

Every published forecast and decision number (Table II, the D1 replay) was
produced WITHOUT it (eval_dump.py calls the forecaster directly). This script
applies predict.py's exact rule, deadband state included, to an existing
eval_dump.py dump, one seed at a time in time order, and writes a new dump in
the same format, so forecast_metrics.py and decision_replay.py can score the
live forecasting mode with the same protocol. Nothing is re-trained or
re-tuned, and the input dump is not modified.

    python model/calibration_mode_eval.py --dump results/eval_dump/v4_tuned \
        --out results/eval_dump/v4_tuned_delta
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEADBAND = 1.0          # model/predict.py CALIBRATION_DEADBAND


def calibrate(dump, prophet_now, deadband=DEADBAND):
    """The offsets predict.py would have applied to this seed's windows, in order."""
    model_now = prophet_now + (dump["hybrid_mean_t1"].to_numpy(float)
                               - dump["prophet_t1"].to_numpy(float))
    raw = dump["current_cpu"].to_numpy(float) - model_now
    offsets = np.empty_like(raw)
    prev = None
    for i, r in enumerate(raw):
        if prev is None or abs(r - prev) >= deadband:
            prev = r
        offsets[i] = prev
    return offsets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.dump.resolve():
        raise SystemExit("--out must differ from --dump (the input dump is never modified)")

    from prophet_model import get_prophet_fitted, load_prophet_model
    files = sorted(args.dump.glob("dump_seed*.csv"))
    if not files:
        raise SystemExit(f"no dump_seed*.csv in {args.dump}")
    first = pd.read_csv(files[0])
    stamps = pd.to_datetime(first["ts_t"])
    prophet_now = np.asarray(get_prophet_fitted(load_prophet_model(), stamps), dtype=float)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for path in files:
        dump = pd.read_csv(path)
        if not (pd.to_datetime(dump["ts_t"]).values == stamps.values).all():
            raise SystemExit(f"{path.name}: windows differ from {files[0].name}")
        off = calibrate(dump, prophet_now)
        for col in ("hybrid_mean_t1", "hybrid_mean_t2", "hybrid_mean_t3", "hybrid_upper_t3"):
            dump[col] = dump[col].to_numpy(float) + off
        dump["predicted_load"] = np.clip(dump["hybrid_mean_t3"], 0.0, 100.0)
        dump["upper_bound"] = np.clip(dump["hybrid_upper_t3"], 0.0, 100.0)
        dump.to_csv(args.out / path.name, index=False)
        summary.append({"file": path.name, "offset_mean": float(off.mean()),
                        "offset_abs_mean": float(np.abs(off).mean()),
                        "offset_changes": int(np.sum(np.diff(off) != 0))})
        print(f"[ProximaScale] {path.name}: mean offset {off.mean():+.3f}, "
              f"mean |offset| {np.abs(off).mean():.3f}")

    # forecast_metrics.py refuses a dump whose Table II differs from the check
    # stored in its meta.json, so the check is re-derived for the calibrated
    # forecasts with eval_dump.py's own function (evaluate.py's metrics).
    import eval_dump as ED
    from preprocessing import chronological_split, load_csv
    _, test_df = chronological_split(load_csv(ED.DATA_CSV), ED.ev.TRAIN_FRAC)
    calibrated = [pd.read_csv(args.out / p.name) for p in files]
    check, _ = ED.table_ii_check(calibrated, test_df)

    meta_path = args.dump / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["table_ii_check_absolute_mode"] = meta.get("table_ii_check")
        meta["table_ii_check"] = check.to_dict("records")
        meta["tag"] = args.out.name
        meta["live_delta_calibration"] = {
            "source_dump": str(args.dump), "deadband_pp": DEADBAND,
            "rule": "model/predict.py _predict_v2 + _apply_live_calibration",
            "per_seed": summary}
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ProximaScale] wrote {len(files)} calibrated dumps -> {args.out}")


if __name__ == "__main__":
    main()
