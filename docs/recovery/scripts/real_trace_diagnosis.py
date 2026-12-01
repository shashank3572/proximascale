"""Recovery check L: why every model loses to persistence on the real trace.

DIAGNOSIS ONLY -- nothing is tuned or selected on this trace. Scores the v4
bundle (seed 0, 30 MC passes) on data/collected/metrics_real_dev.csv in both
forecasting modes, next to persistence, and describes the trace.

    absolute  the evaluated mode (paper Table II): Prophet + residual LSTM
    delta     the live default (model/predict.py): the same forecast
              re-anchored on the measured CPU, predict.py's rule and deadband

Windows: 30 readings ending at row t, target row t+3; a window whose 33 rows
span a gap longer than 300 s is dropped (the trace joins two sessions 35 h
apart). Output: results/recovery/real_trace_diagnosis.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "model"))
from calibration_mode_eval import calibrate      # noqa: E402
from forecaster import StackedForecaster         # noqa: E402
from preprocessing import load_csv               # noqa: E402
from prophet_model import get_prophet_fitted, load_prophet_model  # noqa: E402

CSV = ROOT / "data" / "collected" / "metrics_real_dev.csv"
BUNDLE = ROOT / "model" / "saved" / "proximascale_v4"

df = load_csv(CSV)
df["post_scaling"] = df["post_scaling"].astype(bool)
ts = pd.to_datetime(df["timestamp"])
gaps = ts.diff().dt.total_seconds().to_numpy()
cpu = df["cpu_percent"].to_numpy(float)
t_abs = np.array([t for t in range(29, len(df) - 3)
                  if np.nanmax(gaps[t - 28:t + 4]) <= 300])

prophet = load_prophet_model()
fc = StackedForecaster(BUNDLE, prophet, seed=0)
X, prophet_fc = fc.history_inputs(df, t_abs)
out = fc.forecast(X, prophet_fc, n_passes=30)
mean = np.asarray(out["mean"], float)
prophet_fc = np.asarray(prophet_fc, float)
frame = pd.DataFrame({"hybrid_mean_t1": mean[:, 0], "prophet_t1": prophet_fc[:, 0],
                      "current_cpu": cpu[t_abs]})
prophet_now = np.asarray(get_prophet_fitted(prophet, ts.iloc[t_abs]), float)
offset = calibrate(frame, prophet_now)
actual = cpu[t_abs + 3]
preds = {
    "persistence": cpu[t_abs],
    "v4 absolute (evaluated mode)": np.clip(mean[:, -1], 0, 100),
    "v4 delta-calibrated (live default)": np.clip(mean[:, -1] + offset, 0, 100),
    "Prophet alone": np.clip(prophet_fc[:, -1], 0, 100),
}
rows = [{"model": k, "windows": len(t_abs),
         "rmse": float(np.sqrt(np.mean((p - actual) ** 2))),
         "mae": float(np.mean(np.abs(p - actual))),
         "mean_forecast": float(np.mean(p))} for k, p in preds.items()]
desc = {"rows": len(df), "windows_scored": len(t_abs),
        "median_spacing_s": float(np.nanmedian(gaps)), "max_gap_h": float(np.nanmax(gaps) / 3600),
        "rows_cpu_below_1pct": int((cpu < 1).sum()), "rows_cpu_above_75pct": int((cpu > 75).sum()),
        "onsets_above_75_in_targets": int(sum(1 for t in t_abs if cpu[t + 3] > 75 and cpu[t + 2] <= 75)),
        "mean_actual_target": float(actual.mean()),
        "mean_prophet_level": float(prophet_fc[:, -1].mean())}
out_path = ROOT / "results" / "recovery" / "real_trace_diagnosis.csv"
table = pd.DataFrame(rows)
table.to_csv(out_path, index=False, float_format="%.4f")
print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print(desc)
(out_path.with_suffix(".txt")).write_text(str(desc), encoding="utf-8")
