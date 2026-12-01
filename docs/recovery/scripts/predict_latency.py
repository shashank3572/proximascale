"""Recovery measurement: wall-clock latency of model/predict.py predict_load()
with the v4 bundle (30 readings, default 30 Monte Carlo passes), the call the
live loop makes every poll. MEASUREMENT ONLY -- nothing is tuned.

Windows are 30 consecutive readings of data/collected/metrics.csv (synthetic,
test split), spread evenly over the split. The first call (artifact loading included)
is reported separately from the warm calls.

    venv\\Scripts\\python.exe docs\\recovery\\scripts\\predict_latency.py
Output: results/recovery/predict_latency.json
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))

_t_import = time.perf_counter()
import model.predict as P                       # noqa: E402
import_s = time.perf_counter() - _t_import
from preprocessing import chronological_split, load_csv  # noqa: E402

N_WARM = 30
df = load_csv(ROOT / "data" / "collected" / "metrics.csv")
_, test = chronological_split(df, 0.8)
cols = ["timestamp", "cpu_percent", "memory_percent", "request_rate", "post_scaling"]
test = test[cols].reset_index(drop=True)
test["timestamp"] = test["timestamp"].astype(str)


def window(start):
    return test.iloc[start:start + 30].to_dict("records")


t0 = time.perf_counter()
first = P.predict_load(window(0))
cold_s = time.perf_counter() - t0
mode_first = P.get_forecast_mode()

times, modes = [], set()
step = (len(test) - 30) // (N_WARM + 1)
for i in range(1, N_WARM + 1):
    w = window(step * i)
    assert len(w) == 30
    t0 = time.perf_counter()
    P.predict_load(w)
    times.append(time.perf_counter() - t0)
    modes.add(P.get_forecast_mode())

times = np.array(times)
out = {
    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "type": "measured wall-clock latency of predict_load() on this machine (not a benchmark)",
    "machine": {"processor": platform.processor(), "python": platform.python_version(),
                "system": f"{platform.system()} {platform.release()}"},
    "bundle_active": bool(getattr(P, "V2_WINDOW", None)),
    "window_readings": 30,
    "import_s_model_predict_incl_tensorflow": round(import_s, 3),
    "first_call_s_including_bundle_loading": round(cold_s, 3),
    "first_call_mode": mode_first,
    "warm_calls": N_WARM,
    "warm_modes": sorted(modes),
    "warm_median_s": round(float(np.median(times)), 3),
    "warm_p95_s": round(float(np.percentile(times, 95)), 3),
    "warm_max_s": round(float(times.max()), 3),
    "poll_interval_s": 30,
}
path = ROOT / "results" / "recovery" / "predict_latency.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
