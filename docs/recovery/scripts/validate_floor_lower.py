"""Recovery check R1: adaptive_floor_lower 15 (dev, never validated) vs 30
(the value the engine was tuned with), with and without the reactive floor,
on the VALIDATION period only (rows 64800-71999 of metrics.csv), using
model/tune_decisions.py's own validation predictions and replay. Everything
else is the chosen validated setting (no bound, guard 75, no anomaly bypass).

    venv\Scripts\python.exe docs\recovery\scripts\validate_floor_lower.py
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT))
import tune_decisions as TD                       # noqa: E402
from preprocessing import load_csv                # noqa: E402

TD.BUNDLE = ROOT / "model" / "saved" / "proximascale_v4"   # as in results/tuning/v4/meta.json
full_df = load_csv(TD.DATA_CSV)
with open(ROOT / "config.yaml", encoding="utf-8") as f:
    base = yaml.safe_load(f) or {}
min_cpu = float(base.get("anomaly_min_cpu_percent", 5.0))
t_val, preds = TD.validation_predictions(full_df)
val = TD.period(full_df, t_val, 64800, preds)
rows = []
for floor_lower in (15.0, 30.0):
    for reactive in (False, True):
        cfg = {**base, "adaptive_floor_lower": floor_lower}
        m = TD.run(val, cfg, None, 75.0, None, min_cpu, floor=reactive)
        rows.append({"adaptive_floor_lower": floor_lower, "reactive_floor": reactive, **m})
        print(f"floor_lower {floor_lower:4.0f} reactive {reactive!s:5}: anticipated "
              f"{m['anticipated']:.1f}/{m['onsets']}  false/day {m['false_ups_per_day']:.2f}  "
              f"reversals {m['reversals_5min']:.1f}  replicas {m['mean_replicas']:.2f}", flush=True)
out = ROOT / "results" / "recovery" / "validation_floor_lower.csv"
pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")
print("wrote", out)
