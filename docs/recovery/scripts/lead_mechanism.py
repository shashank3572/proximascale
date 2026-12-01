"""Recovery check: WHEN does the forecast see a spike, and what does the live
re-anchoring do to it? MEASUREMENT ONLY (frozen test dumps, Monte Carlo seed 0).

For each of the 36 test spike onsets (first observed CPU > 75%), the windows
ending 90, 60, 30 and 0 s before the crossing are inspected in
  absolute   results/eval_dump/v4_tuned/dump_seed0.csv        (evaluated mode)
  delta      results/eval_dump/v4_tuned_delta/dump_seed0.csv  (live default,
             model/calibration_mode_eval.py, predict.py's rule)
Output: results/recovery/lead_mechanism.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
a = pd.read_csv(ROOT / "results/eval_dump/v4_tuned/dump_seed0.csv")
d = pd.read_csv(ROOT / "results/eval_dump/v4_tuned_delta/dump_seed0.csv")
assert (a.t.values == d.t.values).all()
act3 = a.actual_t3.to_numpy()
# dump row whose window ends 3 readings (90 s) before the first reading above 75%
onsets = np.where((act3 > 75) & np.r_[False, act3[:-1] <= 75])[0]
rows = []
for j in range(4):
    r = onsets + j
    r = r[r < len(a)]
    absolute, delta = a.hybrid_mean_t3.to_numpy()[r], d.hybrid_mean_t3.to_numpy()[r]
    rows.append({
        "window_ends_s_before_crossing": 90 - 30 * j,
        "spikes": len(r),
        "current_cpu_mean": a.current_cpu.to_numpy()[r].mean(),
        "absolute_t1_mean": a.hybrid_mean_t1.to_numpy()[r].mean(),
        "absolute_t3_mean": absolute.mean(),
        "absolute_t3_above_75_pct": 100 * np.mean(absolute > 75),
        "delta_t3_mean": delta.mean(),
        "delta_t3_above_75_pct": 100 * np.mean(delta > 75),
        "offset_mean": (delta - absolute).mean(),
    })
out = pd.DataFrame(rows)
path = ROOT / "results" / "recovery" / "lead_mechanism.csv"
out.to_csv(path, index=False, float_format="%.2f")
print(out.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
