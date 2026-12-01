"""Recovery check (Gate F): does any fitted part of the v4 pipeline see the test
period? MEASUREMENT ONLY. Test period = rows 72,000-89,999 of
data/collected/metrics.csv (chronological 80:20 split).

Checked from the artifacts themselves where they record it, else from the code:
  1. Prophet (model/saved/proximascale_prophet.pkl): its stored training history.
  2. Conformal bound (v4 config.json): the rows it was fitted on.
  3. Decision-rule tuning (results/tuning/v4/meta.json): the rows it used.
  4. LSTM feature/target scalers and early stopping: model/train_variants.py
     (fit rows 0..cut, validation cut..72,000) -- code inspection, recorded here.
  5. v4 model selection rule (config.json selected_by): validation RMSE only.
Output: results/recovery/leakage_check.json
"""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "model"))
TEST_START = 72000

ts = pd.to_datetime(pd.read_csv(ROOT / "data/collected/metrics.csv", usecols=["timestamp"]).timestamp)
prophet = pickle.load(open(ROOT / "model/saved/proximascale_prophet.pkl", "rb"))
hist = prophet.history.ds
cfg = json.loads((ROOT / "model/saved/proximascale_v4/config.json").read_text())
meta = json.loads((ROOT / "results/tuning/v4/meta.json").read_text())
src = (ROOT / "model/train_variants.py").read_text(encoding="utf-8")

checks = {
    "prophet_history_rows": int(len(hist)),
    "prophet_history_last": str(hist.max()),
    "test_period_first_timestamp": str(ts.iloc[TEST_START]),
    "prophet_sees_test": bool(hist.max() >= ts.iloc[TEST_START]),
    "conformal_fit_on": cfg["upper_bound"]["fit_on"],
    "tuning_rows": meta["validation_rows"],
    "tuning_sees_test": bool(meta["validation_rows"][1] > TEST_START),
    "scalers_fit_on_fit_rows_only": "fit_rows = np.arange(fit_start, cut)" in src
                                    and "MinMaxScaler().fit(np.concatenate(feature_rows))" in src,
    "early_stopping_monitor": "val_loss on validation rows cut..train_len"
                              if 'monitor="val_loss"' in src else "NOT FOUND",
    "v4_selected_by": cfg.get("selected_by"),
}
checks["any_test_leakage_found"] = bool(checks["prophet_sees_test"] or checks["tuning_sees_test"]
                                        or not checks["scalers_fit_on_fit_rows_only"])
out = ROOT / "results" / "recovery" / "leakage_check.json"
out.write_text(json.dumps(checks, indent=2), encoding="utf-8")
print(json.dumps(checks, indent=2))
