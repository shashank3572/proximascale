# Model evaluation and model search (2026-11)

How the served model (`model/saved/proximascale_v4/`) and the engine settings
in `config.yaml` were chosen, what they score, and how to reproduce it. All
data is synthetic (`data/collected/README.md`); nothing here is a measurement
of real traffic.

## Protocol

- `metrics.csv` (90,000 rows of 30 s, seed 42): training period = first 80%,
  of which rows 0-64,799 fit the model and rows 64,800-71,999 are the
  **validation** period (early stopping, every choice below); **test** = rows
  72,000 on, scored once per finished choice.
- Every LSTM is trained with 3 seeds; served models pool the 3 seeds' MC
  Dropout passes (30 passes in total per decision).
- The original model's published numbers (RMSE 5.09, lead 57.5 s) used the
  test split for early stopping. Retrained under this protocol the same design
  scores RMSE 5.13 (the "fair" model).

## What changed, step by step

| Step | Change | Chosen by | Script |
|---|---|---|---|
| Model search | 30-reading window (15 min); Prophet's value now and 90 s ahead as LSTM inputs | validation RMSE over 20+ variants | `train_variants.py`, `variant_eval.py` |
| Round 3 | dropout 0.2 -> 0.1 (Huber loss, LR decay, Conv1D, extra residual input: no gain) | validation RMSE | same |
| Calibration | 95% upper bound = mean + a margin per sigma quintile (split conformal) instead of mean + 2 sigma | validation coverage | `tune_decisions.py` |
| Engine | upper-bound branch off, anomaly bypass off, no scale-down while CPU > 75% | validation replay grid (180 settings) | `tune_decisions.py` |
| Reactive floor | scale up on current CPU: **rejected**, worse on every period | validation | same |
| Varied spikes | train on `metrics.csv` + `metrics_varied.csv` (random spike shapes) | rule fixed before training: original validation RMSE within 2% of v3 and better varied validation RMSE | `generate_varied_data.py`, `train_variants.py --data`, `unseen_eval.py` |

## Results on the test split (Table II windows, 17,988 decisions = 6.25 days)

| | Original (published, early-stopped on test) | Original, fair | **v4 (absolute)** |
|---|---|---|---|
| RMSE / MAE | 5.09 / 3.06 | 5.13 / 3.09 | **4.35 / 2.68** |
| Lead time at 75% | 57.5 s | 53.3 s | **58.2 s** |
| Forecast false alarms / day | 0.48 | 0.96 | **0** |
| 95% bound coverage | 55% (raw 2 sigma) | | **94.9%** (calibrated) |

The `v4 (absolute)` column scores the bundle's own output, `forecaster.forecast()`.
The live control loop serves a **delta-calibrated** version of it
(`model/predict.py::_apply_live_calibration`), which is a different predictor:

| | v4 absolute | v4 delta-calibrated (as deployed) |
|---|---|---|
| RMSE / MAE | **4.35 / 2.68** | 5.56 / 3.68 |
| Lead time at 75% | **58.2 s** | 2.5 s |
| 95% bound coverage | **94.9%** | 89.1% |

`results/forecast_metrics/final_submission_2026/absolute_vs_delta.csv`.

Decisions (`decision_replay.py`). Every row below is the same frozen dump
(`results/eval_dump/v4_verify`), the same 5 seeds and the same harness; only the
configuration or the predictor replayed differs.

| Predictor replayed | Scale-up 30-90 s ahead | False scale-ups/day | Reversals | Mean replicas |
|---|---|---|---|---|
| Absolute forecaster, `config.yaml` (**canonical**) | **36 / 36** | **0** | **0** | **2.67** |
| Absolute forecaster, `adaptive_floor_lower: 15`, reactive floor ON | 24 / 36 | 0.80 | 1 | 6.16 |
| Absolute forecaster, `adaptive_floor_lower: 15`, reactive floor OFF | 29 / 36 | 0 | 0 | 5.73 |
| Deployed delta-calibrated path, `config.yaml` | 32.2 / 36 | 4.3 | 1 | 2.19 |

Artifacts: `results/decision_replay/final_submission_2026/v4_verify/summary.csv`
and `results/decision_replay/final_submission_2026_delta/v4_verify_delta/summary.csv`.

The 36/36 is **not** a disagreement between two harnesses. The earlier 24/36 and
29/36 were both produced with `adaptive_floor_lower: 15`, a value introduced on
2026-11-24 without a validation run: it stops most scale-downs, the fleet climbs
to `max_containers`, and 7 spikes then have no capacity to add. With the
validated 30 the replay reproduces the tuning harness's
`results/tuning/v4/chosen_test.csv` (36/36, 0, 0, 2.668) to four significant
figures. See `docs/FINAL_SUBMISSION_REPAIR_REPORT.md` §E.

## Data no model was trained on (`results/unseen/`)

One-week sets dated after `metrics.csv` ends (Prophet extrapolates). RMSE,
and spikes the forecast missed at 75%:

| Data | Original | v3 | **v4** |
|---|---|---|---|
| fresh (same generator, seed 7) | 5.00 | 4.21 | **4.25**, 0 missed |
| shifted (3-min ramps, 2x spikes) | 4.69, 49 missed | 5.32, 60 missed | **4.11, 0 missed** |
| shifted2 (2.5-min ramps, 1.5x; defined before any result on it) | 4.43, 24 missed | 4.57, 29 missed | **4.12, 0 missed** |
| real_dev (121 idle real readings) | 36.1 | 39.6 | 36.0 (persistence 22.7) |

v3 was fitted to the generator's single 90 s spike shape; v4 keeps v3's
accuracy on that shape (+0.9% RMSE) and forecasts the others. Note for the
decision tables there: "anticipated" counts scale-ups 30-90 s before onset;
on slow ramps the engine scales earlier, so read `capacity_up_before_onset`.

## Limitations

- Synthetic data only. On the real idle container every model is far off:
  the models need retraining on collected traffic before real use.
- The anomaly bypass is off because the synthetic spikes are forecastable; on
  real traffic with unforecastable bursts, re-enable `use_anomaly_bypass`.
- The calibrated bound covers 95% overall but ~80% of readings above 75%.

## Reproduce

The dump is the missing first step in older instructions: `results/eval_dump/`
is git-ignored, so nothing below can run on a fresh clone until step 1 has
produced it. Nothing here retrains, and no step overwrites committed evidence.

```powershell
# 1. Per-window predictions for the whole test split (~6 min). --tag names a
#    folder; reuse "v4_verify" only if you intend to regenerate that evidence.
python model/eval_dump.py --bundle model/saved/proximascale_v4 --tag v4_verify

# 2. Forecasting metrics: Table II, coverage, lead time (absolute forecaster).
python model/forecast_metrics.py --dump results/eval_dump/v4_verify --out-dir results/forecast_metrics/v4_verify

# 3. Decision replay on the committed configuration.
python model/decision_replay.py --dump results/eval_dump/v4_verify --config config.yaml --out-dir results/decision_replay/final_submission_2026

# 4. The deployed (delta-calibrated) path: re-anchors the same dump on the
#    measured CPU, writes a derived dump, and scores both side by side.
python model/delta_calibrated_eval.py --dump results/eval_dump/v4_verify --out-dump results/eval_dump/v4_verify_delta --out-dir results/forecast_metrics/final_submission_2026
python model/decision_replay.py --dump results/eval_dump/v4_verify_delta --config config.yaml --out-dir results/decision_replay/final_submission_2026_delta
```

### Scripts that must NOT be run to reproduce this

Each of these overwrites committed research evidence or model artifacts:

| Command | What it destroys |
|---|---|
| `python model/preprocessing.py` | `model/saved/scaler.pkl` |
| `python model/prophet_model.py` | `proximascale_prophet.pkl` — invalidates every result on this page |
| `python model/train.py` | `proximascale_lstm.h5`, `scaler.pkl`, `scaler_residual.pkl` |
| `python model/train_variants.py` | `model/saved/variants*/` |
| `python model/tune_decisions.py --out results/tuning/v4` | the committed tuning evidence |
| `python model/unseen_eval.py` | `results/unseen/` |
| `python model/cf_ablation.py` | `results/forecast_metrics/cf_ablation.csv` |
| `python dashboard/results_charts.py` | `dashboard/results/*.png` |
| `python main.py`, `python -m monitoring.collector` | real containers, `logs/events.csv`, the live CSVs |

Not the recommended path either: `model/evaluate.py` crashes on a Windows cp1252
console and loops over 17,988 windows in Python (hours), and
`model/evaluate_v4_batched.py` runs at ~1 window/s (~5 h for the full split).
`eval_dump.py` + `forecast_metrics.py` take about 6 minutes together.
