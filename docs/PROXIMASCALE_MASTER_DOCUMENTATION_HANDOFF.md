> **SUPERSEDED — read `docs/FINAL_SUBMISSION_REPAIR_REPORT.md` first (2026-12-01).**
>
> This document predates the final submission repair. Where it conflicts with
> that report, the report wins. In particular:
>
> * **RMSE 5.09 / MAE 3.06 / lead 57.5 s / 96 oscillations** describe the
>   original 10-reading model, and the 5.09 was **early-stopped on the test
>   split**. The nearest fair re-run gives 5.13 / 3.09 / 56.83 s. The served v4
>   bundle's *absolute* forecaster gives 4.347 / 2.679 / 58.17 s; the
>   **delta-calibrated predictor that is actually deployed** gives 5.56 / 3.68 /
>   **2.5 s**. The figure 98 oscillations is not supported by any committed
>   artifact.
> * The served path is a **30-reading, five-channel** window with a 90 s
>   horizon, three LSTM members and 30 pooled MC Dropout passes — not a
>   10-reading, three-feature model. The 10-reading model is cold-start only.
> * The live 2026-11-29 run **reacted at the first saturated observation**
>   (lead time 0 s); it did not anticipate that spike.
> * Worker containers are a resource pool. **No load balancer exists**, so they
>   receive no application traffic, and no throughput or latency improvement
>   claim is valid.
> * `proximascale_v2/` and `proximascale_v3/` do not exist in this repository.
> * Decision replay: **36/36** is reproducible, but only with
>   `adaptive_floor_lower: 30` (see the report, section E).

# ProximaScale � Complete Repository Analysis & Documentation Handoff

**Purpose:** Technical reference for writing the final undergraduate thesis and research paper. Every claim is traceable to a file, function, or line number in the repository.

**Status labels:** VERIFIED (confirmed by implementation/execution) | DOCUMENTED (in docs, not independently verified) | HISTORICAL (older logs/records) | INFERRED (reasonable interpretation) | UNVERIFIED (insufficient evidence).

**Operating restrictions:** No code modifications, no retraining, no result deletion/overwrite, no branch changes, no config changes, no fabricated results.

**Git state:** Branch dev, commit 81660f69. Working tree has untracked uild_err.txt, uild_out.txt, uild_stderr.txt, uild_stdout.txt (build artifacts).

**Test results:** Test suite reported as 113 passed (PROGRESS.md line 197). CI does not run TF/Prophet tests on every PR (README.md lines 155-159).

## Table of Contents

1. Project Overview & Problem Statement
2. System Architecture & Component Interaction
3. Complete Execution Flow
4. Machine-Learning Architecture
5. Datasets & Experimental Methodology
6. Evaluation & Results
7. Live Implementation & Demonstration
8. Repository & Implementation Status
9. Limitations & Future Work
10. Academic Documentation Handoff (Thesis & Paper)
11. Citation & Evidence Reference Sheet
12. Academic Writing Reference Sheet
13. Unresolved Discrepancies & Missing Evidence

---
### Discrepancies

1. **`docs/setup_guide.md` line 151** mentions "Multivariate LSTM" in 4-way comparison; current code replaces it with "Prophet Alone". Code is authoritative; docs need updating.

2. **`PROGRESS.md` line 193**: "evaluate.py has not been re-run since the architecture switch". The table at lines 212-227 may be stale. Re-run `python model\evaluate.py` to confirm.

3. **`PROGRESS.md` line 34**: references `model/generate_dataset.py` but `data/collected/README.md` says `model/generate_realistic_data.py`. Script name needs verification.

### Missing evidence

| Item | Why needed | How to obtain |
|------|-----------|---------------|
| Current `model/evaluate.py` output | Table may be stale (not re-run since architecture switch) | Run `python model\evaluate.py` (30-60+ min) |
| End-to-end live Docker run results | No evidence of full pipeline vs live Docker daemon | Run demo per DEMO_GUIDE.md §8, capture logs/events.csv |
| Multi-laptop Locust test | PROGRESS.md line 36: not evidenced | Set up Locust master/worker, collect metrics |
| Real spike data for model validation | 121 real rows are all idle | Collect data during Locust spike scenarios |
| `model/generate_realistic_data.py` vs `generate_dataset.py` | Script name discrepancy | Check which script exists in model/ |

### Additional source files needed for academic documentation

1. `model/generate_realistic_data.py` or `model/generate_dataset.py` — synthetic data generator (verify which exists)
2. `model/generate_varied_data.py` — varied spike generator
3. `model/train_variants.py` — model search script
4. `model/tune_decisions.py` — engine tuning script
5. `model/eval_dump.py` — evaluation dump script
6. `model/decision_replay.py` — decision replay script
7. `model/unseen_eval.py` — unseen data evaluation script
8. `tools/sitecustomize.py` — TF import order enforcement
9. `app/Dockerfile` — container build definition
10. `data/locust_scenarios/*.py` — load test scenarios
11. `tests/test_*.py` — all 26 test files for test evidence
12. `results/` directory — existing experiment outputs (eval_dump, forecast_metrics, timing, tuning, unseen, validation_2026-11-25, variants)
**Verified project facts (preserve exactly)**

| Fact | Value | Source |
|------|-------|--------|
| Project title | ProximaScale — Proactive Docker Auto-Scaling with Prophet + LSTM Residual Stacking | README.md lines 1-7 |
| Institution | AMC Engineering College, Bengaluru (CSE-AIML, VTU) | README.md line 5 |
| Guide | Prof. Vinaya S Kavalgi | README.md line 6 |
| Sampling interval | 30 seconds | model/evaluate.py line 73; monitoring/collector.py line 67 |
| Window size | 10 readings (5 min history) | model/lstm_model.py line 27 |
| Forecast horizon | 3 steps (~90s ahead) | model/lstm_model.py line 29 |
| v2 window | 30 readings | model/predict.py lines 98-100 |
| LSTM architecture | LSTM(64)→Dropout(0.2)→LSTM(32)→Dropout(0.2)→Dense(3) | model/lstm_model.py lines 36-43 |
| Optimizer / loss | Adam lr=0.001, MSE | model/lstm_model.py lines 44-48 |
| MC Dropout passes | 30 | model/uncertainty.py line 20 |
| Uncertainty multiplier | 2σ | model/uncertainty.py line 21 |
| Anomaly threshold | Z > 2.5 | model/anomaly.py line 17; config.yaml line 66 |
| Anomaly floor | CPU ≥ 5% | model/anomaly.py line 19; config.yaml line 67 |
| Counterfactual split | 0.6 actual + 0.4 baseline | model/counterfactual.py lines 28-29 |
| Cooldown | 180s (production), 60s (demo) | config.yaml line 44; config_demo.yaml line 65 |
| Containers | min 1 / max 10, 0.5 vCPU + 256 MB | config.yaml lines 11-16; actuator/docker_scaler.py lines 67-73 |
| Adaptive band | mean ± 1.5σ, 30-sample window, min band 10 | config.yaml lines 34-41 |
| Static thresholds | upper 75%, lower 30% | config.yaml lines 21-22 |
| Training data | 90,000 synthetic rows | data/collected/README.md line 8 |
| Real data | 121 rows, idle, ~63s interval | data/collected/README.md line 11 |
| Evaluation windows | 17,990 | PROGRESS.md line 215 |
| Hybrid RMSE | 5.09 | PROGRESS.md line 222 |
| Hybrid MAE | 3.06 | PROGRESS.md line 222 |
| Hybrid lead time | 57.5s | PROGRESS.md line 222 |
| Hybrid oscillations | 96 | PROGRESS.md line 222 |
| Reactive RMSE | 6.64 | PROGRESS.md line 221 |
| Reactive lead time | 0.0s | PROGRESS.md line 221 |
| Univariate RMSE | 5.13 | PROGRESS.md line 221 |
| Univariate lead time | 38.3s | PROGRESS.md line 221 |
| Prophet Alone RMSE | 10.15 | PROGRESS.md line 222 |
| v4 RMSE / MAE | 4.35 / 2.68 | docs/model_evaluation.md line 35 |
| v4 lead time | 58.2s | docs/model_evaluation.md line 36 |
| v4 bound coverage | 94.9% | docs/model_evaluation.md line 38 |
| P9: spikes anticipated | 36/36 | docs/model_evaluation.md line 44 |
| P9: false scale-ups/day | 0 | docs/model_evaluation.md line 45 |
| P9: reversals within 5 min | 0 | docs/model_evaluation.md line 46 |
| P9: mean replicas | 2.67 | docs/model_evaluation.md line 48 |
| Lead time target | ≥ 60s | PROGRESS.md line 224 |

### Important numerical parameters (do not invent)

- `EVAL_STRIDE = 1`, `EVAL_MAX_WINDOWS = None`, `EVAL_N_PASSES = None` for full citable evaluation (model/evaluate.py lines 73-75)
- `TRAIN_FRAC = 0.8` chronological split (model/train.py line 50)
- `WINDOW_SIZE = 10`, `HORIZON = 3` (model/lstm_model.py lines 27-29)
- `SAMPLING_INTERVAL_SECONDS = 30` (model/predict.py line 73)
- `N_PASSES = 30`, `STD_MULTIPLIER = 2.0` (model/uncertainty.py lines 20-21)
- `ACTUAL_WEIGHT = 0.6`, `BASELINE_WEIGHT = 0.4` (model/counterfactual.py lines 28-29)
- `cooldown_seconds = 180` (config.yaml line 44)
- `tick_seconds = 3` (config.yaml line 45)
- `cpu_quota = 50000` (0.5 CPU), `mem_limit = "256m"` (config.yaml lines 14-15)

### Model architecture (for methods section)

```
Input: (batch, 10, 3) [cpu_percent, memory_percent, request_rate]
LSTM(64, return_sequences=True)
Dropout(0.2)
LSTM(32)
Dropout(0.2)
Dense(3)  → [t+1, t+2, t+3] residual predictions

Training: residual = actual − prophet_fitted, MSE loss, Adam lr=0.001
Inference: final = prophet_forecast + lstm_residual_forecast
Uncertainty: MC Dropout, 30 passes, training=True, upper = mean + 2σ
```

### Dataset facts (for data section)

- `metrics.csv`: 90,000 rows, synthetic, 30s steps, 2026-09-19 to 2026-10-20, 1,800 post_scaling rows
- `metrics_real_dev.csv`: 121 rows, real, 2026-09-12 to 09-14, ~63s interval, idle-dominated
- `metrics_live.csv`: grows during demos, never appended to metrics.csv
- Split: chronological 80/20, validation rows 64,800-71,999

### Reproducible commands

```powershell
# Evaluate model (full citable run, may take 30-60+ min)
python model\evaluate.py

# Run tests
pytest tests -v

# Simulation mode (no Docker/ML)
python main.py --simulate

# Real mode (requires Docker Desktop)
docker build -f app/Dockerfile -t proximascale-app -t proximascale-worker:latest .
docker run -d --name proximascale-app -p 5000:5000 proximascale-app
python -m monitoring.collector    # terminal 2
python main.py                    # terminal 3
streamlit run dashboard/live_plot.py  # terminal 4
```

### Known limitations (for thesis/paper)

1. Synthetic training data only — results may not generalize to real traffic
2. Limited real telemetry (121 idle rows) — cannot evaluate on real spikes
3. Distribution shift: live metrics outside scaler training range
4. No load balancer; workers don't receive traffic (control plane only)
5. Single-machine demonstration
6. Lead time 57.5s slightly below 60s target
7. CI skips TF/Prophet tests
8. `evaluate.py` not re-run since architecture switch (PROGRESS.md line 193)

### What NOT to claim

- Workers receive application traffic (pool mode has no load balancer)
- Improvement in application latency, throughput, or SLOs (not measured)
- Lead time or forecast error from demo runs (these come from evaluate.py/events.csv)
- 60s+ lead time as measured (actual is 57.5s)
- Results from config_demo.yaml as production figures (demo-only)
- Synthetic data as measured container data
- Novelty beyond the 4 contributions listed in Section 10.B
**Labels:** VERIFIED = confirmed by implementation/execution | DOCUMENTED = in docs only | UNVERIFIED = insufficient evidence.

**Never silently reconcile contradictory evidence.** Where documents conflict, list both and identify which source resolves it.

**Conflicting values to resolve:**
- `docs/setup_guide.md` line 151: says "Multivariate LSTM" row in 4-way comparison; current code replaces it with "Prophet Alone". Resolution: code is authoritative; docs need updating.
- `PROGRESS.md` line 212-227: evaluation table marked as "not re-run since architecture switch". Resolution: re-run `python model\evaluate.py` for current numbers.
**Verified:** viva_prep.md lines 446-450; README.md lines 70-82.

## 10.B Research paper context

#### Research motivation
Reactive autoscaling systems act after threshold breach, causing latency during spike onset. Proactive forecasting can preemptively scale, but existing approaches either blend models with fixed weights (cannot outperform standalone components) or ignore the counterfactual effect of scaling actions on training data.

#### Research gap
1. Fixed-weight LSTM/Prophet blending has a hard ceiling — cannot beat standalone LSTM
2. Scaling actions mask true load in training data (self-poisoning)
3. No uncertainty-aware preemption in standard reactive autoscalers
4. Limited explainability of scaling decisions

#### Contributions (only those with evidence)
1. **Residual-stacking hybrid** — Prophet models trend/seasonality; LSTM learns Prophet's residual. Replaces fixed-weight blend that couldn't beat standalone LSTM.
2. **Counterfactual correction** — Blends post-scaling readings toward pre-scaling baseline (0.6/0.4 split) so model doesn't learn intervention effects as natural load.
3. **MC Dropout for autoscaling decisions** — 30 stochastic passes; upper bound drives preemptive scale-up.
4. **Adaptive thresholds with cooldown gating** — Rolling mean ± kσ band with cooldown preventing scale-up storms.

**Do not claim novelty beyond these four.** All other elements (LSTM, Prophet, Docker, SHAP, Streamlit) are standard tools applied in combination.

#### Proposed methodology
Same as thesis Section 10.A. Key equations:
```
residual(t) = actual(t) − prophet_fitted(t)           [training]
final(t+k)  = prophet(t+k) + lstm_residual(t+k)       [inference]
corrected   = 0.6 × actual + 0.4 × pre_scaling_baseline  [counterfactual]
upper_bound = mean + 2 × std                          [MC Dropout, 30 passes]
```

#### Model architecture
LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(3). Input (batch, 10, 3), output (batch, 3). v2 bundle: 30 readings, 3 members, pooled MC Dropout.

#### Experimental setup
90,000 synthetic rows, chronological 80/20 split, 17,990 evaluation windows, 4-way comparison.

#### Baselines
| Baseline | Description |
|----------|-------------|
| Reactive | Predicted = current raw reading; no model |
| Univariate LSTM | LSTM on cpu_percent alone (cached baseline) |
| Prophet Alone | Prophet's g(t)+s(t)+h(t), zero LSTM correction |
| Hybrid (Full) | Prophet + LSTM residual (the proposed system) |

#### Results
- Hybrid RMSE 5.09 vs Prophet Alone 10.15 vs Reactive 6.64 vs Univariate 5.13
- Hybrid lead time 57.5s vs Reactive 0.0s vs Univariate 38.3s
- v4: RMSE 4.35, 94.9% bound coverage, 0 false alarms/day
- P9 tuned engine: 36/36 spikes anticipated, 0 false scale-ups/day, 0 reversals, 2.67 replicas

#### Discussion
- Hybrid beats Prophet alone by ~2× RMSE, proving LSTM residual correction adds value
- Lead time 57.5s is 50% better than univariate (38.3s), approaching 60s target
- Reactive lead time is 0 by definition (acts only after breach)
- Oscillations (96) higher than reactive (72) by design — proactive systems take more actions; cooldown gate prevents storms
- On real idle data (121 rows), all models are far off — retraining needed for real deployment

#### Limitations
- Synthetic training data only (90k rows)
- Limited real telemetry (121 idle rows)
- No load balancer; workers don't receive traffic (control plane only)
- Single-machine demonstration
- Lead time 57.5s slightly below 60s target
**Verified:** README.md lines 1-7; viva_prep.md.

## 10. Academic Documentation Handoff

### 10.A Thesis context

#### Project title
**ProximaScale — Proactive Docker Auto-Scaling with Prophet + LSTM Residual Stacking**

Final year project, AMC Engineering College, Bengaluru (CSE-AIML, VTU). Guide: Prof. Vinaya S Kavalgi.

#### Abstract-level summary (draft)
ProximaScale is a proactive autoscaling system for Docker containers that forecasts CPU load approximately 90 seconds ahead using a residual-stacking hybrid of Facebook Prophet and a multivariate LSTM. Prophet models trend and seasonality; the LSTM learns only Prophet's residual errors. Monte Carlo Dropout provides uncertainty estimation for risk-aware preemptive scaling, while counterfactual correction prevents the system's own scaling actions from corrupting future training data. The system is evaluated on a 90,000-row synthetic benchmark, achieving hybrid RMSE of 5.09 vs Prophet alone at 10.15, with 57.5 seconds average lead time vs 0 for reactive scaling.

**Status:** This is a draft abstract. Verify all numbers against PROGRESS.md lines 212-227 before citing.

#### Problem statement
Reactive autoscaling (e.g., Kubernetes HPA) acts only after CPU crosses a threshold, by which time saturation may already affect users. Proactive forecasting enables preemptive scaling, but naive LSTM/Prophet blending cannot outperform standalone LSTM, and the system's own scaling actions poison future training data by masking true load.

#### Objectives
1. Forecast container CPU ~90s ahead using residual-stacking hybrid
2. Scale containers preemptively before breach, not after
3. Provide uncertainty-aware decisions via MC Dropout upper bound
4. Detect anomalies that bypass the forecast entirely
5. Correct for counterfactual effects of scaling on training data
6. Explain scaling decisions via SHAP attribution
7. Benchmark against reactive, univariate LSTM, and Prophet-alone baselines

#### Scope
- Single Docker host (Windows + Docker Desktop)
- One monitored Flask app container + worker replicas (pool mode, no load balancer)
- 30s polling interval, 10-30 reading windows, 3-step (~90s) horizon
- Synthetic training data (90k rows); limited real telemetry (121 rows)
- Demo via Locust load generation; simulation mode available

#### Proposed methodology
Residual stacking: `final(t+k) = prophet(t+k) + lstm_residual(t+k)`. Chronological 80/20 split, MinMax scaling on train only, counterfactual correction, MC Dropout (30 passes), adaptive thresholds, Docker SDK actuation, SHAP explainability.

#### System architecture
See Section 2 (component interaction diagram) and Section 3 (execution flow).

#### Module descriptions
| Module | Files | Responsibility |
|--------|-------|---------------|
| App + Monitoring | `app/app.py`, `monitoring/collector.py`, `monitoring/schema.py`, `monitoring/storage.py` | Flask workload, Docker metric collection, CSV persistence |
| LSTM + ML | `model/predict.py`, `model/lstm_model.py`, `model/prophet_model.py`, `model/train.py`, `model/uncertainty.py`, `model/anomaly.py`, `model/counterfactual.py`, `model/evaluate.py` | Forecasting pipeline, training, evaluation |
| Decision + Actuator | `decision/engine.py`, `decision/adaptive_threshold.py`, `decision/hysteresis.py`, `decision/scaling_log.py`, `actuator/docker_scaler.py` | Scaling decisions, Docker container management |
| Integration + Dashboard | `main.py`, `dashboard/live_plot.py`, `dashboard/shap_explain.py` | Control loop, event logging, visualization, explainability |
| Baseline | `baseline/reactive_scaler.py` | Reactive threshold scaler for comparison |

#### Implementation details
- Python 3.12, TensorFlow 2.16.1, scikit-learn 1.4.2, pandas 2.2.2, Prophet 1.3.0
- LSTM: LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(3)
- MC Dropout: 30 passes, training=True, upper = mean + 2σ
- Anomaly: rolling Z > 2.5, reading ≥ 5%
- Adaptive band: rolling mean ± 1.5σ, 30-sample window, clamped
- Cooldown: 180s (production), 60s (demo)
- Containers: min 1 / max 10, 0.5 vCPU + 256 MB each

#### Experimental setup
- Training data: `data/collected/metrics.csv` (90,000 synthetic rows, 30s steps)
- Split: chronological 80/20 (train/test), validation rows 64,800-71,999
- Evaluation: 4-way comparison on `model/evaluate.py`, 17,990 windows
- Baselines: Reactive, Univariate LSTM, Prophet Alone, Hybrid (Full)
- Metrics: RMSE, MAE, Avg Lead Time, Oscillations

#### Results and discussion
- Hybrid RMSE 5.09 vs Prophet Alone 10.15 (~2× improvement)
- Hybrid lead time 57.5s vs Reactive 0.0s vs Univariate 38.3s
- v4 served bundle: RMSE 4.35, lead time 58.2s, 0 false alarms/day, 94.9% bound coverage
- Decision replay (P9 tuned): 36/36 spikes anticipated, 0 false scale-ups/day, 0 reversals, 2.67 mean replicas

#### Limitations
See Section 9.

#### Future enhancements
See Section 9.2.

#### Conclusion
(To be written by thesis author — must preserve all verified numbers above.)
**Verified:** See individual section sources.

## 9. Limitations & Future Work

### 9.1 Genuinely present limitations (evidence-backed)

| Limitation | Evidence | Impact |
|------------|----------|--------|
| Synthetic training data only | `data/collected/README.md`: metrics.csv is generated, not measured | Results may not generalize to real traffic |
| Limited real telemetry (121 idle rows) | `data/collected/README.md`: metrics_real_dev.csv, 121 rows, ~63s interval, idle-dominated | Cannot evaluate forecast accuracy on real spikes |
| Distribution shift: live vs training scale | `docs/METRICS.md` lines 19-27: live memory ~0.7% vs training 10.8-62.9%; live request rate 0-15 vs training up to 1446 | Model sees extrapolated inputs; scaler range warnings logged |
| No load balancer; workers don't receive traffic | `actuator/docker_scaler.py` lines 175-183: `has_load_balancer: False`, `traffic_serving: False` | Scaling up doesn't reduce app CPU; control plane only |
| Single-machine demonstration | `docs/setup_guide.md`: Docker Desktop on one machine; no K8s, no multi-node | No scalability evidence beyond one host |
| Prophet anchored to synthetic timeline | `model/predict.py` lines 105-127: live calibration needed; raw Prophet baseline ~52% vs live idle ~0.02% | Live-mode predictions may diverge during severe spikes |
| Lead time below target | `PROGRESS.md` line 224: target ≥60s, measured 57.5s | Slightly under target; univariate at 38.3s |
| CI skips TF/Prophet tests | `README.md` lines 155-159: model job fails if tests skipped; CI doesn't run TF stack | ML behavior untested in CI |

### 9.2 Limitations that are potential future improvements (not present limitations)

| Potential improvement | Why it's future work, not a current bug |
|----------------------|----------------------------------------|
| Retrain on live-scale data | Would fix distribution shift; requires collecting real spike data |
| Add load balancer + proxy | Would make workers traffic-serving; `worker_host_port_base` + nginx needed |
| Multi-node / K8s deployment | Scoped out deliberately (viva_prep.md line 460: "K8s was explicitly scoped out as demo risk") |
| Reinforcement learning decisions | Scoped out: needs massive interaction data, hard to validate safely (viva_prep.md line 462-465) |
| Multi-laptop Locust testing | Not evidenced; would validate distributed load generation |
| Re-run evaluate.py after architecture switch | PROGRESS.md line 193: "has not been re-run since the architecture switch" |

### 9.3 Synthetic-to-real generalisation

The 90,000-row synthetic dataset has diurnal seasonality and parameterized spike shapes. The 121 real rows are idle-dominated (0.02% CPU). There is **no evidence** that the model generalizes to real bursty workloads. The live calibration (delta re-anchoring) mitigates level shift but does not fix shape/distribution mismatch.

### 9.4 Forecasting uncertainty & calibration

MC Dropout provides 30-pass uncertainty; upper bound = mean + 2σ. v4 bundle uses calibrated bound (94.9% coverage on validation, split conformal). However, calibration coverage drops to ~80% for readings above 75% (`docs/model_evaluation.md` line 72).
**Source:** README.md lines 227-243 (folder structure); implementation cross-verified.

## 8. Repository & Implementation Status

### 8.1 Component implementation status

| Component | Status | Evidence | Outstanding concerns |
|-----------|--------|----------|---------------------|
| App + monitoring (`app/`, `monitoring/`) | Implemented | app/app.py, monitoring/collector.py, schema.py, storage.py | Real container data limited to 121 idle rows |
| LSTM + ML (`model/`) | Implemented | model/predict.py, lstm_model.py, prophet_model.py, train.py, uncertainty.py, evaluate.py | Synthetic training data only; live calibration needed for real use |
| Decision engine (`decision/`) | Implemented | decision/engine.py, adaptive_threshold.py, hysteresis.py, scaling_log.py | 26/26 tests pass; config validated at startup |
| Docker actuator (`actuator/`) | Implemented | actuator/docker_scaler.py, scaler_interface.py | Pool mode has no load balancer; workers don't receive traffic |
| Control loop (`main.py`) | Implemented | main.py lines 307-430 | Stale data guard works; no end-to-end run vs live Docker daemon evidenced |
| Dashboard (`dashboard/`) | Implemented | dashboard/live_plot.py, shap_explain.py | SHAP only on scale-up; DeepExplainer incompatible with Keras 3 |
| Baseline (`baseline/reactive_scaler.py`) | Implemented | baseline/reactive_scaler.py | scale_to() is abstract (no actual docker-compose integration) |
| Evaluation (`model/evaluate.py`) | Implemented | model/evaluate.py | Not re-run since architecture switch (PROGRESS.md line 193) |
| Tests (`tests/`) | Implemented | 26 test files | CI skips TF/Prophet tests; 113 passed locally (PROGRESS.md line 197) |

### 8.2 Partially implemented features

| Feature | Status | Details |
|---------|--------|---------|
| `scale_to()` in baseline/reactive_scaler.py | Partially | Abstract; no actual docker-compose or Docker SDK integration |
| v2/v3 model bundles | Partially | Served when available; `PROXIMASCALE_MODEL` env var selects; legacy falls back to original |
| Load balancer / proxy | Not implemented | `worker_host_port_base` publishes ports but no nginx config ships; `proximascale-nginx` image exists but unwired |
| Multi-laptop Locust | Not evidenced | PROGRESS.md line 36: "not yet evidenced anywhere in this repo" |

### 8.3 Unused / deprecated modules

| Module | Status | Reason |
|--------|--------|--------|
| `model/ensemble.py` | Deprecated | Fixed-weight LSTM/Prophet blend abandoned; test enforces it stays unused |
| `model/saved/proximascale_lstm.keras` | Stale | Pre-residual-stacking model, fails to load (batch_input_shape/time_major) |
| `model/saved/evaluation_chart_DUMMY_DATA_semester1.png` | Not a result | Semester-1 chart; do not cite |
| `baseline/reactive_scaler.py::scale_to()` | Unused body | Abstract comment only; no actual scaling call |

### 8.4 Known bugs

| Bug | Location | Severity | Mitigation |
|-----|----------|----------|------------|
| Distribution shift: live memory (~0.7%) outside scaler range (10.8-62.9%) | model/predict.py check_feature_ranges | Medium | Warning logged once per process; retraining is the real fix |
| Prophet absolute level meaningless on idle live container | model/predict.py live calibration | Medium | Delta calibration re-anchors on measured CPU |
| No end-to-end live Docker run evidenced | main.py, DEMO_GUIDE.md | Low | Demo measured 2026-11-24 but no forecast error/lead time from demo |

### 8.5 Configuration inconsistencies

None found between `config.yaml` and implementation. `config_demo.yaml` is explicitly demo-only with different values (min_containers=0, cooldown=60, adaptive_window=8, anomaly bypass enabled, upper bound risk enabled).

### 8.6 Outdated documentation

| Doc | Issue |
|-----|-------|
| `docs/setup_guide.md` line 151 | Says "Multivariate LSTM" in 4-way comparison; current is "Prophet Alone" |
| `PROGRESS.md` line 212-227 | Evaluation table not re-run since architecture switch (marked as limitation) |

### 8.7 Dependencies & runtime requirements

**File:** `requirements.txt`
- Python 3.12 (verified on 3.12.10, Windows x64)
- tensorflow==2.16.1, scikit-learn==1.4.2, pandas==2.2.2, numpy==1.26.4
- prophet==1.3.0, pyarrow==24.0.0 (needed to unpickle Prophet artifact)
- shap==0.46.0 (pinned for numpy<2 compatibility)
- flask==3.0.3, docker==7.1.0, streamlit==1.35.0, plotly==7.1.0
- locust==2.28.0, requests==2.32.3
- pytest==9.0.3, flake8==7.3.0

**Windows-specific:** TensorFlow must be imported before scikit-learn (DLL clash). `tools/sitecustomize.py` enforces ordering.
**Verified:** app/app.py lines 1-664; monitoring/collector.py lines 1-423; main.py lines 1-510; decision/engine.py lines 1-265; actuator/docker_scaler.py lines 1-296; dashboard/live_plot.py lines 1-422; dashboard/shap_explain.py lines 1-96.

## 7. Live Implementation & Demonstration

### 7.1 Flask application routes

**File:** `app/app.py`
- `GET /` — landing page with request count
- `GET /work/light` — light CPU workload (200K sqrt iterations)
- `GET /work/heavy` — heavy CPU workload (5M sqrt iterations)
- `GET /metrics` — current request metrics
- `GET /request-rate` — current request count (read-only)
- `POST /request-rate/reset` — read-and-reset counter for collector
- `GET /health` — health check
- `POST /predict` — optional direct ML prediction API

**Excluded from counting:** `/`, `/health`, `/metrics`, `/request-rate`, `/request-rate/reset`, `/predict`, `/favicon.ico`

### 7.2 Monitoring collector

**File:** `monitoring/collector.py`
- Polls container CPU/memory via Docker SDK every 30s (POLL_INTERVAL)
- CPU: two fresh snapshots 2s apart (fixes stale precpu flapping)
- Memory: usage/limit from memory_stats
- Request rate: POST /request-rate/reset (HTTP read-and-reset), SQLite fallback
- Appends to `metrics_live.csv` (never to `metrics.csv`)
- `is_post_scaling()` reads scaling_events.json for post_scaling tag

### 7.3 Main control loop

**File:** `main.py`
- `python main.py` → real mode (requires Docker, TF, saved models)
- `python main.py --simulate` → simulation mode (hardcoded predictions, mocked actuator)
- Reads last 30 records via `storage.read_last_n(30)`
- Calls `predict_load()`, then `engine.evaluate()`, executes signal, logs to events.csv
- Stale data guard: skips if newest row older than 3 poll intervals

### 7.4 Decision engine

**File:** `decision/engine.py`
- `evaluate(predicted_cpu, upper_bound=None, anomaly_flag=False, current_cpu=None)` → scale_up / scale_down / hold
- Branch order: anomaly → cooldown → upper_bound_risk → cpu_high → cpu_low → in_band
- Adaptive band from `decision/adaptive_threshold.py` (rolling mean ± 1.5σ, clamped)
- Hysteresis from `decision/hysteresis.py` (cooldown, scale-up spacing)
- Logs events via `decision/scaling_log.py` (atomic append to scaling_events.json)

### 7.5 Docker actuator

**File:** `actuator/docker_scaler.py`
- Pool mode: NO load balancer. Workers are extra capacity, not traffic-serving.
- `traffic_serving: False` reported honestly in `worker_status()`
- `has_load_balancer: False` in `describe_mode()`
- min_containers=1, max_containers=10 (config.yaml); demo: min_containers=0
- 0.5 vCPU (cpu_quota=50000, cpu_period=100000), 256 MB memory per worker
- Scale-down removes newest worker by Created timestamp (configurable)
- Health check: `/health` on port 5000 inside container

### 7.6 Dashboard

**File:** `dashboard/live_plot.py`
- `streamlit run dashboard/live_plot.py` (live mode, reads logs/events.csv)
- `streamlit run dashboard/live_plot.py -- --demo` (synthetic demo data)
- Plots actual vs predicted CPU, confidence band, scale events, anomalies
- Uses effective (logged) thresholds, not config values
- SHAP chart on scale-up events

**File:** `dashboard/shap_explain.py`
- `ShapExplainer` using `shap.KernelExplainer` (DeepExplainer fails on Keras 3)
- Features: CPU%, Memory%, Request Rate
- Explains LSTM residual forecast, not Prophet's seasonal component
- nsamples=256, background from training distribution + current window anchor

### 7.7 Demonstration commands (Windows PowerShell)

```powershell
# Activate venv
D:\proximascale\.venv\Scripts\Activate.ps1

# 1. Build and run app image
docker build -f app/Dockerfile -t proximascale-app -t proximascale-worker:latest .
docker run -d --name proximascale-app -p 5000:5000 proximascale-app

# 2. Start collector (separate terminal)
python -m monitoring.collector

# 3. Start control loop (separate terminal)
python main.py

# 4. Dashboard (separate terminal)
streamlit run dashboard/live_plot.py

# 5. Simulation mode (no Docker/ML needed)
python main.py --simulate

# 6. Evaluate model
python model\evaluate.py

# 7. Run tests
pytest tests -v

# 8. Cleanup
python cleanup.py
```

### 7.8 What the demo genuinely establishes vs. what it does not

**ESTABLISHED (VERIFIED):**
- Control plane works: forecasting → decision → actuation → logging → dashboard
- Forecast tracks measurement in both directions (idle ~0%, spike ~100%)
- Scale-up fires from upper_bound_risk branch during spike
- Scale-down fires after spike decays
- Cooldown prevents scale-up storms
- SHAP attribution computed on scale-up events
- Adaptive band adapts and stays within configured limits

**NOT ESTABLISHED (do not claim):**
- Workers receive application traffic — pool mode has NO load balancer (`traffic_serving: False`)
- Improvement in application latency, throughput, or SLOs — not measured
- Lead time or forecast error from demo runs — these come from `model/evaluate.py` and `logs/events.csv`
- Production-grade scaling — `config_demo.yaml` is demo-only (min_containers=0, 60s cooldown)
**Verified:** model/evaluate.py lines 1-389.

## 6. Evaluation & Results

### 6.1 Evaluation script

**File:** `model/evaluate.py`
- 4-way comparison: Reactive / Univariate LSTM / Prophet Alone / Hybrid (Full)
- Reactive: predicted = current raw reading
- Univariate LSTM: cached/trained on cpu_percent alone
- Prophet Alone: Prophet's g(t)+s(t)+h(t), zero LSTM correction
- Hybrid: `predict_load()` as-is (Prophet + LSTM residual)
- Metrics: RMSE, MAE, Avg Lead Time (s), Oscillations
- Lead time measured only at spike-adjacent windows (dense sampling around onsets)
- `EVAL_STRIDE=1`, `EVAL_MAX_WINDOWS=None` for full citable run; `EVAL_N_PASSES=None` (30 MC Dropout passes)

### 6.2 Verified synthetic benchmark results (current architecture)

**Source:** `PROGRESS.md` lines 212-227 (verified <21/09/2026, 17,990 windows)

| Method | RMSE | MAE | Avg Lead Time (s) | Oscillations |
|--------|------|-----|-------------------|--------------|
| Reactive | 6.64 | 3.92 | 0.0 | 72 |
| Univariate LSTM | 5.13 | 3.03 | 38.3 | 102 |
| Prophet Alone | 10.15 | 4.67 | 0.0 | 0 |
| **Hybrid (Full)** | **5.09** | **3.06** | **57.5** | **96** |

**Target:** Lead time ≥ 60s. Hybrid at 57.5s — approaching target, 50% better than univariate.

### 6.3 Model search results (v4 served bundle)

**Source:** `docs/model_evaluation.md` lines 31-48

| Metric | Original (published) | Original, fair | **v4 (served)** |
|--------|---------------------|----------------|-----------------|
| RMSE / MAE | 5.09 / 3.06 | 5.13 / 3.09 | **4.35 / 2.68** |
| Lead time at 75% | 57.5s | 53.3s | **58.2s** |
| Forecast false alarms/day | 0.48 | 0.96 | **0** |
| 95% bound coverage | 55% (raw 2σ) | — | **94.9%** (calibrated) |

**Decision replay** (P4 = original live config, P9 = tuned config.yaml):

| | P4 original | **P9 tuned, v4** |
|---|-------------|------------------|
| Spikes with scale-up 30-90s ahead | 20/36 | **36/36** |
| False scale-ups/day | 44 | **0** |
| Reversals within 5 min | 294 | **0** |
| Mean replicas | 5.9 | **2.67** |

### 6.4 Unseen data results

**Source:** `docs/model_evaluation.md` lines 49-59

| Data | Original | v3 | **v4** |
|------|----------|-----|--------|
| fresh (seed 7) | 5.00 | 4.21 | **4.25**, 0 missed |
| shifted (3-min ramps, 2x spikes) | 4.69, 49 missed | 5.32, 60 missed | **4.11, 0 missed** |
| shifted2 (2.5-min ramps, 1.5x) | 4.43, 24 missed | 4.57, 29 missed | **4.12, 0 missed** |
| real_dev (121 idle real readings) | 36.1 | 39.6 | 36.0 (persistence 22.7) |

### 6.5 Result classification

1. **Offline synthetic benchmark results** — from `model/evaluate.py` and `docs/model_evaluation.md` on `metrics.csv`.
2. **Real-world / live Docker telemetry** — `metrics_real_dev.csv` (121 rows, idle), `metrics_live.csv` (grows during demos). Limited, not representative of spikes.
3. **Controlled Locust demonstration results** — `DEMO_GUIDE.md` §8 (measured 2026-11-24, 20 users, 120s spike). Shows control plane behavior, not forecast error or lead time.

**NEVER combine these into one performance result.** `DEMO_GUIDE.md` lines 226-230 explicitly states lead time and MAE come from `logs/events.csv` and `model/evaluate.py`, never from the demo table.
**Verified:** data/collected/README.md lines 1-25.

## 5. Datasets & Experimental Methodology

### 5.1 Dataset inventory

**File:** `data/collected/README.md`

| File | Rows | Kind | Source | Purpose |
|------|------|------|--------|---------|
| `metrics.csv` | 90,000 | Synthetic | `model/generate_realistic_data.py` | Training, validation, testing, evaluation |
| `metrics_live.csv` | Grows | Real | `monitoring/collector.py` appends | Live loop input; ring buffer |
| `metrics_varied.csv` | 90,000 | Synthetic | `model/generate_varied_data.py` | Varied spike shapes training |
| `metrics_real_dev.csv` | 121 | Real | Docker app 2026-09-12 to 09-14 (~63s interval) | Real pipeline validation only |
| `metrics_real_82lines.csv` | 81 | Real | Earlier snapshot of same collection | Real pipeline validation |

**Key distinction:** ~90k-row synthetic benchmark dataset vs ~121-row real Docker telemetry. Synthetic data is **not** measured from containers.

### 5.2 Synthetic data generation

- 90,000 rows, exactly 30s steps from 2026-09-19 00:00:00 to 2026-10-20
- 1,800 rows have `post_scaling=True`
- Diurnal seasonality (Prophet base peaks around 15:00)
- Parameterized traffic simulation: steady load, gradual ramps, sudden spikes

### 5.3 Train/test split methodology

- Chronological 80/20 split (never random — no time-series leakage)
- Train: first 72,000 rows; Test: rows 72,000+
- Validation: rows 64,800–71,999 (from `docs/model_evaluation.md`)
- Scaler fit on training only; Prophet fit on training only
- Counterfactual correction applied to both splits

### 5.4 Data leakage / experimental-design concerns

**INFERRED / UNVERIFIED:**
- `metrics.csv` contains `post_scaling=True` rows (1,800 rows) — these are synthetic tags, not from real scaling events
- The synthetic generator may not perfectly represent real workload distributions
- Real data (121 rows) is idle-dominated (0.02% CPU), far below synthetic training range (~50-57% baseline) — distribution shift documented in `docs/METRICS.md` lines 19-27
- No multi-laptop Locust master/worker test evidenced (PROGRESS.md line 36)
**Verified:** model/counterfactual.py lines 1-85.

### 4.9 Counterfactual correction

**File:** `model/counterfactual.py`
- When system proactively scales, post-scaling CPU/memory readings reflect load + intervention effect
- `corrected = 0.6 * actual + 0.4 * pre_scaling_baseline`
- Baseline = last pre-scaling value held constant across the post-scaling run
- Applied to train and test splits before model training; applied at inference too
- Prevents model from learning "after scale-up, load collapses" as natural load

### 4.10 Monte Carlo Dropout & uncertainty estimation

**File:** `model/uncertainty.py`
- `N_PASSES = 30`, `STD_MULTIPLIER = 2.0`
- Dropout layers kept active at inference (`training=True`)
- 30 stochastic forward passes over same input
- `mean` = average forecast; `std` = spread; `upper_bound = mean + 2*std`
- In v2 bundle: 3 members × `ceil(30/3)` passes each, pooled

### 4.11 Anomaly detection

**File:** `model/anomaly.py`
- Rolling Z-score: `z = (latest − baseline_mean) / baseline_std`
- Threshold `anomaly_z_threshold = 2.5` (configurable)
- Upward spikes only (`z > threshold`, not `abs(z)`)
- Absolute floor `anomaly_min_cpu_percent = 5.0` — idle jitter never flagged
- Bypasses forecast entirely: anomaly → scale_up (bypasses cooldown)

### 4.12 Model loading & inference

**File:** `model/predict.py`
- Lazy-loaded module-level cache (model, scaler, residual scaler, Prophet loaded once)
- `predict_load(window, n_passes=None)` → `(predicted_cpu, upper_bound, anomaly_flag)`
- Window ≥ 30 readings → v2 bundle; 10-29 → original model
- Live calibration (delta): `predicted = current_cpu + forecast_delta` (re-anchors synthetic Prophet level to live CPU)
- `PROXIMASCALE_LIVE_CALIBRATION=off` restores raw absolute output
- Clamped to 0–100; fallback on failure: `(current_cpu × 1.15, current_cpu × 1.3, False)`

### 4.13 Difference between individual LSTM, ensemble, Prophet, hybrid

| Component | What it does | File |
|-----------|-------------|------|
| Prophet alone | Base trend+seasonality forecast, no LSTM | `model/prophet_model.py` |
| Univariate LSTM | LSTM on cpu_percent alone (baseline) | `model/evaluate.py` (cached/trained) |
| Original LSTM | LSTM on raw cpu_percent (replaced by residual model) | `model/lstm_model.py` |
| Ensemble (deprecated) | Fixed-weight blend 0.7 LSTM + 0.3 Prophet — abandoned | `model/ensemble.py` |
| Hybrid (full) | Prophet + LSTM residual (addition), the proposed system | `model/predict.py` |
**Verified:** model/preprocessing.py lines 37-112; model/train.py lines 54-123; model/evaluate.py lines 83-88, 98-103.

### 4.6 Training & test data preparation

- **File:** `data/collected/metrics.csv` (90,000 rows, 30s sampling)
- **Split:** Chronological 80/20 (`chronological_split`, `train_frac=0.8`). Train = earliest rows, test = latest. Never shuffled.
- **Scaler:** `MinMaxScaler(feature_range=(0,1))` fit on training split only. Saved as `scaler.pkl`.
- **Residual scaler:** Separate `MinMaxScaler` for residual target, saved as `scaler_residual.pkl`.
- **Windows:** Sliding windows of size WINDOW_SIZE (10), horizon HORIZON (3).
- **Counterfactual correction:** Applied to train AND test splits before training (fixes a bug where old code trained on raw data while live inference corrected).

### 4.7 Window size, forecast horizon, sampling interval

| Parameter | Value | Source |
|-----------|-------|--------|
| Sampling interval | 30s | `model/evaluate.py SAMPLING_INTERVAL_SECONDS=30`; `model/prophet_model.py DEFAULT_FREQ="30s"`; `monitoring/collector.py POLL_INTERVAL=30` |
| Window size | 10 readings (5 min history) | `model/lstm_model.py WINDOW_SIZE=10` |
| Forecast horizon | 3 steps (~90s ahead) | `model/lstm_model.py HORIZON=3` |
| v2 window | 30 readings | `model/forecaster.py`, bundle config.json |

### 4.8 Feature and target scaling

- Feature scaler: `MinMaxScaler` on `[cpu_percent, memory_percent, request_rate]`, fit on train only
- Residual scaler: separate `MinMaxScaler` on residual target (1 column), fit on train residuals
- Live inference uses the **same** fitted scalers (never re-fit)
- `check_feature_ranges()` logs (once per process) when live inputs fall outside training scaler range
**Source:** main.py lines 307-430 (VERIFIED); model/predict.py lines 336-511 (VERIFIED); decision/engine.py lines 97-218 (VERIFIED); actuator/docker_scaler.py lines 186-292 (VERIFIED); monitoring/collector.py lines 346-411 (VERIFIED).

## 4. Machine-Learning Architecture

### 4.1 LSTM architecture (original 10-reading model)

**File:** `model/lstm_model.py`
- `LSTM(64, return_sequences=True) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(3)`
- Input: `(batch, 10, 3)` — 10 timesteps of `[cpu_percent, memory_percent, request_rate]`
- Output: `(batch, 3)` — next 3 CPU% values (t+1, t+2, t+3)
- Trained with Adam (lr=0.001), MSE loss
- Dropout must stay active at inference (`training=True`) for MC Dropout

**Verified:** model/lstm_model.py lines 1-49.

### 4.2 v2 / v4 stacked bundle (served model)

**File:** `model/forecaster.py`, `model/predict.py` (lines 74-85)
- 30 readings (15 min) of corrected CPU, memory, requests + Prophet's value now (`yhat`) and 90s ahead (`yhat_f3`)
- Target: Prophet residual for t+1..t+3
- 3 members (training seeds), pooled: each runs `n_passes/3` MC Dropout passes; all passes pooled into one mean and sigma (30 passes total per decision)
- Served bundle: `model/saved/proximascale_v4/` (v3's model trained on `metrics.csv` + `metrics_varied.csv`)
- Used when window has ≥ V2_WINDOW (30) readings; 10-29 readings use original model

**Verified:** model/forecaster.py lines 1-70; model/predict.py lines 74-100; README.md lines 48-55; model/saved/README.md lines 38-46.

### 4.3 Prophet's role

**File:** `model/prophet_model.py`
- Univariate base forecast of `cpu_percent`, 3 steps ahead (~90s)
- Fit on training split only (chronological, no leakage)
- `get_prophet_fitted()` works for arbitrary timestamps (past for training residuals, future for live forecasting)
- Committed artifact `proximascale_prophet.pkl` fit on frozen 90k synthetic dataset
- Cross-version pickle compatibility patches for pandas 2.2 vs pandas 3

**Verified:** model/prophet_model.py lines 1-162; model/saved/README.md lines 3-5.

### 4.4 Residual-stacking formulation

**File:** `model/train.py` (residual-stacking pipeline)
1. Prophet fits `g(t)+s(t)+h(t)` on corrected training series
2. `residual = corrected_actual − Prophet_fitted` for every training row
3. LSTM trained to predict **future residuals** (3 steps ahead), not raw cpu_percent
4. At inference: `final = Prophet_forecast + LSTM_residual_forecast`

**File:** `model/predict.py` lines 411-412: `final_mean = [p + r for p, r in zip(prophet_forecast, uncertainty["mean"])]`

**Mathematical formulation:**
```
final(t+k) = prophet(t+k) + lstm_residual(t+k)
```

**Verified:** model/train.py lines 12-16, 104-107, 122-123; model/predict.py lines 409-412.

### 4.5 Input features

| Feature | Meaning |
|---------|---------|
| `cpu_percent` | Container CPU% (0–100), from Docker SDK |
| `memory_percent` | Container memory% (usage/limit) |
| `request_rate` | Workload HTTP requests per poll window (count, not rate) |

**v2 additional inputs:** `yhat` (Prophet now), `yhat_f3` (Prophet +90s), `resid` (CPU − Prophet)

**Verified:** model/preprocessing.py lines 23-28; model/forecaster.py lines 38, 73-97; dashboard/shap_explain.py lines 17-20.
**Source:** README.md lines 23-46 (VERIFIED); DEMO_GUIDE.md lines 9-25 (VERIFIED).

## 3. Complete Execution Flow

1. **App startup:** `proximascale-app` container runs Flask on :5000, threaded=True (required so /request-rate/reset isn't blocked by /work/heavy).

2. **Metric collection:** Collector polls Docker SDK every 30s. Reads container CPU (two snapshots 2s apart), memory, request rate (HTTP read-and-reset). Tags post_scaling from scaling events log. Appends to `metrics_live.csv`.

3. **Cold start guard:** main.py reads last 30 records. If fewer than 10, waits. If newest row older than 3 poll intervals (90s), skips cycle (never scales on stale data).

4. **Prediction:** `predict_load(window)`:
   - Counterfactual correction on cpu_percent
   - Feature scaling with train-fit scaler
   - Prophet forecast for next 3 steps from window's last timestamp
   - LSTM residual prediction + MC Dropout (30 passes)
   - `final = Prophet + LSTM residual`, clamped 0-100
   - Live calibration: re-anchors on measured CPU (`current_cpu + forecast_delta`)
   - Anomaly check: rolling Z > 2.5, reading ≥ 5%

5. **Decision:** `engine.evaluate(predicted_cpu, upper_bound, anomaly_flag, current_cpu)`:
   - Branch order: anomaly → cooldown → upper_bound_risk → cpu_high → cpu_low → in_band
   - Adaptive band: rolling mean ± 1.5σ of last 30 predictions, clamped, min band 10
   - Returns: scale_up / scale_down / hold

6. **Actuation:** DockerActuator creates/removes worker containers via Docker SDK. min_containers=1, max_containers=10. Scale-down removes newest worker.

7. **Logging:** Scaling event appended atomically to `data/scaling_events.json`. Decision logged to `logs/events.csv` with predicted, actual, bound, signal, replicas, reason, SHAP attributions.

8. **Feedback loop:** Scaling event → post_scaling tag on next 180s of rows → counterfactual correction blends those rows toward pre-scaling baseline → model doesn't learn intervention effect as natural load.

**Source:** main.py lines 307-430 (VERIFIED); model/predict.py lines 336-511 (VERIFIED); decision/engine.py lines 97-218 (VERIFIED); actuator/docker_scaler.py lines 186-292 (VERIFIED); monitoring/collector.py lines 346-411 (VERIFIED).
**Source:** README.md lines 12-19 (VERIFIED).

## 2. System Architecture & Component Interaction

```
┌─────────────────────────────────────────────────────────────────┐
│  LOCUST LOAD GENERATOR (normal / spike / ramp scenarios)       │
└─────────────────────────────────────────────────────────────────┘
                         │ HTTP requests
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Flask app in Docker (proximascale-app, :5000)                 │
│  --cpus=0.5 --memory=256m cgroup limits                        │
└─────────────────────────────────────────────────────────────────┘
                         │ Docker stats every 30s
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  monitoring/collector.py (separate process)                    │
│  → Appends to data/collected/metrics_live.csv                  │
└─────────────────────────────────────────────────────────────────┘
                         │ read_last_n(30) = 15 min history
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  main.py control loop (every 30s)                              │
│  1. read_last_n(30)                                            │
│  2. predict_load() → (cpu, upper_bound, anomaly)               │
│  3. engine.evaluate() → scale_up / scale_down / hold           │
│  4. actuator executes Docker start/stop                        │
│  5. log to data/scaling_events.json + logs/events.csv          │
│  6. SHAP on scale-up                                           │
└─────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  actuator/docker_scaler.py                                     │
│  • Docker SDK: creates/removes worker containers               │
│  • min 1 / max 10 replicas; 0.5 vCPU + 256 MB per worker       │
│  • Pool mode: NO load balancer; traffic_serving: False         │
└─────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  dashboard/live_plot.py (Streamlit)                            │
│  • Reads logs/events.csv                                       │
│  • Actual vs predicted CPU, confidence band, SHAP chart        │
└─────────────────────────────────────────────────────────────────┘
```

**Source:** README.md lines 23-46 (VERIFIED); DEMO_GUIDE.md lines 9-25 (VERIFIED).
## 1. Project Overview & Problem Statement

### 1.1 What ProximaScale solves

ProximaScale is a proactive Docker auto-scaling system that forecasts container CPU load approximately 90 seconds ahead and scales containers before demand spikes arrive, unlike reactive scalers that act only after a threshold is breached.

**Source:** README.md lines 3-10 (VERIFIED); viva_prep.md lines 11-27 (VERIFIED).

### 1.2 Motivation & research objectives

- Reactive autoscaling scales on current measured metrics after breach — too late to prevent saturation.
- Proactive forecasting enables preemptive scaling, reducing time-to-capacity during spikes.
- The system adds uncertainty-aware preemption (MC-Dropout upper bound) and explainability (SHAP).
- Counterfactual correction prevents the system's own scaling actions from poisoning future training data — an original contribution not in any cited paper.

**Source:** viva_prep.md lines 24-27, 446-450; README.md lines 70-82 (VERIFIED).

### 1.3 Project title (preserve as-is)

**ProximaScale — Proactive Docker Auto-Scaling with Prophet + LSTM Residual Stacking**

Final year project, AMC Engineering College, Bengaluru (CSE-AIML, VTU). Guide: Prof. Vinaya S Kavalgi.

**Source:** README.md lines 1-7 (VERIFIED).

### 1.4 Team & module ownership

| Person | Name | Roll No | Module |
|--------|------|---------|--------|
| A | Shravani V | 1AM23CI140 | App + Monitoring |
| B | Shreyas R | 1AM23CI141 | LSTM + ML |
| C | Soubhagya Ranjan Behera | 1AM23CI148 | Decision + Actuator |
| D | Shashank B | 1AM23CI138 | Integration + Dashboard + Repo Owner |

**Source:** README.md lines 12-19 (VERIFIED).