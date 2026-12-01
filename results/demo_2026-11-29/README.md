# Live run evidence — 29 November 2026

This folder holds the evidence for the live control-loop run of **29 November
2026** in a form that survives a fresh clone. The originals are still in place
and were **not modified**; these are byte-identical copies or excerpts.

## Why this folder exists

`.gitignore` excludes `data/collected/*.csv` and `logs/events.csv`, so before
this folder existed the entire 29 November run was local-only: a fresh clone
had neither the telemetry nor the decision log, and the run was therefore not
reproducible or checkable by anyone else.

## Files

| File | Origin | What it is |
|---|---|---|
| `metrics_live_demo_20261129.csv` | byte-identical copy of `data/collected/metrics_live_demo_20261129.csv` | The collector's telemetry: 109 rows, 30 s interval, `2026-11-29T22:29:03` → `23:23:03`. Columns `timestamp,cpu_percent,memory_percent,request_rate,post_scaling`. |
| `events_20261129.csv` | rows with `2026-11-29` extracted from `logs/events.csv`, plus that file's header | The decision log for the run: 34 decisions. Unmodified rows. |

## What the evidence shows (verified from these files)

* Telemetry is idle at **0.02 %** CPU for the whole pre-spike period.
* The spike is a step: the first saturated sample is **`23:13:12`, CPU 100.0**,
  and CPU stays at 100.0 for `23:13:42`, `23:14:12`, `23:14:42`, then drops to
  **46.81** at `23:15:04`. That is ~112 s of saturated samples at a 30 s poll
  interval.
* The single scale-up is at **`23:13:34`**:
  `actual_cpu=100.0, predicted_cpu=100.0, upper_bound=100.0,
  upper_threshold=60.0, lower_threshold=15.0, anomaly_flag=True,
  signal=scale_up, replicas=6, request_rate=38, forecast_mode=delta_calibrated,
  reason=cpu_high`.
* The single scale-down is at **`23:16:47`**:
  `actual_cpu=0.02, predicted_cpu=0.0, signal=scale_down, replicas=5,
  reason=cpu_low` — 193 s after the scale-up, i.e. after the 180 s cooldown.
* The SHAP row logged for the scale-up is `CPU 45.67, Memory 8.94,
  Request 18.15` = 72.76 %. The missing 27.24 % is the two Prophet channels,
  which the code did not log at the time (fixed on 2026-12-01: `shap_prophet`).

## Honest interpretation

> A live 30 s-polled run on 29 November 2026 measured a sustained 100 % CPU
> interval. The control loop detected the high load at the **first saturated
> observation** and added one worker from the configured minimum of five. The
> worker count returned to five after the spike and the cooldown period. This
> run demonstrated monitoring, threshold-based decision-making and Docker
> worker-pool actuation. **It did not demonstrate advance anticipation of that
> particular spike** — the previous poll was 0.02 % and the spike saturates
> within one interval, so lead time was 0 s. Forecast lead time is an offline,
> synthetic-data property, established separately.

## Limitations of this evidence

* **The worker containers served no traffic.** Pool mode has no load balancer,
  reverse proxy or service discovery (`actuator/docker_scaler.py::describe_mode`
  returns `has_load_balancer: False`, `traffic_serving_verified: False`). The
  sixth container idled; application throughput, latency and capacity were
  unchanged. No throughput or latency claim can be made from this run.
* **No collector log and no Locust log exist for 29 November.** Only
  `logs/demo_*.log` files from 24 November are present. The commonly repeated
  "224 requests / 20 Locust users / 120 s" cannot be traced to any artifact and
  is **withdrawn**. The telemetry and the event log above are the whole record.
* The request counts in the event log (38 at the scale-up) are what the app's
  counter reported; they are not independently corroborated by a Locust CSV.
* The configuration in force was **`config_live.yaml`** (then untracked as
  `config_live_test.yaml`), which starts from `min_containers: 5`. It is not the
  research configuration; no number from this run is a research result.
* The `predicted_cpu` of 100.0 at the scale-up is largely the delta-calibration
  anchor on a saturated reading, not an extrapolation: the deployed predictor is
  re-anchored on the measured CPU (`model/predict.py::_apply_live_calibration`).
