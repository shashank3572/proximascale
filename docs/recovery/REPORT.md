# ProximaScale recovery: final report (2026-11-25)

Branch `fix/recovery-audit` (from `origin/dev` 139e42b8). **Nothing is committed.** Backup: `D:\proximascale_backups\backup_20261125_202513\` (see `00_BASELINE.md`). Paper report: `PAPER_CHANGES.md`.

## 1. Executive summary

**What was broken**
- The shipped `config.yaml` used two settings that were never validated: a scale-down floor of 15 and the reactive floor switched on. In the replay they anticipate 24 of 36 spikes with 6.2 replicas, against 36 of 36 with 2.7 replicas for the validated settings.
- A NaN forecast could become 0% and trigger scaling.
- Docker failures were logged as "max_reached" and a missing worker image went undetected, so rehearsal 1 failed all its scale-ups with a 404.
- Stale data from an earlier session could be treated as live.
- The correction-off ablation silently ran with the correction on.
- The dashboard's lead time showed lag as lead.
- Large parts of the paper described behaviour the system does not have: uncertainty- and anomaly-driven decisions, and feedback through scaled containers.

**What was fixed**
- Eleven grouped repairs (R1–R11), each with tests.
- A verified copy of the paper with 54 documented edits.

**What still works**
- v4 is intact and reproduces bit for bit: RMSE 4.347, MAE 2.679, lead 58.2 s.
- The decision replay result (36/36 anticipated, 0 false scale-ups, 2.67 replicas) is reproduced from the shipped config.
- Real Docker scaling works end to end: in rehearsal 2 the loop went 0 → 3 → 0 healthy workers.

**Readiness:** READY WITH LIMITATIONS for an internal review (section 9).

## 2. Issue tracker

| Issue | Root cause | Files changed | Fix | Test performed | Result |
|---|---|---|---|---|---|
| R1 Unvalidated shipped config | Dev set `adaptive_floor_lower: 15` and `scale_up_on_current_cpu: true` without validation | `config.yaml` | Validated values: floor 30, reactive floor off | 6 R1 tests; validation and test replays | Validation 14/14 vs 6/14; test 36/36, 0/day, 2.67 vs 24/36, 0.8/day, 6.16 |
| R2 NaN forecast became 0% | `min(100, max(0, nan)) == 0.0`; the engine accepted non-finite input | `model/predict.py`, `decision/engine.py` | `_finite_pct`; `invalid_forecast` hold; unknown reading blocks scale-down | 8 R2 tests | Pass |
| R3 Docker failures hidden | `max_reached` reported on errors; cooldown armed after failed actions; no startup check | `decision/engine.py`, `actuator/docker_scaler.py`, `main.py` | `*_error` reasons, no cooldown on failure, `check_docker`, exit code 2, `--dry-run` | 6 mocked R3 tests; real E2E | Pass |
| R4 Stale or old-session data used as live; unknown replicas logged as 0 | Window not cut at session gaps; events.csv overwritten | `main.py` | Session cut, stale skip, archive of events.csv, unknown replicas left empty | 6 R4 tests; live stale skip seen at 21:24:44 | Pass |
| R5 Request-rate sentinel −1 reached the model | No sanitizing; cold-start model unlabelled | `model/predict.py` | Last valid value; `legacy_*` mode labels | 2 R5 tests | Pass |
| R6 Post-scaling flag also set after scale-downs | Differed from the training semantics (scale-up only) | `monitoring/collector.py`, `tests/test_collector_post_scaling.py` | Scale-up-only flag | 11 tests | Pass |
| R7 Workers presented as serving capacity | Pool mode has no load balancer | `dashboard/live_plot.py` | Label "Worker containers (pool, no traffic)" | R7 test; dashboard check | Pass |
| R8 Result charts drawn from sample data without saying so | Unlabelled placeholder CSVs | `dashboard/results_charts.py`, `dashboard/results/exp2-4.png`, `results/SAMPLE_DATA_README.md` | SAMPLE DATA stamp and README | No automated test; checked by regenerating the charts | Done |
| R9 `--no-counterfactual` ignored for the v4 bundle | The flag reached only `build_windows`, which the bundle path does not read | `model/eval_dump.py` | `bundle_history_frame` | 3 R9 tests; ablation rerun (the broken run is kept) | Off: RMSE 4.347 vs on 4.349 |
| R10 Missing worker image found only at the first scale-up | Image built only as `proximascale-app` | `main.py`, `tests/test_docker_e2e.py`, `docs/recovery/scripts/docker_e2e.py`, `DEMO_GUIDE.md` | Startup image check; double-tag build command | 1 mocked test; real rehearsal 2 | Pass |
| R11 Dashboard lead time showed lag as lead | The fallback measured back to an earlier breach | `dashboard/live_plot.py`, `tests/test_bugfix_pass.py` (2 tests updated), `tests/test_recovery_audit.py` | Signed onset-based lead; "–" when there is nothing to measure | 5 new tests; dashboard check | Rehearsal 2: 39 s before, 0 s after (correct) |
| T0 Baseline test failure | The test stopped its loop with StopIteration (PEP 479 → RuntimeError) | `tests/test_bugfix_pass.py` | One bounded cycle | The test itself | Pass |

New tools (measurement only), in `docs/recovery/scripts/`:
- `docker_e2e.py`, `validate_floor_lower.py`, `real_trace_diagnosis.py`
- `predict_latency.py`, `lead_mechanism.py`, `leakage_check.py`, `dashboard_check.py`
- `live_rehearsal1.sh`, `live_rehearsal2.sh`

Also `model/calibration_mode_eval.py`.

## 3. v4 preservation

- **Hashes:** these all still match the baseline:
  - `model/saved/proximascale_v4/config.json`
  - `seed0/1/2/lstm.h5` (9218c068 / 98184ac0 / f27fa89d)
  - the scalers (1c990f33 / 375f6f96)
  - `proximascale_prophet.pkl` (ca1edfaf)
  - the legacy `proximascale_lstm.h5`, `scaler.pkl` and `scaler_residual.pkl`

  `model/saved` has no tracked modifications, and nothing was retrained.
- **Inference:** a re-run of the seed-0 dump is identical to the committed dump (max abs diff 0.0 over 25 columns).
- **Leakage:** none found (`results/recovery/leakage_check.json`).
- **Best validated model:** v4 still has the best validated test RMSE and MAE of every model evaluated, with 0 forecast false alarms per day. No experiment in this recovery produced a better validated model.

## 4. Before vs after (measured only)

| Metric | Original baseline | Fixed version | Change |
|---|---|---|---|
| Tests (dev tree) | 209 passed, 1 failed | 270 passed, 0 failed | +61 tests, failure fixed |
| Replay with the shipped config (5 seeds): anticipated / false per day / reversals / replicas | 24.0 / 0.80 / 1 / 6.16 | 36 / 0 / 0 / 2.67 | Matches the paper's tuned result |
| Validation replay with the shipped config | 6/14, 1.20/day, 7.20 replicas | 14/14, 0/day, 3.34 replicas | |
| Live scale-up success (config_demo) | 0 of 3 (rehearsal 1: image 404) | 3 of 3, plus 3 of 3 scale-downs (rehearsal 2) | |
| Dashboard lead time for rehearsal 2 | 39 s | 0 s | Now correct |
| v4 test RMSE / MAE / lead | 4.347 / 2.679 / 58.2 s | 4.347 / 2.679 / 58.2 s | Unchanged |

## 5. Tests

| Test | Command | Result | Type |
|---|---|---|---|
| Full suite, before R11 | `venv\Scripts\python.exe -m pytest tests -q -rs -p no:cacheprovider` | **265 passed**, 0 skipped, 129.96 s (`results/recovery/pytest_full.txt`) | Unit, mocked and real-artifact tests; includes 1 real-Docker E2E |
| Full suite, final code (R11 included) | same | **270 passed**, 0 failed, 0 skipped, 128.87 s, exit 0 (`results/recovery/pytest_full_final.txt`) | same |
| R11 subset | `pytest tests/test_recovery_audit.py tests/test_bugfix_pass.py tests/test_real_loop.py -k "lead or dashboard or event"` | 13 passed | Unit |
| Real-Docker E2E | `tests/test_docker_e2e.py` → `docs/recovery/scripts/docker_e2e.py` | Passed. Worker healthy in 6.6 s, removed in 5.2 s; failure reported; routing: 40/40 requests to the app, 0 to workers (`results/recovery/docker_e2e.json`) | Real Docker E2E |
| Live rehearsal 1 | `docs/recovery/scripts/live_rehearsal1.sh` | **Failed**. v4 `delta_calibrated` issued 3 scale-ups; all failed with a 404 (image tag). The Docker VM's disk then failed (`hv_storvsc`, ext4 journal abort); 76% of Locust requests failed | Real E2E |
| Live rehearsal 2 | `docs/recovery/scripts/live_rehearsal2.sh` | **Passed**. 0 → 1 → 2 → 3 healthy workers during the spike, 3 → 0 after it; no errors; Locust 1,010 requests with 0 failures. The legacy cold-start model drove it (6 min warm-up) (`results/recovery/e2e_live_run2/`) | Real E2E |
| Dashboard | `docs/recovery/scripts/dashboard_check.py` (Streamlit AppTest) | No exceptions; old log → stale warning; fresh log → "Live", 3 charts | Integration (headless) |
| Latency | `docs/recovery/scripts/predict_latency.py` | Import 3.5 s; first call 0.86 s; warm median 0.51 s, p95 0.59 s | Measurement |

Breakdown of the suite by type:
- Docker is mocked everywhere (`tests/conftest.py` stubs the SDK) except `test_docker_e2e.py`.
- Real model artifacts are loaded in test_model*, forecaster, eval_dump, residual_stacking, shap, variants and recovery_audit.

## 6. Research results

| Model / policy (synthetic test period, 5 seeds) | RMSE | MAE | Lead | Anticipated (replay) | False scale-ups/day | Replicas |
|---|---|---|---|---|---|---|
| Persistence / reactive (P0) | 6.64 | 3.92 | 0 s | 26 | 4.32 | 2.17 |
| Prophet | 10.15 | 4.67 | 0 s | | | |
| Univariate LSTM (P1) | 5.13 | 3.03 | 38.3 s | 34 | 0.32 | 2.53 |
| Initial design | 5.087 | 3.06 | 56.8 s | | | |
| v4, original rules (P4) | 4.347 | 2.679 | 58.2 s | 20 | 44.19 | 5.87 |
| **v4, tuned rules (P9 = config.yaml)** | 4.347 | 2.679 | 58.2 s | **36** | **0** | **2.67** |
| v4, live re-anchored mode (P9) | 5.56 | 3.68 | 2.5 s | 32.2 | 4.26 | 2.19 |

**Not reproduced or corrected:**
- The initial design's 57.5 s lead and 0.48 false alarms/day were single-seed values; the 5-seed means are 56.8 s and 0.58.
- "All models ≈ 36 RMSE" on the real trace is wrong; a non-Prophet LSTM scored 21.7.
- The causal explanation for the reactive floor's harm was not reproduced.
- Live re-anchoring does not reproduce the offline anticipation.

## 7. Paper changes

Separate file `docs/recovery/paper/ProximaScale_IEEE_Research_Draft_verified.docx`; both original drafts are unchanged. 54 edits: 24 contradicted claims corrected, 10 qualified, 15 verified facts added, 3 marked not verified, 2 editorial. The full table (section, previous claim, new claim, reason, evidence) and the 34-claim evidence audit are in `PAPER_CHANGES.md`.

## 8. Remaining problems

**Critical**
- **C: is full.** It had 1.7 GB free at 22:25, down from 6.9 GB at the start of the day. The pagefile is 9.8 GB, the Docker disk 2.0 GB, the pip cache 0.9 GB.
- Rehearsal 1's Docker crash (host rejected the VM's disk writes) is consistent with a full host volume, but no event log confirms the cause.
- Free space before the demo: reboot (shrinks the pagefile), `venv\Scripts\python.exe -m pip cache purge`, and/or move Docker's disk image to D:. These are your decisions.

**Important**
- The live re-anchored mode is not the evaluated mode: it anticipates 32.2/36 in the replay, and the dashboard shows that mode.
- There is no load balancer, so workers receive no traffic.
- The counterfactual correction is applied live to readings that scaling never changed.
- Cold start: no decisions for 5 min; the legacy model runs until 15 min.
- v4 has not driven a successful live scale-up in a single run. Rehearsal 1 used v4, but the image error broke actuation; rehearsal 2 actuated with the legacy model.
- `config_demo.yaml` was never validated.
- `requirements.txt` pins differ from the venv; CI uses 3.12 while `.python-version` and the venv are 3.11.9.
- `InconsistentVersionWarning` appears for the legacy sklearn scalers.
- Fig. 2/3 are outdated, references [9]–[15] are uncited, and the abstract is 370 words.

**Minor**
- The actuator adopts containers by substring prefix.
- The first scale-up attempts a Docker Hub pull if the image is missing (now caught at startup).
- The app container exits with 137 on stop (Flask runs as PID 1).
- `DEMO_GUIDE.md` says `.venv` and Python 3.12; this machine has `venv` and 3.11.9.
- Streamlit `use_container_width` deprecation warnings.

**Not implemented**
- Load balancer or traffic routing, online retraining, adaptive calibration, Kubernetes.

**Blocked by time**
- A live rehearsal with v4 active (≥ 15 min warm-up). Skipped while C: was at 0.8 GB.

## 9. Internal review readiness

**READY WITH LIMITATIONS.**
- The forecasting results, the decision replay and the Docker control path are reproducible and tested, and the verified paper now says what was measured.
- Limitations: the live system differs from the evaluated one (re-anchoring, cold start, no traffic distribution), and the results are synthetic only.
- **Most important risk:** the host disk. With C: full, Docker Desktop failed once under demo load.

## 10. Demo instructions (Windows, PowerShell, from `D:\proximascale`)

```powershell
# 0. Before the demo: free C: (see 8), then start Docker Desktop
docker desktop restart
docker version                       # must print a Server version
# 1. Image (both tags) and the workload container
docker build -f app/Dockerfile -t proximascale-app -t proximascale-worker:latest .
docker rm -f proximascale-app
docker run -d --name proximascale-app --restart unless-stopped -p 5000:5000 proximascale-app:latest
curl.exe -s http://localhost:5000/health
# 2. Terminal 1: monitoring. Start it >= 15 min early so v4 (30 readings) is active
venv\Scripts\python.exe -m monitoring.collector
# 3. Offline forecasting and model check (any time)
venv\Scripts\python.exe model\predict.py
# 4. Terminal 2: controller. Safe test first, then real scaling
venv\Scripts\python.exe main.py --config config_demo.yaml --interval 30 --dry-run
venv\Scripts\python.exe main.py --config config_demo.yaml --interval 30
#    a log line containing mode=delta_calibrated means v4 is active
# 5. Terminal 3: dashboard at http://localhost:8501
venv\Scripts\streamlit.exe run dashboard/live_plot.py
# 6. Terminal 4: spike (rehearsal 2 setting)
venv\Scripts\locust.exe -f data/locust_scenarios/spike_load.py --headless -u 20 -r 5 -t 150s --host http://localhost:5000
docker ps --filter "label=proximascale.managed=true"   # workers appear, then leave
# 7. Stop safely: Ctrl+C in terminals 1-3, then
docker ps -aq --filter "label=proximascale.managed=true" | ForEach-Object { docker rm -f $_ }
docker stop proximascale-app
```

**What to say during the demo**
- `config_demo.yaml` is demo-only (60 s cooldown, proactive switches on); never quote its numbers as results.
- Workers receive no traffic.
- A step spike gives a lead of 0 s; anticipation is an offline result, measured on synthetic ramps.
