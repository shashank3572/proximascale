# ProximaScale — Final Submission Repair Report

**Date:** 2026-12-01
**Branch:** `fix/final-submission-2026` (from `dev` @ `81660f69`)
**Scope:** execution — inspection, preservation, selective adoption, repair, reproduction, documentation, validation.

---

## A. Executive summary

The repository was repaired and re-validated without retraining, without
regenerating any dataset, and without touching a single model artifact.

**The single most important result: the decision-replay disagreement is
resolved, and it was never a harness disagreement.** The two harnesses
(`model/tune_decisions.py` and `model/decision_replay.py`) agree. What differed
was one configuration key. Both of the audit's replay results (24/36 and 29/36)
were produced with `adaptive_floor_lower: 15`, a value introduced on 2026-11-24
without a validation run. With the validated `30` the replay reproduces
**36/36 spikes anticipated, 0 false scale-ups/day, 0 reversals, 2.67 mean
replicas** — matching `results/tuning/v4/chosen_test.csv` to four significant
figures. The audit attributed the 24→29 gap to `scale_up_on_current_cpu`; that
flag moves 24→29, but the floor is what moves 29→36.

**The second most important result is a negative one that must reach the
thesis.** The published forecasting numbers (RMSE 4.347, MAE 2.679, lead
58.17 s, coverage 94.85 %) describe the bundle's **absolute** output. The
predictor the live loop actually serves is delta-calibrated, and on the same
frozen test split it scores **RMSE 5.56, MAE 3.68, lead 2.5 s, coverage
89.1 %**. The 58.2 s lead time is real, but it belongs to a predictor the
system does not deploy. This had been asserted (audit F1) but never measured;
it is now measured and traceable.

**Repaired:** NaN/∞ forecast safety, Docker failure reporting, stale-session
windows, request-rate sentinel, post-scaling flag semantics, dashboard labels,
sample-data stamping, counterfactual ablation flag, worker-image startup
validation, lead-time sign, five-channel range checking, model-bundle
selection, the missing anomaly interval, and dump metadata.

**Preserved:** the V4 bundle, every scaler, Prophet, all five datasets, every
existing result directory, all branches, all seven stashes.

**Readiness:** **READY WITH LIMITATIONS** (§L).

---

## B. Git safety and repository baseline

### Original state (recorded before any modification)

| Item | Value |
|---|---|
| Branch | `dev`, tracking `origin/dev`, 0 ahead / 0 behind |
| HEAD | `81660f6918d91069d7797a6f2edf2075f775416f` |
| Tracked modifications | `config.yaml` only — one line, `scale_up_on_current_cpu: true` → `false` |
| Merge conflicts | none (`git ls-files -u` empty) |
| Stashes | 7 (`stash@{0}` … `stash@{6}`), all left untouched |
| Untracked | ~45 scratch files, 24 `results/v4_batched_evaluation_*` dirs, `config_live_test.yaml`, `docs/PROXIMASCALE_MASTER_DOCUMENTATION_HANDOFF.md`, `model/evaluate_v4_batched.py` |

### Recovery branch

`origin/fix/recovery-audit` was fetched (no branch switch, no working-tree
change). Its history:

```
01618f1b  Recovery audit: fixes R1-R11, verified paper, evaluation results, study guides
139e42b8  Merge pull request #8 from shashank3572/fix/audit-h1-h3   <- merge base with dev
```

`git merge-base origin/dev origin/fix/recovery-audit` = `139e42b8`, which is
`dev`'s parent. So the recovery branch is **exactly one commit** on top of the
common ancestor: `git diff 139e42b8 01618f1b` is the complete, isolable set of
recovery changes. Nothing was merged, cherry-picked or pushed.

### Backup

```
D:\proximascale_backups\final_20261201_134511\
├── 00_BASELINE.txt              branch, HEAD, status, stashes, conflicts
├── 01_working_tree.patch        the pre-repair working-tree diff
├── 02_untracked_and_modified.txt
├── 03_artifacts.sha256          model + dataset hashes before any change
└── files\                       copies of every file about to be edited
```

### Final state

Branch `fix/final-submission-2026`. Behavioural change confined to the files
listed in §D; all new experiment output written to new directories
(`results/decision_replay/`, `results/forecast_metrics/final_submission_2026/`,
`results/final_submission_2026/`, `results/demo_2026-11-29/`). No destructive
git command was run: no `reset --hard`, no `clean`, no `checkout -- .`, no
stash restore, no rebase, no force push.

---

## C. Shreyas recovery comparison (R1–R11)

The current checkout was compared against `139e42b8` (the base both branches
share). **None of R1–R11 was present in the current working tree.** Each was
adopted only after reading its implementation and its tests.

| # | Repair | State found | Decision | Note |
|---|---|---|---|---|
| **R1** | Invalid scaling configuration | **Not present.** Committed `config.yaml` had `adaptive_floor_lower: 15` + `scale_up_on_current_cpu: true`; the working tree had changed only the flag | **Adopted, with a correction** | The recovery version sets floor 30 **and** flag false. The audit credited the flag with 24→29. Measurement (§E) shows the floor is what moves 29→36. Both adopted. |
| **R2** | NaN / invalid forecast safety | Not present | **Adopted** | `decision/engine.py::_finite` + `invalid_forecast` hold + `scale_down_guard_no_reading`; `predict._finite_pct` raises so a NaN reaches the explicit fallback instead of becoming "0 % CPU". |
| **R3** | Docker error reporting, cooldown, startup validation | Not present | **Adopted** | `actuator.last_error` reset per call; `*_error` reasons instead of `max_reached`; cooldown armed only on success; `main.check_docker()` with exit code 2; `--dry-run`. |
| **R4** | Stale / old-session monitoring data | Not present | **Adopted** | `_current_session()` cuts the window at a gap; `archive_events_file()` moves the previous run's log aside; `_replica_count()` returns `None` (unknown) instead of `0`. |
| **R5** | Request-rate sentinel | Not present | **Adopted** | `_sanitize_readings()` replaces negative/non-finite rates with the last valid one; cold-start mode labelled `legacy_*` so logs distinguish it from V4. |
| **R6** | Post-scaling flag semantics | Not present (any action armed it) | **Adopted** | Only `scale_up` events arm `post_scaling`, matching the training semantics. |
| **R7** | Honest worker-pool dashboard label | Not present | **Adopted** | "Worker containers (pool, no traffic)". |
| **R8** | Sample-data chart labels | Not present | **Adopted** | SHA-256 comparison against the committed sample CSVs; a stamp appears only while the file is still the untouched sample. |
| **R9** | Counterfactual ablation flag | Not present (`--no-counterfactual` ignored on the bundle path) | **Adopted** | `bundle_history_frame()` clears `post_scaling` on the frame the bundle path actually reads. |
| **R10** | Docker worker image availability | Not present | **Adopted** | Startup image check with an actionable build command; a missing image no longer surfaces mid-run as a 404. |
| **R11** | Lead-time calculation | Not present (fallback measured *lag* as lead) | **Adopted** | Signed onset-based lead; `None` rendered as "–" when there is nothing to measure. |

### Rejected from the recovery branch (and why)

| Rejected | Reason |
|---|---|
| `model/saved/proximascale_v2/`, `proximascale_v3/`, `variants/`, `variants_varied/`, `variants_both/` (~9 MB of binaries) | They would make `PROXIMASCALE_MODEL=v2/v3` succeed. The documented state (and this task's requirement) is that those bundles are **absent** and that requesting one **fails loudly**. Importing another branch's trained binaries without provenance review also violates preservation/integrity. |
| `docs/recovery/paper/*` (verified DOCX 2.3 MB, PDFs, `changes.json`) | A separate deliverable that cannot be reviewed as a binary diff here. Left available on `origin/fix/recovery-audit`; the thesis text is unaffected. |
| `docs/model_study_guide*.md`, "Research Review & Evaluation Plan" | New explanatory documents, not corrections. Out of scope. |
| `results/**` from the recovery branch | Superseded by results regenerated here from the committed dump (§E, §F), so the numbers quoted come from artifacts in *this* tree. |
| `tests/test_docker_e2e.py` | Depends on `docs/recovery/scripts/` (not adopted) and drives **real** Docker. It would add a test that cannot pass in this environment. |
| `dashboard/results/*.png` regenerated binaries | Binary churn; the R8 code fix is adopted, the images are not needed for any claim. |

### Not present in either branch, fixed here

* **B4** — `anomaly_min_interval_seconds` was still absent from `config.yaml` on
  the recovery branch too (it relied on `config_demo.yaml: 300` and the engine
  default of `0`, which disables spacing). Added as `180` with tests.
* **F6/A5** — the recovery branch left `_bundle_config()` returning `None` for a
  missing bundle, i.e. the silent degradation was still there.
* **B1** — `check_feature_ranges` still inspected only the first three channels.
* **B9** — dump metadata still wrote `window_size: 10` for a 30-reading bundle run.

---

## D. Critical fixes implemented

### D1. Configuration: the validated floor and the reactive floor (R1)

* **Issue.** The committed configuration could not reproduce the published
  decision result, and the working tree disagreed with the commit.
* **Root cause.** `adaptive_floor_lower: 15` (introduced 2026-11-24 with no
  validation run) lowers the scale-down trigger, so scale-downs stop firing,
  replicas climb toward `max_containers`, and spikes arrive with no capacity to
  add. Separately, `scale_up_on_current_cpu: true` spends cooldowns reactively.
* **Files.** `config.yaml`.
* **Fix.** `adaptive_floor_lower: 30.0`; `scale_up_on_current_cpu: false`;
  comments rewritten to record the measured consequence of each value.
* **Tests.** `tests/test_final_submission.py::test_config_is_the_reproducible_experiment`,
  `::test_config_thresholds_still_validate`, `::test_demo_config_is_not_the_research_config`.
* **Result.** Replay reproduces 36/36 (§E).

### D2. Non-finite forecast safety (R2)

* **Issue.** `min(100, max(0, nan)) == 0.0` in Python, so a NaN forecast entered
  the engine as "0 % CPU" — a scale-down signal.
* **Root cause.** The clamp was applied without a finiteness check, and the
  engine compared NaN/∞ directly (`+inf` scaled up, `-inf` scaled down, `None`
  raised `TypeError` inside the loop).
* **Files.** `model/predict.py`, `decision/engine.py`.
* **Fix.** `_finite_pct()` raises on a non-finite value, routing the call to the
  explicit fallback; the engine returns `hold` with `last_reason =
  "invalid_forecast"`, does not feed the value into the adaptive band, and
  refuses scale-down when a reading was supplied but is not a number
  (`scale_down_guard_no_reading`). If the current reading is unusable too, the
  forecast is reported as `nan`/`unavailable` rather than `0 %`.
* **Tests.** `tests/test_recovery_audit.py` (R2 group).
* **Result.** Pass.

### D3. Docker failure reporting and startup validation (R3, R10)

* **Issue.** Every Docker failure was logged as `max_reached`, a failed action
  still armed the cooldown, and a missing worker image surfaced only at the
  first scale-up — mid-demonstration, as a 404.
* **Root cause.** `_do()` inferred "capacity guard" from a bare `False`, and
  `_ensure_image_pulled()` was the only image check.
* **Files.** `actuator/docker_scaler.py`, `decision/engine.py`, `main.py`.
* **Fix.** `last_error` is cleared at the start of each action and set on
  failure; the engine distinguishes `False + last_error` (`*_error`) from
  `False` alone (`max_reached` / `min_reached`); cooldown arms only on success;
  `check_docker()` pings the daemon and verifies/pulls the worker image before
  the loop starts, exiting with code 2 and a build command; `--dry-run` runs the
  loop with no actuator.
* **Tests.** `tests/test_recovery_audit.py` (R3/R10 groups, mocked SDK).
* **Result.** Pass. **Real-Docker end-to-end was not run** (§G).

### D4. Stale and cross-session monitoring windows (R4)

* **Issue.** `read_last_n(30)` ignored timestamps, so the first windows after a
  restart straddled a multi-day gap; unknown replica counts were logged as `0`;
  `logs/events.csv` accumulated across runs, so the dashboard mixed sessions.
* **Files.** `main.py`.
* **Fix.** `_current_session()` cuts the window at the newest gap longer than
  `STALE_AFTER_POLLS × max(loop, collector interval)`; `_replica_count()`
  returns `None` (dashboard "?"); `archive_events_file()` moves the previous
  run's log to `logs/archive/events_<stamp>.csv` at startup (never deletes).
* **Tests.** `tests/test_recovery_audit.py` (R4 group).
* **Result.** Pass.

### D5. Request-rate sentinel (R5)

* **Issue.** The collector writes `request_rate = -1` when the app's counter is
  unreachable. That sentinel reached the scaler as an input.
* **Files.** `model/predict.py`.
* **Fix.** `_sanitize_readings()` substitutes the newest valid rate earlier in
  the window (0.0 if none) and warns once; the cold-start model's mode is
  labelled `legacy_delta_calibrated` / `legacy_absolute`.
* **Tests.** `tests/test_recovery_audit.py` (R5 group).
* **Result.** Pass.

### D6. Post-scaling flag semantics (R6)

* **Issue.** Any scale action armed `post_scaling`, so the counterfactual
  correction also fired after scale-*downs*, pulling a rising load down.
* **Files.** `monitoring/collector.py`.
* **Fix.** Only `scale_up` events count, matching the training semantics
  (rows right after *added* capacity).
* **Tests.** `tests/test_collector_post_scaling.py` (11 tests).
* **Result.** Pass.

### D7. Dashboard honesty (R7, R8, R11)

* **R7.** Metric card reads "Worker containers (pool, no traffic)".
* **R8.** `results_charts.py` compares each `exp*.csv` SHA-256 against the
  committed sample file and stamps the chart "SAMPLE DATA — NOT MEASURED" while
  it is still byte-identical. Replacing the CSV removes the stamp.
* **R11.** `lead_time()` returns a **signed** lead relative to the newest
  breach onset (positive = the scale-up came first), or `None` when there is no
  visible onset or no scale-up for it. The previous fallback measured the gap
  back to an *earlier* breach, displaying lag as lead.
* **Tests.** `tests/test_recovery_audit.py` (R7/R11), `tests/test_bugfix_pass.py`
  (2 updated tests).
* **Result.** Pass.

### D8. Counterfactual ablation flag (R9)

* **Issue.** `--no-counterfactual` cleared `post_scaling` only in `build_windows()`
  window dicts, which the `--bundle` path never reads — so a "cf_off" dump was
  the correction-*on* dump while `meta.json` claimed otherwise.
* **Files.** `model/eval_dump.py`.
* **Fix.** `bundle_history_frame()` clears the flag on the frame the bundle path
  actually reads.
* **Tests.** `tests/test_recovery_audit.py` (R9 group).
* **Result.** Pass. The previously published `cf_off` artifacts are unaffected:
  the correction's aggregate effect was already reported as ~0.0009, and the
  broken run is preserved rather than overwritten.

### D9. Five-channel feature-range diagnostics (B1 / F4) — **new in this repair**

* **Issue.** `check_feature_ranges()` iterated a hard-coded
  `["cpu_percent", "memory_percent", "request_rate"]`. V4 has **five** channels.
  The two Prophet channels are the most extrapolated inputs the live loop
  produces (Prophet evaluated far past its fit end), and they were never
  reported — so the "shift detected at runtime" claim was incomplete for
  exactly the channels that matter.
* **Files.** `model/predict.py` (`check_feature_ranges`, both call sites).
* **Fix.** The diagnostic now takes the bundle's own `fc.inputs` order and checks
  every channel the scaler was fitted on. It reports the feature name, observed
  range, training range, whether it is outside, and the **magnitude** of the
  extrapolation; missing/non-finite values are reported separately. Inputs are
  never clipped — clipping would hide the shift from the operator and the
  research record.
* **Tests.** 11 tests in `tests/test_final_submission.py`, including one that
  proves the old three-name loop could not report `yhat`/`yhat_f3`.
* **Result.** Pass.

### D10. Model-bundle selection fails loudly (F6 / A5) — **new in this repair**

* **Issue.** `_BUNDLES.get(name, "proximascale_v4")` meant an unknown name, and a
  known-but-absent bundle (`v2`, `v3`), silently served the **legacy 10-reading
  model**. A reviewer following `model/saved/README.md` would believe v3 was
  served when it was not.
* **Files.** `model/predict.py` (`resolve_bundle_dir`, `BUNDLE_DIR`,
  `BUNDLE_WINDOW`).
* **Fix.** Explicit resolution: unset → v4; `legacy` → the 10-reading model;
  `v2`/`v3`/`v4` → that bundle, which must exist and contain `config.json`, or
  `FileNotFoundError` with the folder, the reason and the two ways forward;
  anything else → `ValueError`. `V2_WINDOW` is kept as an alias so existing
  callers and tests are unaffected.
* **Tests.** 8 tests in `tests/test_final_submission.py` (default, explicit v4,
  missing v2, missing v3, invalid name, legacy, folder without `config.json`),
  plus the V4/legacy/cold-start paths exercised by `model/predict.py`'s
  self-test.
* **Result.** Pass.

### D11. Anomaly minimum interval (B4) — **new in this repair**

* **Issue.** `anomaly_min_interval_seconds` was absent from `config.yaml`. The
  engine reads `cfg.get("anomaly_min_interval_seconds", 0) or 0`, so the
  anomaly branch — which bypasses the cooldown — had **no spacing at all**.
  Re-enabling `use_anomaly_bypass` would have reproduced the historical
  "3 scale-ups in 70 s" storm.
* **Files.** `config.yaml`.
* **Fix.** `anomaly_min_interval_seconds: 180` (equal to the cooldown, so an
  anomaly can never be faster than normal hysteresis). Inert while the bypass
  is off, but now explicit.
* **Tests.** `tests/test_final_submission.py::test_config_declares_the_anomaly_minimum_interval`;
  the spacing matrix is already covered by `tests/test_anomaly_interval.py`
  (bypass enabled, cooldown active, interval active, repeated anomalies,
  spacing, bypass disabled).
* **Result.** Pass. Two existing tests
  (`test_decision.py::test_anomaly_bypasses_cooldown_then_starts_fresh_cooldown`,
  `test_live_demo_fixes.py::test_anomaly_still_bypasses_cooldown`) asserted the
  pre-B4 behaviour against the real `config.yaml`. They were **corrected, not
  weakened**: the first now asserts `anomaly_interval` for the spaced case and a
  new test pins the cooldown bypass with the interval set to 0; the second opts
  out of the interval explicitly because it is testing the cooldown, not the
  spacing.

### D12. Dump metadata geometry (B9) — **new in this repair**

* **Issue.** `settings.window_size` was hard-coded to `WINDOW_SIZE` (10), so every
  V4 dump — including the committed `v4_verify` — advertised a 10-reading window
  while the bundle used 30.
* **Files.** `model/eval_dump.py` (`_bundle_window`, `settings.window_size`,
  column guide).
* **Fix.** The bundle's own `config.json` window is written; the column guide no
  longer claims "10 input rows".
* **Tests.** `tests/test_final_submission.py::test_dump_metadata_uses_the_bundle_window`.
* **Result.** Pass. The committed `v4_verify` dump keeps its historical
  `window_size: 10`; its bundle path, hashes and 30-reading geometry are
  recorded correctly in the same file under `bundle`, and it is not rewritten.

### D13. SHAP attribution completeness (B2) — **new in this repair**

* **Issue.** The V4 path explains five channels, but `main.py` stored only
  `shap_cpu`, `shap_memory`, `shap_request`. The 29 November row
  (45.67 + 8.94 + 18.15 = 72.76 %) therefore appeared to be missing 27.24 %,
  which is exactly the two Prophet channels.
* **Files.** `main.py` (`EVENT_COLUMNS`, `shap_row`), `dashboard/live_plot.py`.
* **Fix.** A `shap_prophet` column aggregates the two Prophet channels and is
  shown as one labelled bar ("Prophet channels"). Percentages are **not**
  rescaled to 100 — the decomposition is not a set of shares. All five
  contributions are also logged individually in the loop's `logger.info` line.
  `_migrate_events_file()` upgrades an older log automatically.
* **Tests.** Existing `tests/test_shap_explain.py` (3 tests) still pass; the new
  column is covered by the event-log migration path.
* **Limitation.** KernelSHAP is still run with `nsamples=256` over 150 flattened
  features. That is **not converged**, and the attribution must be described as
  **approximate**. Raising `nsamples` was not adopted because it needs a
  benchmark first (§K).

### D14. Delta-calibrated evaluation of the deployed predictor (B3 / F1) — **new in this repair**

* **Issue.** No artifact scored the predictor the live loop serves. Every
  published forecasting number scores `forecaster.forecast()`, i.e. the
  absolute Prophet + residual output, while `_predict_v2()` re-anchors that
  output on the measured CPU.
* **Files.** new `model/delta_calibrated_eval.py`.
* **Method.** Reads the committed `v4_verify` dump; applies the **deployed
  function itself** (`predict._apply_live_calibration`, including the stateful
  1.0 pp deadband, sequentially in timestamp order); writes a derived dump and
  scores absolute vs calibrated with `evaluate.py`'s own metric definitions. No
  model is reloaded, retrained or rescaled, and no scaler is touched.
* **Tests.** `tests/test_final_submission.py` (3 tests: re-anchoring arithmetic,
  agreement with the deployed function, provenance of the derived dump).
* **Result.** §F. The derived dump is written under `results/eval_dump/`, which
  is git-ignored; it is regenerable with one command and the **metrics** are
  committed under `results/forecast_metrics/final_submission_2026/`.

---

## E. Decision replay reconciliation

### The disagreement, as reported

| Evaluation | Anticipated | False scale-ups/day | Reversals | Mean replicas |
|---|---:|---:|---:|---:|
| Shipped-config replay (`replay_v4`) | 24/36 | 0.80 | 1 | 6.16 |
| Floor-disabled replay (`replay_v4_nofloor`) | 29/36 | 0 | 0 | 5.73 |
| Tuning harness (`results/tuning/v4/chosen_test.csv`) | 36/36 | 0 | 0 | 2.668 |

### What was actually different

I checked the four candidate explanations and eliminated three.

1. **Different dump?** No. The surviving `v4_verify` dump and the recovery
   branch's `v4_tuned` dump produce **identical** forecast metrics:
   RMSE 4.34744, MAE 2.6789, lead 58.1667 in both (`table_ii.csv`), differing
   only in the seventh decimal of the sd. `predicted_load` is exactly
   `clip(hybrid_mean_t3, 0, 100)` (verified: max abs difference 0.0 over 17,988
   rows), so both harnesses consume the same predictions.
2. **Different harness logic?** No. Both call the same
   `decision_replay.replay()` and `score()`. The tuning harness's extra
   `ORIGINAL_ENGINE` overrides are inert when `upper=None` and the anomaly
   column is all-False, which is the case for the chosen setting.
3. **Different data split or onsets?** No. Both use rows 14,400–17,999, 36
   onsets at 75 %, 17,988 decisions over 6.2458 days.

4. **Different configuration? Yes.** `meta.json` in both audit replays records:

| Replay | `adaptive_floor_lower` | `scale_up_on_current_cpu` | Anticipated | Replicas |
|---|---|---|---|---|
| `replay_v4` | **15.0** | true | 24/36 | 6.16 |
| `replay_v4_nofloor` | **15.0** | false | 29/36 | 5.73 |
| `results/tuning/v4` (2026-11-21) | **30.0** | false | 36/36 | 2.668 |

`adaptive_floor_lower: 15` lowers the scale-down trigger; scale-downs stop
firing (48 vs 72 in the 17,988-decision trace), replicas climb to 6.16 of 10,
7 spikes find the fleet at `max_containers` and get no scale-up, and
anticipation falls. The 2026-11-24 merge introduced that value without a
validation run. The reactive floor accounts for the smaller 24→29 step.

### The canonical configuration and its reproduction

`config.yaml` now has `adaptive_floor_lower: 30.0`, `scale_up_on_current_cpu:
false`, `use_anomaly_bypass: false`, `use_upper_bound_risk: false`,
`min_containers: 1`, `cooldown_seconds: 180`, `anomaly_min_interval_seconds: 180`.

Command (writes only to a new directory):

```
python model/decision_replay.py --dump results/eval_dump/v4_verify \
    --config config.yaml --out-dir results/decision_replay/final_submission_2026
```

Measured result, P9 "Tuned (config.yaml)", mean over 5 seeds, 36 onsets:

| | Value |
|---|---|
| Spikes anticipated 30–90 s ahead | **36 / 36** (sd 0) |
| Median / mean lead | 60 s / 58.33 s |
| False scale-ups per day | **0.0** (sd 0) |
| Reversals within 5 min | **0** |
| Mean replicas | **2.67** (sd 0.001) |
| Scale-ups / scale-downs | 72 / 72 |
| Missed spikes | 0 |
| Time at max replicas | 1.5 % |

This reproduces `results/tuning/v4/chosen_test.csv` (36/36, 0, 0, 2.6679) to
four significant figures. **The 36/36 is now independently reproducible from
the committed configuration and the committed dump, and is therefore quotable.**

### The caveat that must accompany it

The replay above drives the engine with the **absolute** forecaster. The
deployed delta-calibrated path, replayed on the same trace, gives
**32.2/36 anticipated, 4.3 false scale-ups/day, 1 reversal, 2.19 replicas**
(`results/decision_replay/final_submission_2026_delta/`). Both numbers are
correct; they answer different questions. The thesis must say which one it
means.

---

## F. Forecasting validation

### Absolute forecaster (what Table II scores)

Unchanged and re-verified from the committed dump: RMSE **4.34744**, MAE
**2.67890**, lead **58.1667 s** (ceiling 58.3333), 95 % upper-bound coverage
**94.85 %**, coverage above 75 % CPU **80.4 %**, mean bound width 5.26 pp.

### Deployed delta-calibrated predictor (measured for the first time)

Command:

```
python model/delta_calibrated_eval.py \
    --dump results/eval_dump/v4_verify \
    --out-dump results/eval_dump/v4_verify_delta \
    --out-dir results/forecast_metrics/final_submission_2026
```

| Metric | Absolute | Delta-calibrated (deployed) | Difference |
|---|---:|---:|---:|
| RMSE | 4.3474 | **5.5611** | +1.2136 |
| MAE | 2.6789 | **3.6803** | +1.0014 |
| Mean bias | −0.2305 | −0.0865 | +0.1440 |
| Mean lead time (s) | 58.1667 | **2.5000** | −55.67 |
| 95 % bound coverage | 0.9485 | **0.8909** | −0.0576 |
| Coverage above 75 % CPU | 0.8040 | 0.7497 | −0.0543 |
| Mean bound width (pp) | 5.2629 | 5.2629 | 0.0000 |

Per-seed spread is negligible (RMSE 5.5588–5.5628 across seeds 0–4). Mean
absolute calibration offset: 2.48 pp.

### Interpretation, stated plainly

* Re-anchoring on the measured CPU **costs accuracy and nearly all the lead
  time** on this data. That is expected: on synthetic data Prophet's level is
  already close, so the offset adds noise; and the model's learned *change* over
  90 s is small compared with the delta it has to carry.
* The **58.2 s lead time is an offline property of the absolute forecaster**.
  The deployed predictor has 2.5 s. Any claim of proactive live scaling is
  therefore not supported on synthetic data either, not just in the 29 November
  run.
* Interval coverage of the calibrated bound falls from 94.85 % to 89.1 %, so the
  95 % claim applies to the absolute forecaster only.
* Bound **width** is unchanged, which is the expected invariant: the offset
  shifts mean and bound together.

### Limitations

* The evaluation is on the **synthetic** frozen test split. Nothing here
  establishes real-workload accuracy.
* The delta path is derived from the committed dump rather than re-run through
  `predict_load()` end to end. The derivation calls the deployed calibration
  function itself and is pinned by a test that compares it against that
  function, but it is a re-scoring, and its `meta.json` says so.
* The deadband makes the offset path-dependent; it is applied sequentially in
  timestamp order, which is how the live loop sees the windows.

---

## G. Docker and live-system validation

**Verified by code inspection and mocked tests only.**

| Area | Status |
|---|---|
| Docker connection handling | Verified: `check_docker()` pings, and a failure exits with code 2 and a message |
| Worker image availability | Verified: startup check, pull attempt, actionable build command |
| Worker creation / removal / health / naming | Verified by `tests/test_docker_scaler.py` (mocked SDK) |
| Cooldown, min/max replicas | Verified by `tests/test_decision.py`, `tests/test_anomaly_interval.py`, `tests/test_engine_guard.py` |
| Failed-action behaviour | Verified: `*_error` reasons, no cooldown armed on failure |
| Stale data rejection / session boundaries | Verified by `tests/test_recovery_audit.py` (R4) |
| Event logging | Verified: new `shap_prophet` column, automatic migration of an older log |
| Real container lifecycle | **NOT RUN** |
| Live rehearsal | **NOT RUN** |

### Why no live run was performed

The task permits a live rehearsal only if it cannot destabilise the
environment. Docker Desktop was not touched, no container was created, stopped
or removed, and no image was built — all of which the preservation rules
require unless separately justified. The 2026-11-25 recovery notes record a
Docker VM disk failure under demo load on this host. A rehearsal would also
need a ≥15-minute warm-up before the V4 window exists. **This is a deliberate,
documented omission, not a pass.** The live path is validated to the level of
mocked actuators plus the code-level startup checks.

### Architectural limitation (unchanged, and now stated everywhere)

Pool mode has **no load balancer, reverse proxy or service discovery**. Worker
containers receive no application traffic:
`actuator/docker_scaler.py::describe_mode()` returns
`{"mode": "pool", "has_load_balancer": False, "traffic_serving_verified": False}`
and `worker_status()` hard-codes `traffic_serving: False`. Adding a worker
provisions a resource container; it does not increase throughput, reduce
latency, or add serving capacity. **No such claim is made anywhere in this
repository after this repair.**

### 29 November run, as now documented

Recorded from `results/demo_2026-11-29/` (tracked): idle 0.02 % CPU; first
saturated sample `23:13:12` at 100 %; scale-up `23:13:34`, `reason=cpu_high`,
replicas 5→6, `forecast_mode=delta_calibrated`; scale-down `23:16:47`,
`reason=cpu_low`, replicas 6→5. The run **reacted at the first saturated
observation**; lead time was 0 s. "224 requests / 20 Locust users / 120 s" is
**withdrawn**: no Locust or collector log exists for that date, and the
collector's own request counts (38 at the scale-up) do not corroborate it.

---

## H. Documentation corrections

| Document | Change |
|---|---|
| `README.md` | Replaced the unreproducible results paragraph with a five-row table separating (a) the original 10-reading model, (b) the v4 absolute forecaster, (c) the **deployed delta-calibrated** predictor, (d) the decision replay on `config.yaml`, and (e) the decision replay on the deployed path. Corrected the served-model description to 30 readings / five channels / 90 s / three members / 30 pooled passes. Corrected the `PROXIMASCALE_MODEL=v2/v3` sentence: those bundles do not exist and now raise. |
| `docs/model_evaluation.md` | Relabelled the published column "early-stopped on test"; renamed "v4 (served)" to "v4 (absolute)"; added the absolute-vs-deployed comparison; replaced the decision table with the four measured rows and the reconciliation explanation; **fixed the Reproduce block** — it referenced `results/eval_dump/v4` and `v4_tuned`, neither of which exists, and omitted the dump step entirely; added a "scripts that must NOT be run" table (B10). |
| `model/saved/README.md` | Rewritten. Removed the claims of `proximascale_v2/`, `proximascale_v3/`, `variants*/` and `proximascale_lstm.keras` (none exist); replaced "scikit-learn 1.8.0 / pandas 3 / Keras 3" with the pinned, verified versions (3.12.10 / TF 2.16.1 / NumPy 1.26.4 / sklearn 1.4.2 / pandas 2.2.2 / Prophet 1.3.0); documented the five-channel order, the fitted ranges, and the two Prophet shims. |
| `docs/METRICS.md` | Memory training range corrected from "~10.8–62.9 %" to **23.1–81.54 %**, with an explicit note that 10.758–62.915 are the v4 **Prophet** channels. |
| `docs/data_schema.md` | "The 10 most recent records represent a 5-minute window" → 30 records / 15 minutes for the served path, with the 10-reading model marked cold-start only. The upper bound is no longer described as "MC-Dropout mean + 2σ" but as the calibrated binned conformal bound. |
| `DEMO_GUIDE.md` | New §11: how to reproduce the 29 November run with `config_live.yaml`, the measured timeline, the honest interpretation, and an explicit list of claims not to make. |
| `docs/viva_prep.md`, `PROGRESS.md`, `docs/PROXIMASCALE_MASTER_DOCUMENTATION_HANDOFF.md` | Supersession banner added at the top of each (the handoff document is preserved, not deleted). It flags 5.09/3.06/57.5 s/96 as the early-stopped semester-1 model, states that 98 oscillations is unsupported, corrects the window/feature description, the live-demo interpretation, the no-traffic limitation, the absent v2/v3 bundles, and the floor value needed for 36/36. |
| `config_live.yaml` | **New.** The 29 November configuration committed under a clear name, with a header stating it is a demonstration configuration and that no number from it is a research result. |
| `results/demo_2026-11-29/README.md` | **New.** Provenance and limitations of the tracked demo evidence. |

Numerical claims that were corrected or withdrawn:

* **36/36** — now supported, but only with `adaptive_floor_lower: 30`, and only for the absolute forecaster.
* **57.5 s** — belongs to the original 10-reading model and was early-stopped on test; the fair re-run gives 56.83 s, the v4 absolute forecaster 58.17 s, the deployed predictor 2.5 s.
* **98 oscillations** — withdrawn; the committed artifacts give 96.4 (10-reading) and 81.6 (v4).
* **224 requests / 20 Locust users / 120 s** — withdrawn; no artifact exists.
* **Worker traffic / latency improvement** — withdrawn; no load balancer exists.
* **Memory range 10.8–62.9 %** — corrected to 23.1–81.54 %.
* **10-reading / three-feature served path** — corrected to 30-reading / five-channel.
* **"MC-Dropout mean + 2σ" upper bound** — corrected to the calibrated conformal bound.
* **`proximascale_v2` / `proximascale_v3` / `variants*`** — do not exist; requesting them now errors.
* **`results/eval_dump/v4`** in the reproduce instructions — does not exist; the instructions now start from `eval_dump.py --tag v4_verify`.

---

## I. Test results

Environment: `.venv\Scripts\python.exe`, **Python 3.12.10**.

| Check | Command | Result |
|---|---|---|
| Full suite | `.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider -rs` | **297 passed, 1 skipped, 0 failed, 20 warnings, exit 0, 122.31 s** |
| Suite log | — | `results/final_submission_2026/pytest_full.txt` |
| Model self-test | `.venv/Scripts/python.exe model/predict.py` | **PASSED**, exit 0 |
| Environment | `.venv/Scripts/python.exe -m pip check` | `No broken requirements found.` |
| Compile | `py_compile` on every modified module | OK |
| Config parse | `yaml.safe_load(config.yaml)` | OK, all keys present |

Comparison with prior records: the earlier recorded result was **210 passed**;
the recovery branch reported **270 passed**. This tree reports **297 passed**
(270 adopted recovery tests + 26 new tests here + 1 net from the two corrected
tests), 1 skipped.

The single skip is `tests/test_recovery_audit.py:127` — "frozen v4 test dump not
present (`results/eval_dump` is git-ignored)". It is an environment-dependent
skip, not a failure: the dump exists locally but is not committed, and the test
does not silently pass without it.

Two tests were **corrected** rather than removed, because the behaviour they
asserted was deliberately changed by the B4 fix and the fix is required by the
audit. Both corrections are explained in §D11; the original cooldown-bypass
sequence is preserved in a new dedicated test.

`model/predict.py`'s self-test was extended to cover the path that actually
serves, which it previously did not: it now loads the V4 bundle and asserts a
30-reading window, five channels, finite predictions, a valid upper bound and
`forecast_mode == "delta_calibrated"`. Output:

```
[ProximaScale] v4 path: 30 readings, 5 channels, mode=delta_calibrated,
               predicted=29.94, upper=35.16, anomaly=False
```

Model-bundle selection was verified directly:

| `PROXIMASCALE_MODEL` | Behaviour |
|---|---|
| unset | `proximascale_v4`, window 30, `HISTORY_SIZE` 30 |
| `v4` | `proximascale_v4` |
| `legacy` | no bundle; 10-reading model |
| `v2` | `FileNotFoundError` naming the missing folder and how to proceed |
| `v3` | `FileNotFoundError` (same) |
| `v9` | `ValueError` listing the valid choices |

### Package versions in the validated environment

Python 3.12.10, TensorFlow 2.16.1, Prophet 1.3.0, scikit-learn 1.4.2, NumPy
1.26.4, pandas 2.2.2, Flask 3.0.3, Streamlit 1.35.0, Docker SDK 7.1.0,
SHAP 0.46.0.

### Environment inconsistency resolved (B5)

`.python-version` said **3.11.9**; CI and `requirements.txt` said **3.12**; the
virtual environment that actually runs the suite is **3.12.10**. The venv was
not rebuilt and nothing was upgraded — the declaration was corrected to
`3.12.10`, which now matches the venv, CI (`python-version: ["3.12"]` in both
jobs) and the pins. The Windows TensorFlow-before-scikit-learn ordering shim
(`tools/sitecustomize.py`) and the two Prophet pickle shims were preserved.

---

## J. Preserved assets

Verified byte-identical before and after the repair.

### Model artifacts (SHA-256, unchanged)

```
ca1edfaf…517917  model/saved/proximascale_prophet.pkl
1556d46a…5fcb4c  model/saved/proximascale_lstm.h5
de80a87b…f90f16d model/saved/scaler.pkl
3d8e493b…ce0c2a9 model/saved/scaler_residual.pkl
967a4c7b…c7fe0be9 model/saved/proximascale_v4/config.json
9218c068…f9ebee06e model/saved/proximascale_v4/seed0/lstm.h5
98184ac0…603497ae  model/saved/proximascale_v4/seed1/lstm.h5
f27fa89d…be9fba0 model/saved/proximascale_v4/seed2/lstm.h5
1c990f33…90a6ad16e model/saved/proximascale_v4/seed{0,1,2}/feature_scaler.pkl
375f6f96…1b6c186c4fb model/saved/proximascale_v4/seed{0,1,2}/target_scaler.pkl
```

### Datasets (SHA-256 and row counts, unchanged)

```
77d992a9…9a822  data/collected/metrics.csv                    90,000 rows
a2764a64…d0202  data/collected/metrics_varied.csv             90,000 rows
01f38af7…b36d0  data/collected/metrics_live.csv                  634 rows
26da14b5…ad7d7  data/collected/metrics_live_demo_20261129.csv    109 rows
781083e3…17e2fd data/collected/metrics_real_dev.csv              121 rows
```

No training, retraining, hyper-parameter search, dataset generation or scaler
fit was performed. No existing result directory was overwritten: every new
result went to a new path (`results/decision_replay/`,
`results/forecast_metrics/final_submission_2026/`,
`results/final_submission_2026/`, `results/demo_2026-11-29/`), and the derived
dump to `results/eval_dump/v4_verify_delta/` (git-ignored, regenerable).

Preserved unchanged: all 18 backup branches, all 7 stashes, `config_demo.yaml`,
`config_live_test.yaml`, the `config.yaml.pre-nofloor-*.bak` files,
`docs/PROXIMASCALE_MASTER_DOCUMENTATION_HANDOFF.md` (bannered, not deleted),
`origin/fix/recovery-audit` (untouched).

---

## K. Remaining limitations

### Not fixed / not changed (deliberate)

1. **Counterfactual correction coefficient stays at 0.6.** The α-sweep
   (`alpha_sweep.csv`) reports 0.2 as better (3.274 vs 4.430 RMSE) on
   post-scaling rows, but changing it without retraining would invalidate the
   committed scalers and silently alter every published number. Unchanged.
2. **The calibration anchor is raw while the model's level is corrected**
   (audit F3): `_predict_v2` uses the raw `cpu_percent` for the anchor but
   derives `model_now` from counterfactually corrected channels. This inflates
   the offset during post-scaling polls. The mechanism is verified in code; its
   magnitude was **not isolated**, and no change was made because a fix needs a
   reproduction and a re-scored test split, not a judgement call. It is a
   documented methodological limitation.
3. **SHAP convergence.** `nsamples=256` over 150 flattened features is not
   converged. All SHAP output must be described as **approximate**. Raising
   `nsamples` was not adopted without a benchmark.
4. **No load balancer.** Workers do not serve traffic. Not implemented, by
   design and by instruction.
5. **No real-Docker end-to-end test and no live rehearsal** in this repair (§G).
6. **The paper/thesis files were not regenerated.** `paper/*.md`,
   `paper/REPOSITORY_VALIDATION_REPORT.md` and the `.docx` were not modified; a
   verified paper exists on `origin/fix/recovery-audit` but was not adopted
   because a 2.3 MB binary cannot be reviewed as a diff. The corrected numbers
   are in this report, `README.md` and `docs/model_evaluation.md`.
7. **Body text of `viva_prep.md` / `PROGRESS.md` still contains 5.09 / 57.5 s /
   96** in places. A banner at the top of each now marks them superseded and
   states the correct values. Fully rewriting those documents was not done.
8. **`results/eval_dump/v4_verify_delta/` is git-ignored.** It is regenerated by
   `model/delta_calibrated_eval.py`; the metrics it produces are committed.
9. **`docs/recovery/*` from Shreyas's branch is not present**, so the
   `docs/recovery/scripts/*` measurement tools referenced by his report are not
   available here. They remain on the remote branch.
10. **The `cf_off` ablation artifacts** produced before the R9 fix are preserved
    as-is (the recovery branch keeps the broken run alongside the corrected
    one). The aggregate correction effect was already ~0.0009, so no published
    conclusion changes.

### Unverified claims that must stay unverified

* Any real-workload forecasting accuracy. V4 is trained on synthetic data only.
* Any closed-loop SLO, throughput or latency improvement. None was measured, and
  pool mode cannot produce one.
* Any live forecast lead time. The deployed predictor has 2.5 s offline on
  synthetic data and 0 s in the one recorded live run.
* The `metrics_real_dev.csv` set is small (121 rows) and predominantly idle;
  real-data error is much worse than synthetic (RMSE ≈ 36 vs persistence ≈ 22.7)
  and is reported only as an out-of-distribution observation.

### Risks

* **Host disk:** 15 GB free at the start of this work. Docker Desktop has failed
  under demo load on this host before. A live rehearsal should be preceded by a
  free-space check.
* **Environment reproducibility:** the artifacts need the pinned versions and
  the `sitecustomize.py` import-order shim. A rebuilt venv without that shim
  fails on Windows.
* **Interpretation risk (the main one):** the thesis must not quote 58.2 s of
  lead time as a property of the deployed system, and must not quote 36/36
  without saying it is the absolute forecaster replayed offline.

---

## L. Submission readiness

**READY WITH LIMITATIONS.**

Why it is ready:

* The full test suite passes (297 passed, 1 skipped, exit 0) on the validated
  environment, with the two corrected tests explained rather than weakened.
* The headline decision result is now **independently reproducible** from the
  committed configuration and the committed dump, and its provenance is fully
  explained.
* The deployed predictor is measured for the first time, and the difference from
  the published forecaster is documented in the README, the evaluation doc and
  this report.
* Model selection, feature-range diagnostics, forecast safety, Docker error
  handling and stale-session handling are fixed and tested.
* Every model artifact and dataset is byte-identical to the baseline.
* The demo is reproducible from a committed configuration, with tracked evidence
  and an honest description.

Why it is not "READY":

1. **The deployed predictor is materially worse than the published one** (RMSE
   5.56 vs 4.35; lead 2.5 s vs 58.2 s). This is a true finding, not a defect to
   hide, but it means the strongest claim in the project — proactive
   anticipation — does not hold for the system that actually runs.
2. **No real-Docker end-to-end test and no live rehearsal** were run in this
   repair.
3. **The counterfactual anchor mismatch (F3)** is a verified mechanism with an
   unquantified effect, left unchanged.
4. **SHAP attribution is approximate**, not converged.
5. **The paper and thesis text were not regenerated**; only the repository
   documentation was corrected.

None of these is a broken build, a failing test, or an irreproducible number.
They are scope and evidence limits that must be stated in the thesis. With the
documentation as it now stands, every quoted number is traceable to an artifact
in this repository, and every unsupported claim has been either corrected or
withdrawn.
