# ProximaScale — Research Review & Evaluation Plan

Nov 16, 2026 · @Shreyas

## Summary

The forecasting results are reproducible and honestly reported. However, four of the five claimed contributions have no quantitative evidence yet. Most of the fix is post-processing of predictions your committed models already produce, and only one new training run is essential.

**Reviewed:** repo `shashank3572/proximascale`, branch `dev`, HEAD `bcb98b9`, and `ProximaScale_IEEE_Research_Draft.docx`. No repository files were modified. I ran a few read-only checks on `data/collected/metrics.csv` to confirm what each metric actually measures. Model-dependent numbers (ProximaScale, univariate LSTM, Prophet) were not re-run and come from Table II.

**Evidence legend used below**

- **Verified now**: reproduced from the repo or data during this review.
- **Available**: the data is already in the repo, and only a script is needed.
- **Needs inference**: re-run the committed models, with no training.
- **Needs training**: a small new training run.

**Five headline findings**

1. Table II evaluates the forecaster, not the autoscaler. `model/evaluate.py` applies a fixed 75% threshold to point forecasts. The `DecisionEngine` (adaptive thresholds, hysteresis, cooldown, upper-bound branch, anomaly bypass) never runs, and the MC upper bound and anomaly flag are discarded.
2. Two Table II columns do not measure what the text says. "Reactive" is a persistence forecast: its 6.64 / 3.92 reproduce from the data alone (verified now). The ground truth itself crosses 75% exactly 72 times, so a perfect forecaster would also score 72 "oscillations". Prophet's 0 means it never predicts a spike.
3. The headline RMSE win (5.09 vs 5.13) is a 0.8% gap from one stochastic run. The point forecast averages 30 MC-dropout passes, and no seed is set anywhere in `model/`. Training also early-stops on the test split.
4. The univariate-LSTM comparison changes the input features and residual stacking at the same time, so it cannot show which one helped. Residual stacking itself already appears in \[2\]. The real novelty is the multivariate residual model, the uncertainty estimate and the decision layer, and those are exactly the untested parts.
5. No results support the containerized-environment claim in the abstract, contribution 5 and Sections VIII–IX. The files `results/exp2–4*.csv` are sample files and must not be cited.

## A. Current research assessment

The forecasting pipeline is leak-aware and reproducible. Evaluation stops at forecast accuracy, so the decision-layer contributions rest on description rather than measurement.

### Strengths

- **Reproducible headline numbers.** Table II matches `PROGRESS.md` ("Verified 21/09/2026", `python model/evaluate.py`). The Reactive row reproduces exactly from `metrics.csv`.
- **Leak-aware data handling.** The split is chronological 80/20, and scalers and Prophet are fit on the training split only.
- **Clean residual-stacking code.** A held-out regression test checks that the stacked model beats Prophet alone (`tests/test_residual_stacking.py`).
- **Candid write-up.** The paper already discloses the mixed results, heuristic weights and uncalibrated bound, and reviewers reward this.
- **Committed artifacts.** `model/saved/` holds every model and scaler, so most new analyses need inference only.
- **Known ground truth.** The seeded generator (`model/generate_realistic_data.py`, seed 42) fixes spike starts and the true no-scaling load. Few autoscaling papers can validate against ground truth like this.

### Weaknesses, most serious first

1. **No decision-level evaluation.** `evaluate.py` scores `predict_load(...)[0]` against a static 75% threshold. Nothing measures the engine's actions, the `upper_bound_risk` branch, the anomaly bypass, the adaptive thresholds or the cooldown.
2. **Metric semantics do not match the text.**
   - "Reactive" uses the last observed CPU as the forecast for 90 s ahead (persistence). It is a valid naive baseline, but it is not a scaling policy.
   - "Oscillations" counts flips of `pred > 75` between consecutive windows (`_oscillation_count`). The test split has 36 spike onsets, so the truth itself flips 72 times (verified now). Net excess over the truth is: Reactive 0, ProximaScale +24, Univariate +30, Prophet −72 (it never predicts a spike). Sections VII and IX read "96 vs 72" as ProximaScale being less stable than reactive, but the metric does not support that reading.
   - Lead time can only be nonzero for windows ending 1–3 steps before onset, so it is capped at 90 s. Missed spikes count as 0 s and are averaged in with spikes caught exactly at onset.
   - In 34 of 36 test spikes, the 3-row ramp starts exactly 2 rows before onset, and spike start times are random (verified now). So about 60 s is the practical ceiling for any forecaster that cannot see the future. A 90 s detection can only be coincidental. The "≥60 s target" is therefore the ceiling, and 57.5 s is close to it.
3. **No statistical support.** There is one run, with no confidence intervals or tests. The point forecast is stochastic (the mean of 30 unseeded MC passes), so the 0.04 RMSE and 0.03 MAE gaps to the univariate LSTM could flip on a rerun.
4. **Protocol asymmetry.** `model/train.py` passes the test split as `validation_data` with `EarlyStopping(restore_best_weights=True)`, so the test set picks the epoch. Section VI.B states that test information is not used. The univariate baseline trains a fixed 20 epochs with no early stopping, so only ProximaScale gets this advantage.
5. **Confounded baseline.** The univariate LSTM differs from ProximaScale in its inputs (CPU only vs CPU, memory and request rate) and in residual stacking. The lead-time gain therefore cannot be credited to residual stacking alone.
   - In the generator, request rate jumps by about 300 + 8×ΔCPU at the first ramp row against noise σ = 40. That is a far cleaner onset signal than CPU, whose noise is σ = 3.
   - The median request-rate rise across the ramp is about 709 (verified now).
   - This plausibly explains much of the 57.5 s vs 38.3 s gap, but only an ablation can confirm it.
6. **Novelty positioning.** Guruge & Priyadarshana \[2\] already feed Prophet residuals to an LSTM ([source](https://frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1509165/full)). Section II.B presents residual stacking as what sets ProximaScale apart from \[2\], yet IV.C says it is "inspired by \[2\]". The real differentiators are multivariate residual inputs, MC-dropout uncertainty on the residual, counterfactual-corrected targets and a decision layer. \[2\] reports no HPA comparison, no scaling metrics and no significance tests, which leaves room for ProximaScale to add that evidence.
7. **Unsupported containerized claim.** Section VI.A correctly says Table II is not measured on containers. The abstract, contribution 5, VIII and IX still describe a Docker/Flask/Locust evaluation.
   - `results/exp2_lead_time.csv`, `exp3_latency.csv` and `exp4_oscillation.csv` came from commit `254d04e5`, "Add results charts and sample experiment CSVs" (14 Sep 2026). They match the blank experiment tracker in `PROXIMASCALE_MASTER_PLAN.md`.
   - `scale_to()` in `baseline/reactive_scaler.py` is a no-op stub, so the reactive latency row could not have been measured with this code.
8. **Paper–code mismatches.**
   - Eq. (9) is a two-sided absolute z-test, but `model/anomaly.py` flags only z > 2.5 and ignores readings below 5% CPU.
   - Eq. (5) uses N−1, but `uncertainty.py` uses the population standard deviation.
   - The anomaly branch bypasses cooldown (`decision/engine.py`), which contradicts the description in III.E.
   - The paper does not say that the point forecast is the MC mean or that outputs are clamped to 0–100%.
9. **Evaluation target subtlety.** The learned models forecast counterfactual-corrected CPU, but they are scored against raw CPU, which is 20% lower on post-scaling rows. Persistence uses raw CPU. This slightly favours persistence in post-scaling windows and penalises the correction by design.

### Claim-by-claim evidence

| Claim | Where | Status now | What would support it |
| --- | --- | --- | --- |
| Residual LSTM improves on Prophet alone (RMSE 10.15 → 5.09) | VII, IX | Supported: large effect, regression-tested | Regime breakdown showing where it helps (M3) |
| Lowest RMSE of all methods | Abstract, VII, X | Weak: 0.8% gap, one stochastic run, test-split early stopping | Seeds, DM test, fair protocol (M6, D4) |
| Longest lead time (57.5 s vs 38.3 s) | VII, X | Partly supported: confounded with input features | Lead-time distribution, 2×2 ablation (M1, C1–C2) |
| Uncertainty-aware decisions (contribution 2) | I, III.D, V.A | Unsupported: the bound is computed, then discarded | Coverage (M4), replay ablation (D1) |
| Anomaly awareness | III.D, V.B | Unsupported | Detector precision and recall on known spikes, replay ablation (D3, D1) |
| Hysteresis and cooldown reduce oscillations | Abstract, III.E | Unsupported: the engine never runs in evaluation | Replay with cooldown on and off (D1) |
| Counterfactual correction reduces post-scaling bias | V.C | Unsupported | Error against generator truth, ablation (D3, D2) |
| Feedback-driven loop (contribution 4) | I, III.G | Architecture only: offline evaluation is open-loop | Short live run (D5), or reword |
| Evaluated in a containerized environment (contribution 5) | Abstract, I, VIII, IX | Unsupported | Live run (D5), or remove the claim |
| Residual stacking distinguishes ProximaScale from \[2\] | II.B | Contradicted by \[2\] and by IV.C | Reframe the claim; 2×2 ablation shows what multivariate inputs add (C1–C2) |

## B. Recommended additional metrics

Seven metrics cover the gaps. None needs training, and six are pure post-processing once one inference script saves the per-window predictions.

### Step 0: prediction dump (enables M1–M4, M6, M7)

This is a new standalone script, for example `model/eval_dump.py`. It reuses `evaluate.py`'s helpers and saves one row per test window with these fields:

- window end and target index
- actual CPU
- persistence, univariate and Prophet forecasts
- hybrid mean, upper bound and MC σ
- anomaly flag
- regime label

To keep the unclamped μ and σ and all three horizon steps, mirror about 15 lines of `predict_load`'s internals; no existing module changes. Seed TensorFlow and NumPy on every run. Runtime is similar to one existing `evaluate.py` run, where the hybrid loop dominates.

### M1. Event-based detection and lead-time distribution

- **What:** precision, recall, F1 and false alarms per day for the event "CPU > 75% at t+90 s". Also the outcome per spike: caught at 90, 60 or 30 s, or missed.
- **Why it fits:** autoscaling acts on threshold events, not on average error. This replaces "oscillations" as the stability measure.
- **Strengthens:** it gives a checkable claim of the form "anticipates X of 36 spikes by 60 s at Y false alarms per day". Report it next to the \~60 s feasible ceiling and the linear-extrapolation reference (C4).
- **Data:** needs inference (the dump). **Effort:** Very Easy. **Training:** none.

### M2. Net excess threshold crossings

- **What:** prediction crossings minus true crossings (72). With the dump, split this into spurious and missed crossings.
- **Why it fits:** it corrects the current reading of "oscillations".
- **Strengthens:** the net values are already computable from Table II (verified now): Reactive 0, ProximaScale +24, Univariate +30, Prophet −72. ProximaScale adds fewer spurious crossings than the univariate LSTM.
- **Data:** net values available now; the split needs inference. **Effort:** Very Easy. **Training:** none.

### M3. Regime-stratified error with noise floor

- **What:** RMSE and MAE computed separately for normal, spike (ramp, hold, decay) and post-scaling rows. In the test split, 3.0% of rows are above 75% and 2.0% are post-scaling (verified now).
- **Why it fits:** spikes are a small share of rows, but they dominate RMSE and drive scaling.
  - Generator noise σ = 3 sets a floor of RMSE 3.0 and MAE ≈ 2.39 for any forecaster in the normal regime, which is about 94% of rows.
  - The MAEs of 3.06 and 3.03 sit about 0.65 above this floor, which is why overall MAE barely separates the methods.
- **Strengthens:** it shows where the residual correction helps and whether ProximaScale's edge over the univariate LSTM is concentrated in spikes. Score post-scaling rows against raw CPU and against the generator's true base load, which you can rebuild by re-running the seeded generator in memory.
- **Data:** needs inference; regime labels come from `post_scaling` and the generator. **Effort:** Very Easy. **Training:** none.

### M4. Uncertainty quality of MC Dropout

- **What:**
  - coverage P(actual ≤ upper bound), overall and per regime
  - mean bound width
  - Spearman correlation between σ and absolute error
  - coverage of μ + kσ for k = 0.5 to 3, as a reliability curve
  - M1 computed with the bound as the trigger instead of the mean
- **Why it fits:** contribution 2 rests on the bound, and VIII already concedes it is uncalibrated. This measures by how much. Rossi et al. \[14\] evaluate uncertainty-aware workload models against service-level outcomes, which is a direct precedent ([source](https://cora.ucc.ie/items/2d54173b-d28a-4eaa-b142-f497c1903baa)).
- **Strengthens:** it replaces "practical indicator" with a number. The k sweep shows which multiplier would reach a target coverage. The outcome is unknown, so report whatever comes out.
- **Data:** needs inference. **Effort:** Very Easy. **Training:** none.

### M5. Computational overhead

- **What:**
  - per-decision latency (mean, p95), split into Prophet predict, the 30 MC passes, and correction plus anomaly
  - latency for N = 1, 5, 10 and 30 passes
  - ratio to the 30 s sampling interval
  - model size: 29,923 LSTM parameters (matches the stated architecture), `.h5` 398 KB, Prophet `.pkl` 6.5 MB
  - SHAP cost per scale-up (KernelExplainer, nsamples = 256, which runs in the live loop)
- **Why it fits:** a proactive decision helps only if it costs far less than its lead time. \[2\] reports total prediction time, and \[5\] motivates its work by inference overhead.
- **Strengthens:** it supports the practicality claim, while honestly showing that ProximaScale costs more per decision than the univariate LSTM.
- **Data:** needs a timing run on a few hundred windows. **Effort:** Very Easy. **Training:** none.

### M6. Significance and run-to-run variance

- **What:**
  - Diebold–Mariano test on squared and absolute errors, ProximaScale vs each baseline. Use a HAC variance with lag ≥ 2, because the 3-step forecasts overlap.
  - Moving-block bootstrap 95% CIs for ΔRMSE and ΔMAE.
  - Bootstrap over the 36 spikes for Δ mean lead time; expect a wide CI.
  - 5 MC seeds, giving mean ± sd for every stochastic row.
- **Why it fits:** the RMSE gap is 0.04.
- **Strengthens:** either outcome is publishable. The result is either "significant" or an honest "tied on accuracy, ahead on lead time".
- **Data:** needs inference × 5 seeds. **Effort:** Very Easy for the tests; scipy is already installed as a scikit-learn dependency. Easy for the reruns. **Training:** none.

### M7. Scaling-policy metrics (from the D1 replay)

- **What:**
  - scale-up and scale-down counts
  - direction reversals within 5 min (true oscillation)
  - spikes with a scale-up before onset, and the median lead
  - reaction delay
  - false scale-ups (no spike within the next 5 min)
  - mean replicas
  - optional: under-provisioned time, but only with an explicitly stated per-replica capacity model
- **Why it fits:** these are the quantities that hysteresis, cooldown and the uncertainty branch are claimed to improve.
- **Data:** the dump plus the replay. **Effort:** Easy. **Training:** none.

**Not recommended:** MAPE and sMAPE (unstable at low CPU and add nothing over MAE), R² (saturates on strongly seasonal data), cost or energy (there is no real infrastructure), and latency SLOs from synthetic data (the data has no latency; only a live run provides it).

## C. Recommended comparisons

One new training run, a multivariate LSTM without Prophet, settles the paper's biggest attribution question. The other comparisons are post-processing or a second small run.

| # | Comparison | Question it answers | How | Data | Effort |
| --- | --- | --- | --- | --- | --- |
| C1 | Multivariate LSTM, direct (no Prophet) | Does residual stacking add anything beyond multivariate inputs? | `build_model()` unchanged; target = corrected CPU at t+1..t+3; same epochs and validation as ProximaScale | Needs training (one small run) | Easy |
| C2 | Prophet + univariate residual LSTM | Completes the 2×2; the closest analogue of \[2\] | Same residual pipeline with CPU as the only input | Needs training | Easy |
| C3 | Weighted Prophet–LSTM blend (conventional hybrid) | Does stacking beat averaging, as II.B argues? | Blend C1 and Prophet forecasts; tune the weight on a validation split, not on test | Needs C1 predictions | Very Easy |
| C4 | Linear-trend extrapolation | Is a learned model needed for lead time? | Slope of the last 3 points × 3 steps; no training | Verified now | Very Easy |
| C5 | Reactive policy through the same engine | The proper reactive autoscaler for scaling metrics | Feed current CPU to `DecisionEngine`, with no bound and no anomaly flag | Within D1 | Very Easy |
| C6 | Equal training protocol for the univariate baseline | Removes the early-stopping asymmetry | Same max epochs; early stopping on a validation split carved from training data | Needs training | Easy |

**The 2×2 design.** Two of the four cells exist today: univariate-direct and multivariate-residual. With C1 and C2 filled in, the paper can say how much each design choice contributes to RMSE, spike-regime error and lead time. That is the strongest available evidence for contribution 3.

**C4 numbers (verified now).** These are read-only on the test split, using `evaluate.py`'s own definitions:

- RMSE 10.25 and MAE 7.71
- average lead time 45.8 s: 20 spikes caught at 60 s, 15 at 30 s, 1 missed
- 196 threshold crossings, against 72 true crossings

A trivial extrapolator anticipates spikes earlier than the univariate LSTM (38.3 s), but with about three times the true crossing count. This is the clearest argument that lead time must be reported together with false alarms (M1). In that context, ProximaScale's 57.5 s with +24 excess crossings reads as a real result.

**Caution for C1.** `preprocessing.prepare_training_data()` overwrites `model/saved/scaler.pkl` and skips the counterfactual correction. Use a standalone script that saves to a separate folder such as `model/saved/baselines/`, so the committed artifacts and Table II stay intact.

**Not recommended:** re-implementing Bi-LSTM \[1\], TCN \[4\], the WGAN-Transformer \[5\] or RL \[6\]. The effort is high, and the paper's contribution is the decision layer, not a better forecaster. Cite them in a related-work comparison table instead (see E).

## D. Recommended experiments

Five experiments are listed in order of value. D1–D3 need no training, and together they supply the component ablation that Section IX says is missing.

&#91;embedded content: evaluation workflow · 2 inputs, 1 dump, 3 analyses\]

Timing (M5) reads the committed models directly. Retrained baselines feed back through the same dump, so every table comes from one code path.

### D1. Decision-engine replay with component ablation (highest value)

Feed the dumped predictions, window by window, into the existing `DecisionEngine`, using a mock actuator and a simulated clock. No module changes are needed:

- **Mock actuator:** a `MagicMock` with a replica counter bounded to 1–10, as `main.py`'s `run_simulation()` already does.
- **Simulated clock:** patch `decision.hysteresis.time.time` to return step × 30 s. The 180 s cooldown then equals 6 steps.
- **Event log:** set `SCALING_LOG_PATH` to a temporary file before importing `decision`, because `scaling_log.py` reads it at import. This leaves `data/scaling_events.json` untouched.

| Policy | predicted\_cpu | upper\_bound | anomaly\_flag | Config change | Isolates |
| --- | --- | --- | --- | --- | --- |
| P0 Reactive | current CPU | None | False | — | baseline |
| P1 Univariate LSTM | univariate forecast | None | False | — | CPU-only forecaster |
| P2 ProximaScale, mean only | hybrid mean | None | False | — | forecaster alone |
| P3 + uncertainty | hybrid mean | hybrid bound | False | — | upper-bound branch |
| P4 Full | hybrid mean | hybrid bound | detector | — | anomaly bypass |
| P5 Full, static thresholds | hybrid mean | hybrid bound | detector | very large `adaptive_min_samples` | adaptive thresholds |
| P6 Full, no cooldown | hybrid mean | hybrid bound | detector | `cooldown_seconds: 0` | hysteresis and cooldown |

Report the M7 metrics for every policy. The synthetic trace is open-loop, meaning actions do not change the data. So this measures decision quality, not closed-loop dynamics, and Section VI should say so. **Effort:** Easy, about 100–150 lines. **Training:** none. **Supports:** contribution 2, part of contribution 4, and the hysteresis and anomaly claims.

### D2. Forecasting ablation: the 2×2 plus counterfactual off

- **2×2 (C1, C2):** report RMSE and MAE overall and per regime (M3), plus the M1 metrics.
- **Counterfactual at inference (Very Easy):** set `post_scaling=False` in every window dict. `apply_counterfactual_correction` then leaves CPU unchanged, with no code change and no training. The effect is confined to windows that overlap post-scaling rows, which are 2% of rows, so report it within that regime.
- **Counterfactual at training (optional, Easy):** retrain the residual LSTM on uncorrected CPU.

### D3. Sensitivity sweeps (post-processing or CPU-only)

- **Decision threshold, 65–85% in 5-point steps:** lead time and precision/recall per method. This shows the conclusions do not hinge on 75%.
- **Anomaly z threshold in {2.0, 2.5, 3.0, 3.5}:** detector precision, recall and delay against the generator's known spike starts, using `detect_anomalies_series()`. No model is needed. This addresses Limitation 5.
- **MC passes N in {5, 10, 30, 50}:** stability of the point forecast across seeds, coverage and latency.
- **Counterfactual weight α from 0 to 1.0 in 0.2 steps:** reconstruction error of corrected CPU against the generator's true base load on post-scaling rows. This addresses Limitation 3.
  - Expected by construction: the generator sets post-scaling CPU to 0.8 × base, so the 0.6/0.4 split recovers about 0.88 × base, and full reversion (α = 0) is near-optimal.
  - This checks consistency with the simulator, not with real systems; say so.
  - Measuring the forecast-level effect of α needs retraining (Moderate, optional).

### D4. Repeatability and a fair protocol

- Retrain ProximaScale's LSTM and the univariate baseline with early stopping on the last 10% of the training period instead of the test split. Table II will change; that is the point.
- Run 5 MC seeds for every stochastic row (M6).
- Optional: 3–5 training seeds per LSTM (Moderate in total).

### D5. Short live closed-loop run (Moderate, optional)

This is the only way to support the containerized-evaluation and feedback-driven claims.

- Run `main.py` with `config.yaml` (not `config_demo.yaml`) under a Locust spike scenario. For the reactive arm, run the same engine fed with current CPU. `baseline/reactive_scaler.py` cannot serve as the reactive arm, because its `scale_to()` does nothing.
- Collect `logs/events.csv`, which already logs actual CPU, forecast, bound, signal and replicas. Add Locust's `--csv` response times to get p95 latency, failures, replica-minutes and scaling actions.
- Known threat: Prophet is trained on the synthetic calendar, and `PROGRESS.md` notes that live forecasts can diverge. Report this as a finding.
- If you skip D5, remove the containerized-evaluation wording (see E), which costs nothing.

## E. Paper improvements

All changes below are targeted edits to existing sections, with no restructuring. About half need no new results and can be made now.

| Section | Targeted change | Needs new results? |
| --- | --- | --- |
| Abstract | Replace "demonstrates the feasibility" with 2–3 measured findings: spikes anticipated, excess crossings, the replay ablation. Drop the containerized-evaluation clause unless D5 is run. Fix "on on". | After B–D |
| I. Contributions | Contribution 3: "multivariate residual stacking with MC-dropout uncertainty on the residual and counterfactual-corrected targets, extending \[2\]". Contribution 5: "offline trace-driven evaluation on a synthetic workload with known ground truth, including component ablation". Word contributions 2 and 4 to match what D1 and D5 actually show. | Partly |
| II. Related work | Swap \[1\] and \[2\] in the reference list: the text cites Dang-Quang as \[1\] and Guruge as \[2\], but the list has them reversed. \[9\]–\[15\] appear only in the list, so cite each in the text. Add a paragraph that positions ProximaScale against \[14\] (uncertainty-aware forecasting) and \[15\] (DL plus feedback-control container scaling). Correct II.B, since \[2\] is also residual-based. Add a small comparison table with columns: forecaster, multivariate, uncertainty, decision layer, scaling-level evaluation. | No |
| III.E | Add a short algorithm box with the real order: anomaly, then cooldown, then upper-bound risk, then mean above upper, then mean below lower, then hold. State that anomaly bypasses cooldown. State that thresholds adapt as μ ± 1.5σ of the last 30 forecasts, with upper clamped to 60–90% and lower to 30–45%. | No |
| IV.A | Fix the garbled feature equation to X\_t = \[CPU\_t, Memory\_t, RequestRate\_t\]. | No |
| IV.E, V.A | State that the point forecast is the mean of 30 MC passes and that outputs are clamped to 0–100%. Align Eq. (5) with the code's population sd. | No |
| V.B | Change Eq. (9) to the implemented rule: one-sided z > 2.5 with a 5% absolute CPU floor. Add one sentence on detector precision and recall (D3). | Partly |
| V.A (new sentence) | Report bound coverage and the σ–error correlation (M4). | M4 |
| VI.A | Describe the generator: daily and weekly seasonality; 180 spikes (3-row ramp, 14-row hold, 3-row decay); 10 post-scaling rows at 0.8× load; noise σ = 3. Give the test split: 36 spikes, 3.0% of rows above 75%, 2.0% post-scaling, and 17,988 windows by `evaluate.py`'s formula (`PROGRESS.md` says 17,990; check this). State the implied limits: about 60 s feasible lead time and an MAE noise floor of about 2.39. | Verified now |
| VI.B | Either move early stopping to a validation split carved from training data (D4), or disclose that the test split selects the epoch. | D4 or none |
| VI.D–E | Define lead time precisely: the window it uses, the 90 s cap and how misses count. Replace "oscillations" with net excess crossings plus the M1 event metrics. Add M3–M6 definitions. | No |
| VII. Tables | Table II: rename "Reactive" to "Persistence (reactive signal)", add ± sd, add a net-excess-crossings column, and add rows C1–C4. New Table III: the P0–P6 replay ablation (D1). New Table IV: regime-stratified error (M3). Small Table V: overhead (M5). Rewrite the oscillation paragraph, because the current reading is not supported. | Yes |
| VII. Figures (pick 2–3) | Fig. 5: 2–3 representative spike episodes, showing actual CPU, forecasts, the MC band, the 75% line and scale-up markers per policy. Fig. 6: lead-time distribution per method, as stacked bars for 60 s, 30 s and missed. Fig. 7: lead time against false alarms per day as the threshold sweeps 65–85% (D3). Optional: a reliability plot for M4. | Yes |
| VIII. Limitations | Add: the evaluation is offline and open-loop; a single synthetic generator with an in-distribution test split; Prophet is anchored to the synthetic calendar for live use; MC outputs are stochastic. Drop any limitation the new experiments resolve. | After D |
| VII and IX | There are two discussion sections. Rename VII to "Results"; no restructuring is needed. Fix the stray backtick before "complete" and "three-time steps". | No |
| Repo `results/` | Delete or rename the exp2–4 CSVs and PNGs to `sample_*`, so no one mistakes them for results. This is your call. | No |

## F. Implementation effort

14 of the 19 items below need no training. Only D4's training seeds and D5 are Moderate.

| Item | Recommendation | Class | Training? | Data status |
| --- | --- | --- | --- | --- |
| M1 | Event detection and lead-time distribution | Very Easy | No | Needs inference |
| M2 | Net excess crossings | Very Easy | No | Verified now |
| M3 | Regime-stratified error and noise floor | Very Easy | No | Needs inference |
| M4 | Uncertainty coverage and reliability | Very Easy | No | Needs inference |
| M5 | Inference overhead | Very Easy | No | Needs a timing run |
| M6 | DM test, bootstrap CIs, 5 MC seeds | Very Easy / Easy | No | Needs inference × 5 |
| D1 + M7 | Decision replay and component ablation | Easy | No | Needs inference |
| C1 | Multivariate LSTM, direct | Easy | Yes, one small run | — |
| C2 | Prophet + univariate residual LSTM | Easy | Yes, one small run | — |
| C3 | Weighted-blend hybrid | Very Easy | No | After C1 |
| C4 | Linear extrapolation | Very Easy | No | Verified now |
| C5 | Reactive policy through the same engine | Very Easy | No | Within D1 |
| C6 / D4 | Fair validation protocol | Easy | Yes, retrain two LSTMs | — |
| D2 | Counterfactual off at inference | Very Easy | No | Needs inference |
| D2 | Counterfactual off at training | Easy | Yes | — |
| D3 | Threshold, z, N and α sweeps | Very Easy | No (α forecast effect: yes) | Mostly available |
| D4 | 3–5 training seeds per LSTM | Moderate | Yes | — |
| D5 | Live closed-loop run | Moderate | No, uses existing models | Needs Docker time |
| E | Paper text fixes (citations, equations, claims) | Very Easy | No | — |

**Not Recommended for this revision**

- **Re-implementing Bi-LSTM, TCN, Transformer or RL baselines \[1\], \[4\]–\[6\]:** high effort for a forecaster comparison the paper does not need.
- **Retraining on public real traces (e.g. Google, Alibaba):** this is the biggest external-validity gap reviewers will raise. It needs new preprocessing, a different sampling cadence and retraining, so keep it as stated future work.
- **Kubernetes deployment:** out of scope for the current claims.
- **MAPE, sMAPE, R², cost and energy metrics:** reasons are in B.

## G. Final priority list

Do the decision-engine replay first. It is the only route to numbers for the paper's distinctive contributions, and it needs no training.

1. **Decision-engine replay with component ablation (D1, M7, C5).** Easy, no training.
   - This is the only way contributions 2 and 4, the hysteresis and cooldown claim, and the anomaly claim get numbers.
   - It also supplies the ablation that Section IX itself asks for.
   - It needs the Step 0 dump first.
2. **Correct the metric semantics and add event-based evaluation (M1, M2, C4).** Very Easy.
   - This stops a reviewer reading Table II as "less stable than reactive".
   - It turns lead time into "X of 36 spikes anticipated by 60 s at Y false alarms per day".
   - Linear extrapolation shows why both numbers are needed.
3. **Statistical rigour and a fair protocol (M6, plus D4's validation fix).** Very Easy to Easy.
   - Without it, "lowest RMSE" on a 0.04 gap cannot be defended.
   - It may change the numbers, and it is better that you find that out before a reviewer does.
4. **2×2 forecasting ablation (C1, C2, with C3 computed afterwards).** Easy, two small training runs. It separates residual stacking from the multivariate inputs and positions the work honestly against \[2\].
5. **Uncertainty quality and overhead (M4, M5).** Very Easy, no training. It puts numbers behind "uncertainty-aware" and "practical".

**Suggested order.** If you adopt the fair protocol, do the training first so every table comes from the same models:

1. Retrain with a validation split carved from training data, and train C1 and C2.
2. Run the 5-seed prediction dump once.
3. Do all post-processing (M1–M4, M6, D3).
4. Run the D1 replay.
5. Update the paper.

If you keep the current models and disclose the early-stopping issue instead, run the dump straight away.

### Zero-cost fixes to do regardless

- [ ] Swap \[1\] and \[2\] in the reference list, and cite \[9\]–\[15\] in the text.
- [ ] Reframe II.B and contribution 3 relative to \[2\].
- [ ] Remove or qualify the containerized-evaluation claims (abstract, contribution 5, VIII, IX) unless D5 is run.
- [ ] Do not cite `results/exp2–4`; label or remove those files.
- [ ] Fix Eq. (5), Eq. (9), the feature equation and the typos.
- [ ] Disclose the test-split early stopping if D4 is not done.

## Appendix: verification notes and sources

Every "verified now" figure above comes from read-only checks on `data/collected/metrics.csv`. They used the chronological 80/20 split and the definitions in `evaluate.py`.

| Check | Result |
| --- | --- |
| Persistence forecast error | RMSE 6.64, MAE 3.92; matches Table II "Reactive" |
| Spike onsets in test split | 36 |
| Ground-truth 75% crossings at target steps | 72 (persistence crossings: also 72) |
| Rows above 75% / post-scaling | 3.03% / 2.00% of 18,000 test rows |
| Ramp start relative to onset | 2 rows before onset for 34 spikes; 1 row for 1; 0 for 1 |
| Linear extrapolation (C4) | RMSE 10.25, MAE 7.71; lead 45.8 s; 196 crossings |
| Median request-rate rise across the ramp | ≈709 |
| LSTM parameter count | 29,923; matches the stated architecture |
| Random seeds in `model/` | None set outside the data generators |
| Provenance of `results/exp2–4` | Added in commit `254d04e5` (2026-09-14), "sample experiment CSVs"; unchanged since |
| Repository state after review | Unmodified (`git status` clean) |

The analysis did not re-run the TensorFlow or Prophet models. The \[15\] citation (Cai et al.) was not checked against its full text, so confirm its content before positioning against it.

### Sources

- [Guruge & Priyadarshana (2025), Time series forecasting-based Kubernetes autoscaling using Facebook Prophet and LSTM, Frontiers in Computer Science](https://frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1509165/full)
- [Rossi et al. (2025), Forecasting workload in cloud computing: towards uncertainty-aware predictions and transfer learning, Cluster Computing](https://cora.ucc.ie/items/2d54173b-d28a-4eaa-b142-f497c1903baa)
- [Repository, dev branch](https://github.com/shashank3572/proximascale/tree/dev)
