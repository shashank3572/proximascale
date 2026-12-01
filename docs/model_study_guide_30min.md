# ProximaScale v4 model: the 30-minute version

The short version of `docs/model_study_guide.md`, updated with what the 2026-11-25 audit found. Read sections 1–7 once, then memorise section 8.

---

## 1. The idea in five lines

1. **Goal:** predict container CPU **90 s ahead**, so containers are added *before* a spike.
2. **Prophet** predicts the regular part (the daily and weekly rhythm).
3. **LSTM** predicts the **residual**, the part Prophet gets wrong. **Forecast = Prophet + LSTM residual.**
4. **MC Dropout** (30 passes with dropout on) gives a mean and a spread σ. A **calibrated 95% upper bound** sits on top of that.
5. The **decision engine** turns the forecast into scale_up / scale_down / hold, using adaptive thresholds and a 180 s cooldown.

> Prophet = the calendar · LSTM = the surprises · MC Dropout = the confidence · counterfactual = removing our own footprints from the data.

---

## 2. Data

- **One reading every 30 s:** `cpu_percent, memory_percent, request_rate, post_scaling`.
- **Training data is 100% synthetic.** Two files of 90,000 rows each (31 days):
  - `metrics.csv`: every spike has the **same shape**. It ramps up over 90 s, holds for 7 min, decays over 90 s, and peaks at 78–92%. A spike comes roughly every 4 h.
  - `metrics_varied.csv`: the same base load, but **each spike has a random shape**. The ramp takes 30 s to 4 min, the plateau 2–8 min, the peak is 75–95%, and spikes come every 75 min to 6.7 h. v4 is trained on both files.
- **Base CPU** = 35 + daily sine + weekly sine + noise.
- After every spike, CPU is multiplied by 0.8 for 10 rows. This simulates "we scaled up, so the load dropped", and those rows are flagged `post_scaling = True`.

**Splits** are in time order and never shuffled:
```
rows 0 ─── 64,799 │ 64,800 ── 71,999 │ 72,000 ── 89,999
     FIT (72%)    │ VALIDATION (8%)   │ TEST (20%)
```
- **Prophet** is fit on rows 0–71,999.
- **Scalers** are fit on the FIT rows only.
- **Validation** is used for early stopping, model choice, calibration and decision tuning.
- **Test** is scored once.
- The audit checked this and found **no test leakage**.

> The original design's published RMSE of 5.09 used the test set for early stopping (a leak). Retrained fairly, it scores **5.13**.

---

## 3. Prophet: what's under the hood

Prophet does **regression on time**, not sequence learning:
```
y(t) = trend g(t) + seasonality s(t) + holidays h(t) + noise
```
- **Trend:** piecewise linear, with 25 possible changepoints where the slope can change. A sparse prior (0.05) keeps most of those changes near zero.
- **Seasonality:** Fourier series (sums of sines and cosines). Daily uses order 4, weekly order 3. Yearly is off, because there is too little data.
- **Fit:** one big regression solved by Stan (MAP, L-BFGS). It's fast. We use default settings.
- **yhat** is Prophet's best guess. It **cannot see spikes or noise.**
- **Alone, Prophet gets RMSE 10.15 and misses all 36 spikes.** It knows "3 pm is busy" but nothing about events.
- **How we use it:** we get yhat for the 30 window timestamps and for the next 3 (t+30, +60, +90 s).

---

## 4. LSTM: what's under the hood

**An LSTM cell** keeps a long-term memory **c** and an output **h**. It has three sigmoid gates:
- **forget:** keep old memory?
- **input:** write new information?
- **output:** expose memory?

The memory update is additive, `c = f·c_old + i·candidate`, so gradients don't vanish.

**v4 network** (per member):
```
input 30 timesteps × 5 features
→ LSTM 64 → Dropout 0.1 → LSTM 32 → Dropout 0.1 → Dense 3
= 30,435 parameters (17,920 + 12,416 + 99)
```

**The 5 inputs** (each 30 values long, scaled to 0–1):

| Channel | Meaning |
|---|---|
| cpu | counterfactual-corrected CPU |
| memory | raw |
| requests | raw |
| yhat | Prophet's value at that row's time |
| yhat_f3 | Prophet's value 90 s after that row |

**Target:** `residual(t+k) = corrected_cpu(t+k) − yhat(t+k)` for k = 1, 2, 3, meaning "how far above or below Prophet the CPU will be".

**Training:**
- Adam (learning rate 0.001), MSE loss, batch 32.
- At most 50 epochs, early stopping on validation (patience 5).
- No sample weighting.

---

## 5. Uncertainty: MC Dropout and the calibrated bound

**MC Dropout:** dropout stays **on** at prediction time, so every pass gives a slightly different forecast.
- Their **mean** is the forecast; their **σ** is the uncertainty.
- v4 has **3 members** (seeds 0, 1, 2). Each runs 10 passes, and all **30 passes are pooled**, so σ also captures how much the seeds disagree.

**The problem:** raw mean + 2σ covered only **59%** of outcomes. σ is overconfident: it barely tracks the real error (Spearman ≈ 0.05).

**The fix: split-conformal calibration, binned by σ.**
1. Sort validation windows into 5 σ-quintile bins.
2. In each bin, take the 95th percentile of the error. That gives margins of about 5 CPU points.
3. `upper = mean + margin[bin]`.

**Result:** **94.9% coverage** on test.
- **Caveat:** coverage is only 80% above 75% CPU, and **0% on the rising edge of spikes**.
- **No mathematical guarantee:** conformal guarantees assume exchangeable data, and time series aren't.

---

## 6. Counterfactual correction and anomaly detection

**Counterfactual correction** (the "novelty"):
- **The problem:** we scale up, CPU drops because we helped, and the model would learn "spikes aren't that bad".
- **The fix:** for flagged post-scaling rows, `corrected = 0.6 × actual + 0.4 × last reading before scaling`.
- **Worked example:** pre-scaling 80, observed 55 → 0.6·55 + 0.4·80 = **65**.
- **Honest findings:**
  - Weight 0.2 fits the simulated true load better than 0.6 (RMSE 3.27 vs 4.43). Not changed, because changing it would need retraining.
  - Switching the correction off at prediction time barely changes accuracy (test RMSE 4.349 → 4.347).
  - In the live prototype, the workers get no traffic, so scaling doesn't actually lower the CPU. The correction is then applied to readings that scaling never changed.

**Anomaly detection:**
- A rolling z-score of the newest corrected CPU against the previous 9 readings. Flagged if z > 2.5 and CPU ≥ 5%.
- It catches all 36 test spikes, but **at the onset, not before**, and raises about **84 false flags/day** (precision 0.17).
- **Off as a trigger in the final config** (`use_anomaly_bypass: false`). In the replay it caused 44 false scale-ups/day. The flag is still computed and logged.

---

## 7. One decision, step by step (every 30 s)

```
collector polls Docker every 30 s → metrics_live.csv
main.py takes the newest 30 rows of the current session (skips stale data)
predict_load(window):
  ① correct post-scaling CPU (0.6/0.4)
  ② Prophet yhat for the window + t+30/60/90 s
  ③ build the 30×5 input, MinMax-scale it
  ④ 3 members × 10 MC passes (one batched call each) → residuals t+1..t+3
  ⑤ forecast = yhat + residual; pool 30 passes → mean, σ
  ⑥ upper = mean + conformal margin
  ⑦ use step t+3 (≈90 s ahead), clamp to 0–100
  ⑧ anomaly z-score flag
  ⑨ LIVE ONLY: re-anchor on measured CPU (see "live differences" below)
→ DecisionEngine → scale_up / scale_down / hold → Docker actuator → events.csv → dashboard
```

**Engine order:**
1. invalid forecast → hold
2. anomaly bypass (**off**)
3. cooldown (180 s) → hold
4. upper-bound trigger (**off**)
5. **mean > adaptive upper threshold → scale up** ← v4 decides here
6. reactive floor (**off**, rejected on validation)
7. mean < lower threshold → scale down, **unless current CPU > 75**
8. otherwise hold

**Adaptive thresholds:** mean ± 1.5 sd of the last 30 forecasts, kept at least 10 apart.
- Upper is clamped to 60–90, lower to 30–45.
- The static 75 / 30 apply until 10 forecasts exist.
- Containers: 1 to 10.

**Live differences** (the audit found these; know them):
- **Cold start:**
  - no decision for the first 5 min (10 readings);
  - the old 10-row model runs from 5 to 15 min;
  - v4 takes over at 30 readings (15 min);
  - the log shows `mode=legacy_…` until v4 takes over.
- **Re-anchoring:** live forecasts are shifted so "now" matches the measured CPU.
  - On the test data this costs a lot: RMSE 5.56 instead of 4.35, and 32 of 36 spikes anticipated instead of 36.
  - Why: on a rising edge the model's estimate of "now" already includes the rise, so the shift pulls the forecast down (84% → 65%, 60 s before a crossing).
- **No load balancer:** worker containers start healthy but **receive no requests** (measured: 40/40 requests went to the app, 0 to workers). Scaling does not change the measured load.
- **Speed:** `predict_load` takes about **0.5 s** per warm call (the first call takes 0.9 s plus 3.5 s for imports), against a 30 s poll interval.
- **Fallback:** if prediction fails, `predict_load` never crashes. It returns an explicit fallback, and a NaN forecast never triggers scaling.

---

## 8. Version history and results (memorise this)

| Version | What changed | Why |
|---|---|---|
| v1 (initial / legacy) | Prophet + LSTM residual; 10-row window, 3 features, dropout 0.2, 1 model, mean+2σ | the original design |
| v2 | window **10 → 30**; **Prophet as an LSTM input** (yhat, yhat_f3); **3-seed ensemble** | best of 20+ variants on validation (RMSE 4.04 vs 4.78) |
| v3 | dropout **0.2 → 0.1**; **conformal bound**; **tuned engine** (bypass off, bound trigger off, scale-down guard 75) | small gain; coverage 59% → 95%; replay grid tuned on validation |
| **v4** | the same model **trained on original + varied spikes** | v3 broke on unfamiliar spike shapes |

**Tried and rejected** (on validation): CPU/request deltas, a "clean" Prophet, a bigger LSTM, spike-weighted loss, Huber loss, learning-rate decay, a Conv1D front end, the residual as an input, the reactive floor.

**v4 promotion rule** (fixed before training): stay within 2% of v3 on original validation (4.058 vs 4.023 ✓) and beat it on varied validation (3.984 vs 5.038 ✓).

**Forecast results** (test: 17,988 windows, 6.25 days, 36 spikes; means of 5 seeds):

| Method | RMSE | MAE | Lead time |
|---|---|---|---|
| Persistence (reactive) | 6.64 | 3.92 | 0 s |
| Prophet alone | 10.15 | 4.67 | 0 s |
| Univariate LSTM | 5.13 | 3.03 | 38.3 s |
| Initial design | 5.09 (5.13 fair) | 3.06 | 56.8 s |
| **v4** | **4.35** | **2.68** | **58.2 s**, 0 false alarms |

**What the lead time really means:** the forecast crosses 75% about a minute before the CPU does, but only **once the ramp has started**. 90 s before a crossing, while CPU is still at base level, 0 of 36 spikes are forecast. 60 s before, 34 of 36 are. **It extrapolates a starting rise; it does not foresee spikes out of nothing.** A step spike (0 → 100% within one poll, as in the live demo) gives 0 s lead.

**Decision replay** (a simulation, with no containers started):

| | Original rules | **v4 + tuned rules** |
|---|---|---|
| Spikes anticipated (scale-up 30–90 s ahead) | 20/36 | **36/36** |
| False scale-ups per day | 44 | **0** |
| Up/down reversals | 294 | **0** |
| Mean replicas | 5.9 | **2.67** (55% fewer) |

**Generalisation:**
- On spike shapes never seen in training, v4 misses **0 onsets**, at a cost of up to 4.6 false alarms/day.
- A model trained only on the original shape misses 29/59 and 60/79 onsets.

**Real trace** (121 readings from an idle container):
- Prophet-based models do badly (RMSE 36–40), because Prophet's synthetic load level is far above an idle container.
- Persistence scores 22.7, and a non-Prophet LSTM 21.7.
- **The models must be retrained on real traffic.**

---

## 9. Limitations (say these before someone else does)

1. Synthetic data only; there is no real-world validation.
2. The live re-anchored mode is not the evaluated mode (32/36, not 36/36).
3. No load balancer, so workers serve no traffic and scaling has no measurable effect on load.
4. The uncertainty bound is weak during spikes (0% on rising edges). σ alone carries little information.
5. The anomaly and upper-bound triggers are off. Real bursts that can't be forecast may need the bypass back on.
6. The 0.6/0.4 counterfactual weights are heuristic (0.2 fit better).
7. No online learning: the model is trained offline only.
8. `config_demo.yaml` (used for the demo) is not validated; never quote numbers from it.

---

## 10. Likely questions, with one-line answers

- **Why Prophet + LSTM, not just an LSTM?** Prophet handles the clock-driven pattern for free, so the LSTM learns only the residual. 4.35 vs 5.13 RMSE.
- **Why stacking, not averaging?** An average can't beat its best part; stacking lets the LSTM correct Prophet's errors.
- **Why give Prophet's forecast to the LSTM too?** So the LSTM knows what Prophet expects and can judge how far off it will be. It improved validation RMSE.
- **What does MC Dropout give you?** Uncertainty from the same network, with no extra training: the spread of 30 dropout-on passes.
- **Why calibrate?** Raw mean+2σ covered 59%; conformal margins reach 94.9% on average.
- **Why 3 seeds?** Lower variance, and σ also includes how much the models disagree.
- **Why disable the bound and anomaly triggers?** On validation, the mean alone caught every spike; the triggers only added false scale-ups.
- **How do you avoid leakage?** Splits are chronological, scalers use fit rows only, tuning uses validation only, and test is scored once (checked).
- **Horizon?** 3 × 30 s = 90 s; the engine uses the t+3 value.
- **Does it anticipate spikes before they start?** No. It anticipates the crossing about 60 s ahead once the ramp has begun.
- **Does scaling reduce the load in your demo?** No. There's no load balancer; the workers are started and health-checked but serve no traffic.

---

## Cheat sheet

```
DATA     30 s readings; 2 × 90k synthetic rows; split fit | val 64,800 | test 72,000+
PROPHET  trend (piecewise linear) + daily/weekly Fourier, Stan MAP; blind to spikes
CF       corrected = 0.6·actual + 0.4·last pre-scaling CPU
INPUT    30 × [cpu_corr, mem, req, yhat, yhat_f3]
LSTM     64 → drop .1 → 32 → drop .1 → Dense 3   (30,435 params), target = residual t+1..t+3
OUTPUT   yhat + residual; 3 seeds × 10 passes pooled → mean, σ; bound = mean + ~5 (94.9%)
ENGINE   cooldown 180 s; mean > adaptive upper → up; < lower and cpu ≤ 75 → down
RESULT   RMSE 4.35, MAE 2.68, lead 58.2 s; replay 36/36, 0 false, 2.67 replicas
v4 WHY   trained on varied spikes → 0 missed on new shapes
LIVE     5 min no decisions, legacy model until 15 min; re-anchored (32/36); workers get no traffic
CAVEAT   synthetic only; real idle trace RMSE ~36; bound 0% on rising edges
```
