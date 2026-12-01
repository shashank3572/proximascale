# ProximaScale v4: Model Study Guide

Read it top to bottom once, then reread the **bold** lines and the "Remember" boxes.
Every number here comes from the repo (`docs/model_evaluation.md`, `results/`, `model/saved/proximascale_v4/`).

---

## 0. The whole thing in 5 sentences

1. ProximaScale **predicts container CPU about 90 s ahead** so the autoscaler adds containers *before* a spike arrives, not after.
2. The forecaster is a **hybrid**. **Prophet** predicts the slow, regular part (daily and weekly pattern). An **LSTM** predicts the **residual**, the part Prophet gets wrong. **Final forecast = Prophet + LSTM residual.**
3. **MC Dropout** runs the LSTM 30 times with dropout left on, which gives a mean and a spread (σ). A **calibrated 95% upper bound** is built on top of that.
4. **Counterfactual correction** fixes the training data. After we scale up, CPU drops because we helped, not because the load dropped. We pull those readings back toward the pre-scaling level.
5. The **decision engine** turns the forecast into scale_up / scale_down / hold, using adaptive thresholds and a 180 s cooldown.

> **Remember:** Prophet = the calendar, LSTM = the surprises, MC Dropout = the confidence, counterfactual = cleaning our own footprints out of the data.

---

## 1. The data

### What a reading is
One row every **30 seconds**: `timestamp, cpu_percent, memory_percent, request_rate, post_scaling`

- `post_scaling = True` means the reading was taken just after a scale-up, so the system's own action has affected it.

### Training data (all synthetic)
| File | Rows | What |
|---|---|---|
| `metrics.csv` | 90,000 (31 days, from 2026-09-19) | Original generator, seed 42 |
| `metrics_varied.csv` | 90,000 (same timestamps) | Same base load, but every spike has a **random shape** (new in v4) |

### How `metrics.csv` is generated (`generate_realistic_data.py`)
- **Base CPU** = 35 + 20·sin(daily, peak ~15:00, low ~03:00) + 8·sin(weekly) + noise N(0, 3)
- **Spikes:** 180 of them (about 1 every 500 rows, roughly every 4 h). Each spike has the same fixed shape: **ramp 3 rows (90 s) → hold 14 rows (7 min) → decay 3 rows**, with a peak of 78–92%.
- **Post-scaling dip:** for the 10 rows (5 min) after each spike, CPU = base × 0.8. This simulates "we scaled, so CPU dropped". These rows get `post_scaling = True`.
- **Memory** = 40 + 0.5·(cpu − 30) + noise + a slow leak (the leak drops by 15% at each scale event)
- **Requests** = 100 + 8·cpu + 200 during daytime + 300 during spikes + noise
- CPU is clipped to the range 5–98.

### Varied data (`generate_varied_data.py`, seed 1001)
- Same base process, but each spike draws its own shape:
  - ramp 1–8 rows (30 s to 4 min)
  - hold 4–16 rows
  - decay 1–8 rows
  - peak 75–95%
  - gap 150–800 rows between spikes
- **Why it exists:** v3 learned only the single 90 s ramp shape and failed on slower ramps (see §9).

### Splits ("fair protocol"), never shuffled, always in time order
```
rows 0 ───────── 64,799 │ 64,800 ── 71,999 │ 72,000 ───── 89,999
        FIT (72%)        │  VALIDATION (8%)  │     TEST (20%)
  train weights+scalers  │ early stop, every │  scored ONCE per
                         │ choice, calibration│  finished choice
```
- **Prophet** is fit on the first 80% (rows 0–71,999).
- **Scalers** (MinMax) are fit on the FIT rows only.

> **Remember:** the original model's published RMSE of 5.09 used the **test** set for early stopping, which is a leak. Retrained fairly, the same design scores **5.13**. All v4 numbers use the fair protocol.

---

## 2. Prophet: what it is and what's under the hood

### What
Prophet is Facebook/Meta's time-series forecasting library. It treats a series as an **additive regression on time**, not as a sequence:

```
y(t) = g(t) + s(t) + h(t) + ε(t)
       trend  seasonality  holidays  noise
```
- **g(t), the trend:** piecewise linear. Prophet places **25 candidate changepoints** in the first 80% of the history. At each one the slope may change. A Laplace (sparse) prior keeps most of those changes near zero (`changepoint_prior_scale` = 0.05).
- **s(t), seasonality:** a **Fourier series**, a sum of sines and cosines, one set per period:
  `s(t) = Σ [aₙ cos(2πnt/P) + bₙ sin(2πnt/P)]`
  - **Daily** (P = 1 day, Fourier order 4) and **weekly** (P = 7 days, order 3) are switched on automatically.
  - **Yearly** (order 10) is off, because Prophet needs about 2 years of data before it turns that on.
- **h(t), holidays:** none are used here.
- **Fitting:** all the parameters (trend slopes, changepoint deltas, Fourier coefficients) are found by **MAP optimisation in Stan (L-BFGS)**. It's one big regression, so it trains quickly.
- **yhat** = g + s + h, Prophet's best guess. It **cannot predict ε**: spikes and noise are invisible to it.

### How we use it
- `Prophet()` with default settings, fit on the training 80% of `metrics.csv` and saved as `model/saved/proximascale_prophet.pkl`.
- The v4 bundle reuses this same Prophet. Because `metrics_varied.csv` has the same timestamps and base load, the same Prophet fits it.
- `get_prophet_fitted(model, timestamps)` returns yhat for **any** timestamp, past or future. We call it with the window's own timestamps plus the next 3 (t+30 s, t+60 s, t+90 s).
  - This fixed an old bug where `predict_prophet()` forecast forward from the end of Prophet's *training* data instead of from "now".

### Strengths and weaknesses
- **Prophet alone:** RMSE **10.15** and **36/36 spikes missed**. It knows "3 pm is busy" but nothing about spikes.
- That is exactly why the LSTM is there: it models the residual `cpu − yhat`, which holds the spikes.

> **Remember:** Prophet is a curve-fit on the clock (trend + Fourier seasonality, Stan MAP fit). It's good at rhythm and blind to events.

---

## 3. LSTM: what's under the hood

### What an LSTM cell does
An LSTM is a recurrent network with a **cell state c** (long memory) and a **hidden state h** (output). At each time step it reads the input xₜ and h₍ₜ₋₁₎, then uses three gates. Each gate is a sigmoid between 0 and 1.

```
fₜ = σ(W_f·[h,x] + b)   forget gate : how much old memory to keep
iₜ = σ(W_i·[h,x] + b)   input gate  : how much new info to write
c̃ₜ = tanh(W_c·[h,x] + b) candidate memory
oₜ = σ(W_o·[h,x] + b)   output gate : how much memory to expose
cₜ = fₜ⊙c₍ₜ₋₁₎ + iₜ⊙c̃ₜ        (the additive update avoids vanishing gradients)
hₜ = oₜ⊙tanh(cₜ)
```
- There are 4 weight blocks, so the parameters per layer = **4 × (units × (inputs + units) + units)**.

### Our architecture (v4, per member)
```
Input (30 timesteps × 5 features)
 → LSTM(64, return_sequences=True)   17,920 params   (passes all 30 states on)
 → Dropout(0.1)
 → LSTM(32)                          12,416 params   (only the last state)
 → Dropout(0.1)
 → Dense(3)                              99 params   → residual at t+1, t+2, t+3
Total 30,435 parameters (tiny)
```
- **Training settings:**
  - Adam, learning rate 1e-3, MSE loss, batch size 32
  - at most 50 epochs, **early stopping on validation with patience 5**, best weights restored
- **Run length:** seed 0 stopped at its best epoch, 23 of 28, after about 17 min on CPU.
- **Training windows:**
  - 129,536 fit windows: 64,768 from each dataset. Windows never cross from one file into the other.
  - 14,336 validation windows.

### The 5 input features (each is 30 values long)
| Channel | Meaning |
|---|---|
| `cpu_percent` | **counterfactual-corrected** CPU |
| `memory_percent` | raw memory |
| `request_rate` | raw requests |
| `yhat` | Prophet's value at that row's time |
| `yhat_f3` | Prophet's value **90 s after** that row (new in v2) |

- All 5 are scaled to 0–1 with a MinMaxScaler fit on the FIT rows.

### The target: the residual
```
residual(t+k) = corrected_cpu(t+k) − yhat(t+k),   k = 1, 2, 3
```
- The residual is scaled with its own MinMaxScaler (`target_scaler`).
- The LSTM learns "how far above or below Prophet the real CPU will be".

> **Remember:** 2 stacked LSTMs (64 → 32), dropout 0.1, Dense(3). Input 30×5, output = 3 future residuals. About 30k parameters.

---

## 4. MC Dropout: the uncertainty

- Normally dropout is switched **off** at prediction time. **Monte Carlo Dropout keeps it on** (`model(x, training=True)`).
- Each forward pass randomly drops 10% of the units, so every pass gives a slightly different forecast. Running many passes approximates a Bayesian posterior (Gal & Ghahramani, 2016).
- From the passes: **mean** = the forecast, **σ** = the standard deviation across passes (the model's uncertainty).

### v4 ensemble pooling
- v4 has **3 members** (the same model trained with seeds 0, 1, 2).
- Each member runs ⌈30/3⌉ = **10 passes**, and all **30 passes are pooled** into one mean and one σ.
- That way one decision still costs 30 passes, but the spread now covers both **dropout noise and seed-to-seed disagreement**.

### Speed fix
- The old code ran 30 sequential model calls: **1.36 s per decision**, 97% of it spent on those calls.
- v4 copies the input 10 times and makes **one batched call per member**: about **49 ms**, with the same result.

### Calibrated upper bound (new in v3/v4)
- **The problem:** raw `mean + 2σ` should cover 97.7% of outcomes, but it only covered about **56–64%**. MC-Dropout σ is too small.
  - Spearman(σ, |error|) ≈ 0.05, so σ barely tracks the real error.
- **The fix: split conformal calibration, binned by σ.**
  1. Sort validation windows into **5 σ-quintile bins**. The bin edges are 0.22, 0.26, 0.29, 0.36.
  2. In each bin, take the 95th percentile of (actual − mean). That gives margins q ≈ **5.5, 5.2, 5.2, 5.0, 5.4 CPU points**.
  3. `upper = mean + q[bin(σ)]`
- **Result:** test coverage is **94.9%** against the 95% target. It is stored in `config.json → "upper_bound"`.
- **Caveat:** only about 80% of readings above 75% CPU are covered. The bound is weaker exactly during spikes.

> **Remember:** MC Dropout gives σ, but σ was overconfident. Conformal calibration fixes it with per-bin margins learned on validation, reaching 95% coverage.

---

## 5. Counterfactual correction (the "original novelty")

**The problem: a feedback loop.** We scale up before a spike, so CPU stays low. If we then train on that low CPU, the model learns "spikes aren't that bad" and stops scaling early. Its own success poisons its training data.

**The fix:** for every run of `post_scaling = True` rows:
```
baseline  = the last CPU reading BEFORE the run started (held constant over the run)
corrected = 0.6 × actual + 0.4 × baseline
```
- **Worked example:** CPU reached 80 and then we scaled, so the first post-scaling reading is 55. Corrected = 0.6·55 + 0.4·80 = **65**.
- **Why 0.6/0.4 and not a full reset:** scaling really did reduce the load, so a full reset would erase true information.
- It is applied to **CPU only**: in training (the whole training split) and live (on each window).
- The ablation ("D2") checked something different: what happens if the correction is turned **off at prediction time**, with the model unchanged.
  - The ProximaScale forecast moves by only about 0.06 points.
  - A univariate LSTM gets 1.2–1.6 RMSE worse against the true load.
- An α sweep on simulator truth found that α = 0.2 beat the configured 0.6. That is a finding only; the configured value was not changed.

> **Remember:** corrected = 0.6·actual + 0.4·last-pre-scaling value. It stops the model learning from its own interventions.

---

## 6. Anomaly detection

- **Rolling z-score** of the newest corrected reading against the previous 9 readings: z = (latest − mean) / std.
  - It is flagged as an anomaly if **z > 2.5** and the reading is **≥ 5% CPU**. The 5% floor stops idle jitter (0.02% → 0.35%) from counting.
  - Only upward spikes are flagged, never drops.
- **Detector quality:** recall is 1.0, but precision is only 0.18 at z = 2.5 (84 false flags per day). At z = 3.5 false flags drop to 24 per day and no spikes are lost.
- **In v4 the flag is still computed, but `use_anomaly_bypass: false`, so it no longer forces a scale-up.**
  - **Why:** in the replay, the bypass caused 44 false scale-ups per day, and replicas sat at maximum 47% of the time.
  - **Caveat for real traffic:** turn the bypass back on if bursts are not forecastable.

---

## 7. The full data flow (one decision, every 30 s)

```
 Docker containers
      │  monitoring/collector.py polls every 30 s
      ▼
 metrics_live.csv  ──  main.py run_real_loop() reads last HISTORY_SIZE = 30 rows
      │                (skips if newest row is stale)
      ▼
 predict_load(window)                                   model/predict.py
  │  ≥30 rows → v4 bundle   (10–29 rows → old 10-row model; <10 → fallback)
  │
  ├─①  Counterfactual correction on CPU (post_scaling runs)
  ├─②  Prophet yhat for the 30 window timestamps + t+30/60/90 s
  ├─③  Build 30×5 input [cpu_corr, mem, req, yhat, yhat_f3]
  ├─④  For each of 3 members: MinMax-scale → 10 MC-Dropout passes (1 batched call)
  │     → inverse target scaler → residual(t+1..t+3)
  ├─⑤  forecast = Prophet yhat(t+k) + residual  → pool 30 passes → mean, σ
  ├─⑥  upper = mean + conformal margin q[bin(σ)]
  ├─⑦  take step t+3 (≈90 s ahead), clamp both to 0–100
  └─⑧  anomaly flag: z-score on last 10 corrected readings
      │
      ▼  returns (predicted_cpu, upper_bound, anomaly_flag)
 DecisionEngine.evaluate(pred, ub, anomaly, current_cpu)   decision/engine.py
      │
      ▼  "scale_up" | "scale_down" | "hold"  (+ last_reason)
 DockerActuator (1–10 containers, 0.5 CPU / 256 MB each) → logs → SHAP (scale-ups only)
```
- **Fallback:** if anything fails, `predict_load` never crashes. It returns (cpu×1.15, cpu×1.3, anomaly = True), which forces a safe scale-up.
- **SHAP:** a KernelExplainer explains **member 0** of the bundle, and only on scale-ups (each call costs about 256 model evaluations). The dashboard shows how much CPU, memory and requests each contributed.

### Decision engine order (`decision/engine.py`)
1. **Anomaly bypass:** goes straight to scale_up. **Off in v4.**
2. **Cooldown:** if fewer than 180 s have passed since the last action, hold.
3. **Upper-bound risk:** scale up if ub > upper threshold. **Off in v4** (`use_upper_bound_risk: false`).
4. **cpu_high:** scale up if the predicted mean > upper threshold. ← v4 decides here.
5. *(Reactive floor, scale up if current CPU > threshold: tested and **rejected**, off.)*
6. **cpu_low:** scale down if predicted < lower threshold, **unless current CPU > 75** (new **scale-down guard**).
7. Otherwise **hold** (in band).

### Adaptive thresholds
- They are computed over the **last 30 predictions**: upper/lower = μ ± 1.5σ, with a minimum band of 10.
- Upper is clamped to **60–90**, lower to **30–45**.
- Until 10 predictions exist, the static 75 / 30 thresholds are used.

> **Remember the pipeline:** correct → Prophet → 30×5 window → 3 members × 10 passes → Prophet + residual → pool → calibrated bound → engine (cooldown, mean vs adaptive threshold, scale-down guard).

---

## 8. Structural changes: the version history (presentation core)

| Version | What changed | Why |
|---|---|---|
| **Phase 4 (old)** | weighted blend 0.7·LSTM + 0.3·Prophet (later 0.93/0.07) | **dropped**: a blend can never beat its best component |
| **v1 / legacy** | **residual stacking**: Prophet + LSTM(residual); 10-row window, 3 features, dropout 0.2, 1 model, mean + 2σ | the paper's Table II design (RMSE 5.09, which was leaky; 5.13 when trained fairly) |
| **v2** | window **10 → 30** (15 min); **Prophet as LSTM input** (`yhat`, `yhat_f3`); **3-seed ensemble** pooled | the model-search winner on validation, out of 20+ variants |
| **v3** | dropout **0.2 → 0.1**; **conformal-calibrated bound**; **tuned engine** (anomaly bypass off, upper-bound branch off, scale-down guard 75) | validation RMSE 4.023 vs 4.043; coverage 64% → 95%; replay grid of 180 settings |
| **v4 (served)** | the same v3 model **trained on metrics.csv + metrics_varied.csv** | v3 was over-fitted to one spike shape; v4 generalises |

### Why the v2 changes work
- **A 30-row window** shows the LSTM where in the daily cycle it is and what happened before the spike. 10 rows (5 min) was too short.
- **`yhat_f3`** tells the LSTM what Prophet expects 90 s ahead, so it doesn't have to reinvent the seasonality.

### Tried and rejected (all on validation)
- deltas (Δcpu, Δreq)
- a "clean" Prophet fit on the base load only
- a bigger LSTM (128/64)
- a spike-weighted loss (worse)
- Huber loss
- learning-rate plateau decay
- a Conv1D front end
- the residual as an extra input
- the reactive floor

### How v4 was promoted
The rule was fixed **before training**:
- v4's validation RMSE on the original data must stay within 2% of v3's. It was **4.058 vs 4.023 (+0.9%) ✓**.
- v4 must beat v3 on the varied validation data. It did, **3.984 vs 5.038 ✓**.

Switch models with the `PROXIMASCALE_MODEL` environment variable: `v3`, `v2` or `legacy`.

---

## 9. Results (test split: 17,988 decisions, 6.25 days, 36 spikes)

### Forecast accuracy (Table II)
| Method | RMSE | MAE | Lead time at 75% | Spikes missed |
|---|---|---|---|---|
| Persistence (reactive) | 6.64 | 3.92 | n/a | 36 |
| Linear extrapolation | 10.25 | 7.71 | 45.8 s | 1 (9.3 false alarms/day) |
| Prophet alone | 10.15 | 4.68 | n/a | 36 |
| Univariate LSTM | 5.13 | 3.03 | 38.3 s | 6 |
| Original ProximaScale (fair) | 5.13 | 3.09 | 53.3 s | n/a |
| **ProximaScale v4** | **4.35** | **2.68** | **58.2 s** | **0**, 0 false alarms |
| Feasible ceiling (generator) | n/a | n/a | 58.3 s | 0 |

- **Lead time** = how many seconds before CPU actually crossed 75% the forecast had already crossed it.
- The 58.3 s **ceiling** is the best that is physically possible with the 90 s spike ramp. v4 is at 58.2 s, essentially the ceiling.

### Decisions (replay of the test period)
| | Original engine (P4) | **v4 + tuned engine (P9)** |
|---|---|---|
| Spikes with a scale-up 30–90 s ahead | 20/36 | **36/36** |
| False scale-ups per day | 44 | **0** |
| Up/down flips within 5 min | 294 | **0** |
| Mean replicas | 5.9 | **2.67** |

So v4 is **more responsive and uses less than half the containers**.

### Data no model was trained on (one week each, dated after the training data)
| Set | Original | v3 | **v4** |
|---|---|---|---|
| fresh (same generator, seed 7) | 5.00 | 4.21 | 4.25, 0 missed |
| shifted (3-min ramps, 2× spikes) | 4.69, 49 missed | 5.32, **60 missed** | **4.11, 0 missed** |
| shifted2 (2.5-min ramps, 1.5×) | 4.43, 24 missed | 4.57, 29 missed | **4.12, 0 missed** |
| real_dev (121 idle real readings) | 36.1 | 39.6 | 36.0 (persistence 22.7) |

**The v3 → v4 story in one line:** v3 was the best on familiar spikes but broke on new shapes. v4 gives up 0.9% accuracy and handles all of them.

---

## 10. Limitations (say these before someone else does)

1. **Synthetic data only.** On real idle container data every model is far off (RMSE about 36). The models need retraining on collected traffic.
2. **The anomaly bypass is off** because synthetic spikes are forecastable. Real unforecastable bursts would need it back on.
3. **The bound is weaker in spikes:** about 80% coverage above 75% CPU, against 95% overall.
4. **σ alone is uninformative** (Spearman 0.05). The calibration margins do most of the work.
5. **The `ceil_lower = 45` threshold** (a teammate's code) makes replicas ratchet up during busy hours.
6. **The counterfactual weights** (0.6/0.4) are a design choice. The α sweep suggested 0.2.

---

## 11. Likely questions, with short answers

- **Why Prophet + LSTM rather than just an LSTM?** Prophet handles the clock-driven seasonality for free, so the LSTM only has to learn the irregular residual. That's an easier target, and it gave a lower RMSE (4.35 vs 5.13 univariate).
- **Why residual stacking and not averaging?** An average is bounded by its better component. Stacking lets the LSTM correct Prophet's error.
- **Why is Prophet also an input, if we already add it at the end?** The LSTM needs to know what Prophet expects (yhat, yhat_f3) in order to judge how far off it will be. Validation RMSE improved.
- **What does MC Dropout give you?** Uncertainty from one model with no extra training. Keeping dropout on gives a different forecast each pass, and their spread is σ.
- **Why calibrate the bound?** Raw mean + 2σ covered only about 60%. Conformal margins learned on validation reach 94.9%.
- **Why 3 seeds?** It reduces variance and widens σ to include disagreement between models. It still costs 30 passes total.
- **Why turn off the upper-bound and anomaly branches?** In the validation replay the mean alone caught every spike, and those branches only added false or early scale-ups. The grid had 180 settings, all chosen on validation and never on test.
- **How do you avoid leakage?** Splits are chronological. Scalers are fit on FIT rows only. Early stopping, calibration and engine tuning all use validation. Test is scored once. (The original 5.09 was leaky, and we disclose it.)
- **What's the forecast horizon?** 3 steps × 30 s = 90 s. The engine acts on the t+3 value.
- **How fast is it?** About 49 ms per decision (batched MC passes), against a 30 s polling interval.
- **What happens if the model fails?** The fallback returns cpu×1.15 and cpu×1.3 with anomaly = True, so the system scales up safely and never crashes.

---

## 12. One-minute cheat sheet

```
DATA      30 s readings: cpu, mem, req, post_scaling; 90k rows × 2 synthetic files
SPLIT     fit 0–64,799 | val 64,800–71,999 | test 72,000+  (chronological)
PROPHET   y = trend(piecewise linear, 25 changepoints) + daily & weekly Fourier; Stan MAP
CF        corrected = 0.6·actual + 0.4·last pre-scaling CPU
INPUT     30 × [cpu_corr, mem, req, yhat, yhat_f3], MinMax
LSTM      64 → drop 0.1 → 32 → drop 0.1 → Dense 3   (30,435 params)
TARGET    residual = cpu − yhat at t+1..t+3
OUTPUT    Prophet + residual; 3 seeds × 10 MC passes = 30 pooled → mean, σ
BOUND     mean + conformal margin per σ-quintile (~5 pts) → 94.9% coverage
ENGINE    cooldown 180 s; mean > adaptive upper → up; < lower & cpu ≤ 75 → down
RESULT    RMSE 4.35, lead 58.2 s (ceiling 58.3), 36/36 ahead, 0 false, 2.67 replicas
v4 WHY    + varied-spike data → 0 missed on shifted sets (v3 missed 60)
CAVEAT    synthetic only; anomaly bypass off; bound ~80% in spikes
```
