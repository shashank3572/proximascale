# model/saved/ — artifact provenance

Everything in this folder is committed research evidence. Nothing here should be
regenerated casually: `model/preprocessing.py`, `model/prophet_model.py`,
`model/train.py` and `model/train_variants.py` all overwrite files listed below
when run as scripts.

## What is actually present

```
model/saved/
├── proximascale_prophet.pkl        Prophet base model (needs pyarrow to unpickle)
├── proximascale_lstm.h5            LSTM that predicts the Prophet residual
├── scaler.pkl                      feature scaler (cpu, memory, request_rate)
├── scaler_residual.pkl             residual scaler
├── proximascale_lstm_univariate.h5 cached baseline for the "Univariate LSTM" row
├── scaler_univariate.pkl           its scaler
├── proximascale_v4/                THE SERVED BUNDLE (see below)
└── README.md
```

That is the complete list. There is no `proximascale_v2/`, no
`proximascale_v3/`, no `variants/`, `variants_varied/` or `variants_both/`
folder, and no `proximascale_lstm.keras`. Earlier versions of this file
documented those paths; they do not exist in this repository. Consequences:

* `PROXIMASCALE_MODEL=v2` or `=v3` now raises `FileNotFoundError` with an
  explanation, instead of silently serving the 10-reading model
  (`model/predict.py::resolve_bundle_dir`).
* `PROXIMASCALE_MODEL=legacy`, or leaving it unset during the first 10-29
  readings after a cold start, serves `proximascale_lstm.h5` + `scaler.pkl` +
  `scaler_residual.pkl`.

## The served bundle: `proximascale_v4/`

`hx3_drop10`, copied from the model search's `variants_both/hx3_drop10`
(which is why `info.json` records `data: [metrics.csv, metrics_varied.csv]`).

| Field | Value |
|---|---|
| `config.json` `variant` | `hx3_drop10` |
| Input window | **30 readings** (15 min at 30 s) |
| Forecast horizon | 3 steps = **90 s** |
| Inputs, in order | `cpu_percent`, `memory_percent`, `request_rate`, `yhat`, `yhat_f3` (**5 channels**) |
| Target | residual = CPU − Prophet `yhat` |
| Counterfactual correction | `correct: true` |
| Members | `seed0/`, `seed1/`, `seed2/` — 3 independent LSTMs |
| MC Dropout passes | 10 per member, **30 pooled** (`default_passes: 30`) |
| Architecture | `LSTM(64, return_sequences=True) → Dropout(0.1) → LSTM(32) → Dropout(0.1) → Dense(3)`, 30,435 parameters |
| Upper bound | binned conformal, level 0.95, σ-edges `[0.2219, 0.2563, 0.2947, 0.3602]`, margins q ≈ `[5.55, 5.22, 5.19, 4.98, 5.38]` CPU points, fit on validation rows 64800–71999 |
| Fitted ranges (feature scaler) | CPU `[5.0, 97.0]`, memory `[22.0, 81.99]`, requests `[0, 1446]`, yhat `[10.758, 62.915]`, yhat_f3 `[10.758, 62.915]` |
| Target scaler range | `[-16.981, 83.036]` |

Each member folder holds `lstm.h5`, `feature_scaler.pkl`, `target_scaler.pkl`
and `info.json` (window, dropout, parameter count, best epoch, training data).
`StackedForecaster.__init__` rejects any member whose input shape is not
`(30, 5)`, so a mismatched bundle fails at load rather than at prediction.

## Versions

These artifacts are loaded with the environment pinned in `requirements.txt`:
**Python 3.12.10, TensorFlow 2.16.1, NumPy 1.26.4 (deliberately < 2),
scikit-learn 1.4.2, pandas 2.2.2, Prophet 1.3.0**.

Loading the legacy `scaler.pkl` / `scaler_residual.pkl` emits
`InconsistentVersionWarning` because they were pickled under a newer
scikit-learn. That warning is expected and harmless; the values are unchanged.
Earlier versions of this file claimed the artifacts were built with
scikit-learn 1.8.0 / pandas 3 / Keras 3, which contradicted the pins and is not
what the committed files load with.

Two compatibility shims in `model/prophet_model.py` are required for the
committed Prophet pickle (`_stringdtype_unpickle_compat`,
`_repair_cross_version_state`). Do not remove them because they look unusual —
without them the pickle does not load under pandas 2.2.

On Windows, TensorFlow must be imported before scikit-learn or the process
dies with an access violation. `tools/sitecustomize.py` enforces that order and
must be copied into `.venv/Lib/site-packages` after any environment rebuild.
