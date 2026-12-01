# Recovery baseline (Phase 0), recorded 2026-11-25 before any modification

## Backup

| Item | Location | Verified |
|---|---|---|
| Full copy of `D:\proximascale` (untracked files, `.git`, `venv` included) | `D:\proximascale_backups\backup_20261125_202513\proximascale\` | robocopy: 48,139 files / 8,202 dirs / 2.875 GB copied, 0 failed, 0 skipped; SHA-256 of all 578 files under `model/saved`, `data`, `results` and both configs identical to the source (`source_hashes.txt` = `backup_hashes.txt`) |
| Git bundle of every ref (local branches, remote-tracking refs, stash, tag) | `...\proximascale_all_refs.bundle` | `git bundle verify`: complete history, 16 refs |
| Paper and related files from `C:\Users\rshre\Downloads` | `...\paper_files\` | copied with timestamps; SHA-256 recorded below |
| Test logs | `...\baseline_pytest.txt` (local v4), `...\dev_baseline_pytest.txt` (dev) | |

Nothing in the backup folder is modified by the recovery work.

## Repository state

| Item | Value |
|---|---|
| Local branch at start | `feature/model-v4` at `4001a0f0` (= local tag `proximascale-v4`) |
| Working tree at start | clean tracked tree; untracked: `model/saved/proximascale_v2/`, `proximascale_v3/`, `variants/`, `variants_both/`, `variants_varied/`, `results/d1_replay/`, `docs/model_study_guide.md`, the Research Review & Evaluation Plan `.md` |
| Stash | `stash@{0}` "local model edits before syncing dev" (kept) |
| Remote | `origin` = github.com/shashank3572/proximascale. **Every remote branch was force-updated** since the v4 push (history rewritten with new SHAs; the v4 commit is now `3e79b00a`, tree-identical to `4001a0f0`; the remote tag `proximascale-v4` points to `3e79b00a`). |
| Team state audited | `origin/dev` at `139e42b8` = v4 + PR #8 `fix/audit-h1-h3` (teammate's audit fixes, 2026-11-22..24) |
| Repair branch | `fix/recovery-audit`, created from `origin/dev` (`139e42b8`), upstream unset (cannot push to dev by accident). `feature/model-v4` and the tag are untouched. |

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 Home 10.0.26200 |
| CPU / RAM / GPU | Intel i5-13420H (8 cores, 12 threads) / 15.7 GB / NVIDIA RTX 4050 Laptop (not used by the code) |
| Python (project venv) | 3.11.9 (`D:\proximascale\venv`) |
| Key packages (venv) | tensorflow 2.21.0, keras 3.14.0, prophet 1.3.0, cmdstanpy 1.3.0, numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0, scipy 1.17.1, shap 0.51.0, docker 7.2.0, Flask 3.1.3, streamlit 1.63.0, plotly 7.1.0, PyYAML 6.0.1, pytest 9.1.1 |
| `requirements.txt` on dev | pins an OLDER stack (Python 3.12, TF 2.16.1, numpy 1.26.4, pandas 2.2.2, scikit-learn 1.4.2, shap 0.46.0). This machine's venv does not match it; all verification here uses the venv above. |
| Docker | client 29.4.0 installed; Docker Desktop installed; **daemon not running** at baseline |
| Disk | D: 216 GB free; **C: 6.9 GB free (97% full)** |
| Tools absent | pandoc, LibreOffice, Poppler (paper read via the .docx XML) |

## Model artifacts (dev tree)

v4 bundle `model/saved/proximascale_v4/` (3 members). `lstm.h5` files are byte-identical to the v4 commit:

| File | SHA-256 |
|---|---|
| config.json | 967a4c7b37ec973ab08ca3e72f7ea12128f8b78b4fb33a082f71dd69c7fe0be9 |
| seed0/lstm.h5 | 9218c068efe24eacde5ced79c3183a8b51d58783c3b27f761241856f9ebee06e |
| seed1/lstm.h5 | 98184ac03239b27867915dd90e8eb655d7692e175abbed89a28fdb45603497ae |
| seed2/lstm.h5 | f27fa89d7b3cdc105c24020bccb023dbc91e80280e385dd80c9fa24b2be9fba0 |
| seed*/feature_scaler.pkl (dev) | 1c990f331dffab376528194b4dc8fceced7a63e6590adf2effe79490a6ad16e9 |
| seed*/target_scaler.pkl (dev) | 375f6f96f460952979ea937a773c66a5806118bc0b2726a73d4261b6c186c4fb |
| proximascale_prophet.pkl | ca1edfaf2a9552b05a43bed040676a03c16babada5be6f06d77810bb51917917 |
| scaler.pkl / scaler_residual.pkl (dev) | de80a87b... / 3d8e493b... |

Dev re-pickled the scalers (v4 commit: feature `9c8e5c1d...`, target `e0693511...`). Loaded and compared attribute by attribute: `scale_`, `min_`, `data_min_`, `data_max_`, `data_range_`, `n_features_in_` are **identical**; only `n_samples_seen_` is absent from dev's copies (not used by `transform`).

## Configuration (dev, as shipped)

`config.yaml` (SHA-256 b1bb6f54...): `use_anomaly_bypass: false`, `use_upper_bound_risk: false`, `scale_down_max_current_cpu: 75`, **`scale_up_on_current_cpu: true`**, `adaptive_floor_lower: 15`, `adaptive_ceil_lower: 45`, `adaptive_floor_upper: 60`, `adaptive_ceil_upper: 90`, cooldown 180 s, min/max containers 1/10.

`config_demo.yaml` (SHA-256 8b193f1a...): `use_upper_bound_risk: true`, `use_anomaly_bypass: true`, `anomaly_min_interval_seconds: 300`, `scale_up_on_current_cpu: true`, `scale_down_max_current_cpu: 50`, cooldown 60 s, adaptive window 8, min containers 0.

`model/predict.py` (dev): live delta calibration **on by default** (`PROXIMASCALE_LIVE_CALIBRATION` unset = `delta`).

## Tests at baseline

| Tree | Command | Result |
|---|---|---|
| local v4 (`4001a0f0`) | `venv\Scripts\python.exe -m pytest -v -p no:cacheprovider tests` | **172 passed**, 0 failed, 0 skipped (31 s) |
| dev (`139e42b8`) | same | **209 passed, 1 failed** (`tests/test_bugfix_pass.py::test_collector_appends_to_live_file_not_training_csv`), 70 s |

## Paper files

| File | SHA-256 | Note |
|---|---|---|
| `ProximaScale_IEEE_Research_Draft.docx` (Nov 16) | f91f6ead22b2f5a1bb48066b6d830e6d3e14a118a1b3f97a776fe30200104488 | original draft |
| `ProximaScale_IEEE_Research_Draft_updated.docx` (Nov 22) | f7b9854dff3923ae6b05e5b269d7e0b6a9e2368696e1bf20f08dfae43d1f0c05 | latest; v4 results. No paper file exists inside the repository. |

Table II of the latest paper (synthetic test split): Reactive 6.64 / 3.92 / 0.0 s / 72; Univariate LSTM 5.13 / 3.03 / 38.3 s / 102; Prophet 10.15 / 4.67 / 0.0 s / 0; ProximaScale initial 5.09 / 3.06 / 57.5 s / 96; ProximaScale final 4.35 / 2.68 / 58.2 s / 82 (RMSE / MAE / lead / forecast crossings of 75%). Decision replay claims: 36/36 spikes anticipated, 0 false scale-ups, 0 reversals, 2.67 replicas (tuned engine) vs 20/36, 44/day, 294, 5.9 (original engine).
