# Sample files in this folder are not results

`exp2_lead_time.csv`, `exp3_latency.csv` and `exp4_oscillation.csv` were
committed on 2026-09-14 together with `dashboard/results_charts.py`
(commit 99902338, "Add results charts and sample experiment CSVs") as
**sample inputs for the chart script**. They were never measured: no lead
time, latency, replica or oscillation number in them comes from an
experiment, and none of them appears in the paper.

`dashboard/results_charts.py` recognises these files by their SHA-256 and
stamps every chart drawn from them "SAMPLE DATA - NOT MEASURED". Replace a
file with measured data and the stamp disappears.

Measured results live in the sub-folders (`forecast_metrics/`, `tuning/`,
`unseen/`, `variants/`, `recovery/`) and are described in
`docs/model_evaluation.md` and `docs/recovery/REPORT.md`.
