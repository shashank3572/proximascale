"""
dashboard/results_charts.py
Person D — Static results figures for the final report.

Reads experiment CSVs from results/ and produces PNGs in
dashboard/results/. Run:

    python dashboard/results_charts.py

Inputs (create these as experiments are run):
    results/exp1_accuracy.csv     -> model, rmse, mae
    results/exp2_lead_time.csv    -> run, lead_time_seconds
    results/exp3_latency.csv      -> condition, avg_ms, p95_ms, replicas
    results/exp4_oscillation.csv  -> variant, oscillation_count
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(ROOT, "dashboard", "results")
os.makedirs(OUT_DIR, exist_ok=True)


# Recovery fix R8: exp2-exp4 CSVs in results/ are the SAMPLE files committed
# with this script on 2026-09-14 ("Add results charts and sample experiment
# CSVs", 99902338). They were never measured. While a file still has the
# sample's exact content (SHA-256 below), its chart is stamped as sample data
# so it cannot be shown as a result. Replacing the CSV with measured data
# removes the stamp automatically.
SAMPLE_SHA256 = {
    "exp2_lead_time.csv": "26dee67d0816496cc13cdef8b87f61dc06182e012a627c510ab5356a03d92bb0",
    "exp3_latency.csv": "0f7a7cac289d59691eda0e32f532a533be86120dc1b201c044cc2832d883a013",
    "exp4_oscillation.csv": "be8f6c9b03a9ed86a53c8cd1622f33c20e7659456290e8821655c333f5b3ae53",
}
_SAMPLE_LOADED = set()


def is_sample(name: str) -> bool:
    """True if results/<name> is byte-identical to the committed sample file."""
    import hashlib
    path = os.path.join(RESULTS_DIR, name)
    if name not in SAMPLE_SHA256 or not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest() == SAMPLE_SHA256[name]


def _load(name: str) -> pd.DataFrame:
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        print(f"[skip] {name} not found at {path}")
        return pd.DataFrame()
    if is_sample(name):
        _SAMPLE_LOADED.add(name)
        print(f"[warn] {name} is the committed SAMPLE file (not measured); its chart is stamped")
    return pd.read_csv(path)


def _finish(ax, fig, out_path: str) -> None:
    """Shared report-figure polish: value labels on every bar + a light
    y-gridline behind the bars, applied the same way to all four charts so
    they read as one consistent set in the report rather than four
    independently-styled figures. Colors/data/titles are untouched."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#000000", alpha=0.08)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for container in ax.containers:
        ax.bar_label(
            container,
            labels=[f"{v:g}" for v in container.datavalues],
            padding=2, fontsize=8,
        )
    source = {"exp2": "exp2_lead_time.csv", "exp3": "exp3_latency.csv",
              "exp4": "exp4_oscillation.csv"}.get(os.path.basename(out_path)[:4])
    if source in _SAMPLE_LOADED:
        fig.text(0.5, 0.5, "SAMPLE DATA - NOT MEASURED", ha="center", va="center",
                 rotation=25, fontsize=22, color="#c62828", alpha=0.35, weight="bold")
        ax.set_title(ax.get_title() + " (illustrative sample CSV, not an experiment result)",
                     fontsize=9, color="#c62828")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[ok] {out_path}")


# ── Experiment 1 — Prediction accuracy ────────────────────────────────────────
def exp1_accuracy():
    df = _load("exp1_accuracy.csv")
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(df))
    w = 0.38
    ax.bar([i - w/2 for i in x], df["rmse"], w, label="RMSE", color="#1f77b4")
    ax.bar([i + w/2 for i in x], df["mae"],  w, label="MAE",  color="#ff7f0e")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["model"])
    ax.set_ylabel("Error")
    ax.set_title("Exp 1 — Prediction accuracy (lower is better)")
    ax.legend()
    _finish(ax, fig, os.path.join(OUT_DIR, "exp1_accuracy.png"))


# ── Experiment 2 — Lead time ──────────────────────────────────────────────────
def exp2_lead_time():
    df = _load("exp2_lead_time.csv")
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(len(df)), df["lead_time_seconds"],
           color="#2ca02c")
    ax.axhline(60, color="red", linestyle="--", label="Target ≥60s")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([f"run {i+1}" for i in range(len(df))])
    ax.set_ylabel("Lead time (s)")
    ax.set_title("Exp 2 — Proactive scaling lead time")
    ax.legend()
    _finish(ax, fig, os.path.join(OUT_DIR, "exp2_lead_time.png"))


# ── Experiment 3 — Response latency ───────────────────────────────────────────
def exp3_latency():
    df = _load("exp3_latency.csv")
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(df))
    w = 0.38
    ax.bar([i - w/2 for i in x], df["avg_ms"], w,
           label="Avg latency", color="#1f77b4")
    ax.bar([i + w/2 for i in x], df["p95_ms"], w,
           label="P95 latency", color="#d62728")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["condition"])
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Exp 3 — Response latency under spike")
    ax.legend()
    _finish(ax, fig, os.path.join(OUT_DIR, "exp3_latency.png"))


# ── Experiment 4 — Oscillation ────────────────────────────────────────────────
def exp4_oscillation():
    df = _load("exp4_oscillation.csv")
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["variant"], df["oscillation_count"],
           color=["#d62728", "#2ca02c"])
    ax.set_ylabel("Oscillations in 5-min window")
    ax.set_title("Exp 4 — Counterfactual correction effect")
    _finish(ax, fig, os.path.join(OUT_DIR, "exp4_oscillation.png"))


if __name__ == "__main__":
    exp1_accuracy()
    exp2_lead_time()
    exp3_latency()
    exp4_oscillation()
    print("Done. Figures written to dashboard/results/")