"""Recovery check (Gate D): does the Streamlit dashboard show the CURRENT event
log, and does it refuse to present old data as live? Runs dashboard/live_plot.py's
own load_live() + render() headlessly with Streamlit's AppTest (no browser).

  A. logs/events.csv as left by the last live run, read at check time
     (expected: stale warning, because the run has ended).
  B. the same rows with timestamps shifted so the newest is "now"
     (expected: no stale warning; charts rendered from those rows).
Output: results/recovery/dashboard_check.json
"""
import json
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[3]
EVENTS = ROOT / "logs" / "events.csv"


def run(log_path: Path) -> dict:
    """Write a tiny Streamlit script that calls the dashboard's own functions
    on log_path, and run it with AppTest."""
    src = Path(tempfile.mkdtemp()) / "dash_app.py"
    body = ("def app(log_path):\n"
            + "    import sys\n"
            + f"    sys.path.insert(0, r'{ROOT}')\n"
            + f"    sys.path.insert(0, r'{ROOT / 'dashboard'}')\n"
            + "    import live_plot as lp\n"
            + "    lp.LOG_PATH = log_path\n"
            + "    lp.render(lp.load_live(), lp.load_threshold(lp.DEFAULT_CONFIG_PATH), is_live=True)\n"
            + f"app(r'{log_path}')\n")
    src.write_text(body, encoding="utf-8")
    at = AppTest.from_file(str(src), default_timeout=120)
    at.run()
    md = " ".join(m.value for m in at.markdown)
    return {
        "exceptions": [str(e.value)[:200] for e in at.exception],
        "errors": [e.value[:200] for e in at.error],
        "warnings": [w.value[:200] for w in at.warning],
        "success": [s.value[:200] for s in at.success],
        "captions": [c.value[:200] for c in at.caption][:6],
        "metrics": {m.label: m.value for m in at.metric},
        "charts": len(at.get("plotly_chart")),
        "pool_label_present": "pool, no traffic" in (md + json.dumps([m.label for m in at.metric])),
    }


df = pd.read_csv(EVENTS)
result = {"events_file": str(EVENTS), "rows": len(df),
          "newest_row": str(df.timestamp.iloc[-1]), "checked_at": datetime.now().isoformat(timespec="seconds")}
result["A_as_left"] = run(EVENTS)

shifted = df.copy()
ts = pd.to_datetime(shifted.timestamp)
shifted["timestamp"] = (ts + (pd.Timestamp.now() - ts.iloc[-1])).dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
tmp = Path(tempfile.mkdtemp()) / "events_shifted.csv"
shifted.to_csv(tmp, index=False)
result["B_shifted_to_now"] = run(tmp)

out = ROOT / "results" / "recovery" / "dashboard_check.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
