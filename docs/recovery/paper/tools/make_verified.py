"""Builds ProximaScale_IEEE_Research_Draft_verified.docx from the latest draft
(..._updated.docx, read-only). Every edit checks the exact old text and aborts
on any mismatch; formatting of the edited runs is kept. Prints a change log
(JSON) used for docs/recovery/PAPER_CHANGES.md.

    python make_verified.py <in.docx> <out.docx> <changes.json>
"""
import html
import json
import re
import sys
import zipfile

SRC, OUT, LOG = sys.argv[1], sys.argv[2], sys.argv[3]
CF_SENTENCE = open(sys.argv[4], encoding="utf-8").read().strip() if len(sys.argv) > 4 else ""

zin = zipfile.ZipFile(SRC)
xml = zin.read("word/document.xml").decode("utf-8")
head, body = xml[:xml.index("<w:body>")], xml[xml.index("<w:body>"):]
parts = re.split(r"(<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>)", body, flags=re.S)
ITEM_POS = list(range(1, len(parts), 2))          # parts[ITEM_POS[k]] is item k
WT = re.compile(r"<w:t(?: [^>]*)?>([^<]*)</w:t>")
changes = []
inserted = {}                                     # item k -> list of new paragraph xml


def item(k):
    return parts[ITEM_POS[k]]


def set_item(k, value):
    parts[ITEM_POS[k]] = value


def text(k):
    return html.unescape("".join(WT.findall(item(k))))


def _segments(x):
    return [(m.start(), m.end(), html.unescape(m.group(1))) for m in WT.finditer(x)]


def _wt(t):
    return f'<w:t xml:space="preserve">{html.escape(t, quote=False)}</w:t>'



def _run_fmt(x, pos):
    """Formatting flags of the run whose text starts at pos (bold/italic/...)."""
    start = max(x.rfind("<w:r>", 0, pos), x.rfind("<w:r ", 0, pos))
    m = re.search(r"<w:rPr>.*?</w:rPr>", x[start:pos], flags=re.S)
    rpr = m.group(0) if m else ""
    pats = (("bold", r'<w:b(?: w:val="(?:1|true|on)")?/>'), ("italic", r'<w:i(?: w:val="(?:1|true|on)")?/>'),
            ("vertAlign", r"w:vertAlign"), ("underline", r"<w:u "), ("caps", r"<w:caps"),
            ("smallCaps", r"<w:smallCaps"), ("highlight", r"<w:highlight"))
    return [n for n, pat in pats if re.search(pat, rpr)]

def replace(k, old, new, why="", evidence="", status="", log=True):
    """Replace `old` (exact, unique within item k's text) by `new`, across runs.
    The new text takes the formatting of the run where `old` starts."""
    x = item(k)
    segs = _segments(x)
    full = "".join(s[2] for s in segs)
    if full.count(old) != 1:
        sys.exit(f"[{k}] expected 1 occurrence of {old[:70]!r}, found {full.count(old)}")
    s = full.index(old)
    e = s + len(old)
    pos, new_texts = 0, []
    for a, b, t in segs:
        lo, hi = pos, pos + len(t)
        if hi <= s or lo >= e:
            new_texts.append(t)
        else:
            keep_left = t[:max(0, s - lo)] if lo < s else ""
            keep_right = t[e - lo:] if hi > e else ""
            insert = new if lo <= s < hi or (s == hi and False) else ""
            new_texts.append(keep_left + insert + keep_right)
        pos = hi
    first = next(i for i, (a, b, t) in enumerate(segs) if sum(len(z[2]) for z in segs[:i + 1]) > s)
    last = next(i for i, (a, b, t) in enumerate(segs) if sum(len(z[2]) for z in segs[:i + 1]) >= e)
    if "<m:oMath" in x[segs[first][1]:segs[last][0]]:
        sys.exit(f"[{k}] replacement would cross an equation")
    if new and new not in "".join(new_texts):
        sys.exit(f"[{k}] new text was not placed")
    out, cursor = [], 0
    for (a, b, _), t in zip(segs, new_texts):
        out.append(x[cursor:a])
        out.append(_wt(t))
        cursor = b
    out.append(x[cursor:])
    set_item(k, "".join(out))
    fmt = _run_fmt(x, segs[first][0])
    if log:
        changes.append({"item": k, "kind": "replace", "old": old, "new": new, "why": why,
                        "evidence": evidence, "status": status, "fmt": fmt})
    return fmt


def replace_parts(k, pairs, why, evidence, status):
    """Contiguous replacements in one paragraph, logged as ONE change. Used where
    a lead phrase is bold and the rest is not: each part keeps its own run's
    formatting (bold lead phrase -> bold, remainder -> regular)."""
    fmts = [replace(k, o, n, log=False) for o, n in pairs]
    changes.append({"item": k, "kind": "replace", "old": "".join(o for o, _ in pairs),
                    "new": "".join(n for _, n in pairs), "why": why, "evidence": evidence,
                    "status": status, "fmt": [], "part_fmt": fmts})


def append(k, extra, why, evidence, status):
    x = item(k)
    segs = _segments(x)
    a, b, t = segs[-1]
    if "<m:oMath" in x[b:] or "<w:drawing" in x[b:]:
        sys.exit(f"[{k}] an equation or drawing follows the last text run; append would misplace text")
    set_item(k, x[:a] + _wt(t + extra) + x[b:])
    changes.append({"item": k, "kind": "append", "old": "", "new": extra.strip(), "why": why,
                    "evidence": evidence, "status": status, "fmt": _run_fmt(x, a)})


def insert_after(k, template_k, new_text, why, evidence, status):
    """New body paragraph after item k, formatted like item template_k (a plain paragraph)."""
    tpl = item(template_k)
    if "<m:oMath" in tpl or "<w:drawing" in tpl:
        sys.exit(f"template {template_k} is not a plain paragraph")
    runs = list(re.finditer(r"<w:r[ >].*?</w:r>", tpl, flags=re.S))
    runs = [r for r in runs if WT.search(r.group(0))]
    first = runs[0].group(0)
    new_run = WT.sub("", first).replace("</w:r>", _wt(new_text) + "</w:r>")
    p = tpl[:runs[0].start()] + new_run + tpl[runs[-1].end():]
    p = re.sub(r' w14:paraId="[^"]*"| w14:textId="[^"]*"| w:rsid\w*="[^"]*"', "", p)
    p = re.sub(r"<w:bookmarkStart [^>]*/>|<w:bookmarkEnd [^>]*/>|<w:commentRangeStart [^>]*/>"
               r"|<w:commentRangeEnd [^>]*/>|<w:proofErr [^>]*/>", "", p)
    if "commentReference" in p or "<w:numPr>" in p:
        sys.exit(f"template {template_k} carries a comment or list numbering")
    inserted.setdefault(k, []).append(p)
    changes.append({"item": k, "kind": "insert after", "old": "", "new": new_text, "why": why,
                    "evidence": evidence, "status": status, "fmt": _run_fmt(new_run, len(new_run) - 6)})


E_CFG = "config.yaml (use_upper_bound_risk/use_anomaly_bypass false); results/tuning/v4/meta.json"
E_E2E = "results/recovery/docker_e2e.json (real Docker: checks A-E, D = routing)"
E_DELTA = ("results/recovery/forecast_metrics/v4_tuned_delta/table_ii.csv; "
           "results/recovery/replay_floor30_nofloor/v4_tuned_delta/summary.csv")

# ------------------------------------------------------------------ abstract
replace(4, "Prediction uncertainty and anomalous workload behaviour are incorporated into the scaling "
           "decision process, enabling the system to distinguish between expected workload changes and "
           "potentially unreliable predictions.",
        "Prediction uncertainty (Monte Carlo dropout with a conformally calibrated upper bound) and a "
        "rolling z-score anomaly signal are computed for every forecast and were evaluated as decision "
        "triggers; tuning on a held-out validation period disabled both triggers in the final "
        "configuration, which scales on the forecast mean and blocks scale-downs while the current load "
        "is high.",
        "Uncertainty and anomalies do not drive decisions in the final configuration.", E_CFG, "CONTRADICTED")
replace(4, "Scaling decisions are executed through a container-based actuator, while observed application "
           "and resource behaviour is continuously fed back into the monitoring loop. The resulting "
           "closed-loop architecture integrates forecasting, uncertainty handling, anomaly awareness, and "
           "feedback-driven control within a unified auto-scaling pipeline.",
        "Scaling decisions are executed by a Docker actuator that starts and stops health-checked worker "
        "containers, and every decision uses the newest measurements. The prototype has no load balancer, "
        "so the worker containers do not serve requests and the effect of scaling on the measured load is "
        "modelled in the synthetic data rather than observed.",
        "Workers receive no traffic; scaling has no observable effect on the measured load.", E_E2E,
        "VERIFIED WITH LIMITATIONS")
replace(4, "while using 55% fewer replicas than the initial configuration.",
        "while using 55% fewer replicas than the initial configuration. These are offline results with "
        "the forecast as produced by the model; the live prototype also re-anchors each forecast on the "
        "measured CPU, which in the same replay anticipates 32 of the 36 spikes with 4.3 false scale-ups "
        "per day.",
        "The live default forecasting mode was not the evaluated one; measured on the same protocol.",
        E_DELTA, "VERIFIED WITH LIMITATIONS")

# ------------------------------------------------------------------ introduction
replace(10, "a `complete scaling strategy", "a complete scaling strategy", "Typo.", "-", "n/a (editorial)")
replace(11, "while the decision layer considers prediction reliability and anomalous workload conditions "
            "before initiating scaling actions.",
        "while the decision layer can take the calibrated uncertainty of the forecast and an anomaly "
        "signal into account; for the evaluated workloads, tuning on a validation period selected scaling on "
        "the forecast mean, with scale-downs blocked while the current load is high.",
        "Both triggers are disabled in the final configuration.", E_CFG, "CONTRADICTED")
replace(11, "Scaling actions are executed in a containerized environment, with the resulting application "
            "and resource behaviour continuously returned to the monitoring loop.",
        "Scaling actions start and stop worker containers in a Docker environment, and the monitoring "
        "loop re-reads the measured load before every decision.",
        "Scaling does not change the measured application behaviour (no routing).", E_E2E,
        "VERIFIED WITH LIMITATIONS")
replace_parts(14, [
    ("An uncertainty-aware decision mechanism", "An uncertainty-aware decision design"),
    (" that considers the reliability of predicted workload behaviour and anomalous conditions rather "
     "than treating forecasts as deterministic scaling commands.",
     " in which a conformally calibrated upper bound and an anomaly signal are available to the decision "
     "engine as optional triggers, together with a validation-based evaluation of when they help; for the "
     "evaluated workloads both triggers are disabled in the final configuration.")],
    "Contribution restated to what was implemented and found.", E_CFG, "CONTRADICTED")
replace_parts(16, [
    ("A feedback-driven scaling loop", "A closed monitoring–forecasting–decision–actuation loop"),
    (" in which observed application and resource behaviour is continuously incorporated into subsequent "
     "scaling decisions, enabling the system to adapt to changing workload conditions.",
     " in which every decision uses the newest measurements, and readings taken after a scale-up are "
     "counterfactually corrected before forecasting.")],
    "No adaptation mechanism beyond re-forecasting and the post-scaling correction exists.",
    "main.py run_real_loop; monitoring/collector.py is_post_scaling", "VERIFIED WITH LIMITATIONS")
replace_parts(17, [
    ("An experimental evaluation", "An offline evaluation"),
    (" of the framework using a synthetically generated workload dataset and a containerized "
     "cloud-application environment to examine prediction performance and the resulting scaling behaviour.",
     " of forecasting and decision quality on a synthetically generated workload dataset, and a functional "
     "verification of the container-based prototype (actuation, health checks, failure handling and "
     "request routing).")],
    "No scaling behaviour was measured in the container environment.", E_E2E, "VERIFIED WITH LIMITATIONS")

# ------------------------------------------------------------------ related work / gap
replace(35, "while incorporating predictive information, uncertainty, anomaly awareness, and observed "
            "system feedback into the scaling loop.",
        "while making predictive information, uncertainty and anomaly signals, and the observed system "
        "state available to the scaling loop.",
        "Uncertainty and anomaly signals are available but disabled as triggers.", E_CFG, "CONTRADICTED")
replace(39, "the framework uses the prediction as an input to a decision layer that considers prediction "
            "reliability and current system conditions. The resulting scaling action is then observed "
            "through the monitoring loop, allowing subsequent decisions to incorporate the actual "
            "behaviour of the application and infrastructure.",
        "the framework uses the prediction as an input to a decision layer that applies adaptive "
        "thresholds, a cooldown and the current system state, and that can optionally act on the "
        "forecast's uncertainty and on anomalies. The monitoring loop then continues to observe the "
        "application, so that subsequent decisions use the newest measurements.",
        "Describes the implemented decision layer.", E_CFG + "; decision/engine.py", "CONTRADICTED")

# ------------------------------------------------------------------ III. proposed system
replace(44, "The decision engine evaluates the forecast together with uncertainty, anomaly information, "
            "current utilization, and adaptive thresholds. The resulting decision is passed to the "
            "actuator, which modifies the number of application containers when scaling is required. The "
            "resulting system state is subsequently observed by the monitoring layer, completing the "
            "feedback loop.",
        "The decision engine compares the forecast with adaptive thresholds, subject to a cooldown and to "
        "the current utilization; uncertainty and anomaly information are available as optional triggers "
        "(Section III-D). The resulting decision is passed to the actuator, which starts or stops worker "
        "containers. The monitoring layer then takes the next measurement, which closes the loop.",
        "Describes the implemented pipeline.", E_CFG + "; " + E_E2E, "CONTRADICTED")
append(46, " In the prototype, the collector measures the application container only; the worker "
           "containers started by the actuator are not behind a load balancer and receive no requests "
           "(Section III-F).",
       "The figure's feedback arrow from the scaled containers is not what the prototype measures.",
       E_E2E + "; monitoring/collector.py CONTAINER_NAME", "VERIFIED WITH LIMITATIONS")
replace(57, "ProximaScale therefore incorporates prediction reliability and anomalous workload behaviour "
            "into the scaling decision process.",
        "ProximaScale therefore estimates the uncertainty of every forecast and flags anomalous readings, "
        "and the decision engine can use both as scaling triggers.",
        "Optional triggers, disabled in the final configuration.", E_CFG, "CONTRADICTED")
replace(58, "The decision layer evaluates the relationship between predicted and observed workload "
            "behaviour and identifies conditions in which the current workload deviates substantially "
            "from expected behaviour. Such deviations can indicate an anomalous workload or a situation in "
            "which the forecasting model may be less reliable.",
        "Uncertainty is represented by an upper bound on the forecast (Section V-A); when the "
        "corresponding option is enabled, the engine scales up as soon as this bound, rather than the "
        "forecast mean, exceeds the upper threshold. Anomalies are detected with a rolling z-score of the "
        "newest corrected CPU reading against the preceding readings of the window (Section V-B); when "
        "enabled, an anomaly triggers a scale-up that bypasses the cooldown.",
        "No predicted-vs-observed comparison exists; this is what the engine implements.",
        "decision/engine.py evaluate(); model/anomaly.py", "NOT VERIFIED")
replace(59, "Instead of treating every forecast as an unconditional instruction to scale, the framework "
            "uses this information to modulate the confidence placed in the prediction. This allows the "
            "system to distinguish between an expected increase in workload and a potentially unreliable "
            "or anomalous prediction, reducing the possibility of aggressive scaling based solely on an "
            "uncertain forecast.",
        "Both options were evaluated on the validation period: neither anticipated more spikes than "
        "scaling on the forecast mean, and both added false scale-ups or reversals (Section VII-C). They "
        "are therefore disabled in the final configuration: the bound and the anomaly flag are still "
        "computed and logged with every decision, but they do not trigger scaling.",
        "No confidence modulation is implemented.", E_CFG, "CONTRADICTED")
insert_after(63, 63,
             "In the implementation, the upper and lower thresholds are the mean plus and minus 1.5 "
             "standard deviations of the last 30 forecasts, kept at least 10 points apart and clamped to "
             "60–90% and 30–45% CPU, respectively; until ten forecasts are available, static thresholds "
             "of 75% and 30% apply. A scale-up is issued when the forecast exceeds the upper threshold and "
             "a scale-down when it falls below the lower threshold, at most once per 180 s cooldown and "
             "within 1 to 10 replicas. No scale-down is issued while the current CPU exceeds 75%, and a "
             "missing or non-finite forecast never triggers an action.",
             "States the implemented, validated decision rule.",
             "config.yaml; decision/adaptive_threshold.py; decision/engine.py; tests/test_recovery_audit.py",
             "VERIFIED")
append(66, " In the final configuration, the uncertainty and anomaly terms do not trigger actions "
           "(Section III-D).", "Conceptual formula vs final configuration.", E_CFG, "CONTRADICTED")
replace(71, "The actuator modifies the number of application containers according to the decision "
            "produced by the control layer. This provides a practical execution environment in which the "
            "effect of predictive decisions can be observed directly through changes in application and "
            "resource behaviour.",
        "The actuator starts and stops worker containers from the application image through the Docker "
        "API. Workers are labelled, health-checked and bounded by the configured minimum and maximum "
        "counts, and the replica count is always read back from Docker; a failed Docker call is reported "
        "as an error and does not start a cooldown. The prototype does not include a load balancer: in a "
        "measured test, all 40 requests sent to the application were served by the application container "
        "and none by a worker. Added workers therefore neither reduce the measured load nor add serving "
        "capacity, and the actuator demonstrates the control path from decision to container lifecycle "
        "rather than throughput or latency gains.",
        "The effect of decisions is not observable through application behaviour.", E_E2E, "CONTRADICTED")
replace(77, "This feedback mechanism prevents the system from operating solely on open-loop predictions. "
            "For example, a predicted workload increase may trigger a scale-up action, but the subsequent "
            "observed resource and request behaviour provides evidence of whether the workload actually "
            "increased and whether the resulting resource allocation was appropriate.",
        "Because every forecast is recomputed from the newest measurements, a scale-up triggered by a "
        "forecast that does not materialize is followed by lower forecasts and, once they fall below the "
        "lower threshold and the cooldown has expired, by a scale-down. Readings taken within the cooldown after a scale-up are flagged and counterfactually "
        "corrected (Section V-C), so that a load reduction caused by added capacity is not mistaken for "
        "reduced demand. The loop does not retrain or otherwise update the forecasting model online.",
        "No mechanism evaluates whether an allocation was appropriate; no online learning.",
        "main.py; monitoring/collector.py; model/predict.py", "NOT VERIFIED")
replace(78, "Consequently, ProximaScale combines the anticipatory capability of predictive forecasting "
            "with the corrective capability of runtime feedback. This integration forms the basis of the "
            "proposed feedback-driven auto-scaling framework.",
        "In the present prototype the added workers receive no traffic, so a scale-up does not change the "
        "measured load: the post-scaling correction is exercised on the synthetic data, where this effect "
        "is simulated, but not on live measurements.",
        "Corrective feedback is not observable without traffic distribution.", E_E2E, "CONTRADICTED")
replace(80, "The prediction is then evaluated together with uncertainty, anomaly information, and the "
            "current resource state.",
        "The prediction is then evaluated against the adaptive thresholds and the current resource state.",
        "Final configuration.", E_CFG, "CONTRADICTED")
replace(81, "the actuator increases the available application capacity",
        "the actuator starts an additional worker container",
        "Workers do not add serving capacity.", E_E2E, "CONTRADICTED")
replace(81, "the system can reduce the allocated capacity", "the system stops a worker container",
        "Workers do not add serving capacity.", E_E2E, "CONTRADICTED")
insert_after(82, 82,
             "Two aspects of live operation differ from the evaluated configuration. After start-up, the "
             "loop takes no decision until ten readings exist (five minutes at 30 s), and until thirty "
             "readings exist (fifteen minutes) the forecast is served by the ten-reading model of the "
             "initial design; the final model takes over afterwards. In addition, every live forecast is "
             "re-anchored on the measured CPU: the difference between the newest reading and the model's "
             "estimate of the current level (Prophet's value now plus the predicted residual of the next "
             "step) is added to the forecast, and changes of this offset smaller than one percentage point "
             "are ignored. Section VII-C reports the effect of this re-anchoring on the test period.",
             "Undocumented live behaviour.", "main.py run_real_loop; model/predict.py _apply_live_calibration",
             "VERIFIED")

# ------------------------------------------------------------------ IV / V model, uncertainty
append(106, " In the final configuration, the residuals of the next three steps are the LSTM's training "
            "target, while its inputs are the corrected CPU, memory utilization, request rate and the two "
            "Prophet channels over the window (Section IV-A), not the residual sequence itself.",
       "Fig. 2 and this section suggested the residual sequence is the LSTM input.",
       "model/saved/proximascale_v4/config.json; model/forecaster.py window_inputs", "VERIFIED")
append(129, " The figure depicts a ten-observation, three-feature window; in the final configuration the "
            "LSTM receives thirty observations of five channels (corrected CPU, memory, request rate, and "
            "Prophet's value at each reading and 90 s later) and is trained to predict the Prophet "
            "residuals of the next three steps.",
       "Figure shows the initial design.", "model/saved/proximascale_v4/config.json", "CONTRADICTED")
append(145, " This is an empirical calibration: the exchangeability assumption behind conformal coverage "
            "guarantees does not hold for time series, so no coverage guarantee is claimed. Coverage is "
            "also lower where it matters most: 80% when the actual CPU exceeds 75%, and 0% for the 108 test "
            "rows on the rising edge of a spike.",
       "No unsupported guarantee; regime coverage.", "results/recovery/coverage_by_regime.csv",
       "VERIFIED WITH LIMITATIONS")
append(146, " The figure shows a single network and the original bound μ + 2σ; the final configuration "
            "pools ten passes from each of three networks and replaces μ + 2σ by the calibrated bound "
            "described above.",
       "Figure shows the initial design.", "model/forecaster.py; model/saved/proximascale_v4/config.json",
       "CONTRADICTED")
append(154, " On the test period this detector flags all 36 spikes, but at their onset rather than before "
            "it, and raises about 84 false flags per day (precision 0.17).",
       "Measured detector behaviour.", "results/forecast_metrics/v4_tuned/anomaly_sweep.csv (decision-time, z 2.5)",
       "VERIFIED")
replace(157, "applies a counterfactual correction to measurements collected after scaling actions.",
        "applies a counterfactual correction to measurements collected after scale-up actions.",
        "Training-data semantics; the live flag was fixed to match (R6).",
        "model/generate_realistic_data.py; monitoring/collector.py is_post_scaling", "VERIFIED")
cf_text = ("The pre-scaling baseline is the last reading before the flagged readings, held constant. In "
           "the synthetic data, the effect of scaling is simulated by reducing the CPU to 80% of its "
           "underlying level for ten readings after each spike. In the prototype, readings within the "
           "cooldown after a scale-up are flagged; because the added workers receive no traffic, the "
           "correction is applied there to readings that scaling did not change. On the 360 post-scaling "
           "test rows, the configured weights reconstruct the simulated underlying load less closely than "
           "a weight of 0.2 on the observation (RMSE 4.43 against 3.27); the weights were not changed, "
           "because this comparison uses the test period and a change would require retraining.")
if CF_SENTENCE:
    cf_text += " " + CF_SENTENCE
insert_after(164, 164, cf_text, "Implementation facts and measured sensitivity.",
             "model/counterfactual.py; model/generate_realistic_data.py; "
             "results/forecast_metrics/v4_tuned/alpha_sweep.csv; results/recovery/eval_dump/v4_cf_off",
             "VERIFIED WITH LIMITATIONS")
append(165, " Conceptual: the drop after scaling is simulated in the synthetic data; in the prototype the "
            "workers receive no traffic and the measured CPU does not drop.",
       "Figure vs prototype.", E_E2E, "VERIFIED WITH LIMITATIONS")

# ------------------------------------------------------------------ VI setup
append(168, " The prototype runs the application in a single container on one Docker host; worker "
            "containers started by the actuator are not behind a load balancer (Section III-F).",
       "Environment description.", E_E2E, "VERIFIED")
replace(194, "with the forecasts as input.",
        "with the forecasts as input, using the unmodified engine with a simulated clock and replica "
        "counter (no containers are started).",
        "The replay is a simulation.", "model/decision_replay.py", "VERIFIED")
replace(194, "false scale-ups (scale-ups not followed by a spike)",
        "false scale-ups (scale-ups after which the CPU stays at or below 75% for the next five minutes)",
        "Exact metric definition.", "model/decision_replay.py METRICS", "VERIFIED")

# ------------------------------------------------------------------ VII results
replace(199, "57.5 s", "56.8 s",
        "Initial-design lead was a single-seed value; all other entries are 5-seed means.",
        "results/forecast_metrics/baseline/table_ii.csv (lead_mean_s 56.83)", "CONTRADICTED")
replace(202, "compared with 57.5 s for the initial design (53.3 s when retrained under the fair protocol)",
        "compared with 56.8 s for the initial design (53.3 s for a three-seed ensemble of the initial "
        "design retrained under the fair protocol)",
        "Initial design: 57.5 s was Monte Carlo seed 0; the final model's 58.2 s is the five-seed mean, so "
        "the five-seed mean is used. The 53.3 s value is a different model (the fair-protocol three-seed "
        "ensemble from the model search); it is kept and labelled. The single fair model under the Table II "
        "protocol gives 55.7 s.",
        "results/forecast_metrics/baseline/table_ii.csv; results/forecast_metrics/baseline/events_per_seed.csv "
        "(seed 0: 57.5 s); results/variants/summary.csv (hybrid+ens MC mean 53.3 s); "
        "results/forecast_metrics/fair/table_ii.csv (55.7 s)", "CONTRADICTED")
replace(202, "(0 per day, against 0.48 for the initial design)", "(0 per day, against 0.58 for the initial design)",
        "Same protocol as the final model.", "results/forecast_metrics/baseline/table_ii.csv", "CONTRADICTED")
append(202, " All ProximaScale values in Table II are means over five Monte Carlo seeds.",
       "Protocol statement.", "results/eval_dump/v4_tuned/meta.json", "VERIFIED")
append(207, " On the validation period, the reactive floor lowered the anticipated spikes from 14 to 10 of "
            "14 and raised false scale-ups from 0 to 3.6 per day, and lowering the adaptive scale-down "
            "floor from 30% to 15% reduced the anticipated spikes to 9 of 14 and raised the mean replica count from 3.3 to "
            "6.5.",
       "Validation evidence for the final configuration.", "results/recovery/validation_floor_lower.csv",
       "VERIFIED")
insert_after(207, 207,
             "The live prototype re-anchors every forecast on the measured CPU (Section III-H). Applied "
             "with the same rule to the same test forecasts, this raises the RMSE from 4.35 to 5.56 and "
             "the MAE from 2.68 to 3.68, and the forecast crosses 75% ahead of the actual load for only "
             "about 3 of the 36 spikes (mean lead 2.5 s). The cause is the estimate of the current level: "
             "it uses the model's one-step-ahead forecast, which on a rising edge already contains the "
             "predicted rise. Sixty seconds before a crossing, this estimate averages 68% CPU against a "
             "measured 50%, so the offset of about −18 points lowers the 90 s forecast from 84% to 65% "
             "(Monte Carlo seed 0). With the tuned decision rules the replay then "
             "anticipates 32.2 of 36 spikes (mean of five Monte Carlo seeds), with 4.3 false scale-ups per "
             "day, 1.0 reversal and 2.19 replicas on average. This is fewer anticipated spikes than the "
             "univariate LSTM in the same replay (34, with 0.3 false scale-ups per day) and close to "
             "reactive scaling (26, with 4.3). The results above therefore describe the model as "
             "evaluated, not the default live mode, and the re-anchoring has not been validated.",
             "New measured result for the live mode.", E_DELTA, "VERIFIED")
replace(209, "and misses no spike onset, whereas a model of identical architecture",
        "and misses no spike onset, at the cost of up to 4.6 forecast false alarms per day, whereas a "
        "model of identical architecture",
        "Completeness.", "results/unseen/forecast.csv (shifted, v3 trained on both = v4)", "VERIFIED")
replace(209, "On the only real container trace available (121 readings of a mostly idle container), all "
             "models perform poorly (RMSE of about 36, against 22.7 for persistence), because the trace "
             "lies far outside the synthetic training distribution.",
        "On the only real container trace available (121 readings of a mostly idle container, sampled "
        "every 63 s instead of 30 s, with gaps of up to 35 hours between sessions), the Prophet-based "
        "models, including the final configuration, obtain an RMSE of 36 to 40 over 79 windows, against "
        "22.7 for persistence and 27.4 for the univariate LSTM, mainly because Prophet's synthetic load level lies far above an idle "
        "container. On the 40 windows that do not span a gap, the final model's forecast is on average 22 "
        "points above the actual load (MAE 29.1 against 16.2 for persistence); re-anchoring on the "
        "measured CPU removes this offset (MAE 16.2) but adds nothing to persistence. With a single spike "
        "onset, the trace supports no conclusion about anticipation.",
        "Not all models scored ~36 (a non-Prophet LSTM scored 21.7); diagnosis added.",
        "results/unseen/forecast.csv; results/recovery/real_trace_diagnosis.csv", "CONTRADICTED")

# ------------------------------------------------------------------ VIII limitations
append(215, " On the synthetic post-scaling rows, a weight of 0.2 on the observation reconstructs the "
            "simulated load more closely than the configured 0.6 (Section V-C).",
       "Measured sensitivity.", "results/forecast_metrics/v4_tuned/alpha_sweep.csv", "VERIFIED")
insert_after(217, 217,
             "Sixth, the prototype has no load balancer. Worker containers do not receive requests, so "
             "scaling neither adds serving capacity nor changes the measured load, and no throughput or "
             "latency improvement is claimed. The feedback effect of scaling and the counterfactual "
             "correction are therefore exercised only on synthetic data.",
             "Missing limitation.", E_E2E, "VERIFIED")
insert_after(217, 217,
             "Seventh, the live prototype differs from the evaluated configuration in two respects: it "
             "re-anchors forecasts on the measured CPU, which reduces anticipation on the synthetic test "
             "period (Section VII-C), and it takes no decision during its first five minutes and uses the "
             "ten-reading model of the initial design until fifteen minutes after start-up. The forecasting model is trained offline and is not updated online.",
             "Missing limitation.", E_DELTA + "; main.py", "VERIFIED")

# ------------------------------------------------------------------ IX / X
replace(222, "indicating that a Prophet baseline combined with an LSTM residual model, given a longer history "
             "and Prophet's own forecast, provides a predictive signal before a workload change is reflected in "
             "the observed system state.",
        "indicating that a Prophet baseline combined with an LSTM residual model, given a longer history and "
        "Prophet's own forecast, extrapolates the beginning of a rise far enough to forecast the 75% crossing "
        "about a minute before it occurs. The signal appears only once the rise has begun: for windows ending "
        "90 s before a crossing, while the load is still at its base level, none of the 36 test spikes is "
        "forecast, whereas 60 s before the crossing 34 of them are.",
        "The forecast does not anticipate a spike before the load starts rising.",
        "results/recovery/lead_mechanism.csv (docs/recovery/scripts/lead_mechanism.py)", "CONTRADICTED")
replace(223, "made decisions worse because it interacted with the cooldown mechanism.",
        "made decisions worse on the validation period (10 instead of 14 anticipated spikes and 3.6 false "
        "scale-ups per day); the mechanism behind this, for example an interaction with the cooldown, was not "
        "isolated.",
        "Causal explanation not verified; effect measured on validation.",
        "results/recovery/validation_floor_lower.csv; results/tuning/v4/grid_validation.csv", "NOT VERIFIED")
replace(226, "A scaling action changes the resource state of the application, which subsequently affects "
             "the measurements supplied to the forecasting pipeline. Consequently, ProximaScale operates as "
             "a closed-loop process rather than as an isolated prediction model.",
        "In a deployment that distributes traffic across replicas, a scaling action changes the resource "
        "state of the application and therefore the measurements supplied to the forecasting pipeline, "
        "which is why ProximaScale is designed as a closed-loop process rather than as an isolated "
        "prediction model. In the present prototype this effect is simulated in the synthetic data but not "
        "observed live, because the worker containers receive no traffic.",
        "Effect not observable in the prototype.", E_E2E, "CONTRADICTED")
replace(231, "These results were obtained on synthetic data; on a small real trace the models do not "
             "transfer without retraining.",
        "These results were obtained offline on synthetic data with the forecast as produced by the model; "
        "the live prototype's re-anchored mode anticipates 32 of the 36 spikes in the same replay, its "
        "worker containers do not yet receive traffic, and on a small real trace the models do not "
        "transfer without retraining.",
        "Scope of the results.", E_DELTA + "; " + E_E2E, "VERIFIED WITH LIMITATIONS")
replace(232, "Future work will focus on collecting real application traffic to retrain and evaluate the "
             "models,",
        "Future work will focus on adding a load balancer so that worker containers serve traffic and the "
        "effect of scaling on the measured load can be observed, validating the live re-anchoring of "
        "forecasts on held-out data, collecting real application traffic to retrain and evaluate the "
        "models,",
        "Future work follows from the limitations.", "-", "n/a (editorial)")

# ------------------------------------------------------------------ references: [1] and [2] swapped
a, b = ITEM_POS[236], ITEM_POS[237]
if not (text(236).startswith("[1] P. B. Guruge") and text(237).startswith("[2] N.-M. Dang-Quang")):
    sys.exit("reference entries [1]/[2] not as expected")
parts[a], parts[b] = parts[b], parts[a]
replace(236, "[2] N.-M. Dang-Quang", "[1] N.-M. Dang-Quang",
        "In-text [1] cites Dang-Quang and Yoo and [2] cites Guruge and Priyadarshana; the list had them "
        "swapped. Numbering still does not follow the order of first citation ([3] and [4] are cited before [2]); left to the authors.", "paper text, Sections II-A, II-B, IV-C", "CONTRADICTED")
replace(237, "[1] P. B. Guruge", "[2] P. B. Guruge", "See above.", "-", "CONTRADICTED")

# ------------------------------------------------------------------ write
for k in sorted(inserted, reverse=True):
    pos = ITEM_POS[k]
    parts[pos] = parts[pos] + "".join(inserted[k])
new_xml = head + "".join(parts)
with zipfile.ZipFile(OUT, "w") as zout:
    for info in zin.infolist():
        data = new_xml.encode("utf-8") if info.filename == "word/document.xml" else zin.read(info.filename)
        zout.writestr(info, data, compress_type=info.compress_type)
json.dump(changes, open(LOG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"{len(changes)} changes -> {OUT}")
for c in changes:
    if c.get("fmt"):
        print(f"  FORMAT WARNING item {c['item']} ({c['kind']}): new text sits in a {'/'.join(c['fmt'])} run")
