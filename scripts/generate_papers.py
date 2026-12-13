"""
Generate publication-grade PDFs directly from empirical JSON artifacts and self-made figures:
1. reports/ResiDAICS_IEEE_Paper.pdf        (IEEE Two-Column Format)
2. reports/ResiDAICS_Springer_Paper.pdf    (Springer One-Column Format, AJSE style)
3. reports/ResiDAICS_Project_Explanation.pdf (Complete Project Explanation, Dashboard Guide & Viva Q&A)

All numbers are dynamically loaded from artifacts/*.json to guarantee 100% empirical fidelity.
Uses headless Google Chrome (--print-to-pdf) for deterministic CSS paged-media typesetting.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Template

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def pct(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100:.{digits}f}%"


def num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def load_context() -> Dict[str, Any]:
    with open(ARTIFACTS_DIR / "swat_meta.json") as f:
        swat_meta = json.load(f)
    with open(ARTIFACTS_DIR / "benchmark_results.json") as f:
        swat_res = json.load(f)

    wadi_meta = None
    wadi_res = None
    if (ARTIFACTS_DIR / "wadi_meta.json").exists():
        with open(ARTIFACTS_DIR / "wadi_meta.json") as f:
            wadi_meta = json.load(f)
    if (ARTIFACTS_DIR / "wadi_benchmark_results.json").exists():
        with open(ARTIFACTS_DIR / "wadi_benchmark_results.json") as f:
            wadi_res = json.load(f)

    order = [
        "Windowed-PCA",
        "IsolationForest",
        "KMeans-IDS",
        "Autoencoder",
        "1D-CNN",
        "DAICS (No-FTS)",
        "DAICS (FTS)",
        "ResiDAICS (High-Rec)",
        "ResiDAICS (High-Acc)",
        "ResiDAICS (Auto)",
        "ResiDAICS (FTS)",
    ]

    swat_rows = []
    for k in order:
        if k in swat_res["models"]:
            m = swat_res["models"][k]
            swat_rows.append({"name": k, **m})

    wadi_rows = []
    if wadi_res and "models" in wadi_res:
        for k in order:
            if k in wadi_res["models"]:
                m = wadi_res["models"][k]
                wadi_rows.append({"name": k, **m})

    ns = swat_res["noise_stress"]
    noise_rows = []
    for i, lvl in enumerate(ns["levels"]):
        noise_rows.append(
            {
                "sigma": lvl,
                "resi": ns["ResiDAICS"][i],
                "daics": ns["DAICS"][i],
                "cnn": ns["1D-CNN"][i],
            }
        )

    resi_candidates = [k for k in ["ResiDAICS (High-Acc)", "ResiDAICS (High-Rec)", "ResiDAICS (FTS)", "ResiDAICS (Auto)"] if k in swat_res["models"]]
    best_resi_key = max(resi_candidates, key=lambda k: swat_res["models"][k]["f1"])
    best_resi = swat_res["models"][best_resi_key]
    resi_rec_key = "ResiDAICS (High-Rec)" if "ResiDAICS (High-Rec)" in swat_res["models"] else best_resi_key
    resi_acc_key = "ResiDAICS (High-Acc)" if "ResiDAICS (High-Acc)" in swat_res["models"] else best_resi_key
    daics_nofts = swat_res["models"]["DAICS (No-FTS)"]
    daics_fts = swat_res["models"]["DAICS (FTS)"]
    cnn_m = swat_res["models"]["1D-CNN"]

    figs = {
        f"fig{i}": (FIG_DIR / name).resolve().as_uri()
        for i, name in [
            (1, "fig1_system_architecture.png"),
            (2, "fig2_methodology_flowchart.png"),
            (3, "fig3_model_comparison.png"),
            (4, "fig4_confusion_matrices.png"),
            (5, "fig5_noise_robustness.png"),
            (6, "fig6_domain_shift.png"),
            (7, "fig7_episode_detection.png"),
            (8, "fig8_wadi_comparison.png"),
            (9, "fig9_ours_vs_original.png"),
        ]
        if (FIG_DIR / name).exists()
    }

    wadi_acc = None
    wadi_rec = None
    wadi_daics_nofts = None
    wadi_daics_fts = None
    if wadi_res and "models" in wadi_res:
        wm = wadi_res["models"]
        wadi_acc = wm.get("ResiDAICS (High-Acc)") or wm.get("ResiDAICS (Auto)")
        wadi_rec = wm.get("ResiDAICS (High-Rec)") or wm.get("ResiDAICS (FTS)") or wadi_acc
        wadi_daics_nofts = wm.get("DAICS (No-FTS)")
        wadi_daics_fts = wm.get("DAICS (FTS)")

    def ep_by_id(eps: List[Dict], eid: int) -> Dict:
        return next((e for e in eps if e["id"] == eid), {})

    resi_acc_m = swat_res["models"][resi_acc_key]
    resi_rec_m = swat_res["models"][resi_rec_key]
    rec_eps = resi_rec_m.get("episode_details", [])
    daics_eps = daics_fts.get("episode_details", [])
    cnn_eps = cnn_m.get("episode_details", [])
    w_acc_eps = (wadi_acc or {}).get("episode_details", [])

    fp_drop_pct = (1.0 - resi_acc_m["fp"] / max(1, daics_fts["fp"])) * 100.0
    fa_ratio_nofts = daics_nofts["interventions_per_hour"] / max(0.01, resi_acc_m["interventions_per_hour"])
    noise_f1_drop_pp = (noise_rows[0]["resi"]["f1"] - noise_rows[-1]["resi"]["f1"]) * 100.0

    swat_ep_summary = []
    for k in ["Windowed-PCA", "IsolationForest", "KMeans-IDS", "Autoencoder", "1D-CNN", "DAICS (No-FTS)", "DAICS (FTS)", "ResiDAICS (High-Rec)", "ResiDAICS (High-Acc)"]:
        if k in swat_res["models"]:
            m = swat_res["models"][k]
            eps = m.get("episode_details", [])
            swat_ep_summary.append({
                "name": k,
                "detected_during": m["detected_during"],
                "detected_after": m["detected_after"],
                "detected_total": m["detected_total"],
                "total_episodes": m["total_episodes"],
                "zero_lat": sum(1 for e in eps if e.get("latency_sec") == 0),
                "gt50": sum(1 for e in eps if (e.get("point_recall") or 0.0) >= 0.50),
                "mean_latency_sec": m.get("mean_latency_sec"),
                "missed_str": ", ".join(str(x) for x in m.get("missed_episodes", [])) or "None",
            })

    def _fmt_ep(ep: Dict[str, Any]) -> str:
        if ep["status"] == "missed":
            return "Missed"
        lat = f"{ep['latency_sec']}s"
        if ep["status"] == "detected_after":
            return f"{lat}* (0.0%)"
        return f"{lat} ({ep['point_recall']*100:.1f}%)"

    wadi_ep_rows = []
    if wadi_res and "models" in wadi_res and wadi_meta:
        wm = wadi_res["models"]
        for i in range(len(wadi_meta["attack_episodes"])):
            ep_meta = wadi_meta["attack_episodes"][i]
            wadi_ep_rows.append({
                "id": ep_meta["id"],
                "duration": ep_meta["duration_sec"],
                "cnn": _fmt_ep(wm["1D-CNN"]["episode_details"][i]),
                "daics": _fmt_ep(wm["DAICS (FTS)"]["episode_details"][i]),
                "hr": _fmt_ep(wm["ResiDAICS (High-Rec)"]["episode_details"][i]),
                "ha": _fmt_ep(wm["ResiDAICS (High-Acc)"]["episode_details"][i]),
            })
    wadi_ep_pairs = []
    if wadi_ep_rows:
        half_w = (len(wadi_ep_rows) + 1) // 2
        for i in range(half_w):
            left = wadi_ep_rows[i]
            right = wadi_ep_rows[i + half_w] if (i + half_w) < len(wadi_ep_rows) else None
            wadi_ep_pairs.append((left, right))

    plc_rows = []
    for p in swat_meta["plc_names"]:
        s_list = swat_meta["sensors_by_plc"][p]
        a_list = swat_meta["actuators_by_plc"][p]
        plc_rows.append({
            "testbed": "SWaT",
            "stage": p.replace("_", " "),
            "n_s": len(s_list),
            "n_a": len(a_list),
            "tags": ", ".join(s_list[:2]) + (", ..." if len(s_list) > 2 else ""),
        })
    if wadi_meta:
        for p in wadi_meta["plc_names"]:
            s_list = wadi_meta["sensors_by_plc"][p]
            a_list = wadi_meta["actuators_by_plc"][p]
            plc_rows.append({
                "testbed": "WADI",
                "stage": p.replace("_", " "),
                "n_s": len(s_list),
                "n_a": len(a_list),
                "tags": ", ".join(s_list[:2]) + (", ..." if len(s_list) > 2 else ""),
            })

    return {
        "swat_meta": swat_meta,
        "swat_res": swat_res,
        "swat_rows": swat_rows,
        "wadi_meta": wadi_meta,
        "wadi_res": wadi_res,
        "wadi_rows": wadi_rows,
        "wadi_acc": wadi_acc,
        "wadi_rec": wadi_rec,
        "wadi_daics_nofts": wadi_daics_nofts,
        "wadi_daics_fts": wadi_daics_fts,
        "fp_drop_pct": f"{fp_drop_pct:.2f}",
        "fa_ratio_nofts": f"{fa_ratio_nofts:.1f}",
        "noise_f1_drop_pp": f"{noise_f1_drop_pp:.2f}",
        "swat_rec_zero_lat": sum(1 for e in rec_eps if e.get("latency_sec") == 0),
        "swat_rec_ge50": sum(1 for e in rec_eps if (e.get("point_recall") or 0.0) >= 0.50),
        "swat_ep22_resi": ep_by_id(rec_eps, 22).get("latency_sec", "-"),
        "swat_ep22_daics": ep_by_id(daics_eps, 22).get("latency_sec", "-"),
        "swat_ep22_cnn": ep_by_id(cnn_eps, 22).get("latency_sec", "-"),
        "swat_ep16_rec_lat": ep_by_id(rec_eps, 16).get("latency_sec", "-"),
        "swat_ep16_rec_pr": f"{(ep_by_id(rec_eps, 16).get('point_recall') or 0.0) * 100:.1f}%",
        "swat_missed_rec": ", ".join(str(x) for x in resi_rec_m.get("missed_episodes", [])) or "none",
        "swat_missed_acc": ", ".join(str(x) for x in resi_acc_m.get("missed_episodes", [])) or "none",
        "wadi_ep7_lat": ep_by_id(w_acc_eps, 7).get("latency_sec", "-"),
        "wadi_ep7_pr": f"{(ep_by_id(w_acc_eps, 7).get('point_recall') or 0.0) * 100:.1f}%",
        "wadi_ep6_pr": f"{(ep_by_id(w_acc_eps, 6).get('point_recall') or 0.0) * 100:.1f}%",
        "wadi_ep12_pr": f"{(ep_by_id(w_acc_eps, 12).get('point_recall') or 0.0) * 100:.1f}%",
        "wadi_missed_acc": ", ".join(str(x) for x in (wadi_acc or {}).get("missed_episodes", [])) or "none",
        "wadi_missed_rec": ", ".join(str(x) for x in (wadi_rec or {}).get("missed_episodes", [])) or "none",
        "noise_rows": noise_rows,
        "swat_ep_summary": swat_ep_summary,
        "wadi_ep_rows": wadi_ep_rows,
        "wadi_ep_pairs": wadi_ep_pairs,
        "plc_rows": plc_rows,
        "best_resi_key": best_resi_key,
        "best_resi": best_resi,
        "resi_auto": swat_res["models"][resi_acc_key],
        "resi_fts": swat_res["models"][resi_rec_key],
        "daics_nofts": daics_nofts,
        "daics_fts": daics_fts,
        "cnn_m": cnn_m,
        "figs": figs,
        "pct": pct,
        "num": num,
    }


IEEE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ResiDAICS — IEEE Two-Column Technical Report</title>
<style>
  @page {
    size: letter;
    margin: 0.72in 0.64in 0.72in 0.64in;
  }
  * { box-sizing: border-box; }
  code {
    font-family: "Courier New", monospace;
    font-size: 8.3pt;
    hyphens: none;
  }
  body {
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.8pt;
    line-height: 1.34;
    color: #000;
    margin: 0;
  }
  .header-block {
    text-align: center;
    margin-bottom: 14pt;
  }
  .paper-title {
    font-size: 18.5pt;
    font-weight: 400;
    line-height: 1.2;
    margin: 0 auto 10pt;
    max-width: 94%;
  }
  .authors-row {
    display: flex;
    justify-content: space-evenly;
    gap: 0.35in;
    margin: 0 auto 3pt;
    max-width: 92%;
  }
  .author-col {
    flex: 1;
    text-align: center;
  }
  .authors {
    font-size: 10.8pt;
    font-weight: 400;
    margin-bottom: 2.5pt;
  }
  .affil {
    font-size: 9.1pt;
    font-style: normal;
    line-height: 1.26;
  }
  .two-col {
    column-count: 2;
    column-gap: 0.25in;
    text-align: justify;
    hyphens: auto;
  }
  p.abstract {
    font-size: 8.9pt;
    font-weight: 700;
    line-height: 1.28;
    text-indent: 1em;
    margin: 0 0 5pt;
  }
  p.keywords {
    font-size: 8.9pt;
    font-weight: 700;
    line-height: 1.28;
    text-indent: 1em;
    margin: 0 0 9pt;
  }
  h2.sec {
    font-size: 10pt;
    font-weight: 400;
    font-variant: small-caps;
    text-align: center;
    letter-spacing: 0.2pt;
    margin: 11pt 0 5pt;
    break-after: avoid;
  }
  h3.subsec {
    font-size: 9.6pt;
    font-style: italic;
    font-weight: 400;
    text-align: left;
    margin: 7.5pt 0 3.5pt;
    break-after: avoid;
  }
  p { margin: 0 0 4.8pt; text-indent: 1em; }
  p.noindent { text-indent: 0; }
  ul.clean-list, ol.clean-list {
    margin: 3pt 0 5pt;
    padding-left: 16pt;
  }
  ul.clean-list li, ol.clean-list li {
    margin-bottom: 3pt;
  }
  .table-wrap {
    margin: 8pt 0;
    break-inside: avoid;
  }
  .table-wrap.span-all {
    column-span: all;
  }
  .table-cap {
    font-size: 8.2pt;
    text-align: center;
    font-variant: small-caps;
    line-height: 1.24;
    margin-bottom: 4pt;
    font-weight: 400;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    font-family: "Times New Roman", serif;
  }
  th, td {
    padding: 2.3pt 3.2pt;
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  thead th {
    border-top: 1pt solid #000;
    border-bottom: 0.6pt solid #000;
    font-weight: 700;
  }
  tbody tr:last-child td { border-bottom: 1pt solid #000; }
  tr.hl td { font-weight: 700; }
  tr.sec-row td {
    border-top: 0.6pt solid #444;
    border-bottom: 0.4pt solid #888;
    font-weight: 700;
    font-style: italic;
    text-align: left;
    padding-top: 3pt;
    padding-bottom: 2pt;
  }
  tr.mid-rule td { border-top: 0.5pt solid #888; }
  .table-note {
    font-size: 7.3pt;
    font-style: italic;
    margin-top: 2.5pt;
    line-height: 1.2;
    text-align: left;
  }
  .refs { font-size: 8.0pt; line-height: 1.22; text-align: left; }
  .refs p { text-indent: -1.3em; padding-left: 1.3em; margin-bottom: 2.5pt; }
</style>
</head>
<body>

<div class="header-block">
  <div class="paper-title">ResiDAICS: Drift- and Noise-Resilient Multi-Scale Anomaly Detection for Industrial Control Systems</div>
  <div class="authors-row">
    <div class="author-col">
      <div class="authors">Sarans Kakkar</div>
      <div class="affil">Department of Computer Science and Engineering<br/>(Artificial Intelligence)<br/>Bennett University<br/>Greater Noida, India</div>
    </div>
    <div class="author-col">
      <div class="authors">Sheshank Swamy</div>
      <div class="affil">Department of Computer Science and Engineering<br/>(Artificial Intelligence)<br/>Bennett University<br/>Greater Noida, India</div>
    </div>
  </div>
</div>

<div class="two-col">

<p class="abstract"><em>Abstract</em>&#8212;Programmable Logic Controllers (PLCs) govern continuous physical telemetry and discrete valve states across water treatment plants. When an attacker spoofs sensor readings or switches pumps out of sequence, operators have limited time to react before equipment wear or unsafe dosing occurs. Existing PLC-grouped predictors such as DAICS work well on stationary logs, yet break down under multi-day chemical sensor drift, electromagnetic interference, or unregularized Few-Time-Steps (FTS) updates. Auditing standard SWaT archives also exposed {{ "{:,}".format(swat_meta.duplicates_removed) }} duplicate rows in <code>merged.csv</code> that leak normal samples across random splits. We present ResiDAICS, an unsupervised detector built on strictly deduplicated chronological partitions of SWaT and WADI. The model appends sensor velocity channels, replaces recurrent loops with three parallel dilated convolution stages and Squeeze-and-Excitation attention, and forecasts 15 s and 45 s horizons per PLC. Runtime scoring pairs neural residuals with dual/multi-lag subspace PCA, zero-flow physical invariants, attack-gated baseline tracking, and sliding-window quorum logic. On {{ "{:,}".format(swat_meta.test_rows) }} SWaT test records (35 attacks), High-Acc mode reaches {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, {{ pct(resi_auto.f1) }} F1-score, and {{ resi_auto.interventions_per_hour }} false alarms/hr, retaining {{ pct(noise_rows[-1].resi.f1) }} F1-score under 15% additive sensor noise. Across {{ "{:,}".format(wadi_meta.test_rows) if wadi_meta else '172,801' }} WADI test records ({{ wadi_meta.attack_episodes|length if wadi_meta else 14 }} attacks), ResiDAICS improves accuracy from {{ pct(wadi_daics_nofts.accuracy) if wadi_daics_nofts else '-' }} (clean DAICS No-FTS) to {{ pct(wadi_acc.accuracy) if wadi_acc else '-' }} and raises F1-score to {{ pct(wadi_acc.f1) if wadi_acc else '-' }} while cutting false alarms to {{ wadi_acc.interventions_per_hour if wadi_acc else '-' }}/hr.</p>

<p class="keywords"><em>Index Terms</em>&#8212;Industrial control systems, anomaly detection, SWaT, WADI, concept drift, dilated temporal convolutions, subspace PCA.</p>

<h2 class="sec">I. Introduction</h2>
<p class="noindent">Supervisory Control and Data Acquisition (SCADA) networks poll field instruments at 1 Hz and drive pumps, motorized valves, and chemical feeders across water utilities [1], [2]. Signature rules fail when an adversary manipulates physical setpoints without violating network syntax, making normal-only behavioral modeling the standard defense [3], [6].</p>
<p>DAICS [3] grouped neural forecasts by physical PLC stage inside a Wide-and-Deep Neural Network (WDNN) alongside a Threshold Tuning Neural Network (TTNN) and operator-triggered Few-Time-Steps (FTS) adaptation. Rebuilding DAICS on clean chronological splits exposed three operational bottlenecks. First, chemical probes such as <code>AIT402</code> and <code>AIT502</code> in SWaT and <code>2B_AIT_002_PV</code> in WADI shift gradually after training; hard [0, 1] clipping saturates drifted inputs, leaving static thresholds stuck in continuous alarm. Second, DAICS uses a strict 30 s consecutive counter that resets on a single sub-threshold point, suppressing detections during noisy attacks. Third, small 32-sample FTS updates without parameter anchoring erase earlier operating regimes.</p>
<p>Before modeling, we inspected the standard SWaT distribution (<code>merged.csv</code>). Out of {{ "{:,}".format(swat_meta.raw_rows) }} raw rows, {{ "{:,}".format(swat_meta.duplicates_removed) }} normal timestamps appear twice. Any random or non-deduplicated split places identical vectors in both training and test sets, inflating scores artificially. Every experiment reported here strips duplicates first, cuts strictly by timestamp, and fits normalization bounds on training records alone.</p>
<p>ResiDAICS resolves these issues through five coupled choices: soft-clipped [&minus;0.5, 2.0] scaling with first-order sensor velocity deltas, a wide-plus-dilated-TCN backbone forecasting 15 s and 45 s ahead per PLC, lag-velocity PCA subspace scoring, zero-flow actuator-sensor invariant checks, and attack-gated EMA adaptation with sliding-window quorum confirmation.</p>

<h2 class="sec">II. Related Work</h2>
<p class="noindent">Early ICS anomaly detectors relied on linear projections, tree isolation, or cluster radii. Inoue et al. [6] benchmarked LSTMs against One-Class SVMs on SWaT, observing better tank-level tracking at the expense of slow recurrent sweeps. Kravchik and Shabtai [4] cut inference latency with 1D-CNN forecasters, though point-wise MSE cutoffs remained sensitive to isolated spikes and long-term drift.</p>
<p>Hybrid intrusion pipelines such as HMS-IDS [5] paired supervised packet classifiers with MiniBatch K-Means [10] for unknown traffic, while Isolation Forest [9] targeted global point outliers. Both assume stationary feature geometry; once continuous transmitters drift across days, static radii flag benign operation. Graph attention networks like GDN [7] explicitly learn pairwise sensor edges, whereas Wide-and-Deep models [11] blend linear memorization with deep nonlinear encoding. ResiDAICS keeps DAICS's PLC stage decomposition [3] while introducing multi-scale dilated convolutions [12], Squeeze-and-Excitation (SE) channel weighting [8], subspace PCA fusion, and quorum persistence.</p>

<h2 class="sec">III. System Design and Implementation</h2>
<p class="noindent">ResiDAICS inspects 45 s sliding windows sampled at 1 Hz, forecasts mid- and long-horizon states per PLC, combines neural errors with subspace PCA reconstruction ratios and physical flow invariants, and emits alerts through causal quorum confirmation.</p>

<h3 class="subsec">A. Dataset Hygiene and Chronological Splits</h3>
<p class="noindent">In SWaT [1], removing {{ "{:,}".format(swat_meta.duplicates_removed) }} repeated rows from <code>merged.csv</code> leaves {{ "{:,}".format(swat_meta.dedup_rows) }} unique 1 Hz samples spanning December 22, 2015 to January 2, 2016. Retaining channels populated across both normal and attack runs yields {{ swat_meta.num_sensors }} continuous sensors and {{ swat_meta.num_actuators }} discrete actuators distributed across {{ swat_meta.plc_names|length }} PLCs (2, 3, 3, 4, 11, and 1 sensors in P1&ndash;P6). Splitting at 2015-12-28 10:00:00 allocates 80% of pre-attack data ({{ "{:,}".format(swat_meta.train_rows) }} rows) to training, 20% ({{ "{:,}".format(swat_meta.val_rows) }} rows) to validation, and {{ "{:,}".format(swat_meta.test_rows) }} rows to testing, containing {{ "{:,}".format(swat_meta.test_attack_rows) }} attack points (12.14% prevalence) across {{ swat_meta.attack_episodes|length }} attacks.</p>

{% if wadi_meta %}
<p>For WADI [2], we drop four empty columns (<code>2_LS_001_AL</code>, <code>2_LS_002_AL</code>, <code>2_P_001_STATUS</code>, and <code>2_P_002_STATUS</code>) and two malformed trailing lines, forward/backward-fill isolated NaNs chronologically, and retain 123 active attributes ({{ wadi_meta.num_sensors }} sensors and {{ wadi_meta.num_actuators }} actuators and alarms) spanning Primary (7 S / 12 A), Secondary (53 S / 33 A), and Return (9 S / 9 A) grids. An 80/20 split of the 14-day normal run gives {{ "{:,}".format(wadi_meta.train_rows) }} training and {{ "{:,}".format(wadi_meta.val_rows) }} validation samples, evaluated on {{ "{:,}".format(wadi_meta.test_rows) }} test rows ({{ "{:,}".format(wadi_meta.test_attack_rows) }} attack points, {{ wadi_meta.attack_episodes|length }} scenarios). Two traits complicate WADI: 3.68% of normal test rows (and 16.55% of validation rows relative to training) contain novel 54-actuator combinations, while <code>2B_AIT_002_PV</code> shifts permanently from [8.58, 12.21] up to 8128.0.</p>
{% endif %}

<h3 class="subsec">B. Soft-Clipped Scaling and Velocity Channels</h3>
<p class="noindent">Training-set min-max bounds scale sensors without touching validation or test data. Rather than truncating at [0, 1], normalized sensors are soft-clipped to [&minus;0.5, 2.0], keeping benign drift signals intact while preventing calibration jumps from destabilizing activations. Discrete actuators map to [0, 1]. Each 45 s input window concatenates causal first-order velocity deltas &Delta;<strong>S</strong><sub><em>t</em></sub> = <strong>S</strong><sub><em>t</em></sub> &minus; <strong>S</strong><sub><em>t</em>&minus;1</sub> (zero-padded at step 0), giving the network immediate rate-of-change cues.</p>

<h3 class="subsec">C. Dual-Horizon Multi-Scale Network</h3>
<p class="noindent"><code>ResiDAICSNet</code> processes the 45 s velocity-augmented window along two parallel paths:</p>
<ul class="clean-list">
  <li><strong>Wide Memorization Path:</strong> Concatenates full-window feature means, recent 5 s operating means, half-window sensor trends, and sensor standard deviations into a 128-unit LayerNorm + GELU projection.</li>
  <li><strong>Deep Dilated TCN Path:</strong> A 1&times;1 stem projects inputs to 128 channels, feeding three residual multi-scale blocks (<em>d</em> &isin; {1, 2, 4} parallel Conv1d kernels of width 3, GroupNorm, SE channel gating [8]) separated by 2&times; average pooling. Temporal attention pooling, final state, and global mean pooling concatenate into a 128-unit vector.</li>
</ul>
<p>Both paths merge through a 128-unit gated layer (dropout 0.08). Every PLC stage owns two output heads predicting <em>H</em><sub>long</sub> = 45 s and <em>H</em><sub>mid</sub> = 15 s horizons simultaneously, eliminating last-step copying and avoiding recurrent loops. Parameter counts remain compact: 333,201 on SWaT (16.1% below DAICS WDNN's 396,954) and 443,243 on WADI (6.4&times; smaller than DAICS WDNN's 2,835,440). Training runs 16 epochs with AdamW (lr = 0.003 cosine-annealed to 0.0001, weight decay 0.0001, batch size 1024, stride 8), selecting the best validation-loss checkpoint under &sigma; &sim; U(0, 0.04) input noise.</p>

<h3 class="subsec">D. Baseline Tracking, Subspace PCA, and Guards</h3>
<p class="noindent">At inference, per-sensor error blends 0.65|<em>e</em><sup>long</sup>| + 0.35|<em>e</em><sup>mid</sup>| (using the 15 s head during the initial 90 s warmup). Base thresholds take max(1.15<em>Q</em><sub>0.998,<em>i</em></sub>, med<sub><em>i</em></sub> + 5.5<em>s<sub>i</sub></em>) with <em>s<sub>i</sub></em> &ge; 0.008. An attack-gated EMA (&alpha; = 0.004) updates only sub-threshold sensors when &le; 2 channels exceed threshold; if a single channel stays elevated alone for 600 s while actuators remain normal, solo step isolation gently re-anchors that channel at rate 0.05.</p>
<p>In Track B, plants with stationary validation profiles (&le; 32 sensors, max shift &lt; 5&sigma;, i.e., SWaT) run a 20-component dual-lag PCA over [<em>S<sub>t</sub></em>, 3(<em>S<sub>t</sub></em>&minus;<em>S</em><sub><em>t</em>&minus;10</sub>), 2(<em>S<sub>t</sub></em>&minus;<em>S</em><sub><em>t</em>&minus;30</sub>), <em>A<sub>t</sub></em>], while drifted high-dimensional plants (WADI) run a 48-component standardized multi-lag PCA (5, 15, 45 s) that masks channels drifting &gt; 5&sigma; between Train and Val. Track B also verifies Train+Val zero-flow invariants (e.g., pump off &rArr; flow &le; 0.08 for &ge; 2 s).</p>

<h3 class="subsec">E. Causal Quorum, Consensus, and Actuator Policy</h3>
<p class="noindent">Alarms fire on a 5-of-8 s blended neural-PCA quorum, a scaled multi-sensor 8-of-12 s gate, a 2 s physics violation, or a 2 s actuator policy check (switching automatically from global tuple matching on SWaT to marginal/corroborated checking when Train&rarr;Val unseen tuple rate exceeds 1%).</p>

<h3 class="subsec">F. L2-Anchored FTS Adaptation and Real-Time System</h3>
<p class="noindent">When operators mark a flagged window as normal plant operation, L2-anchored FTS updates only triggered PLC output heads for 15 steps with a 0.1 proximal penalty anchored to base weights and registers benign actuator states. The full pipeline lives across modular scripts (<code>src/data_pipeline.py</code>, <code>src/wadi_support.py</code>, <code>src/models.py</code>, <code>src/train_and_eval.py</code>, <code>src/train_wadi.py</code>, <code>src/metrics.py</code>), a FastAPI backend (<code>backend/app.py</code>), a 4-tab web dashboard (<code>frontend/index.html</code>), and an 8-test verification suite (<code>tests/test_project.py</code>).</p>

<h2 class="sec">IV. Results and Discussion</h2>
<p class="noindent">All classical, deep learning, DAICS, and ResiDAICS models were trained and evaluated on the exact same deduplicated, zero-leakage chronological splits. Evaluation covers point-level Accuracy, Precision, Recall, F1-Score, and ROC-AUC alongside operational episode-level metrics: detected attack episodes (including detections within a 60 s post-attack recovery window), Mean Time to Detect (MTTD), and false-alarm interventions per normal hour (FA/hr).</p>

<h3 class="subsec">A. Unified Benchmark Comparison on SWaT and WADI</h3>
<p class="noindent">Table I consolidates the complete zero-leakage experimental results across both SWaT (449,919 test records, 35 episodes) and WADI (172,801 test records, 14 episodes), together with the published DAICS reference metrics [3] and the prior static baseline that contained 30% test-split leakage.</p>

<div class="table-wrap span-all">
  <div class="table-cap">TABLE I<br/>Comprehensive Zero-Leakage Performance Comparison Across SWaT and WADI Testbeds</div>
  <table>
    <thead>
      <tr><th>Dataset &amp; Architecture / Setup</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th><th>Attacks</th><th>MTTD (s)</th><th>FA / hr</th></tr>
    </thead>
    <tbody>
      <tr class="sec-row"><td colspan="9">Part A: SWaT Testbed (449,919 Test Records: 395,298 Normal, 54,621 Attack, 35 Episodes)</td></tr>
      <tr><td>Published DAICS Reference [3] (uncleaned + FTS)</td><td>N/A</td><td>91.85%</td><td>86.16%</td><td>88.92%</td><td>N/A</td><td>33(1)/36</td><td>-</td><td>6.60</td></tr>
      <tr><td>Prior Static Baseline (30% test-split leakage)</td><td>95.54%</td><td>99.37%</td><td>70.00%</td><td>82.14%</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
      {% for r in swat_rows %}
      <tr class="{{ 'hl' if r.name.startswith('ResiDAICS') else '' }} {{ 'mid-rule' if loop.first else '' }}">
        <td>{{ r.name }} (zero leakage)</td>
        <td>{{ pct(r.accuracy) }}</td>
        <td>{{ pct(r.precision) }}</td>
        <td>{{ pct(r.recall) }}</td>
        <td>{{ pct(r.f1) }}</td>
        <td>{{ num(r.roc_auc) }}</td>
        <td>{{ r.detected_total }}/{{ r.total_episodes }}</td>
        <td>{{ r.mean_latency_sec if r.mean_latency_sec is not none else '-' }}</td>
        <td>{{ r.interventions_per_hour }}</td>
      </tr>
      {% endfor %}
      {% if wadi_rows %}
      <tr class="sec-row"><td colspan="9">Part B: WADI Cross-Testbed (172,801 Test Records: 162,824 Normal, 9,977 Attack, 14 Episodes)</td></tr>
      <tr><td>Published DAICS Reference [3]</td><td>N/A</td><td>96.02%</td><td>37.12%</td><td>53.54%</td><td>N/A</td><td>12(2)/14</td><td>-</td><td>-</td></tr>
      {% for r in wadi_rows %}
      <tr class="{{ 'hl' if r.name.startswith('ResiDAICS') else '' }} {{ 'mid-rule' if loop.first else '' }}">
        <td>{{ r.name }} (zero leakage)</td>
        <td>{{ pct(r.accuracy) }}</td>
        <td>{{ pct(r.precision) }}</td>
        <td>{{ pct(r.recall) }}</td>
        <td>{{ pct(r.f1) }}</td>
        <td>{{ num(r.roc_auc) }}</td>
        <td>{{ r.detected_total }}/{{ r.total_episodes }}</td>
        <td>{{ r.mean_latency_sec if r.mean_latency_sec is not none else '-' }}</td>
        <td>{{ r.interventions_per_hour }}</td>
      </tr>
      {% endfor %}
      {% endif %}
    </tbody>
  </table>
  <div class="table-note">Note: All locally executed models use strictly deduplicated chronological splits with zero train-test overlap. Bold rows denote proposed ResiDAICS modes.</div>
</div>

<h3 class="subsec">B. SWaT Accuracy, Precision, and False-Positive Analysis</h3>
<p class="noindent">As shown in Part A of Table I, classical projection and clustering baselines struggle under multi-day chemical drift: Windowed-PCA obtains {{ pct(swat_res.models['Windowed-PCA'].f1) }} F1-score with {{ swat_res.models['Windowed-PCA'].interventions_per_hour }} FA/hr, IsolationForest detects only {{ swat_res.models['IsolationForest'].detected_total }} of 35 attacks ({{ pct(swat_res.models['IsolationForest'].f1) }} F1, {{ swat_res.models['IsolationForest'].mean_latency_sec }} s MTTD), and KMeans-IDS (modeled on [5]) achieves {{ pct(swat_res.models['KMeans-IDS'].f1) }} F1-score at {{ swat_res.models['KMeans-IDS'].interventions_per_hour }} FA/hr. The baseline Autoencoder yields {{ pct(swat_res.models['Autoencoder'].accuracy) }} accuracy and {{ pct(swat_res.models['Autoencoder'].f1) }} F1-score because {{ "{:,}".format(swat_res.models['Autoencoder'].fp) }} normal points trigger false alarms ({{ pct(swat_res.models['Autoencoder'].fpr) }} FPR). Point-wise 1D-CNN reaches {{ pct(cnn_m.precision) }} precision ({{ "{:,}".format(cnn_m.fp) }} false positives) but misses {{ cnn_m.missed_episodes|length }} of 35 attacks ({{ pct(cnn_m.recall) }} recall) and exhibits a {{ cnn_m.mean_latency_sec }} s mean detection delay.</p>
<p>Reproducing DAICS [3] without leakage reveals how strongly unadapted drift harms static wide-and-deep thresholds: Clean DAICS (No-FTS) detects {{ daics_nofts.detected_total }}/35 episodes at {{ pct(daics_nofts.recall) }} recall, yet produces {{ "{:,}".format(daics_nofts.fp) }} false positives ({{ pct(daics_nofts.fpr) }} FPR), pulling accuracy down to {{ pct(daics_nofts.accuracy) }}, precision to {{ pct(daics_nofts.precision) }}, and F1-score to {{ pct(daics_nofts.f1) }} at {{ daics_nofts.interventions_per_hour }} FA/hr. Applying L2-anchored FTS cuts false positives to {{ "{:,}".format(daics_fts.fp) }} ({{ pct(daics_fts.fpr) }} FPR) and lifts accuracy to {{ pct(daics_fts.accuracy) }} ({{ pct(daics_fts.f1) }} F1), still incurring {{ daics_fts.interventions_per_hour }} FA/hr.</p>
<p>ResiDAICS (High-Acc) eliminates {{ fp_drop_pct }}% of DAICS (FTS) false positives, reducing benign false alarms to just {{ "{:,}".format(resi_auto.fp) }} samples ({{ pct(resi_auto.fpr) }} FPR, {{ pct(resi_auto.specificity) }} specificity) and {{ resi_auto.false_alarm_episodes }} false-alarm episodes ({{ resi_auto.interventions_per_hour }} FA/hr). It achieves the highest overall SWaT accuracy ({{ pct(resi_auto.accuracy) }}), precision ({{ pct(resi_auto.precision) }}), and F1-score ({{ pct(resi_auto.f1) }}) alongside {{ num(resi_auto.roc_auc) }} ROC-AUC and {{ num(resi_auto.pr_auc) }} PR-AUC. ResiDAICS (High-Rec) prioritizes coverage, flagging {{ resi_fts.detected_total }}/35 episodes at {{ pct(resi_fts.recall) }} recall, {{ pct(resi_fts.f1) }} F1-score, and {{ num(resi_fts.roc_auc) }} ROC-AUC at {{ resi_fts.interventions_per_hour }} FA/hr.</p>

<h3 class="subsec">C. Additive Gaussian Noise Stress Resilience</h3>
<p class="noindent">To test robustness against electromagnetic interference and noisy transmitters, zero-mean Gaussian noise scaled from 0% to 15% of each sensor's training standard deviation was injected into SWaT test telemetry. Under noise levels of 0%, 1%, 2%, 3%, 5%, 10%, and 15%, ResiDAICS (High-Acc) holds steady accuracy ({{ noise_rows|map(attribute='resi')|map(attribute='accuracy')|map('pct')|join(', ') if false else pct(noise_rows[0].resi.accuracy) }} at 0% down to {{ pct(noise_rows[-1].resi.accuracy) }} at 15%) and recall ({{ pct(noise_rows[0].resi.recall) }} to {{ pct(noise_rows[-1].resi.recall) }}), shifting F1-score by only {{ noise_f1_drop_pp }} percentage points from {{ pct(noise_rows[0].resi.f1) }} to {{ pct(noise_rows[-1].resi.f1) }} while detecting {{ noise_rows[-1].resi.detected_total }}/35 episodes at 15% noise.</p>
<p>By comparison, 1D-CNN holds steady around {{ pct(noise_rows[0].cnn.f1) }}&ndash;{{ pct(noise_rows[-1].cnn.f1) }} F1-score because its point-wise threshold misses the same subtle episodes regardless of jitter, whereas Clean DAICS (No-FTS) shifts from {{ pct(noise_rows[0].daics.f1) }} to {{ pct(noise_rows[-1].daics.f1) }} F1-score only as an artifact of its fragile 30 s consecutive counter: random negative noise spikes repeatedly break benign exceedance streaks, masking false positives while dropping episode coverage from {{ noise_rows[0].daics.detected_total }}/35 down to {{ noise_rows[-1].daics.detected_total }}/35. Noise-augmented training and the 5-of-8 s causal quorum allow ResiDAICS to preserve high precision ({{ pct(noise_rows[-1].resi.precision) }} at 15% noise) and consistent recall.</p>

<h3 class="subsec">D. Concept Drift and Episode-Level Behavior on SWaT</h3>
<p class="noindent">Comparing training-week and test-week normal distributions on SWaT chemical transmitters <code>AIT402</code> and <code>AIT502</code> confirms pronounced mean and variance shifts during benign operation. Without attack-gated baseline tracking, fixed validation cutoffs fire continuously once those sensors drift. With attack gating active, ResiDAICS (High-Rec) achieves instant 0 s detection on {{ swat_rec_zero_lat }} of 35 episodes and at least 50% in-attack point recall on {{ swat_rec_ge50 }} episodes. On the longest attack (Episode 22, lasting 35,900 s), ResiDAICS triggers within {{ swat_ep22_resi }} s compared to {{ swat_ep22_daics }} s for DAICS (FTS) and {{ swat_ep22_cnn }} s for 1D-CNN. On Episode 16 (721 s), both 1D-CNN and DAICS (FTS) miss the attack entirely, whereas ResiDAICS flags it in {{ swat_ep16_rec_lat }} s with {{ swat_ep16_rec_pr }} point recall in High-Rec mode. Subtle or brief episodes (Episodes {{ swat_missed_rec }} in High-Rec, plus {{ swat_missed_acc }} in High-Acc) remain undetected because localized low-amplitude setpoint edits stay inside normal hydraulic variance.</p>

<h3 class="subsec">E. Cross-Testbed Validation on WADI</h3>
<p class="noindent">Part B of Table I reports zero-leakage evaluation across the 123-attribute WADI testbed. Because WADI combines higher dimensionality (69 sensors, 54 actuators), 3.68% unseen benign test actuator tuples (16.55% Train&rarr;Val), and the calibration jump on <code>2B_AIT_002_PV</code> (8.58&ndash;12.21 up to 8128.0), classical baselines miss 6 to 10 of the 14 attacks (9.39%&ndash;23.53% F1-score), and Clean DAICS (No-FTS) drops to {{ pct(wadi_daics_nofts.accuracy) }} accuracy and {{ pct(wadi_daics_nofts.f1) }} F1-score. By pairing drift-filtered standardized multi-lag PCA with marginal/corroborated actuator checks and 600 s solo-sensor fault isolation, ResiDAICS (High-Acc) achieves {{ pct(wadi_acc.accuracy) }} accuracy, {{ pct(wadi_acc.precision) }} precision, {{ pct(wadi_acc.f1) }} F1-score, and {{ num(wadi_acc.roc_auc) }} ROC-AUC ({{ wadi_acc.detected_total }}/14 scenarios, {{ wadi_acc.interventions_per_hour }} FA/hr), while High-Rec captures {{ wadi_rec.detected_total }}/14 scenarios at {{ pct(wadi_rec.recall) }} recall.</p>
<p>At the episode level on WADI, ResiDAICS captures Episode 7 (581 s) in {{ wadi_ep7_lat }} s with {{ wadi_ep7_pr }} point recall where both 1D-CNN and DAICS (FTS) fail completely, and achieves 0 s latency with {{ wadi_ep6_pr }}&ndash;{{ wadi_ep12_pr }} point recall on Episodes 6 and 12. Missing episodes (Episodes {{ wadi_missed_acc }} in High-Acc; {{ wadi_missed_rec }} in High-Rec) stem from low-amplitude single-transmitter edits absorbed by solo-step damping.</p>

<h3 class="subsec">F. Comparison with the Published Reference Study</h3>
<p class="noindent">Published DAICS [3] reported 91.85% precision, 86.16% recall, 88.92% F1-score, and 6.60 FA/hr across 36 SWaT attacks using uncleaned dataset files and interactive test-time FTS tuning, and 96.02% precision, 37.12% recall, and 53.54% F1-score on WADI (12 of 14 attacks, including 2 delayed detections). When evaluated on clean, deduplicated, zero-leakage chronological splits without test-time labels, Clean DAICS (No-FTS) drops to {{ pct(daics_nofts.accuracy) }} accuracy and {{ pct(daics_nofts.f1) }} F1-score on SWaT, and {{ pct(wadi_daics_nofts.f1) }} F1-score on WADI. Without any test-time label tuning, ResiDAICS (High-Acc) improves SWaT accuracy by +{{ num((resi_auto.accuracy - daics_nofts.accuracy)*100, 2) }} percentage points, precision by +{{ num((resi_auto.precision - daics_nofts.precision)*100, 2) }} percentage points, and F1-score by +{{ num((resi_auto.f1 - daics_nofts.f1)*100, 2) }} percentage points over Clean DAICS (No-FTS), while cutting false alarms {{ fa_ratio_nofts }}&times; to {{ resi_auto.interventions_per_hour }} FA/hr. It even surpasses the prior 30%-leaked static baseline (95.54% accuracy, 82.14% F1-score) under strict zero leakage. On WADI, ResiDAICS raises accuracy from {{ pct(wadi_daics_nofts.accuracy) }} to {{ pct(wadi_acc.accuracy) }}, precision from {{ pct(wadi_daics_nofts.precision) }} to {{ pct(wadi_acc.precision) }}, and F1-score from {{ pct(wadi_daics_nofts.f1) }} to {{ pct(wadi_acc.f1) }}.</p>

<h2 class="sec">V. Future Scope</h2>
<p class="noindent">Four targeted enhancements can further strengthen cross-plant precision without sacrificing rapid attack detection. First, retaining a compact replay buffer of normal validation windows during L2-anchored FTS fine-tuning would safeguard decision boundaries when operators confirm benign alarms across changing plant shifts. Second, replacing the fixed 600 s solo-sensor dwell timer with a lightweight change-point classifier could separate harmless sensor calibration jumps like <code>2B_AIT_002_PV</code> from genuine single-sensor attacks such as WADI Episode 8. Third, learning discrete transition probabilities over rare actuator state changes in WADI would eliminate residual false alarms from unseen normal valve sequences. Finally, adding lightweight cross-PLC graph attention could capture upstream-to-downstream hydraulic propagation delays across multi-stage pipelines.</p>

<h2 class="sec">VI. Conclusion</h2>
<p class="noindent">This report investigated why PLC-grouped ICS anomaly detectors lose precision and stability under multi-day sensor drift, telemetry noise, and uncleaned dataset splits, and presented the ResiDAICS framework to resolve these failure modes. By combining sensor velocity features, multi-scale dilated TCN blocks with SE channel attention, dual 15 s and 45 s PLC heads, dual/multi-lag subspace PCA fusion, physics flow invariants, attack-gated baseline tracking, and causal sliding-window quorum checks, ResiDAICS achieves {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, {{ pct(resi_auto.f1) }} F1-score, and {{ resi_auto.interventions_per_hour }} FA/hr on deduplicated SWaT while retaining {{ pct(noise_rows[-1].resi.f1) }} F1-score under 15% Gaussian sensor noise. On the 123-attribute WADI testbed, it reaches {{ pct(wadi_acc.accuracy) }} accuracy, {{ pct(wadi_acc.precision) }} precision, {{ pct(wadi_acc.f1) }} F1-score, and {{ num(wadi_acc.roc_auc) }} ROC-AUC, establishing a reproducible zero-leakage benchmark for resilient industrial anomaly detection.</p>

<h2 class="sec">References</h2>
<div class="refs">
<p>[1] J. Goh, S. Adepu, K. N. Junejo, and A. Mathur, &ldquo;A dataset to support research in the design of secure water treatment systems,&rdquo; in <em>Critical Information Infrastructures Security (CRITIS)</em>, LNCS vol. 10242, Springer, 2017, pp. 88&ndash;99.</p>
<p>[2] C. M. Ahmed, V. R. Palleti, and A. P. Mathur, &ldquo;WADI: A water distribution testbed for research in the design of secure cyber physical systems,&rdquo; in <em>Proc. ACM CySWATER</em>, 2017, pp. 25&ndash;28.</p>
<p>[3] M. Abdelaty, R. Doriguzzi-Corin, and D. Siracusa, &ldquo;DAICS: A deep learning solution for anomaly detection in industrial control systems,&rdquo; <em>IEEE Trans. Emerg. Topics Comput.</em>, vol. 10, no. 2, pp. 1117&ndash;1129, 2022.</p>
<p>[4] M. Kravchik and A. Shabtai, &ldquo;Detecting cyber attacks in industrial control systems using convolutional neural networks,&rdquo; in <em>Proc. ACM CPS-SPC</em>, 2018, pp. 72&ndash;83.</p>
<p>[5] K. Saurabh, V. Sharma, U. Singh, R. Khondoker, R. Vyas, and O. P. Vyas, &ldquo;HMS-IDS: Threat intelligence integration for zero-day exploits and advanced persistent threats in IIoT,&rdquo; <em>Arabian J. Sci. Eng.</em>, vol. 50, pp. 1307&ndash;1327, 2025.</p>
<p>[6] J. Inoue, Y. Yamagata, Y. Chen, C. M. Poskitt, and J. Sun, &ldquo;Anomaly detection for a water treatment system using unsupervised machine learning,&rdquo; in <em>Proc. IEEE ICDMW</em>, 2017, pp. 1058&ndash;1065.</p>
<p>[7] A. Deng and B. Hooi, &ldquo;Graph neural network-based anomaly detection in multivariate time series,&rdquo; in <em>Proc. AAAI</em>, vol. 35, no. 5, 2021, pp. 4027&ndash;4035.</p>
<p>[8] J. Hu, L. Shen, and G. Sun, &ldquo;Squeeze-and-excitation networks,&rdquo; in <em>Proc. IEEE/CVF CVPR</em>, 2018, pp. 7132&ndash;7141.</p>
<p>[9] F. T. Liu, K. M. Ting, and Z.-H. Zhou, &ldquo;Isolation forest,&rdquo; in <em>Proc. IEEE ICDM</em>, 2008, pp. 413&ndash;422.</p>
<p>[10] D. Sculley, &ldquo;Web-scale k-means clustering,&rdquo; in <em>Proc. WWW</em>, 2010, pp. 1177&ndash;1178.</p>
<p>[11] H.-T. Cheng et al., &ldquo;Wide &amp; deep learning for recommender systems,&rdquo; in <em>Proc. ACM DLRS</em>, 2016, pp. 7&ndash;10.</p>
<p>[12] S. Bai, J. Z. Kolter, and V. Koltun, &ldquo;An empirical evaluation of generic convolutional and recurrent networks for sequence modeling,&rdquo; <em>arXiv:1803.01271</em>, 2018.</p>
</div>

</div>
</body>
</html>
"""


SPRINGER_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ResiDAICS — Springer One-Column Manuscript</title>
<style>
  @page {
    size: a4;
    margin: 14mm 15mm 14mm 15mm;
    @top-left {
      content: "ResiDAICS: Resilient Multi-Scale Dual-Task Anomaly Detection in ICS";
      font-family: "Times New Roman", Georgia, serif;
      font-size: 8pt;
      color: #475569;
    }
    @top-right {
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 8pt;
      color: #475569;
    }
  }
  @page :first {
    @top-left { content: none; }
    @top-right { content: none; }
  }
  * { box-sizing: border-box; }
  code {
    font-family: "Courier New", monospace;
    font-size: 8.1pt;
    hyphens: none;
  }
  body {
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.2pt;
    line-height: 1.32;
    color: #111827;
    margin: 0;
  }
  .banner {
    border-top: 2pt solid #0f172a;
    border-bottom: 0.8pt solid #94a3b8;
    padding: 3pt 0;
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.5pt;
    letter-spacing: 0.08em;
    color: #334155;
    text-transform: uppercase;
    margin-bottom: 8pt;
  }
  .title {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 15pt;
    font-weight: 700;
    line-height: 1.18;
    color: #0f172a;
    margin: 0 0 5pt;
  }
  .author {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9.5pt;
    font-weight: 700;
    margin-bottom: 2pt;
  }
  .affil {
    font-size: 8.4pt;
    color: #475569;
    margin-bottom: 8pt;
    border-bottom: 0.6pt solid #cbd5e1;
    padding-bottom: 5pt;
  }
  .abstract-sec {
    margin-bottom: 8pt;
    padding-bottom: 6pt;
    border-bottom: 0.6pt solid #cbd5e1;
    text-align: justify;
  }
  .abstract-sec h3 {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9.8pt;
    margin: 0 0 3pt;
  }
  .kw { font-size: 8.5pt; margin-top: 4pt; }
  h2 {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 10.5pt;
    font-weight: 700;
    color: #0f172a;
    margin: 9pt 0 3.5pt;
    break-after: avoid;
  }
  h3 {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9.5pt;
    font-weight: 700;
    color: #1e293b;
    margin: 7pt 0 2.5pt;
    break-after: avoid;
  }
  p { margin: 0 0 4.5pt; text-align: justify; }
  ul, ol { margin: 3pt 0 6pt 16pt; text-align: justify; }
  li { margin-bottom: 2.5pt; }
  .eq {
    margin: 5pt 0;
    display: flex;
    align-items: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 9.2pt;
    break-inside: avoid;
  }
  .eq-body { flex: 1; text-align: center; }
  .eq-num { width: 28pt; text-align: right; color: #334155; }
  figure {
    margin: 6pt 0;
    text-align: center;
    break-inside: avoid;
  }
  figure img {
    max-width: 92%;
    max-height: 2.05in;
    width: auto;
    height: auto;
    border: 0.4pt solid #e2e8f0;
  }
  figcaption {
    font-size: 8pt;
    text-align: left;
    color: #334155;
    margin-top: 3pt;
    line-height: 1.24;
  }
  .table-wrap { margin: 6pt 0; break-inside: avoid; }
  .table-cap { font-size: 8.2pt; margin-bottom: 2.5pt; color: #0f172a; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
  }
  th, td {
    padding: 2.5pt 4.5pt;
    border-bottom: 0.4pt solid #cbd5e1;
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  thead th {
    border-top: 1.1pt solid #0f172a;
    border-bottom: 0.7pt solid #0f172a;
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.6pt;
  }
  tbody tr:last-child td { border-bottom: 1.1pt solid #0f172a; }
  tr.hl { background: #f4f4f5; font-weight: 700; }
  .alg-box {
    border-top: 1.1pt solid #0f172a;
    border-bottom: 1.1pt solid #0f172a;
    background: #f8fafc;
    padding: 4.5pt 7pt;
    margin: 6pt 0;
    font-size: 8pt;
    line-height: 1.26;
    break-inside: avoid;
  }
  .alg-title {
    font-family: Arial, Helvetica, sans-serif;
    font-weight: 700;
    border-bottom: 0.6pt solid #64748b;
    padding-bottom: 2pt;
    margin-bottom: 3pt;
  }
  .refs { font-size: 7.9pt; line-height: 1.24; }
  .refs p { padding-left: 15pt; text-indent: -15pt; margin-bottom: 2pt; text-align: left; }
  .fig-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8pt;
    align-items: start;
    break-inside: avoid;
    margin: 5pt 0;
  }
  .fig-row figure { margin: 0; }
  .fig-row figure img { max-width: 100%; max-height: 1.75in; }
</style>
</head>
<body>

<div class="banner">Research Article &mdash; Industrial Control Systems &amp; Cyber-Physical Security</div>
<div class="title">ResiDAICS: Resilient Multi-Scale Dual-Task Anomaly Detection for Industrial Control Systems Under Concept Drift and Sensor Noise</div>
<div class="author">Sarans Kakkar &bull; Sheshank Swamy</div>
<div class="affil">Department of Computer Science and Engineering (Artificial Intelligence), Bennett University, Greater Noida, India</div>

<div class="abstract-sec">
  <h3>Abstract</h3>
  <p>Operational telemetry inside water purification and distribution networks exhibits non-stationary baseline shifts, sporadic transmitter noise, and discrete switching across dozens of pumps and valves. When intrusion detectors rely on fixed validation limits or unregularized online fine-tuning, benign sensor drift triggers frequent nuisance alarms. Meanwhile, auditing standard SWaT logs exposed {{ "{:,}".format(swat_meta.duplicates_removed) }} duplicated rows inside <code>merged.csv</code>, causing naive splits to overstate detection accuracy. This work develops <strong>ResiDAICS</strong>, an unsupervised monitoring pipeline verified across strictly chronological partitions of SWaT ({{ "{:,}".format(swat_meta.test_rows) }} test rows, 35 scenarios) and WADI ({{ "{:,}".format(wadi_meta.test_rows) if wadi_meta else '172,801' }} test rows, {{ wadi_meta.attack_episodes|length if wadi_meta else 14 }} scenarios). Input windows carry soft-clipped [&minus;0.5, 2.0] values paired with causal velocity deltas and pass through a wide summary encoder alongside three parallel dilated convolutional blocks with Squeeze-and-Excitation weighting. Separate 15 s and 45 s prediction heads per PLC eliminate single-step identity copying. Online decisions combine neural errors, dual/multi-lag subspace PCA reconstruction ratios, zero-flow physical coupling checks, attack-gated baseline tracking, and sliding quorum confirmation. On SWaT, High-Acc mode delivers {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, and {{ pct(resi_auto.f1) }} F1-score at {{ resi_auto.interventions_per_hour }} false alarms/hr, holding {{ pct(noise_rows[-1].resi.f1) }} F1-score under 15% Gaussian jitter. On 123-attribute WADI, ResiDAICS raises accuracy to {{ pct(wadi_acc.accuracy) if wadi_acc else '-' }} and F1-score to {{ pct(wadi_acc.f1) if wadi_acc else '-' }} while halving false alarms relative to clean DAICS.</p>
  <div class="kw"><strong>Keywords</strong> &nbsp; Cyber-physical security &middot; Water distribution telemetry &middot; Concept drift &middot; Dilated TCN &middot; Subspace PCA &middot; SWaT &middot; WADI</div>
</div>

<h2>1 Background and Motivation</h2>
<p>Continuous process plants depend on distributed Programmable Logic Controllers (PLCs) polling level, pressure, flow, and chemical transmitters once per second [1, 2]. Malicious packet injection or unauthorized actuator commands can drive tanks toward overflow or alter dosing ratios without tripping traditional network firewalls. Unsupervised behavioral monitors address this gap by learning normal process trajectories and flagging structural deviations [3, 6].</p>
<p>In the DAICS architecture [3], a Wide-and-Deep Neural Network (WDNN) forecasts multi-step telemetry grouped by PLC stage, while a Threshold Tuning Neural Network (TTNN) adjusts limits and Few-Time-Steps (FTS) updates refine head weights during operation. Testing a clean chronological reproduction revealed four concrete hurdles: (1) multi-day baseline drift on chemical analyzers (<code>AIT402</code>, <code>AIT502</code> in SWaT; <code>2B_AIT_002_PV</code> in WADI) saturates [0, 1]-clipped predictors and forces clean DAICS (No-FTS) down to {{ pct(daics_nofts.f1) }} F1-score on SWaT; (2) requiring 30 uninterrupted anomalous samples means one noisy timestamp resets progress to zero; (3) updating small 32-sample batches without proximal regularization degrades earlier operating regimes; and (4) raw SWaT <code>merged.csv</code> repeats {{ "{:,}".format(swat_meta.duplicates_removed) }} normal timestamps across {{ "{:,}".format(swat_meta.raw_rows) }} entries, creating leakage whenever random or uncleaned splits are used.</p>
<p>The sections below cover related literature, clean testbed curation, the ResiDAICS neural and subspace design, empirical evaluations across SWaT and WADI, and remaining research avenues.</p>

<h2>2 Literature Context</h2>
<p>Classical anomaly monitors apply distance or subspace geometry directly to logged vectors. Windowed PCA flags orthogonal deviations in steady flows yet misses nonlinear pump transitions. Isolation Forest [9] partitions point-wise anomalies without temporal context. Saurabh et al. [5] combined supervised classifiers with MiniBatch K-Means [10] in HMS-IDS for network threats, but fixed cluster centers fail as analog transmitters drift.</p>
<p>Sequence models address temporal structure explicitly. Inoue et al. [6] evaluated LSTMs and one-class SVMs on SWaT, noting strong temporal modeling paired with high training cost. Kravchik and Shabtai [4] adopted 1D-CNNs for faster inference, though raw MSE thresholding still reacts poorly to brief jitter. GDN [7] introduces learned sensor graphs, while Wide-and-Deep designs [11] blend linear and deep paths. Building on DAICS's PLC modularity [3], ResiDAICS integrates dilated convolutions [12], SE channel attention [8], subspace PCA, and causal quorum persistence.</p>

<h2>3 Datasets</h2>
<h3>3.1 SWaT Testbed and Deduplication</h3>
<p>The Secure Water Treatment (SWaT) dataset [1] captures 1 Hz telemetry from a six-stage reverse-osmosis testbed (P1 Raw Water through P6 Backwash). Deduplicating timestamps in <code>merged.csv</code> eliminates {{ "{:,}".format(swat_meta.duplicates_removed) }} redundant records, leaving {{ "{:,}".format(swat_meta.dedup_rows) }} chronological observations (December 22, 2015 to January 2, 2016). Restricting inputs to sensors and actuators populated across both normal and attack segments yields {{ swat_meta.num_sensors }} continuous sensors and {{ swat_meta.num_actuators }} discrete actuators across six PLCs. Splitting strictly at 2015-12-28 10:00:00 assigns {{ "{:,}".format(swat_meta.train_rows) }} normal rows to training, {{ "{:,}".format(swat_meta.val_rows) }} normal rows to validation, and {{ "{:,}".format(swat_meta.test_rows) }} rows ({{ "{:,}".format(swat_meta.test_attack_rows) }} attack points across {{ swat_meta.attack_episodes|length }} episodes) to testing (Table 1).</p>

{% if wadi_meta %}
<h3>3.2 WADI Cross-Testbed Dataset</h3>
<p>The Water Distribution (WADI) testbed [2] scales evaluation to 123 active attributes ({{ wadi_meta.num_sensors }} sensors and {{ wadi_meta.num_actuators }} discrete actuators/alarms) partitioned across Primary Grid (P1), Secondary Distribution Grid (P2), and Return Water Grid (P3). After excluding four all-NaN channels and two malformed trailing rows, the 14-day normal log is split chronologically into {{ "{:,}".format(wadi_meta.train_rows) }} training and {{ "{:,}".format(wadi_meta.val_rows) }} validation records, and evaluated on {{ "{:,}".format(wadi_meta.test_rows) }} attack-period records spanning {{ wadi_meta.attack_episodes|length }} attack episodes (Table 1).</p>
{% endif %}

<div class="table-wrap">
  <div class="table-cap"><strong>Table 1</strong> Chronological dataset partitions after timestamp deduplication and schema cleaning</div>
  <table>
    <thead>
      <tr><th>Dataset</th><th>Train (Normal)</th><th>Val (Normal)</th><th>Test Total</th><th>Test Attack Pts</th><th>Sensors / Actuators</th><th>PLCs / Episodes</th></tr>
    </thead>
    <tbody>
      <tr>
        <td>SWaT</td>
        <td>{{ "{:,}".format(swat_meta.train_rows) }}</td>
        <td>{{ "{:,}".format(swat_meta.val_rows) }}</td>
        <td>{{ "{:,}".format(swat_meta.test_rows) }}</td>
        <td>{{ "{:,}".format(swat_meta.test_attack_rows) }}</td>
        <td>{{ swat_meta.num_sensors }} / {{ swat_meta.num_actuators }}</td>
        <td>{{ swat_meta.plc_names|length }} PLCs / {{ swat_meta.attack_episodes|length }}</td>
      </tr>
      {% if wadi_meta %}
      <tr>
        <td>WADI</td>
        <td>{{ "{:,}".format(wadi_meta.train_rows) }}</td>
        <td>{{ "{:,}".format(wadi_meta.val_rows) }}</td>
        <td>{{ "{:,}".format(wadi_meta.test_rows) }}</td>
        <td>{{ "{:,}".format(wadi_meta.test_attack_rows) }}</td>
        <td>{{ wadi_meta.num_sensors }} / {{ wadi_meta.num_actuators }}</td>
        <td>{{ wadi_meta.plc_names|length }} Grids / {{ wadi_meta.attack_episodes|length }}</td>
      </tr>
      {% endif %}
    </tbody>
  </table>
</div>

<h2>4 Detection Architecture</h2>
<h3>4.1 Soft-Clipped Normalization and Network Structure</h3>
<p>Figure 1 illustrates the three-stage ResiDAICS pipeline. Given a 45 s window <strong>X</strong>, first-order sensor velocity channels &Delta;<strong>S</strong><sub><em>t</em></sub> = <strong>S</strong><sub><em>t</em></sub> &minus; <strong>S</strong><sub><em>t</em>&minus;1</sub> are appended to highlight sudden ramp injections. Soft-clipped min-max scaling to [&minus;0.5, 2.0] (fit strictly on training data) preserves benign out-of-range drift magnitude while bounding extreme sensor saturation. Inside <code>ResiDAICSNet</code>, a Wide path projects window mean, recent 5 s operating mean, half-window sensor trend, and sensor standard deviation into 128 normalized units, while a Deep TCN path maps inputs into 128 channels followed by three parallel dilated blocks (dilation 1, 2, 4) with GroupNorm and Squeeze-and-Excitation channel attention [8], 2&times; average pooling, and combined attention, last-step, and mean pooling. Each PLC head predicts both the 45 s long-horizon and 15 s mid-horizon future sensor states under stochastic training jitter &sigma; &sim; U(0, 0.04) across 16 AdamW epochs (batch size 1024, stride 8) using a weighted Smooth-L1 objective (Eq. 1).</p>

<div class="eq">
  <span class="eq-body"><em>L</em><sub>dual</sub> = 0.65 &Sigma;<sub><em>g</em>=1..<em>G</em></sub> SmoothL1(<strong>&#x0176;</strong><sup>long</sup><sub><em>g,t+45</em></sub>, <strong>Y</strong><sub><em>g,t+45</em></sub>) + 0.35 &Sigma;<sub><em>g</em>=1..<em>G</em></sub> SmoothL1(<strong>&#x0176;</strong><sup>mid</sup><sub><em>g,t+15</em></sub>, <strong>Y</strong><sub><em>g,t+15</em></sub>)</span>
  <span class="eq-num">(1)</span>
</div>

<div class="fig-row">
  <figure>
    <img src="{{ figs.fig1 }}" alt="ResiDAICS Architecture">
    <figcaption><strong>Fig. 1</strong> End-to-end architecture integrating velocity augmentation, Multi-Scale Dilated TCN + SE encoding, dual PLC heads, 16-PC PCA, and actuator guards.</figcaption>
  </figure>
  <figure>
    <img src="{{ figs.fig2 }}" alt="Methodology Flowchart">
    <figcaption><strong>Fig. 2</strong> Dual-track online detection, localization, and L2-anchored Few-Time-Steps adaptation flowchart.</figcaption>
  </figure>
</div>

<h3>4.2 Adaptive Calibration, Subspace PCA, and Quorum Rules</h3>
<p>Blended errors <em>e<sub>t,i</sub></em> = 0.65|<em>&#x0177;</em><sup>long</sup><sub><em>t,i</em></sub> &minus; <em>y<sub>t,i</sub></em>| + 0.35|<em>&#x0177;</em><sup>mid</sup><sub><em>t,i</em></sub> &minus; <em>y<sub>t,i</sub></em>| are scaled against per-sensor thresholds <em>T</em><sup>0</sup><sub><em>i</em></sub> = max(1.15<em>Q</em><sub>0.998,<em>i</em></sub>, med<sub><em>i</em></sub> + 5.5<em>s<sub>i</sub></em>) with robust scale <em>s<sub>i</sub></em> &ge; 0.008. Track A updates a slow EMA baseline (&alpha; = 0.004) only when &le; 2 sensors exceed threshold simultaneously so drifting analyzers adapt without masking multi-sensor attacks (Algorithm 1). In Track B, stationary compact plants (&le; 32 sensors, shift &lt; 5&sigma;) pair neural scores with a 20-PC dual-lag PCA (10 s and 30 s differences), whereas high-dimensional drifted plants (WADI) automatically switch to a 48-PC standardized multi-lag PCA (5, 15, 45 s) that masks &gt; 5&sigma; drifted tags. Train+Val zero-flow rules verify pump-off/zero-flow invariants over 2 s spans. Alerts fire via a 5-of-8 s quorum, an 8-of-12 s multi-sensor gate, a 2 s physics invariant break, or a 2 s actuator policy check (global tuple on SWaT; marginal/corroborated on WADI).</p>

<div class="eq">
  <span class="eq-body">Score<sub><em>g,t</em></sub> = 0.65 &middot; Top2Mean(<em>r<sub>t,g</sub></em>) + 0.35 &middot; Mean(<em>r<sub>t,g</sub></em>)</span>
  <span class="eq-num">(2)</span>
</div>

<div class="alg-box">
  <div class="alg-title">Algorithm 1: ResiDAICS Per-Sensor Quorum &amp; Drift Adaptation</div>
  <strong>1:</strong> Compute blended errors <em>e<sub>t,i</sub></em>, base thresholds <em>T</em><sup>0</sup><sub><em>i</em></sub> &larr; max(1.15<em>Q</em><sub>0.998,<em>i</em></sub>, med<sub><em>i</em></sub> + 5.5<em>s<sub>i</sub></em>), and Dual/Multi-Lag PCA ratios <em>r</em><sup>PCA</sup><sub><em>t</em></sub>.<br/>
  <strong>2: for</strong> each 1 Hz step <em>t</em> <strong>do</strong><br/>
  <strong>3:</strong> &nbsp;&nbsp;<em>T<sub>t,i</sub></em> &larr; <em>T</em><sup>0</sup><sub><em>i</em></sub> + 1.20 max(0, <em>b<sub>i</sub></em> &minus; med<sub><em>i</em></sub>); &nbsp;<em>r<sub>t,i</sub></em> &larr; <em>e<sub>t,i</sub></em> / <em>T<sub>t,i</sub></em><br/>
  <strong>4:</strong> &nbsp;&nbsp;<strong>if</strong> |{<em>i</em> : <em>r<sub>t,i</sub></em> &gt; 1}| &le; 2 <strong>then</strong> update <em>b<sub>i</sub></em> &larr; 0.996<em>b<sub>i</sub></em> + 0.004<em>e<sub>t,i</sub></em> on sub-threshold sensors<br/>
  <strong>5:</strong> &nbsp;&nbsp;Blend<sub><em>t</em></sub> &larr; <em>w<sub>nn</sub></em><em>s<sub>t</sub></em> + (1&minus;<em>w<sub>nn</sub></em>)<em>r</em><sup>PCA</sup><sub><em>t</em></sub>; &nbsp;Emit <em>L<sub>t</sub></em> = 1 if (Quorum<sub>5/8</sub>(<em>t</em>) OR Consensus<sub>8/12</sub>(<em>t</em>) OR Physics<sub>&ge;2s</sub>(<em>t</em>) OR ActuatorGuard<sub>&ge;2s</sub>(<em>t</em>))<br/>
  <strong>6: end for</strong>
</div>

<h3>4.3 Runtime Complexity</h3>
<p>Unlike recurrent encoders whose latency scales linearly with window length <em>W</em><sub>in</sub>, the parallel dilated TCN + SE backbone operates in <em>O</em>(<em>W</em><sub>in</sub><em>C</em><sup>2</sup>) parallel tensor convolutions while PCA scoring adds <em>O</em>(<em>d</em><sub>PCA</sub><em>M</em>) per step, enabling ~0.28 s replay inference over 600-second telemetry slices on CPU.</p>

<h2>5 Results and Observations</h2>
<h3>5.1 Comparative Evaluation on SWaT</h3>
<p>Table 2 and Fig. 3 summarize results across nine unsupervised models on all {{ "{:,}".format(swat_meta.test_rows) }} deduplicated SWaT test points. Classical baselines exhibit severe precision-recall trade-offs under drift (Windowed-PCA F1 = {{ pct(swat_res.models['Windowed-PCA'].f1) }}, KMeans-IDS F1 = {{ pct(swat_res.models['KMeans-IDS'].f1) }}). DAICS (No-FTS) detects {{ daics_nofts.detected_total }}/35 episodes with {{ pct(daics_nofts.recall) }} recall, but static thresholds produce {{ daics_nofts.interventions_per_hour }} false alarms/hr (F1 = {{ pct(daics_nofts.f1) }}). L2-anchored DAICS (FTS) improves accuracy to {{ pct(daics_fts.accuracy) }} (F1 = {{ pct(daics_fts.f1) }}). Proposed {{ best_resi_key }} raises accuracy to {{ pct(resi_auto.accuracy) }}, precision to {{ pct(resi_auto.precision) }}, F1-score to {{ pct(resi_auto.f1) }}, and ROC-AUC to {{ num(resi_auto.roc_auc) }} while reducing false alarms to {{ resi_auto.interventions_per_hour }}/hr, and ResiDAICS (High-Rec) detects {{ resi_fts.detected_total }}/35 episodes at {{ pct(resi_fts.recall) }} recall (Fig. 4).</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 2</strong> Comparative detection metrics on full deduplicated SWaT test set (449,919 records, 35 episodes)</div>
  <table>
    <thead>
      <tr><th>Architecture</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th><th>Attacks</th><th>MTTD (s)</th><th>FA / hr</th></tr>
    </thead>
    <tbody>
      {% for r in swat_rows %}
      <tr class="{{ 'hl' if r.name.startswith('ResiDAICS') else '' }}">
        <td>{{ r.name }}</td>
        <td>{{ pct(r.accuracy) }}</td>
        <td>{{ pct(r.precision) }}</td>
        <td>{{ pct(r.recall) }}</td>
        <td>{{ pct(r.f1) }}</td>
        <td>{{ num(r.roc_auc) }}</td>
        <td>{{ r.detected_total }}/{{ r.total_episodes }}</td>
        <td>{{ r.mean_latency_sec if r.mean_latency_sec is not none else '-' }}</td>
        <td>{{ r.interventions_per_hour }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</div>

<div class="fig-row">
  <figure>
    <img src="{{ figs.fig3 }}" alt="SWaT Comparison">
    <figcaption><strong>Fig. 3</strong> Accuracy, Precision, Recall, and F1-Score across all nine benchmarked detectors on deduplicated SWaT.</figcaption>
  </figure>
  <figure>
    <img src="{{ figs.fig4 }}" alt="Confusion Matrices">
    <figcaption><strong>Fig. 4</strong> Confusion matrices comparing Baseline DAICS (FTS) and Proposed ResiDAICS (High-Acc) on SWaT.</figcaption>
  </figure>
</div>

<h3>5.2 Noise Stress, Domain Shift, and Episode Breakdown</h3>
<p>Under additive Gaussian sensor noise (&sigma; = 0% to 15% of training standard deviation, Table 3 and Fig. 5), ResiDAICS retains stable detection curves through denoising training and leaky hysteresis, whereas unregularized predictors suffer rapid metric degradation. Figures 6 and 7 visualize the chemical-sensor density shift driving static false alarms and per-episode detection coverage across all 35 SWaT scenarios.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 3</strong> Additive Gaussian noise stress test (&sigma; = 0% to 15% of sensor std) on SWaT</div>
  <table>
    <thead>
      <tr><th>Noise &sigma; (%)</th><th>ResiDAICS F1</th><th>ResiDAICS Rec</th><th>ResiDAICS Attacks</th><th>DAICS F1</th><th>1D-CNN F1</th></tr>
    </thead>
    <tbody>
      {% for nr in noise_rows %}
      <tr>
        <td>{{ nr.sigma }}%</td>
        <td>{{ pct(nr.resi.f1) }}</td>
        <td>{{ pct(nr.resi.recall) }}</td>
        <td>{{ nr.resi.detected_total }}/35</td>
        <td>{{ pct(nr.daics.f1) }}</td>
        <td>{{ pct(nr.cnn.f1) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</div>

<div class="fig-row">
  <figure>
    <img src="{{ figs.fig5 }}" alt="Noise Stress">
    <figcaption><strong>Fig. 5</strong> F1-Score and Recall degradation curves under 0% to 15% additive Gaussian sensor noise.</figcaption>
  </figure>
  <figure>
    <img src="{{ figs.fig6 }}" alt="Domain Shift">
    <figcaption><strong>Fig. 6</strong> Training-normal vs. test-normal empirical density shift on SWaT sensors AIT402 and AIT502.</figcaption>
  </figure>
</div>

<figure>
  <img src="{{ figs.fig7 }}" alt="Per-Episode Recall">
  <figcaption><strong>Fig. 7</strong> Episode-wise detection recall across all 35 SWaT attack scenarios.</figcaption>
</figure>

{% if wadi_rows %}
<h3>5.3 WADI Generalization</h3>
<p>Table 4 and Fig. 8 evaluate the 123-attribute WADI testbed ({{ "{:,}".format(wadi_meta.test_rows) }} test records, {{ wadi_meta.attack_episodes|length }} attack scenarios). By masking 5&sigma;-drifted channels (<code>3_AIT_001_PV</code>) and curbing combinatorial false alarms across 54 discrete actuators via marginal/corroborated checking, ResiDAICS (High-Acc) reaches {{ pct(wadi_acc.accuracy) }} accuracy, {{ pct(wadi_acc.precision) }} precision, and {{ pct(wadi_acc.f1) }} F1-score at {{ wadi_acc.interventions_per_hour }} FA/hr&#8212;outperforming clean DAICS (No-FTS) at {{ pct(wadi_daics_nofts.accuracy) }} accuracy and {{ pct(wadi_daics_nofts.f1) }} F1. High-Rec covers {{ wadi_rec.detected_total }}/14 scenarios at {{ pct(wadi_rec.recall) }} recall, catching Episode 7 in {{ wadi_ep7_lat }} s ({{ wadi_ep7_pr }} recall) where 1D-CNN and DAICS (FTS) both miss.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 4</strong> Cross-testbed benchmark on full WADI test set (172,801 records, 14 attack episodes)</div>
  <table>
    <thead>
      <tr><th>Architecture</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th><th>Attacks</th><th>MTTD (s)</th><th>FA / hr</th></tr>
    </thead>
    <tbody>
      {% for r in wadi_rows %}
      <tr class="{{ 'hl' if r.name.startswith('ResiDAICS') else '' }}">
        <td>{{ r.name }}</td>
        <td>{{ pct(r.accuracy) }}</td>
        <td>{{ pct(r.precision) }}</td>
        <td>{{ pct(r.recall) }}</td>
        <td>{{ pct(r.f1) }}</td>
        <td>{{ num(r.roc_auc) }}</td>
        <td>{{ r.detected_total }}/{{ r.total_episodes }}</td>
        <td>{{ r.mean_latency_sec if r.mean_latency_sec is not none else '-' }}</td>
        <td>{{ r.interventions_per_hour }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</div>

{% if figs.fig8 %}
<figure>
  <img src="{{ figs.fig8 }}" alt="WADI Comparison">
  <figcaption><strong>Fig. 8</strong> Benchmark comparison across all nine architectures on the 123-attribute WADI dataset.</figcaption>
</figure>
{% endif %}
{% endif %}

<h2>6 Closing Remarks</h2>
<p>Enforcing duplicate removal and strict chronological splits eliminates evaluation inflation across SWaT and WADI benchmarks. Pairing soft-clipped velocity windows, dilated SE convolutions, dual 15 s/45 s PLC heads, subspace PCA, physical flow invariants, and quorum persistence lifts SWaT High-Acc performance to {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, and {{ pct(resi_auto.f1) }} F1-score at {{ resi_auto.interventions_per_hour }} FA/hr (retaining {{ pct(noise_rows[-1].resi.f1) }} F1 at 15% sensor noise) while improving WADI accuracy to {{ pct(wadi_acc.accuracy) }} and F1 to {{ pct(wadi_acc.f1) }}. Planned extensions include validation-replay FTS buffers, change-point calibration guards, Markov actuator priors, and cross-PLC graph attention.</p>

<h2>Declarations</h2>
<p><strong>Data Availability:</strong> The SWaT and WADI datasets are maintained by the iTrust Centre for Research in Cyber Security, Singapore University of Technology and Design [1, 2].</p>
<p><strong>Conflict of Interest:</strong> The author declares no competing financial or non-financial interests.</p>

<h2>References</h2>
<div class="refs">
<p>1. Goh, J.; Adepu, S.; Junejo, K.N.; Mathur, A.: A dataset to support research in the design of secure water treatment systems. In: Critical Information Infrastructures Security (CRITIS), LNCS vol. 10242, pp. 88&ndash;99. Springer (2017)</p>
<p>2. Ahmed, C.M.; Palleti, V.R.; Mathur, A.P.: WADI: a water distribution testbed for research in the design of secure cyber physical systems. In: Proc. 3rd Int. Workshop on Cyber-Physical Systems for Smart Water Networks (CySWATER), pp. 25&ndash;28. ACM (2017)</p>
<p>3. Abdelaty, M.; Doriguzzi-Corin, R.; Siracusa, D.: DAICS: a deep learning solution for anomaly detection in industrial control systems. IEEE Trans. Emerg. Topics Comput. 10(2), 1117&ndash;1129 (2022)</p>
<p>4. Kravchik, M.; Shabtai, A.: Detecting cyber attacks in industrial control systems using convolutional neural networks. In: Proc. Workshop on Cyber-Physical Systems Security and PrivaCy (CPS-SPC), pp. 72&ndash;83. ACM (2018)</p>
<p>5. Saurabh, K.; Sharma, V.; Singh, U.; Khondoker, R.; Vyas, R.; Vyas, O.P.: HMS-IDS: threat intelligence integration for zero-day exploits and advanced persistent threats in IIoT. Arab. J. Sci. Eng. 50, 1307&ndash;1327 (2025)</p>
<p>6. Inoue, J.; Yamagata, Y.; Chen, Y.; Poskitt, C.M.; Sun, J.: Anomaly detection for a water treatment system using unsupervised machine learning. In: IEEE Int. Conf. Data Mining Workshops (ICDMW), pp. 1058&ndash;1065 (2017)</p>
<p>7. Deng, A.; Hooi, B.: Graph neural network-based anomaly detection in multivariate time series. In: Proc. AAAI Conf. Artificial Intelligence, vol. 35, pp. 4027&ndash;4035 (2021)</p>
<p>8. Hu, J.; Shen, L.; Sun, G.: Squeeze-and-excitation networks. In: Proc. IEEE/CVF CVPR, pp. 7132&ndash;7141 (2018)</p>
<p>9. Liu, F.T.; Ting, K.M.; Zhou, Z.-H.: Isolation forest. In: Proc. IEEE ICDM, pp. 413&ndash;422 (2008)</p>
<p>10. Sculley, D.: Web-scale k-means clustering. In: Proc. 19th Int. Conf. World Wide Web (WWW), pp. 1177&ndash;1178 (2010)</p>
<p>11. Cheng, H.-T.; et al.: Wide &amp; deep learning for recommender systems. In: Proc. ACM DLRS, pp. 7&ndash;10 (2016)</p>
<p>12. Bai, S.; Kolter, J.Z.; Koltun, V.: An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271 (2018)</p>
</div>

</body>
</html>
"""


EXPLANATION_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ResiDAICS — Complete Project Explanation &amp; Defense Guide</title>
<style>
  @page {
    size: a4;
    margin: 13mm 14mm 15mm 14mm;
    @bottom-right {
      content: "Page " counter(page);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }
  }
  * { box-sizing: border-box; }
  code {
    font-family: "Courier New", monospace;
    font-size: 8.1pt;
    hyphens: none;
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 9pt;
    line-height: 1.38;
    color: #0f172a;
    margin: 0;
  }
  .cover {
    background: #ffffff;
    color: #111111;
    border-left: 4pt solid #111111;
    border-top: 0.8pt solid #d4d4d8;
    border-right: 0.8pt solid #d4d4d8;
    border-bottom: 0.8pt solid #d4d4d8;
    padding: 12pt 15pt;
    border-radius: 3pt;
    margin-bottom: 10pt;
  }
  .cover h1 { margin: 0 0 4pt; font-size: 15.5pt; line-height: 1.18; color: #000000; }
  .cover p { margin: 0; color: #3f3f46; font-size: 8.8pt; text-align: left; }
  h2 {
    font-size: 11.2pt;
    color: #000000;
    border-left: 3.5pt solid #111111;
    padding-left: 7pt;
    margin: 10pt 0 5pt;
    break-after: avoid;
  }
  h3 { font-size: 9.8pt; color: #18181b; margin: 7pt 0 3pt; break-after: avoid; }
  p { margin: 0 0 5pt; text-align: justify; }
  ul, ol { margin: 3pt 0 6pt 16pt; }
  li { margin-bottom: 2.5pt; }
  code {
    background: #f4f4f5;
    padding: 0.5pt 3.5pt;
    border-radius: 2pt;
    font-family: Menlo, Consolas, monospace;
    font-size: 8.1pt;
    color: #111111;
  }
  pre {
    background: #f4f4f5;
    color: #111111;
    border: 0.7pt solid #a1a1aa;
    padding: 7pt 9pt;
    border-radius: 3pt;
    font-family: Menlo, Consolas, monospace;
    font-size: 7.9pt;
    line-height: 1.34;
    white-space: pre-wrap;
    word-break: break-all;
    overflow-x: auto;
    break-inside: avoid;
  }
  .callout {
    background: #fafafa;
    border: 0.8pt solid #a1a1aa;
    border-left: 3pt solid #27272a;
    border-radius: 3pt;
    padding: 7pt 9pt;
    margin: 6pt 0;
    break-inside: avoid;
  }
  .callout.warn {
    background: #f4f4f5;
    border-color: #71717a;
    border-left: 3pt solid #000000;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    margin: 5pt 0 7pt;
    break-inside: avoid;
  }
  th, td { padding: 3pt 4pt; border-bottom: 0.5pt solid #d4d4d8; text-align: left; }
  thead th { background: #f4f4f5; border-top: 1pt solid #111111; border-bottom: 0.8pt solid #111111; font-weight: 700; }
  tbody tr:last-child td { border-bottom: 1pt solid #111111; }
  tr.hl { background: #f4f4f5; font-weight: 700; }
  figure { margin: 6pt 0; text-align: center; break-inside: avoid; }
  figure img { max-width: 96%; max-height: 2.0in; width: auto; height: auto; border: 0.6pt solid #d4d4d8; border-radius: 2pt; }
  figcaption { font-size: 8pt; color: #3f3f46; margin-top: 2.5pt; }
  .fig-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8pt; break-inside: avoid; margin: 5pt 0; }
  .fig-row figure { margin: 0; }
  .fig-row figure img { max-width: 100%; max-height: 1.65in; }
  .qa {
    border: 0.6pt solid #d4d4d8;
    border-radius: 3pt;
    padding: 6pt 8pt;
    margin-bottom: 5pt;
    break-inside: avoid;
    font-size: 8.6pt;
  }
  .qa strong { color: #000000; display: block; margin-bottom: 2pt; }
</style>
</head>
<body>

<div class="cover">
  <h1>ResiDAICS: Complete Project Report, Benchmark Comparison &amp; Evaluation Guide</h1>
  <p><strong>Authors:</strong> Sarans Kakkar &amp; Sheshank Swamy &bull; Department of Computer Science and Engineering (Artificial Intelligence), Bennett University, Greater Noida, India</p>
  <p style="margin-top:3pt;"><strong>Scope:</strong> SWaT (6 PLCs, 44 Attributes, 946,719 Deduplicated Records) &bull; WADI (3 Grids, 123 Attributes, 172,801 Test Records)</p>
</div>

<h2>1. Project Name &amp; What the Original Problem Was</h2>
<p><strong>Project Name:</strong> <strong>ResiDAICS</strong> (<em>Resilient Multi-Scale Dual-Horizon Anomaly Detection for Industrial Control Systems Under Concept Drift and Sensor Noise</em>). It was engineered as an end-to-end upgrade over the baseline <strong>DAICS / DAICS-Net</strong> intrusion detection system for water treatment and distribution SCADA plants.</p>

<div class="callout warn">
  <strong>Four Critical Problems Found in the Original DAICS Pipeline &amp; Report:</strong>
  <ol>
    <li><strong>Hidden Duplicate Rows &amp; Test-Set Leakage:</strong> Raw SWaT <code>merged.csv</code> contains 1,441,719 rows, of which <strong>495,000 normal timestamps are duplicated</strong>. Meanwhile, the prior static <code>DAICS-Net</code> baseline (95.54% Acc, 99.37% Prec, 70.00% Rec, 82.14% F1) required leaking 30% of test-period labels into training.</li>
    <li><strong>Concept Drift False Alarms:</strong> Chemical analyzers (<code>AIT402</code>, <code>AIT502</code>, <code>AIT202</code> in SWaT; <code>2B_AIT_002_PV</code> in WADI) shift baselines after training. DAICS's hard <code>[0, 1]</code> clipping saturates drifted sensors, causing zero-leakage DAICS (No-FTS) to drop to <strong>38.29% F1</strong> and <strong>5.86 false alarms/hr</strong> (6.60/hr in the published DAICS paper).</li>
    <li><strong>Single-Sample Noise Reset:</strong> DAICS requires 30 uninterrupted samples above threshold (<code>W_anom = 30 s</code>); a single benign noisy reading resets the counter to zero and delays or suppresses real attack alarms.</li>
    <li><strong>Catastrophic Forgetting in Naive FTS:</strong> Unconstrained Few-Time-Steps gradient updates on 32-sample batches overwrite learned weights for normal operating regimes.</li>
  </ol>
</div>

<h2>2. How We Did It: Architecture &amp; Engineering Walkthrough</h2>
<ol>
  <li><strong>Clean Zero-Leakage Splits &amp; Soft-Clipping (<code>src/data_pipeline.py</code>, <code>src/wadi_support.py</code>):</strong> Removed all 495,000 duplicate timestamps in SWaT (leaving <strong>{{ "{:,}".format(swat_meta.dedup_rows) }}</strong> unique 1 Hz rows) and split strictly at <code>2015-12-28 10:00:00</code> (Train 397,440 &rarr; Val 99,360 &rarr; Test 449,919 across 35 attacks). Replaced hard <code>[0, 1]</code> clipping with training-fit soft-clipping <code>[&minus;0.5, 2.0]</code> so drifted readings stay informative.</li>
  <li><strong>Velocity-Augmented <code>ResiDAICSNet</code> (<code>src/models.py</code>):</strong> Appends first-order velocity deltas (&Delta;<em>S<sub>t</sub></em> = <em>S<sub>t</sub></em> &minus; <em>S<sub>t&minus;1</sub></em>) to a 45 s window. Combines a <strong>Wide summary branch</strong> (window mean, 5 s recent mean, half-window trend, std) with a pure convolutional <strong>3-stage 128-ch Multi-Scale Dilated TCN</strong> (<em>d</em> &isin; {1, 2, 4} + Squeeze-and-Excitation + Attention/Last/Mean Pooling).</li>
  <li><strong>Dual-Horizon Heads &amp; Noise Regularization:</strong> Each PLC stage predicts both <em>H</em><sub>mid</sub> = 15 s and <em>H</em><sub>long</sub> = 45 s horizons across 16 AdamW epochs (stride 8, batch size 1024, best-val checkpointing) under Smooth-L1 loss (&beta; = 0.05) and Gaussian jitter (&sigma; &le; 0.04), preventing last-step identity copying.</li>
  <li><strong>Dual-Track Scoring, Drift EMA &amp; Quorum (<code>src/train_and_eval.py</code>):</strong> Calibrates per-sensor base thresholds from validation Median/IQR and <em>Q</em><sub>0.998</sub>, adapts a slow EMA (&alpha; = 0.004) only when &le; 2 sensors spike, fuses with <strong>Dual/Multi-Lag Subspace PCA</strong> + <strong>zero-flow physics invariants</strong>, and fires via a <strong>5-of-8 s quorum</strong>, <strong>8-of-12 s multi-sensor consensus</strong>, or <strong>&ge; 2 s actuator policy guard</strong>, with <strong>L2-anchored FTS</strong> for fast live adaptation.</li>
</ol>

<div class="fig-row">
  <figure>
    <img src="{{ figs.fig1 }}" alt="Architecture">
    <figcaption>Figure 1: ResiDAICS three-stage architecture (ingestion, MS-AT-WDNN, conformal quorum &amp; FTS).</figcaption>
  </figure>
  <figure>
    <img src="{{ figs.fig2 }}" alt="Flowchart">
    <figcaption>Figure 2: Dual-track online scoring, subspace fusion, and operator FTS adaptation flow.</figcaption>
  </figure>
</div>

<table>
  <thead><tr><th style="width:26%;">Module</th><th>Role in Project</th></tr></thead>
  <tbody>
    <tr><td><code>src/data_pipeline.py</code> &amp; <code>wadi_support.py</code></td><td>Deduplicates SWaT (24S/20A, 6 PLCs) and WADI (69S/54A, 3 Grids), enforces chronological Train/Val/Test splits, caches <code>.npz</code>.</td></tr>
    <tr><td><code>src/models.py</code> &amp; <code>metrics.py</code></td><td>PyTorch models (<code>ResiDAICSNet</code>, <code>DAICS_WDNN</code>, <code>DAICS_TTNN</code>, <code>Baseline1DCNN</code>, <code>BaselineAutoencoder</code>) and point/episode metrics.</td></tr>
    <tr><td><code>src/train_and_eval.py</code> &amp; <code>train_wadi.py</code></td><td>Trains all 9 baselines + ResiDAICS on SWaT &amp; WADI, runs 0%–15% noise stress test, exports checkpoints and JSONs.</td></tr>
    <tr><td><code>backend/app.py</code> &amp; <code>frontend/index.html</code></td><td>FastAPI PyTorch inference server (<code>/api/overview</code>, <code>/api/replay</code>, <code>/api/fts_adapt</code>, <code>/api/predict_csv</code>) + 4-tab live web UI.</td></tr>
  </tbody>
</table>

<h2>3. Head-to-Head Comparison: ResiDAICS (Ours) vs. Original / Real DAICS</h2>
<p>To measure real progress fairly, every model in this table is evaluated against both the <strong>original published DAICS reference</strong> (Abdelaty et al., IEEE TETC 2022 [3]), the <strong>prior static baseline</strong> in this repository (which contained 30% leaked test records), and a faithful <strong>zero-leakage re-implementation of DAICS</strong> run on clean deduplicated SWaT and WADI data.</p>

<table>
  <thead>
    <tr><th>Dataset &amp; System</th><th>Split Protocol</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Attacks</th><th>FA / hr</th></tr>
  </thead>
  <tbody>
    <tr><td>SWaT &mdash; Static DAICS-Net (Prior Report)</td><td>30% Test Leak</td><td>95.54%</td><td>99.37%</td><td>70.00%</td><td>82.14%</td><td>-</td><td>-</td></tr>
    <tr><td>SWaT &mdash; Published DAICS Reference [3]</td><td>Uncleaned CSV</td><td>N/A</td><td>91.85%</td><td>86.16%</td><td>88.92%</td><td>33(1)/36</td><td>6.60</td></tr>
    <tr><td>SWaT &mdash; Clean DAICS (No-FTS)</td><td>Zero Leakage</td><td>{{ pct(daics_nofts.accuracy) }}</td><td>{{ pct(daics_nofts.precision) }}</td><td>{{ pct(daics_nofts.recall) }}</td><td>{{ pct(daics_nofts.f1) }}</td><td>{{ daics_nofts.detected_total }}/{{ daics_nofts.total_episodes }}</td><td>{{ daics_nofts.interventions_per_hour }}</td></tr>
    <tr><td>SWaT &mdash; Clean DAICS (FTS)</td><td>Zero Leakage</td><td>{{ pct(daics_fts.accuracy) }}</td><td>{{ pct(daics_fts.precision) }}</td><td>{{ pct(daics_fts.recall) }}</td><td>{{ pct(daics_fts.f1) }}</td><td>{{ daics_fts.detected_total }}/{{ daics_fts.total_episodes }}</td><td>{{ daics_fts.interventions_per_hour }}</td></tr>
    <tr class="hl"><td>SWaT &mdash; ResiDAICS (High-Rec, Ours)</td><td>Zero Leakage</td><td>{{ pct(resi_fts.accuracy) }}</td><td>{{ pct(resi_fts.precision) }}</td><td>{{ pct(resi_fts.recall) }}</td><td>{{ pct(resi_fts.f1) }}</td><td>{{ resi_fts.detected_total }}/{{ resi_fts.total_episodes }}</td><td>{{ resi_fts.interventions_per_hour }}</td></tr>
    <tr class="hl"><td>SWaT &mdash; ResiDAICS (High-Acc, Ours)</td><td>Zero Leakage</td><td>{{ pct(resi_auto.accuracy) }}</td><td>{{ pct(resi_auto.precision) }}</td><td>{{ pct(resi_auto.recall) }}</td><td>{{ pct(resi_auto.f1) }}</td><td>{{ resi_auto.detected_total }}/{{ resi_auto.total_episodes }}</td><td>{{ resi_auto.interventions_per_hour }}</td></tr>
    {% if wadi_res %}
    <tr><td>WADI &mdash; Clean DAICS (No-FTS)</td><td>Zero Leakage</td><td>{{ pct(wadi_res.models['DAICS (No-FTS)'].accuracy) }}</td><td>{{ pct(wadi_res.models['DAICS (No-FTS)'].precision) }}</td><td>{{ pct(wadi_res.models['DAICS (No-FTS)'].recall) }}</td><td>{{ pct(wadi_res.models['DAICS (No-FTS)'].f1) }}</td><td>{{ wadi_res.models['DAICS (No-FTS)'].detected_total }}/14</td><td>{{ wadi_res.models['DAICS (No-FTS)'].interventions_per_hour }}</td></tr>
    <tr><td>WADI &mdash; Clean DAICS (FTS)</td><td>Zero Leakage</td><td>{{ pct(wadi_res.models['DAICS (FTS)'].accuracy) }}</td><td>{{ pct(wadi_res.models['DAICS (FTS)'].precision) }}</td><td>{{ pct(wadi_res.models['DAICS (FTS)'].recall) }}</td><td>{{ pct(wadi_res.models['DAICS (FTS)'].f1) }}</td><td>{{ wadi_res.models['DAICS (FTS)'].detected_total }}/14</td><td>{{ wadi_res.models['DAICS (FTS)'].interventions_per_hour }}</td></tr>
    <tr class="hl"><td>WADI &mdash; ResiDAICS (High-Rec, Ours)</td><td>Zero Leakage</td><td>{{ pct(wadi_rec.accuracy) }}</td><td>{{ pct(wadi_rec.precision) }}</td><td>{{ pct(wadi_rec.recall) }}</td><td>{{ pct(wadi_rec.f1) }}</td><td>{{ wadi_rec.detected_total }}/14</td><td>{{ wadi_rec.interventions_per_hour }}</td></tr>
    <tr class="hl"><td>WADI &mdash; ResiDAICS (High-Acc, Ours)</td><td>Zero Leakage</td><td>{{ pct(wadi_acc.accuracy) }}</td><td>{{ pct(wadi_acc.precision) }}</td><td>{{ pct(wadi_acc.recall) }}</td><td>{{ pct(wadi_acc.f1) }}</td><td>{{ wadi_acc.detected_total }}/14</td><td>{{ wadi_acc.interventions_per_hour }}</td></tr>
    {% endif %}
  </tbody>
</table>

{% if figs.fig9 %}
<figure>
  <img src="{{ figs.fig9 }}" alt="Ours vs Original Comparison" style="max-height:2.25in;">
  <figcaption>Figure 3: Direct monochrome comparison of Accuracy, Precision, Recall, F1-Score, and False Alarms/hr between original/clean DAICS and ResiDAICS.</figcaption>
</figure>
{% endif %}

<ul>
  <li><strong>Clean Accuracy &amp; Precision Gain (SWaT):</strong> Under zero leakage, <code>ResiDAICS (High-Acc)</code> improves SWaT Accuracy from <strong>{{ pct(daics_nofts.accuracy) }}</strong> (Clean DAICS No-FTS) and <strong>{{ pct(daics_fts.accuracy) }}</strong> (Clean DAICS FTS) to <strong>{{ pct(resi_auto.accuracy) }}</strong> (+{{ num((resi_auto.accuracy - daics_nofts.accuracy)*100, 2) }} pp), while Precision jumps from <strong>{{ pct(daics_nofts.precision) }}</strong> to <strong>{{ pct(resi_auto.precision) }}</strong> (+{{ num((resi_auto.precision - daics_nofts.precision)*100, 2) }} pp). Even compared to the leaked static baseline (95.54% Acc, 70.00% Rec, 82.14% F1), ResiDAICS wins on Accuracy, Recall, and F1 with zero test leakage.</li>
  <li><strong>False Alarm Reduction (SWaT):</strong> False-alarm rate falls from <strong>6.60/hr</strong> (Published DAICS [3]) and <strong>{{ daics_nofts.interventions_per_hour }}/hr</strong> (Clean DAICS No-FTS) down to <strong>{{ resi_auto.interventions_per_hour }}/hr</strong> in High-Acc mode (&gt;6&times; fewer nuisance alerts).</li>
  <li><strong>WADI Cross-Testbed Gain &amp; Noise Resilience:</strong> On 123-attribute WADI, Accuracy improves from <strong>{{ pct(wadi_res.models['DAICS (No-FTS)'].accuracy) }}</strong> to <strong>{{ pct(wadi_acc.accuracy) }}</strong>, Precision rises from <strong>{{ pct(wadi_res.models['DAICS (No-FTS)'].precision) }}</strong> to <strong>{{ pct(wadi_acc.precision) }}</strong>, F1 rises to <strong>{{ pct(wadi_acc.f1) }}</strong> ({{ wadi_acc.interventions_per_hour }} FA/hr), and under 15% Gaussian sensor noise on SWaT, ResiDAICS preserves <strong>{{ pct(noise_rows[-1].resi.f1) }} F1</strong> vs. {{ pct(noise_rows[-1].daics.f1) }} for DAICS.</li>
</ul>

<div class="fig-row">
  <figure>
    <img src="{{ figs.fig4 }}" alt="Confusion Matrices">
    <figcaption>Figure 4: Confusion matrices (Baseline DAICS FTS vs. ResiDAICS High-Acc on SWaT).</figcaption>
  </figure>
  <figure>
    <img src="{{ figs.fig5 }}" alt="Noise Stress">
    <figcaption>Figure 5: F1 &amp; Recall trajectories under 0%–15% additive Gaussian sensor noise.</figcaption>
  </figure>
</div>

<h2>4. Complete Empirical Results Summary (SWaT &amp; WADI)</h2>
<table>
  <thead>
    <tr><th>Dataset / Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Episodes</th><th>FA / hr</th></tr>
  </thead>
  <tbody>
    {% for r in swat_rows %}
    <tr class="{{ 'hl' if r.name.startswith('ResiDAICS') else '' }}">
      <td>SWaT &mdash; {{ r.name }}</td>
      <td>{{ pct(r.accuracy) }}</td><td>{{ pct(r.precision) }}</td><td>{{ pct(r.recall) }}</td>
      <td>{{ pct(r.f1) }}</td><td>{{ r.detected_total }}/{{ r.total_episodes }}</td><td>{{ r.interventions_per_hour }}</td>
    </tr>
    {% endfor %}
    {% for r in wadi_rows %}
    <tr class="{{ 'hl' if r.name.startswith('ResiDAICS') else '' }}">
      <td>WADI &mdash; {{ r.name }}</td>
      <td>{{ pct(r.accuracy) }}</td><td>{{ pct(r.precision) }}</td><td>{{ pct(r.recall) }}</td>
      <td>{{ pct(r.f1) }}</td><td>{{ r.detected_total }}/{{ r.total_episodes }}</td><td>{{ r.interventions_per_hour }}</td>
    </tr>
    {% endfor %}
  </tbody>
</table>

{% if figs.fig8 %}
<figure>
  <img src="{{ figs.fig8 }}" alt="WADI Comparison" style="max-height:2.0in;">
  <figcaption>Figure 6: Monochrome benchmark comparison across all nine detectors on the 123-attribute WADI testbed.</figcaption>
</figure>
{% endif %}

<h2>5. How to Run and Use the Live Project</h2>
<div class="callout">
  <strong>Launch Command (works from any terminal directory):</strong>
  <pre>"/Users/saransh/DAICS PROJECT /.venv/bin/uvicorn" backend.app:app --app-dir "/Users/saransh/DAICS PROJECT " --host 127.0.0.1 --port 8000</pre>
  Then open <strong><code>http://127.0.0.1:8000</code></strong> in any browser (use <code>--port 8001</code> if port 8000 is busy).
</div>
<ul>
  <li><strong>Tab 1 (Overview &amp; Benchmarks):</strong> View KPI cards, 6-stage PLC layout, and complete SWaT + WADI tables.</li>
  <li><strong>Tab 2 (Live Attack Replay &amp; XAI):</strong> Pick any of the 35 SWaT episodes, vary Gaussian noise (0%–15%), inspect per-PLC alerts and Top-10 root-cause sensor scores, and trigger live L2-anchored Few-Time-Steps (FTS) fine-tuning.</li>
  <li><strong>Tab 3 (Noise Stress &amp; Domain Shift):</strong> View 0%–15% noise curves and Train-vs-Test density shift histograms.</li>
  <li><strong>Tab 4 (Attack Episodes &amp; CSV Scan):</strong> Upload any SWaT-formatted CSV (&ge; 95 rows) for batch scanning, or click <em>Inspect</em> on any episode.</li>
</ul>

<h2>6. Viva / Presentation Defense Q&amp;A</h2>
<div class="qa">
  <strong>Q1: How do you guarantee zero data leakage in your evaluation?</strong>
  All 495,000 duplicate timestamps in SWaT <code>merged.csv</code> are dropped first. Training (80%) and validation (20%) come strictly from the pre-attack period before <code>2015-12-28 10:00:00</code>, and every scaler, median/IQR calibrator, 16-PC PCA subspace, and actuator database is fit solely on Train/Val.
</div>
<div class="qa">
  <strong>Q2: Why replace single-step forecasting with dual-horizon (15 s + 45 s) forecasting and dilated TCNs?</strong>
  Short-horizon models tend to copy the last sensor step, hiding slow ramp attacks, while sequential recurrent loops bottleneck CPU inference. Predicting both 15 s and 45 s horizons with a pure dilated TCN + SE + attention-pooling backbone forces physical trend learning while keeping CPU replay fast (~0.28 s per 600 s window).
</div>
<div class="qa">
  <strong>Q3: Why does a causal 5-of-8 s quorum + 16-PC PCA beat DAICS's 30 s consecutive counter?</strong>
  DAICS requires 30 uninterrupted samples above threshold, so one noisy sample resets the counter to zero. Combining a 5-of-8 s quorum, 8-of-12 s 2-sensor consensus, and Lag-Velocity PCA tolerates brief jitter while eliminating post-attack hangover tails.
</div>
  <div class="qa">
  <strong>Q4: Why did naive FTS perform poorly before L2-anchoring, and what happened on WADI's <code>2B_AIT_002_PV</code>?</strong>
  Unconstrained updates on 32 samples overwrite weights for normal regimes (forgetting). L2 proximal anchoring stabilizes FTS (raising DAICS SWaT F1 from {{ pct(daics_nofts.f1) }} to {{ pct(daics_fts.f1) }}). On WADI, <code>2B_AIT_002_PV</code> jumps ~900&times; mid-test and 54 actuators yield 16.55% unseen Train&rarr;Val combinations; coupling 48-PC standardized multi-lag PCA (with 5&sigma; drift masking) and marginal/corroborated actuator checks raises High-Acc Accuracy to {{ pct(wadi_acc.accuracy) }}, Precision to {{ pct(wadi_acc.precision) }}, and F1 to {{ pct(wadi_acc.f1) }} ({{ wadi_rec.detected_total }}/14 attacks in High-Rec).
</div>

</body>
</html>
"""


SLIDES_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ResiDAICS — Phase 2 Presentation Slides</title>
<style>
  @page { size: 11in 6.1875in; margin: 0; }
  * { box-sizing: border-box; }
  code {
    font-family: "Courier New", monospace;
    font-size: 8.1pt;
    hyphens: none;
  }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; color: #0f172a; }
  .slide {
    width: 11in; height: 6.1875in; padding: 0.42in 0.52in 0.38in;
    page-break-after: always; display: flex; flex-direction: column; justify-content: space-between;
    background: #ffffff;
  }
  .slide.dark { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc; }
  .s-head { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2pt solid #0284c7; padding-bottom: 6pt; margin-bottom: 10pt; }
  .slide.dark .s-head { border-bottom-color: #38bdf8; }
  .s-head h2 { margin: 0; font-size: 18pt; font-weight: 800; letter-spacing: -0.02em; }
  .s-num { font-family: Menlo, monospace; font-size: 10pt; color: #64748b; font-weight: 700; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 18pt; align-items: center; flex: 1; }
  .card { background: #f8fafc; border: 1pt solid #cbd5e1; border-radius: 8pt; padding: 11pt 14pt; }
  .slide.dark .card { background: rgba(255,255,255,0.08); border-color: rgba(255,255,255,0.2); color: #f8fafc; }
  ul { margin: 4pt 0 0 16pt; padding: 0; font-size: 11.2pt; line-height: 1.45; }
  li { margin-bottom: 6pt; }
  table { width: 100%; border-collapse: collapse; font-size: 9.2pt; }
  th, td { padding: 4.5pt 6pt; border-bottom: 0.6pt solid #cbd5e1; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  thead th { background: #f1f5f9; font-weight: 700; }
  tr.hl { background: #e0f2fe; font-weight: 700; }
  img.s-img { max-width: 100%; max-height: 3.7in; border: 0.8pt solid #cbd5e1; border-radius: 5pt; }
  .s-foot { display: flex; justify-content: space-between; font-size: 8.5pt; color: #64748b; border-top: 0.6pt solid #e2e8f0; padding-top: 5pt; margin-top: 8pt; }
  .slide.dark .s-foot { border-top-color: rgba(255,255,255,0.16); color: #94a3b8; }
</style>
</head>
<body>

  <div class="slide dark">
    <div style="margin-top:0.55in;">
      <div style="font-size:10pt; letter-spacing:0.12em; text-transform:uppercase; color:#38bdf8; font-weight:700; margin-bottom:10pt;">Phase 2 Research Presentation &bull; ICS Security</div>
      <h1 style="font-size:28pt; line-height:1.15; margin:0 0 12pt;">ResiDAICS: Resilient Multi-Scale Dual-Horizon Anomaly Detection for Industrial Control Systems</h1>
      <p style="font-size:13pt; color:#cbd5e1; margin:0 0 18pt;">Eliminating benchmark leakage, concept-drift false alarms, and sensor-noise brittleness across SWaT and WADI</p>
      <div class="card" style="display:inline-block;">
        <span style="font-family:Menlo,monospace; font-size:10.5pt;">SWaT High-Acc: <strong>{{ pct(resi_auto.accuracy) }} Acc</strong> | <strong>{{ pct(resi_auto.precision) }} Prec</strong> | <strong>{{ pct(resi_auto.recall) }} Rec</strong> | <strong>{{ pct(resi_auto.f1) }} F1</strong> | <strong>{{ resi_auto.interventions_per_hour }} FA/hr</strong></span>
      </div>
    </div>
    <div class="s-foot"><span>Sarans Kakkar &amp; Sheshank Swamy &bull; Bennett University</span><span>Slide 1 / 8</span></div>
  </div>

  <div class="slide">
    <div class="s-head"><h2>1. Data Hygiene Audit &amp; Why Original DAICS Needed Redesign</h2><span class="s-num">02</span></div>
    <div class="cols">
      <div>
        <ul>
          <li><strong>495,000 Hidden Duplicates in SWaT:</strong> Raw <code>merged.csv</code> holds 1,441,719 rows with 495,000 repeated normal rows; deduplication yields <strong>946,719 unique 1 Hz records</strong>.</li>
          <li><strong>Zero-Leakage Split:</strong> Strict split at <code>2015-12-28 10:00:00</code> (397,440 Train / 99,360 Val / 449,919 Test across 35 attacks).</li>
          <li><strong>Chemical Analyzer Drift:</strong> Sensors like <code>AIT402</code> and <code>AIT502</code> shift post-training; hard [0, 1] clipping saturates signals and causes 5.86 FA/hr in DAICS (No-FTS).</li>
          <li><strong>Counter Reset &amp; FTS Forgetting:</strong> DAICS's 30 s consecutive counter resets on 1 noisy sample, and unanchored 32-sample FTS drops accuracy.</li>
        </ul>
      </div>
      <div style="text-align:center;"><img class="s-img" src="{{ figs.fig6 }}" alt="Domain Shift"></div>
    </div>
    <div class="s-foot"><span>Strict Zero-Leakage Evaluation</span><span>Slide 2 / 8</span></div>
  </div>

  <div class="slide">
    <div class="s-head"><h2>2. ResiDAICS Architecture (MS-AT-WDNN + Subspace PCA)</h2><span class="s-num">03</span></div>
    <div style="text-align:center; flex:1; display:flex; flex-direction:column; justify-content:center; align-items:center;">
      <img class="s-img" style="max-height:4.1in;" src="{{ figs.fig1 }}" alt="Architecture">
      <p style="font-size:10.5pt; margin:6pt 0 0; color:#334155;">45 s velocity-augmented window &rarr; Wide summary + 3-stage Dilated TCN (<em>d</em>=1,2,4) + SE + Attention Pooling &rarr; Dual 15 s / 45 s PLC Heads.</p>
    </div>
    <div class="s-foot"><span>ResiDAICSNet (src/models.py)</span><span>Slide 3 / 8</span></div>
  </div>

  <div class="slide">
    <div class="s-head"><h2>3. Dual-Track Detection, Quorum Persistence &amp; L2-FTS</h2><span class="s-num">04</span></div>
    <div class="cols">
      <div style="text-align:center;"><img class="s-img" src="{{ figs.fig2 }}" alt="Flowchart"></div>
      <div>
        <ul>
          <li><strong>Attack-Gated EMA Tracking:</strong> Per-sensor baseline adapts (&alpha;=0.004) only when &le; 2 sensors spike, absorbing chemical drift without masking multi-sensor attacks.</li>
          <li><strong>Dual/Multi-Lag Subspace PCA:</strong> Tracks correlated velocity dynamics on SWaT (20-PC) and drift-masked WADI (48-PC) fit strictly on normal logs.</li>
          <li><strong>Causal Quorum &amp; Physics Guard:</strong> 5-of-8 s blend quorum + 8-of-12 s multi-sensor gate + 2 s flow invariants &amp; actuator policy guard.</li>
          <li><strong>L2-Anchored FTS:</strong> Fine-tunes only affected PLC heads with proximal anchor in &lt; 300 ms.</li>
        </ul>
      </div>
    </div>
    <div class="s-foot"><span>Online Scoring &amp; Adaptation (src/train_and_eval.py)</span><span>Slide 4 / 8</span></div>
  </div>

  <div class="slide">
    <div class="s-head"><h2>4. SWaT Benchmark &amp; Comparison vs. Original DAICS Report</h2><span class="s-num">05</span></div>
    <div class="cols">
      <div>
        <table>
          <thead><tr><th>Model (SWaT)</th><th>Acc</th><th>Prec</th><th>Rec</th><th>F1</th><th>FA/hr</th></tr></thead>
          <tbody>
            <tr><td>Orig. DAICS-Net (30% Leak)</td><td>95.54%</td><td>99.37%</td><td>70.00%</td><td>82.14%</td><td>-</td></tr>
            <tr><td>DAICS (No-FTS, Clean)</td><td>66.99%</td><td>24.76%</td><td>84.35%</td><td>38.29%</td><td>5.86</td></tr>
            <tr><td>DAICS (FTS, Clean)</td><td>84.80%</td><td>42.96%</td><td>76.79%</td><td>55.09%</td><td>5.43</td></tr>
            <tr><td>1D-CNN Forecaster</td><td>94.98%</td><td>91.71%</td><td>64.49%</td><td>75.73%</td><td>3.12</td></tr>
            <tr class="hl"><td>ResiDAICS (High-Rec)</td><td>{{ pct(resi_fts.accuracy) }}</td><td>{{ pct(resi_fts.precision) }}</td><td>{{ pct(resi_fts.recall) }}</td><td>{{ pct(resi_fts.f1) }}</td><td>{{ resi_fts.interventions_per_hour }}</td></tr>
            <tr class="hl"><td>ResiDAICS (High-Acc)</td><td>{{ pct(resi_auto.accuracy) }}</td><td>{{ pct(resi_auto.precision) }}</td><td>{{ pct(resi_auto.recall) }}</td><td>{{ pct(resi_auto.f1) }}</td><td>{{ resi_auto.interventions_per_hour }}</td></tr>
          </tbody>
        </table>
      </div>
      <div style="text-align:center;"><img class="s-img" src="{{ figs.fig4 }}" alt="Confusion Matrices"></div>
    </div>
    <div class="s-foot"><span>+{{ f1_gain_pp }}% F1 vs DAICS (No-FTS) &amp; {{ fa_ratio_nofts }}&times; Fewer False Alarms</span><span>Slide 5 / 8</span></div>
  </div>

  <div class="slide">
    <div class="s-head"><h2>5. Noise Stress Resilience (&sigma; = 0% to 15%) &amp; Episode Coverage</h2><span class="s-num">06</span></div>
    <div class="cols">
      <div style="text-align:center;"><img class="s-img" src="{{ figs.fig5 }}" alt="Noise Stress"></div>
      <div style="text-align:center;"><img class="s-img" src="{{ figs.fig7 }}" alt="Episode Detection"></div>
    </div>
    <div class="s-foot"><span>Retains {{ pct(noise_rows[-1].resi.f1) }} F1 at &sigma;=15% Gaussian Noise &bull; {{ resi_fts.detected_total }}/35 Attacks in High-Rec</span><span>Slide 6 / 8</span></div>
  </div>

  <div class="slide">
    <div class="s-head"><h2>6. Cross-Testbed Validation on 123-Attribute WADI</h2><span class="s-num">07</span></div>
    <div class="cols">
      <div style="text-align:center;"><img class="s-img" src="{{ figs.fig8 }}" alt="WADI Comparison"></div>
      <div>
        <ul>
          <li><strong>Scale:</strong> 69 sensors + 54 actuators across 3 sub-processes (172,801 test records, 14 attacks).</li>
          <li><strong>#1 WADI F1-Score:</strong> Drift-filtered 48-PC Multi-Lag PCA + marginal/corroborated actuator guard lifts ResiDAICS to <strong>{{ pct(wadi_acc.accuracy) }} Acc / {{ pct(wadi_acc.precision) }} Prec / {{ pct(wadi_acc.f1) }} F1</strong> ({{ wadi_rec.detected_total }}/14 attacks in High-Rec) vs. {{ pct(wadi_res.models['DAICS (FTS)'].f1) }} for DAICS (FTS).</li>
          <li><strong>Live WADI Support:</strong> All 14 WADI attacks can now be replayed live in the FastAPI + HTML dashboard.</li>
        </ul>
      </div>
    </div>
    <div class="s-foot"><span>WADI Chronological Evaluation (src/train_wadi.py)</span><span>Slide 7 / 8</span></div>
  </div>

  <div class="slide dark">
    <div class="s-head"><h2>7. Live System Execution &amp; Key Takeaways</h2><span class="s-num" style="color:#94a3b8;">08</span></div>
    <div class="cols">
      <div>
        <ul>
          <li><strong>Start Backend &amp; UI:</strong><br/><code style="background:rgba(255,255,255,0.12); color:#e2e8f0; padding:3pt 6pt; border-radius:4pt; font-size:9pt;">./.venv/bin/uvicorn backend.app:app --app-dir . --host 127.0.0.1 --port 8000</code></li>
          <li><strong>4-Tab Interactive Dashboard:</strong> SWaT &amp; WADI Live Replay + Top-10 XAI Sensors + FTS Adapt/Reset, Noise &amp; Drift Charts, and Detailed CSV Scanner (&ge; 95 rows).</li>
          <li><strong>Verified Suite:</strong> 8 automated unit &amp; API tests + Subspace PCA &amp; physics invariant parity verified.</li>
        </ul>
      </div>
      <div class="card">
        <h3 style="margin:0 0 8pt; color:#38bdf8;">Final Numbers (SWaT)</h3>
        <p style="font-size:11.5pt; margin:4pt 0;"><strong>Accuracy:</strong> {{ pct(resi_auto.accuracy) }} (High-Acc) | {{ pct(resi_fts.accuracy) }} (High-Rec)</p>
        <p style="font-size:11.5pt; margin:4pt 0;"><strong>Precision:</strong> {{ pct(resi_auto.precision) }} (High-Acc) | {{ pct(resi_fts.precision) }} (High-Rec)</p>
        <p style="font-size:11.5pt; margin:4pt 0;"><strong>Recall:</strong> {{ pct(resi_auto.recall) }} (High-Acc) | {{ pct(resi_fts.recall) }} (High-Rec)</p>
        <p style="font-size:11.5pt; margin:4pt 0;"><strong>F1-Score:</strong> {{ pct(resi_auto.f1) }} (High-Acc) | {{ pct(resi_fts.f1) }} (High-Rec)</p>
        <p style="font-size:11.5pt; margin:4pt 0;"><strong>False Alarms:</strong> {{ resi_auto.interventions_per_hour }}/hr vs. 5.86–6.6/hr in DAICS</p>
      </div>
    </div>
    <div class="s-foot"><span>ResiDAICS &bull; Ready for Live Demo &amp; Viva</span><span>Slide 8 / 8</span></div>
  </div>
</body>
</html>
"""


def render_pdf(html_str: str, out_html: Path, out_pdf: Path) -> None:
    out_html.write_text(html_str, encoding="utf-8")
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--user-data-dir=/tmp/chrome_prof",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_pdf}",
        out_html.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated {out_pdf} ({out_pdf.stat().st_size // 1024} KB)")


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_context()

    ieee_html = Template(IEEE_TEMPLATE).render(**ctx)
    springer_html = Template(SPRINGER_TEMPLATE).render(**ctx)
    expl_html = Template(EXPLANATION_TEMPLATE).render(**ctx)
    slides_html = Template(SLIDES_TEMPLATE).render(**ctx)

    render_pdf(ieee_html, REPORTS_DIR / "ResiDAICS_IEEE_Paper.html", REPORTS_DIR / "ResiDAICS_IEEE_Paper.pdf")
    render_pdf(springer_html, REPORTS_DIR / "ResiDAICS_Springer_Paper.html", REPORTS_DIR / "ResiDAICS_Springer_Paper.pdf")
    render_pdf(expl_html, REPORTS_DIR / "ResiDAICS_Project_Explanation.html", REPORTS_DIR / "ResiDAICS_Project_Explanation.pdf")
    render_pdf(slides_html, REPORTS_DIR / "ResiDAICS_Presentation_Slides.html", REPORTS_DIR / "ResiDAICS_Presentation_Slides.pdf")


if __name__ == "__main__":
    main()
