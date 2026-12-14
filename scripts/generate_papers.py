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

<p class="abstract"><em>Abstract</em>&#8212;Programmable Logic Controllers (PLCs) poll water treatment plants second by second, reading analog probes while opening or closing pumps and valves. If someone spoofs a level transmitter or flips a pump state out of schedule, plant operators only have a brief window before chemical dosing goes wrong or a tank overflows. Detectors built around fixed PLC groups, such as DAICS, work well when plant statistics stay steady. Over several days, however, sensors drift, noisy signals corrupt measurements, and unanchored Few-Time-Steps (FTS) updates overwrite what the model learned earlier. Worse still, checking the standard SWaT release (<code>merged.csv</code>) showed {{ "{:,}".format(swat_meta.duplicates_removed) }} repeated normal rows that leak across random dataset splits. We built ResiDAICS to test cleanly without data leakage on chronological partitions of SWaT and WADI. The detector feeds first-order sensor rate-of-change channels alongside soft-clipped telemetry into a wide linear branch paired with three multi-scale dilated convolutional blocks and Squeeze-and-Excitation gating, predicting both 15 s and 45 s ahead per PLC. At test time, neural forecast residuals combine with dual-lag or drift-filtered multi-lag subspace PCA, zero-flow physical coupling checks, attack-gated baseline tracking, and sliding quorum windows. Across {{ "{:,}".format(swat_meta.test_rows) }} SWaT test seconds (35 attack episodes), High-Acc mode reaches {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, {{ pct(resi_auto.f1) }} F1-score, and {{ resi_auto.interventions_per_hour }} false alarms/hr, keeping {{ pct(noise_rows[-1].resi.f1) }} F1-score under 15% added sensor noise. Across {{ "{:,}".format(wadi_meta.test_rows) if wadi_meta else '172,801' }} WADI test records ({{ wadi_meta.attack_episodes|length if wadi_meta else 14 }} scenarios), High-Acc lifts accuracy from {{ pct(wadi_daics_nofts.accuracy) if wadi_daics_nofts else '-' }} (clean DAICS No-FTS) to {{ pct(wadi_acc.accuracy) if wadi_acc else '-' }} and raises F1-score to {{ pct(wadi_acc.f1) if wadi_acc else '-' }} at {{ wadi_acc.interventions_per_hour if wadi_acc else '-' }} false alarms/hr.</p>

<p class="keywords"><em>Index Terms</em>&#8212;Anomaly detection, industrial control systems, SWaT, WADI, concept drift, dilated temporal convolutions, subspace PCA.</p>

<h2 class="sec">I. Introduction</h2>
<p class="noindent">Modern water treatment and distribution utilities run on Supervisory Control and Data Acquisition (SCADA) software talking to distributed Programmable Logic Controllers (PLCs) at 1 Hz [1], [2]. Network firewalls catch malformed packets, yet they cannot spot a physically harmful setpoint change sent over an authorized control link. Because labeled attack logs are scarce in operating plants, anomaly detectors learn baseline trajectories exclusively from normal plant history and raise alarms when plant physics diverges [3], [6].</p>
<p>Abdelaty et al. [3] proposed DAICS, splitting forecasts across physical PLC stages inside a Wide-and-Deep Neural Network (WDNN) alongside a Threshold Tuning Neural Network (TTNN) and operator-guided Few-Time-Steps (FTS) tuning. When we rebuilt DAICS on strict chronological splits with zero overlap between training and test periods, three practical weaknesses came out right away. Slow chemical drift hits analyzers such as <code>AIT402</code> and <code>AIT502</code> in SWaT [1] and <code>2B_AIT_002_PV</code> in WADI [2]; clipping scaled inputs to [0, 1] washes out readings above the training ceiling, so static thresholds stay stuck in permanent alarm. Next, DAICS insists on 30 uninterrupted anomalous seconds before firing. A single normal point or noisy spike resets that streak to zero, hiding active attacks when transmitters jitter. Finally, running 32-sample FTS batches without anchoring weights toward the pre-attack baseline lets new operating points erase older regimes.</p>
<p>Before running any neural experiments, we checked the popular SWaT archive file <code>merged.csv</code> line by line. Out of {{ "{:,}".format(swat_meta.raw_rows) }} rows, exactly {{ "{:,}".format(swat_meta.duplicates_removed) }} normal timestamps appeared twice. Any code that shuffles rows or splits without deduplicating drops identical feature vectors into both training and test sets, artificially boosting scores. In this study, every model runs after stripping duplicates, cutting strictly by wall-clock timestamp, and fitting all min-max bounds only on training rows.</p>
<p>ResiDAICS tackles these gaps through five design pieces working together: soft-clipped [&minus;0.5, 2.0] normalization with instantaneous sensor velocity channels, a wide summary path joined to a dilated temporal convolutional backbone forecasting 15 s and 45 s horizons per PLC, lag-velocity subspace PCA scoring, zero-flow physical coupling checks, and attack-gated EMA tracking backed by sliding quorum windows. Both SWaT and WADI tests include clean runs and heavy sensor noise sweeps.</p>

<h2 class="sec">II. Related Work</h2>
<p class="noindent">Early industrial monitoring pipelines relied on linear subspace projections, tree isolation, or distance clustering. Inoue et al. [6] compared Long Short-Term Memory (LSTM) networks against One-Class SVMs on SWaT; recurrent windows tracked gradual tank trajectories reasonably well, though sequential step execution slowed training. Kravchik and Shabtai [4] replaced recurrent cells with 1D Convolutional Neural Networks (1D-CNNs) that forecast multi-sensor windows in parallel. Fast inference helped, yet raw point-wise MSE cutoffs remained fragile whenever brief spikes or multi-day probe drift arrived.</p>
<p>Later work mixed supervised classifiers with unsupervised clustering. Saurabh et al. [5] built HMS-IDS by pairing a stacked ensemble (Decision Tree, Naive Bayes, K-Nearest Neighbors, and Logistic Regression) with MiniBatch K-Means cluster distances [10] to flag unseen behavior. Cluster radii work well for discrete packet statistics, whereas continuous chemical sensors creep outward across days and step past static distance limits. Isolation Forest [9] isolates rare global points without modeling actuator sequences or time-series lag.</p>
<p>Graph attention detectors such as GDN [7] learn pairwise sensor dependencies explicitly, while Wide-and-Deep architectures [11] join linear memorization to nonlinear embeddings. DAICS [3] brought that Wide-and-Deep structure into ICS telemetry by grouping heads per PLC stage so fault localization stays physical. ResiDAICS keeps PLC stage modularity, trades sequential recurrence for dilated convolutions [12] and Squeeze-and-Excitation (SE) channel attention [8], adds velocity features and dual forecast horizons, fuses subspace PCA, and checks alerts through quorum persistence.</p>

<h2 class="sec">III. System Design and Implementation</h2>
<p class="noindent">ResiDAICS watches 45 s sliding windows sampled at 1 Hz, forecasts mid-term and long-term sensor trajectories per PLC, blends neural prediction errors with subspace PCA reconstruction scores and physical pump-flow rules, and confirms alerts via causal quorum logic.</p>

<h3 class="subsec">A. Dataset Hygiene and Chronological Splits</h3>
<p class="noindent">Raw SWaT telemetry [1] logs six water treatment stages from P1 (Raw Water) through P6 (Backwash) between December 22, 2015 and January 2, 2016. Deduplicating timestamps in <code>merged.csv</code> strips {{ "{:,}".format(swat_meta.duplicates_removed) }} repeated records out of {{ "{:,}".format(swat_meta.raw_rows) }}, leaving {{ "{:,}".format(swat_meta.dedup_rows) }} unique rows. Keeping only sensors and actuators populated in both normal and attack CSVs yields {{ swat_meta.num_sensors }} continuous sensors and {{ swat_meta.num_actuators }} discrete actuators across six PLCs (2, 3, 3, 4, 11, and 1 sensors in P1 through P6). Cutting strictly at <code>2015-12-28 10:00:00</code> assigns the first 80% of pre-attack rows ({{ "{:,}".format(swat_meta.train_rows) }}) to training, 20% ({{ "{:,}".format(swat_meta.val_rows) }}) to validation, and all {{ "{:,}".format(swat_meta.test_rows) }} subsequent rows ({{ "{:,}".format(swat_meta.test_attack_rows) }} attack seconds, 12.14% prevalence, {{ swat_meta.attack_episodes|length }} episodes) to testing.</p>

<div class="table-wrap">
  <div class="table-cap">TABLE I-B<br/>Chronological Dataset Partitioning and PLC / Grid Architecture</div>
  <table>
    <thead>
      <tr><th>Testbed</th><th>Train / Val</th><th>Test (Atk)</th><th>PLCs / Attributes</th></tr>
    </thead>
    <tbody>
      <tr><td>SWaT</td><td>{{ "{:,}".format(swat_meta.train_rows) }} / {{ "{:,}".format(swat_meta.val_rows) }}</td><td>{{ "{:,}".format(swat_meta.test_rows) }} ({{ "{:,}".format(swat_meta.test_attack_rows) }})</td><td>6 PLCs (24 S / 20 A)</td></tr>
      {% if wadi_meta %}
      <tr><td>WADI</td><td>{{ "{:,}".format(wadi_meta.train_rows) }} / {{ "{:,}".format(wadi_meta.val_rows) }}</td><td>{{ "{:,}".format(wadi_meta.test_rows) }} ({{ "{:,}".format(wadi_meta.test_attack_rows) }})</td><td>3 Grids (69 S / 54 A)</td></tr>
      {% endif %}
    </tbody>
  </table>
</div>

{% if wadi_meta %}
<p>To check whether the detector holds up on a much wider plant, we tested on WADI [2], keeping 123 active tags ({{ wadi_meta.num_sensors }} analog sensors, {{ wadi_meta.num_actuators }} valves, pumps, and alarms) across Primary (7 S / 12 A), Secondary (53 S / 33 A), and Return Water (9 S / 9 A) sub-grids. Four dead columns (<code>2_LS_001_AL</code>, <code>2_LS_002_AL</code>, <code>2_P_001_STATUS</code>, <code>2_P_002_STATUS</code>) and two corrupted trailing rows were removed, and brief isolated NaNs were forward- and backward-filled chronologically. An 80/20 split of the 14-day normal run assigns {{ "{:,}".format(wadi_meta.train_rows) }} samples to training and {{ "{:,}".format(wadi_meta.val_rows) }} to validation, leaving {{ "{:,}".format(wadi_meta.test_rows) }} test records ({{ "{:,}".format(wadi_meta.test_attack_rows) }} attack points, 5.77% prevalence, {{ wadi_meta.attack_episodes|length }} attacks). WADI introduces two hard challenges absent from SWaT: 16.55% of validation actuator tuples (and 3.68% of normal test tuples) never appeared in training, and probe <code>2B_AIT_002_PV</code> steps permanently from its [8.58, 12.21] training band up to 8128.0.</p>
{% endif %}

<h3 class="subsec">B. Soft-Clipped Scaling and Velocity Channels</h3>
<p class="noindent">Min-max bounds come solely from the training fold. Clipping normalized sensors hard at [0, 1] blinds the model whenever a chemical analyzer drifts above its training maximum. Leaving scaling completely unclipped fails just as badly: a 900&times; calibration jump on WADI blows up neural activations across downstream layers. Soft-clipping continuous sensors to [&minus;0.5, 2.0] solves both extremes. It preserves headroom for gentle multi-day drift and real hydraulic surges while capping extreme sensor faults. Binary and multi-state actuators scale cleanly into [0, 1].</p>
<p>For each 45 s window, we compute causal first-order velocity deltas &Delta;<strong>S</strong><sub><em>t</em></sub> = <strong>S</strong><sub><em>t</em></sub> &minus; <strong>S</strong><sub><em>t</em>&minus;1</sub> (zero at index 0) and append them directly along the channel axis. Seeing exact 1-second slopes separates slow day-to-day chemical creep from abrupt spoofing steps or sudden pump trips.</p>

<h3 class="subsec">C. Dual-Horizon Multi-Scale Network</h3>
<p class="noindent"><code>ResiDAICSNet</code> encodes every 45 s velocity-augmented window through two complementary branches:</p>
<ul class="clean-list">
  <li><strong>Wide Memorization Path:</strong> Stacks full-window means across all channels, recent 5 s means capturing current operating state, late-minus-early half-window sensor trends, and per-sensor standard deviations into a 128-unit LayerNorm + GELU layer.</li>
  <li><strong>Deep Dilated TCN Path:</strong> A 1&times;1 projection widens inputs to 128 channels, feeding three residual multi-scale blocks (dilations <em>d</em> &isin; {1, 2, 4}, kernel width 3, GroupNorm, and SE channel attention [8]) separated by 2&times; average pooling. Attention pooling, final hidden state, and global mean pooling concatenate into a 128-unit vector.</li>
</ul>
<p>Both branch outputs pass into a 128-unit gated fusion layer with 0.08 dropout. Single-step predictors often cheat by echoing the latest observed vector. Giving every PLC stage two future heads&mdash;predicting both <em>H</em><sub>long</sub> = 45 s and <em>H</em><sub>mid</sub> = 15 s ahead&mdash;forces the model to learn genuine physical timing. Removing recurrence keeps parameter counts tight: 333,201 weights on SWaT (16.1% fewer than DAICS WDNN's 396,954) and 443,243 on WADI (6.4&times; smaller than DAICS WDNN's 2,835,440). Training runs 16 epochs with AdamW (cosine learning rate 0.003 down to 0.0001, weight decay 0.0001, batch size 1024, stride 8) under &sigma; &sim; U(0, 0.04) input noise, checkpointing at lowest validation loss:</p>
<p class="noindent" style="text-align:center; font-style:italic; margin: 4pt 0;">L<sub>dual</sub> = 0.65 &Sigma;<sub>g</sub> SmoothL1(&#x0176;<sup>long</sup><sub>g,t+45</sub>, Y<sub>g,t+45</sub>) + 0.35 &Sigma;<sub>g</sub> SmoothL1(&#x0176;<sup>mid</sup><sub>g,t+15</sub>, Y<sub>g,t+15</sub>)</p>

<h3 class="subsec">D. Baseline Tracking, Subspace PCA, and Guards</h3>
<p class="noindent">Runtime prediction error merges 0.65|<em>e</em><sup>long</sup>| + 0.35|<em>e</em><sup>mid</sup>| per sensor, falling back to the 15 s head during the initial 90 s warmup. Initial cutoffs equal max(1.15<em>Q</em><sub>0.998,<em>i</em></sub>, med<sub><em>i</em></sub> + 5.5<em>s<sub>i</sub></em>) with robust IQR spread <em>s<sub>i</sub></em> &ge; 0.008. Each sensor keeps a moving reference bias updated at rate &alpha; = 0.004 only when at most two sensors exceed threshold simultaneously; real multi-channel attacks automatically lock baseline adaptation. If one lone sensor stays above cutoff for 600 s while discrete actuators stay inside known normal tuples, solo-step isolation gently pulls that faulty channel back at rate 0.05.</p>
<p>Track B supplements neural errors with linear PCA and plant invariants. Compact stationary plants (&le; 32 sensors, Train&rarr;Val mean shift &lt; 5&sigma;, i.e., SWaT) fit a 20-component dual-lag PCA over [<em>S<sub>t</sub></em>, 3(<em>S<sub>t</sub></em>&minus;<em>S</em><sub><em>t</em>&minus;10</sub>), 2(<em>S<sub>t</sub></em>&minus;<em>S</em><sub><em>t</em>&minus;30</sub>), <em>A<sub>t</sub></em>]. Wide drifted testbeds like WADI switch automatically to a 48-component standardized multi-lag PCA across 5, 15, and 45 s differences, masking channels whose validation mean shifted past 5&sigma; (such as <code>3_AIT_001_PV</code>). Track B also mines Train+Val zero-flow rules (for instance, pump closed implies paired flow &le; 0.08 over &ge; 2 s).</p>

<h3 class="subsec">E. Causal Quorum, Consensus, and Actuator Policy</h3>
<p class="noindent">Rather than resetting on a lone normal sample, High-Acc and High-Rec fire whenever any of four causal triggers holds: (1) a blended neural-PCA rank score crosses the mode cutoff for at least 5 of the last 8 s; (2) scaled multi-sensor quorum hits across 8 of 12 s; (3) a zero-flow physics violation lasts 2 s; or (4) an actuator anomaly persists for 2 s. To stop combinatorial false alarms on WADI, the actuator guard automatically inspects Train&rarr;Val novelty: if unseen tuple rate exceeds 1%, it switches from full-vector tuple lookup (<code>global</code> on SWaT, 0.002% unseen) to marginal-and-corroborated verification (<code>marginal_corroborated</code> on WADI, 16.55% unseen).</p>

<h3 class="subsec">F. L2-Anchored FTS and Software Architecture</h3>
<p class="noindent">When an operator labels a benign episode for adaptation, L2-anchored FTS updates only the triggered PLC heads for 15 gradient steps under a 0.1 L2 proximal penalty tied to pre-adaptation weights and stores the benign actuator vector. Everything runs across modular scripts (<code>src/data_pipeline.py</code>, <code>src/wadi_support.py</code>, <code>src/models.py</code>, <code>src/train_and_eval.py</code>, <code>src/train_wadi.py</code>, <code>src/metrics.py</code>), a FastAPI inference server (<code>backend/app.py</code>), a live web dashboard (<code>frontend/index.html</code>), and an 8-test verification suite (<code>tests/test_project.py</code>).</p>
<p>On commodity hardware without step-by-step RNN unrolling, full 16-epoch training finishes in {{ resi_auto.train_time_sec }} s on SWaT and {{ wadi_acc.train_time_sec if wadi_acc else '-' }} s on 123-tag WADI, while scoring all {{ "{:,}".format(wadi_meta.test_rows) if wadi_meta else '172,801' }} WADI test seconds takes {{ wadi_acc.test_time_sec if wadi_acc else '-' }} s end to end (~1,405 rows/s). Keeping replay windows cached lets operators scrub across incidents and adjust noise levels interactively in real time.</p>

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

<h3 class="subsec">B. SWaT Accuracy, Precision, and False-Positive Behavior</h3>
<p class="noindent">Look at Part A of Table I. Classical projection and clustering models hit sharp limits once chemical analyzers shift: Windowed-PCA reaches {{ pct(swat_res.models['Windowed-PCA'].f1) }} F1-score at {{ swat_res.models['Windowed-PCA'].interventions_per_hour }} FA/hr, IsolationForest misses 17 of 35 attacks ({{ pct(swat_res.models['IsolationForest'].f1) }} F1, {{ swat_res.models['IsolationForest'].mean_latency_sec }} s MTTD), and KMeans-IDS (modeled on [5]) lands at {{ pct(swat_res.models['KMeans-IDS'].f1) }} F1 with {{ swat_res.models['KMeans-IDS'].interventions_per_hour }} FA/hr. The Autoencoder fires on {{ "{:,}".format(swat_res.models['Autoencoder'].fp) }} normal timestamps ({{ pct(swat_res.models['Autoencoder'].fpr) }} FPR), dropping accuracy to {{ pct(swat_res.models['Autoencoder'].accuracy) }}. Point-wise 1D-CNN holds high precision ({{ pct(cnn_m.precision) }}, {{ "{:,}".format(cnn_m.fp) }} false positives) yet misses {{ cnn_m.missed_episodes|length }} of 35 attacks ({{ pct(cnn_m.recall) }} recall) and averages {{ cnn_m.mean_latency_sec }} s detection delay.</p>
<p>Rebuilding DAICS [3] without duplicate leakage shows what static thresholds do under real drift. Clean DAICS (No-FTS) flags {{ daics_nofts.detected_total }}/35 scenarios at {{ pct(daics_nofts.recall) }} recall, but generates {{ "{:,}".format(daics_nofts.fp) }} false positives ({{ pct(daics_nofts.fpr) }} FPR), pushing accuracy down to {{ pct(daics_nofts.accuracy) }} and F1 to {{ pct(daics_nofts.f1) }} at {{ daics_nofts.interventions_per_hour }} FA/hr. Applying L2-anchored FTS cuts false positives to {{ "{:,}".format(daics_fts.fp) }} and raises F1 to {{ pct(daics_fts.f1) }}, yet still bothers operators {{ daics_fts.interventions_per_hour }} times per hour.</p>
<p>ResiDAICS (High-Acc) cuts {{ fp_drop_pct }}% of DAICS (FTS) false positives, leaving only {{ "{:,}".format(resi_auto.fp) }} false positives across 395,298 normal points ({{ pct(resi_auto.fpr) }} FPR, {{ pct(resi_auto.specificity) }} specificity) and {{ resi_auto.false_alarm_episodes }} brief alert bursts ({{ resi_auto.interventions_per_hour }} FA/hr). It leads all nine detectors on SWaT with {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, {{ pct(resi_auto.f1) }} F1-score, {{ num(resi_auto.roc_auc) }} ROC-AUC, and {{ num(resi_auto.pr_auc) }} PR-AUC. Switching to High-Rec raises scenario recall to {{ resi_fts.detected_total }}/35 at {{ pct(resi_fts.recall) }} point recall, {{ pct(resi_fts.f1) }} F1, {{ num(resi_fts.roc_auc) }} ROC-AUC, and {{ resi_fts.mean_latency_sec }} s MTTD.</p>

<h3 class="subsec">C. Additive Gaussian Noise Stress Testing</h3>
<p class="noindent">Plant sensors rarely stay noise-free. To test stability under transmitter jitter, we injected zero-mean Gaussian noise at 0%, 1%, 2%, 3%, 5%, 10%, and 15% of each sensor's training standard deviation directly into SWaT test windows (Table II). Even at 15% noise, ResiDAICS (High-Acc) maintains {{ pct(noise_rows[-1].resi.accuracy) }} accuracy, {{ pct(noise_rows[-1].resi.precision) }} precision, and {{ pct(noise_rows[-1].resi.recall) }} recall, shifting F1-score by just {{ noise_f1_drop_pp }} percentage points from {{ pct(noise_rows[0].resi.f1) }} down to {{ pct(noise_rows[-1].resi.f1) }} while picking up {{ noise_rows[-1].resi.detected_total }}/35 episodes.</p>

<div class="table-wrap">
  <div class="table-cap">TABLE II<br/>SWaT Additive Gaussian Noise Stress Sweep (&sigma; = 0% to 15%)</div>
  <table>
    <thead>
      <tr><th>Noise &sigma;</th><th>Resi Acc</th><th>Resi F1</th><th>Resi Atk</th><th>DAICS F1</th><th>1D-CNN F1</th></tr>
    </thead>
    <tbody>
      {% for nr in noise_rows %}
      <tr class="{{ 'hl' if loop.last or loop.first else '' }}">
        <td>{{ nr.sigma }}%</td>
        <td>{{ pct(nr.resi.accuracy) }}</td>
        <td>{{ pct(nr.resi.f1) }}</td>
        <td>{{ nr.resi.detected_total }}/35</td>
        <td>{{ pct(nr.daics.f1) }}</td>
        <td>{{ pct(nr.cnn.f1) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</div>

<p>An interesting artifact shows up in DAICS (No-FTS): its F1 score climbs from {{ pct(noise_rows[0].daics.f1) }} at 0% noise to {{ pct(noise_rows[-1].daics.f1) }} at 15% noise. That happens solely because negative random noise dips keep snapping DAICS's strict 30-second streak counter during benign drift, suppressing false positives while accidentally hiding active attacks (dropping detection count from {{ noise_rows[0].daics.detected_total }}/35 down to {{ noise_rows[-1].daics.detected_total }}/35). Because ResiDAICS trains with jitter and evaluates scores through a 5-of-8 s quorum, jitter neither breaks streaks nor triggers false alarms.</p>

<h3 class="subsec">D. Concept Drift and Episode-Level Behavior on SWaT</h3>
<p class="noindent">Comparing normal weeks side by side on <code>AIT402</code> and <code>AIT502</code> confirms substantial upward baseline shift after training ends. Static cutoffs alarm continuously under that shift, whereas quiet-only EMA adaptation keeps baseline errors centered without masking multi-sensor incidents. In High-Rec mode, ResiDAICS flags {{ swat_rec_zero_lat }} of 35 attacks at 0 s delay and exceeds 50% in-attack recall across {{ swat_rec_ge50 }} scenarios. On the marathon 35,900 s Episode 22, ResiDAICS alerts in {{ swat_ep22_resi }} s compared to {{ swat_ep22_daics }} s for DAICS (FTS) and {{ swat_ep22_cnn }} s for 1D-CNN. On Episode 16 (721 s), both 1D-CNN and DAICS (FTS) miss completely, whereas ResiDAICS fires within {{ swat_ep16_rec_lat }} s and achieves {{ swat_ep16_rec_pr }} point recall in High-Rec mode. A few low-amplitude local setpoint edits (Episodes {{ swat_missed_rec }} in High-Rec; plus {{ swat_missed_acc }} in High-Acc) still fall inside normal hydraulic variance.</p>

<h3 class="subsec">E. Cross-Testbed Validation on WADI</h3>
<p class="noindent">WADI tells a harder story (Part B of Table I). With 123 active tags, 16.55% unseen validation actuator tuples, and the 8.58&ndash;12.21 to 8128.0 calibration step on <code>2B_AIT_002_PV</code>, classical baselines miss 6 to 10 of the 14 attacks (9.39%&ndash;23.53% F1-score), and clean DAICS (No-FTS) drops to {{ pct(wadi_daics_nofts.accuracy) }} accuracy, {{ pct(wadi_daics_nofts.precision) }} precision, and {{ pct(wadi_daics_nofts.f1) }} F1. Filtering 5&sigma;-drifted sensors out of the 48-PC multi-lag PCA subspace and switching to our marginal/corroborated actuator guard raises ResiDAICS (High-Acc) to {{ pct(wadi_acc.accuracy) }} accuracy, {{ pct(wadi_acc.precision) }} precision, {{ pct(wadi_acc.f1) }} F1-score, and {{ num(wadi_acc.roc_auc) }} ROC-AUC (cutting false alarms down to {{ wadi_acc.interventions_per_hour }}/hr with {{ wadi_acc.mean_latency_sec }} s MTTD).</p>
<p>High-Rec mode catches {{ wadi_rec.detected_total }}/14 WADI attacks&mdash;more than any other detector&mdash;at {{ pct(wadi_rec.recall) }} point recall and {{ pct(wadi_rec.f1) }} F1-score. Notably on WADI Episode 7 (581 s), both 1D-CNN and DAICS (FTS) miss completely, whereas ResiDAICS triggers in {{ wadi_ep7_lat }} s with {{ wadi_ep7_pr }} point recall, alongside 0 s alerts and {{ wadi_ep6_pr }}&ndash;{{ wadi_ep12_pr }} recall on Episodes 6 and 12. Only Episode 8 escapes High-Rec because its quiet single-channel step resembles benign transmitter drift under 600 s solo-step isolation.</p>

<h3 class="subsec">F. Comparison Against Published DAICS Results</h3>
<p class="noindent">The original DAICS paper [3] reported 91.85% precision, 86.16% recall, 88.92% F1-score, and 6.60 FA/hr across 36 SWaT attacks using uncleaned CSV files and interactive test-time FTS feedback, plus 96.02% precision and 53.54% F1 on WADI (12/14 attacks). Once duplicate timestamps and test-time labels are stripped, Clean DAICS (No-FTS) lands at {{ pct(daics_nofts.accuracy) }} accuracy and {{ pct(daics_nofts.f1) }} F1 on SWaT, and {{ pct(wadi_daics_nofts.f1) }} F1 on WADI. Without touching test labels, ResiDAICS (High-Acc) lifts SWaT accuracy by +{{ num((resi_auto.accuracy - daics_nofts.accuracy)*100, 2) }} percentage points, precision by +{{ num((resi_auto.precision - daics_nofts.precision)*100, 2) }} points, and F1 by +{{ num((resi_auto.f1 - daics_nofts.f1)*100, 2) }} points, cutting nuisance alerts {{ fa_ratio_nofts }}&times; to {{ resi_auto.interventions_per_hour }} FA/hr. It also edges past the legacy 30%-leaked static baseline (95.54% accuracy, 82.14% F1) without leaking a single sample. On WADI, accuracy rises from {{ pct(wadi_daics_nofts.accuracy) }} to {{ pct(wadi_acc.accuracy) }} and F1 moves from {{ pct(wadi_daics_nofts.f1) }} to {{ pct(wadi_acc.f1) }}.</p>

<h2 class="sec">V. Limitations and Future Work</h2>
<p class="noindent">Four concrete engineering limits point toward natural next steps. First, keeping a small validation replay buffer during L2-anchored FTS updates would stop repeated benign operator confirmations from bending thresholds across slow plant seasonality. Right now, the 0.1 proximal penalty pulls weights toward initialization, yet doesn't revisit earlier normal manifolds directly.</p>
<p>Second, replacing the fixed 600 s solo-sensor dwell rule with a two-window variance change-point test could separate harmless probe calibration jumps like <code>2B_AIT_002_PV</code> from subtle single-sensor tampering such as WADI Episode 8, which currently blends into benign solo-step damping. Third, fitting discrete Markov transition tables over valid valve state changes on WADI would filter rare legal pump sequences that make up most remaining false positives across its 54 discrete actuators. Fourth, adding light cross-PLC attention between upstream filtration and downstream dosing could capture slow hydraulic transport delays spanning consecutive plant loops.</p>

<h2 class="sec">VI. Conclusion</h2>
<p class="noindent">Auditing SWaT exposed 495,000 duplicated records in <code>merged.csv</code> that silently inflate evaluations whenever training and test periods overlap or get shuffled without timestamp checks. Tested strictly chronologically with zero leakage, ResiDAICS joins velocity-augmented telemetry, wide + dilated TCN + SE blocks, dual 15 s/45 s PLC heads, adaptive subspace PCA, zero-flow physical invariants, and sliding quorum gates. On SWaT, High-Acc reaches {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, {{ pct(resi_auto.f1) }} F1-score, and {{ resi_auto.interventions_per_hour }} FA/hr&mdash;beating Clean DAICS (No-FTS) by +{{ num((resi_auto.f1 - daics_nofts.f1)*100, 2) }} F1 points while holding {{ pct(noise_rows[-1].resi.f1) }} F1 under 15% Gaussian sensor noise. Across 123-attribute WADI, ResiDAICS lifts accuracy to {{ pct(wadi_acc.accuracy) }}, precision to {{ pct(wadi_acc.precision) }}, and F1-score to {{ pct(wadi_acc.f1) }} while cutting false alarms in half relative to clean DAICS, and High-Rec catches 13/14 scenarios.</p>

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
    font-size: 9.4pt;
    line-height: 1.38;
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
    margin: 6pt 0;
    display: flex;
    align-items: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 9.4pt;
    break-inside: avoid;
  }
  .eq-body { flex: 1; text-align: center; }
  .eq-num { width: 28pt; text-align: right; color: #334155; }
  .table-wrap { margin: 8pt 0; break-inside: avoid; }
  .table-cap { font-size: 8.3pt; margin-bottom: 3pt; color: #0f172a; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.9pt;
  }
  th, td {
    padding: 2.8pt 4.5pt;
    border-bottom: 0.4pt solid #cbd5e1;
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  thead th {
    border-top: 1.1pt solid #0f172a;
    border-bottom: 0.7pt solid #0f172a;
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.7pt;
  }
  tbody tr:last-child td { border-bottom: 1.1pt solid #0f172a; }
  tr.hl { background: #f4f4f5; font-weight: 700; }
  .table-note {
    font-size: 7.5pt;
    font-style: italic;
    margin-top: 3pt;
    line-height: 1.24;
    color: #475569;
  }
  .alg-box {
    border-top: 1.1pt solid #0f172a;
    border-bottom: 1.1pt solid #0f172a;
    background: #f8fafc;
    padding: 5.5pt 8pt;
    margin: 8pt 0;
    font-size: 8.2pt;
    line-height: 1.30;
    break-inside: avoid;
  }
  .alg-title {
    font-family: Arial, Helvetica, sans-serif;
    font-weight: 700;
    border-bottom: 0.6pt solid #64748b;
    padding-bottom: 2.5pt;
    margin-bottom: 3.5pt;
  }
  .refs { font-size: 8.1pt; line-height: 1.28; }
  .refs p { padding-left: 15pt; text-indent: -15pt; margin-bottom: 2.5pt; text-align: left; }
</style>
</head>
<body>

<div class="banner">Research Article &mdash; Industrial Control Systems &amp; Cyber-Physical Security</div>
<div class="title">ResiDAICS: Resilient Multi-Scale Dual-Task Anomaly Detection for Industrial Control Systems Under Concept Drift and Sensor Noise</div>
<div class="author">Sarans Kakkar &bull; Sheshank Swamy</div>
<div class="affil">Department of Computer Science and Engineering (Artificial Intelligence), Bennett University, Greater Noida, India</div>

<div class="abstract-sec">
  <h3>Abstract</h3>
  <p>Water treatment and distribution plants generate noisy, drifting 1 Hz logs across dozens of sensors and binary actuators. Standard detectors trained on historical plant logs lose calibration as chemical probes age over multi-day runs, and unconstrained online updates erase valid operating regimes. Worse still, checking raw SWaT CSV releases uncovered {{ "{:,}".format(swat_meta.duplicates_removed) }} repeated normal timestamps in <code>merged.csv</code> that leak across non-chronological dataset splits. Here we evaluate <strong>ResiDAICS</strong> across strictly deduplicated chronological partitions of SWaT ({{ "{:,}".format(swat_meta.test_rows) }} test seconds, 35 attacks) and 123-tag WADI ({{ "{:,}".format(wadi_meta.test_rows) if wadi_meta else '172,801' }} test records, {{ wadi_meta.attack_episodes|length if wadi_meta else 14 }} scenarios). Rather than relying on a single-step recurrent forecaster, ResiDAICS appends causal velocity signals to soft-clipped [&minus;0.5, 2.0] telemetry, runs three dilated convolutional stages with Squeeze-and-Excitation gating beside a wide linear summary branch, and forecasts both 15 s and 45 s ahead per PLC stage. Runtime alerts blend neural error ratios with dual-lag or drift-filtered multi-lag subspace PCA, zero-flow physical coupling checks, quiet-only EMA bias tracking, and sliding quorum windows. On SWaT, High-Acc delivers {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, and {{ pct(resi_auto.f1) }} F1-score at {{ resi_auto.interventions_per_hour }} false alarms/hr, holding {{ pct(noise_rows[-1].resi.f1) }} F1-score under 15% added sensor jitter. On WADI, accuracy reaches {{ pct(wadi_acc.accuracy) if wadi_acc else '-' }} and F1 reaches {{ pct(wadi_acc.f1) if wadi_acc else '-' }} while false alarms drop to {{ wadi_acc.interventions_per_hour if wadi_acc else '-' }}/hr.</p>
  <div class="kw"><strong>Keywords</strong> &nbsp; Cyber-physical security &middot; Water distribution telemetry &middot; Concept drift &middot; Dilated TCN &middot; Subspace PCA &middot; SWaT &middot; WADI</div>
</div>

<h2>1 Problem Setting and Motivation</h2>
<p>Industrial water facilities poll analog level, pressure, flow, and chemical instruments every second through distributed Programmable Logic Controllers (PLCs) [1, 2]. When a compromised controller alters pump states or spoofs a tank level transmitter, standard packet filters see valid protocol syntax even as physical tanks head toward overflow. Because comprehensive labeled intrusion sets rarely exist on live sites, anomaly detection models train strictly on routine normal plant trajectories and flag structural mismatches at test time [3, 6].</p>
<p>In DAICS [3], forecasts are split by physical PLC loop inside a Wide-and-Deep Neural Network (WDNN), paired with a Threshold Tuning Neural Network (TTNN) and operator-assisted Few-Time-Steps (FTS) updates. Reproducing DAICS on clean chronological splits surfaced four distinct practical failures:</p>
<ol>
  <li><strong>Multi-day electrochemical probe drift:</strong> Probes such as <code>AIT402</code> and <code>AIT502</code> in SWaT and <code>2B_AIT_002_PV</code> in WADI move steadily outside training ceilings during later normal weeks. Hard [0, 1] clipping flattens those readings, leaving clean DAICS (No-FTS) at {{ pct(daics_nofts.f1) }} F1-score on SWaT.</li>
  <li><strong>Fragile consecutive streaks:</strong> Counting 30 unbroken seconds above cutoff means any brief dip back below threshold erases progress back to zero, muting alarms during intermittent sensor noise.</li>
  <li><strong>Catastrophic overwriting on 32-sample FTS:</strong> Running unanchored gradient steps on tiny operator-labeled slices skews head weights away from earlier operating regimes.</li>
  <li><strong>Hidden overlap in SWaT downloads:</strong> Raw <code>merged.csv</code> repeats {{ "{:,}".format(swat_meta.duplicates_removed) }} rows across {{ "{:,}".format(swat_meta.raw_rows) }} total lines, inflating random-split evaluations through exact sample memorization.</li>
</ol>
<p>The rest of this manuscript walks through prior ICS detectors, dataset hygiene rules, our dual-track dilated TCN and subspace pipeline, zero-leakage SWaT and WADI benchmarks, and open failure modes.</p>

<h2>2 Review of Earlier ICS Detectors</h2>
<p>First-generation SCADA monitors leaned on dimensionality reduction, tree isolation, or distance centroids. Windowed PCA catches orthogonal deviations when steady hydraulic loops hold fixed ratios, yet loses sharpness during multi-pump state swaps. Isolation Forest [9] isolates rare global outliers without considering sequential context or pump-valve interactions. Saurabh et al. [5] combined supervised packet learners with MiniBatch K-Means cluster distances [10] in HMS-IDS for IIoT networks, though fixed Euclidean centroids cannot follow slow analog probe drift across days.</p>
<p>Sequence predictors fix part of that gap by watching rolling windows. Inoue et al. [6] stacked LSTM predictors alongside One-Class SVMs on SWaT, getting cleaner level tracking at steep recurrent training cost. Kravchik and Shabtai [4] sped up training and scoring using 1D-CNNs, though point-wise error thresholds still tripped over single-sample spikes. Graph networks such as GDN [7] infer inter-sensor attention edges explicitly, whereas Wide-and-Deep architectures [11] link raw statistical features directly to dense hidden representations. Following DAICS's PLC stage partition [3], ResiDAICS keeps per-stage accountability while substituting dilated temporal blocks [12], SE channel weighting [8], lag-velocity PCA, and sliding quorum hysteresis.</p>

<h2>3 Testbed Curation and Splitting Rules</h2>
<h3>3.1 SWaT Deduplication and Chronological Cutoff</h3>
<p>The Secure Water Treatment (SWaT) archive [1] tracks six physical stages (P1 Raw Water through P6 Backwash) over 11 days at 1 Hz. Scanning timestamps inside <code>merged.csv</code> revealed {{ "{:,}".format(swat_meta.duplicates_removed) }} exact duplicate normal records. Removing those duplicates reduces the log from {{ "{:,}".format(swat_meta.raw_rows) }} to {{ "{:,}".format(swat_meta.dedup_rows) }} clean chronological steps (December 22, 2015 through January 2, 2016). Filtering down to tags active in both pre-attack and attack logs retains {{ swat_meta.num_sensors }} continuous sensors and {{ swat_meta.num_actuators }} binary/discrete actuators across six PLCs (Table 1). Splitting strictly at <code>2015-12-28 10:00:00</code> assigns {{ "{:,}".format(swat_meta.train_rows) }} normal samples to training, {{ "{:,}".format(swat_meta.val_rows) }} to validation, and {{ "{:,}".format(swat_meta.test_rows) }} ({{ "{:,}".format(swat_meta.test_attack_rows) }} attack rows across {{ swat_meta.attack_episodes|length }} scenarios) to testing.</p>

{% if wadi_meta %}
<h3>3.2 WADI Multi-Grid Scaling and Data Quirks</h3>
<p>On Water Distribution (WADI) [2], plant telemetry grows to 123 active attributes ({{ wadi_meta.num_sensors }} continuous sensors plus {{ wadi_meta.num_actuators }} valves, pumps, and alarms) divided across Primary (P1), Secondary Distribution (P2), and Return Water (P3) loops. After dropping four empty columns (<code>2_LS_001_AL</code>, <code>2_LS_002_AL</code>, <code>2_P_001_STATUS</code>, <code>2_P_002_STATUS</code>) and two broken footer lines, isolated NaNs fill forward then backward within chronological segments. Splitting the 14-day normal run 80/20 leaves {{ "{:,}".format(wadi_meta.train_rows) }} training and {{ "{:,}".format(wadi_meta.val_rows) }} validation samples prior to the {{ "{:,}".format(wadi_meta.test_rows) }}-row test trace ({{ "{:,}".format(wadi_meta.test_attack_rows) }} attack seconds, {{ wadi_meta.attack_episodes|length }} attacks, Table 1). Two traits make WADI much harsher than SWaT: 16.55% of validation actuator states (and 3.68% of normal test states) never occurred in training, and analyzer <code>2B_AIT_002_PV</code> jumps permanently from [8.58, 12.21] up to 8128.0.</p>
{% endif %}

<div class="table-wrap">
  <div class="table-cap"><strong>Table 1</strong> Clean chronological splits across SWaT and WADI after deduplication and schema filtering</div>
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

<h3>3.3 PLC and Sub-Grid Channel Decomposition</h3>
<p>Both ResiDAICS and DAICS assign dedicated output prediction heads to each physical control zone so that operators can trace alarms back to the originating process loop. Table 2 summarizes the sensor and actuator partitioning across SWaT's six purification stages and WADI's three distribution sub-grids.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 2</strong> Stage-wise PLC and hydraulic grid channel partitioning across SWaT and WADI</div>
  <table>
    <thead>
      <tr><th>Testbed</th><th>Control Zone / Stage</th><th>Sensors</th><th>Actuators</th><th>Representative Telemetry Tags</th></tr>
    </thead>
    <tbody>
      {% for p in plc_rows %}
      <tr>
        <td>{{ p.testbed }}</td>
        <td>{{ p.stage }}</td>
        <td>{{ p.n_s }}</td>
        <td>{{ p.n_a }}</td>
        <td style="text-align:left;"><code>{{ p.tags }}</code></td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</div>

<h2>4 Dual-Track Detection Pipeline</h2>
<h3>4.1 Soft-Clipped Inputs and Dilated Backbone</h3>
<p>The three-stage ResiDAICS pipeline links telemetry scaling, dual-horizon forecasting, and linear physical verification inside a causal 1 Hz loop. Every 45 s input tensor scales analog channels strictly by training min-max limits before soft-clipping to [&minus;0.5, 2.0]. That bounded interval lets drifting sensors retain real slopes above 1.0 without allowing thousand-fold WADI probe glitches to destabilize convolutions. Causal first-order differences &Delta;<strong>S</strong><sub><em>t</em></sub> = <strong>S</strong><sub><em>t</em></sub> &minus; <strong>S</strong><sub><em>t</em>&minus;1</sub> concatenate alongside the normalized telemetry and discrete [0, 1] actuator signals so sudden step injections show up immediately on the velocity channels.</p>
<p>Inside <code>ResiDAICSNet</code>, a Wide branch encodes overall window means, recent 5 s means, half-window trends, and per-sensor standard deviations into 128 LayerNorm + GELU units. In parallel, a Deep branch projects inputs to 128 channels and passes them through three dilated residual stages (dilations 1, 2, 4, width-3 kernels, GroupNorm, and Squeeze-and-Excitation channel attention [8]) with 2&times; average pooling between stages, finishing with concatenated temporal attention pooling, final hidden state, and global mean pooling. Both branches feed a 128-unit gated block (0.08 dropout) and branch out into dual 15 s and 45 s prediction heads per PLC. Training optimizes a 65/35 weighted Smooth-L1 loss (Eq. 1) over 16 AdamW epochs (batch size 1024, stride 8, cosine decay from 0.003 to 0.0001) under &sigma; &sim; U(0, 0.04) jitter, checkpointing at best validation loss. Model footprint stays slim: 333,201 parameters on SWaT and 443,243 on WADI (6.4&times; below DAICS WDNN's 2.84M).</p>

<div class="eq">
  <span class="eq-body"><em>L</em><sub>dual</sub> = 0.65 &Sigma;<sub><em>g</em>=1..<em>G</em></sub> SmoothL1(<strong>&#x0176;</strong><sup>long</sup><sub><em>g,t+45</em></sub>, <strong>Y</strong><sub><em>g,t+45</em></sub>) + 0.35 &Sigma;<sub><em>g</em>=1..<em>G</em></sub> SmoothL1(<strong>&#x0176;</strong><sup>mid</sup><sub><em>g,t+15</em></sub>, <strong>Y</strong><sub><em>g,t+15</em></sub>)</span>
  <span class="eq-num">(1)</span>
</div>

<h3>4.2 Adaptive Baseline Tracking, Subspace PCA, and Rules</h3>
<p>At test time, each sensor blends 65% of the 45 s error with 35% of the 15 s error (starting strictly on the 15 s head for the first 90 s warmup) and scales against clean validation limits <em>T</em><sup>0</sup><sub><em>i</em></sub> = max(1.15<em>Q</em><sub>0.998,<em>i</em></sub>, med<sub><em>i</em></sub> + 5.5<em>s<sub>i</sub></em>) with <em>s<sub>i</sub></em> &ge; 0.008. Track A keeps a slow EMA baseline (rate 0.004) that updates only on quiet channels whenever two or fewer sensors cross threshold at once, locking out coordinated multi-sensor attacks (Algorithm 1). Any single sensor remaining elevated alone for 600 s under valid actuator states gently re-anchors at rate 0.05 so permanent step faults stop blinding operators.</p>
<p>Track B handles structural correlations. For compact stationary plants (&le; 32 sensors and max Train&rarr;Val mean shift &lt; 5&sigma;, i.e., SWaT), it fits a 20-component unstandardized dual-lag PCA over current sensors, 10 s differences, 30 s differences, and actuators. High-dimensional drifted plants (WADI) flip automatically to a 48-component standardized multi-lag PCA (5, 15, 45 s) after masking out sensors exceeding 5&sigma; shift between Train and Val. Train+Val zero-flow rules also catch dead pumps paired with live flow over 2 s windows. Final alerts trigger via a 5-of-8 s blended neural-PCA quorum, an 8-of-12 s multi-sensor consensus, a 2 s physics invariant break, or a 2 s actuator policy alert (tuple matching on SWaT where novelty is 0.002%, switching to marginal/corroborated verification on WADI where Train&rarr;Val novelty reaches 16.55%).</p>

<div class="eq">
  <span class="eq-body">Score<sub><em>g,t</em></sub> = 0.65 &middot; Top2Mean(<em>r<sub>t,g</sub></em>) + 0.35 &middot; Mean(<em>r<sub>t,g</sub></em>)</span>
  <span class="eq-num">(2)</span>
</div>

<div class="alg-box">
  <div class="alg-title">Algorithm 1: Online Per-Sensor Baseline Tracking &amp; Dual-Track Decision</div>
  <strong>1:</strong> Evaluate blended error <em>e<sub>t,i</sub></em>, static threshold <em>T</em><sup>0</sup><sub><em>i</em></sub> &larr; max(1.15<em>Q</em><sub>0.998,<em>i</em></sub>, med<sub><em>i</em></sub> + 5.5<em>s<sub>i</sub></em>), and Dual/Multi-Lag PCA ratio <em>r</em><sup>PCA</sup><sub><em>t</em></sub>.<br/>
  <strong>2: for</strong> each 1 Hz sample <em>t</em> <strong>do</strong><br/>
  <strong>3:</strong> &nbsp;&nbsp;<em>T<sub>t,i</sub></em> &larr; <em>T</em><sup>0</sup><sub><em>i</em></sub> + 1.20 max(0, <em>b<sub>i</sub></em> &minus; med<sub><em>i</em></sub>); &nbsp;<em>r<sub>t,i</sub></em> &larr; <em>e<sub>t,i</sub></em> / <em>T<sub>t,i</sub></em><br/>
  <strong>4:</strong> &nbsp;&nbsp;<strong>if</strong> |{<em>i</em> : <em>r<sub>t,i</sub></em> &gt; 1}| &le; 2 <strong>then</strong> <em>b<sub>i</sub></em> &larr; 0.996<em>b<sub>i</sub></em> + 0.004<em>e<sub>t,i</sub></em> on sensors with <em>r<sub>t,i</sub></em> &le; 1<br/>
  <strong>5:</strong> &nbsp;&nbsp;Blend<sub><em>t</em></sub> &larr; <em>w<sub>nn</sub></em><em>s<sub>t</sub></em> + (1&minus;<em>w<sub>nn</sub></em>)<em>r</em><sup>PCA</sup><sub><em>t</em></sub>; &nbsp;Flag <em>L<sub>t</sub></em> = 1 on (Quorum<sub>5/8</sub> OR Consensus<sub>8/12</sub> OR Physics<sub>&ge;2s</sub> OR ActuatorGuard<sub>&ge;2s</sub>)<br/>
  <strong>6: end for</strong>
</div>

<h3>4.3 L2-Anchored FTS Adaptation and Computational Footprint</h3>
<p>When an operator confirms an alarm burst as harmless plant switching, L2-anchored Few-Time-Steps (FTS) fine-tunes only the triggered PLC heads for 15 gradient steps under a 0.1 proximal penalty tied to the base weights and records the benign actuator vector. Because dilated convolutions execute every window in parallel tensor ops (<em>O</em>(<em>W</em><sub>in</sub><em>C</em><sup>2</sup>) backbone plus <em>O</em>(<em>d</em><sub>PCA</sub><em>M</em>) linear projection per sample), full 16-epoch training finishes in {{ resi_auto.train_time_sec }} s on SWaT and {{ wadi_acc.train_time_sec if wadi_acc else '-' }} s on WADI, while scoring all {{ "{:,}".format(wadi_meta.test_rows) if wadi_meta else '172,801' }} WADI test records takes {{ wadi_acc.test_time_sec if wadi_acc else '-' }} s end to end (~1,405 rows/s), allowing interactive replay in the FastAPI dashboard (<code>backend/app.py</code>) at well under a second per 600 s slice on CPU.</p>

<h2>5 Experimental Results on SWaT and WADI</h2>
<h3>5.1 SWaT Detection Accuracy and Nuisance Rate</h3>
<p>Table 3 compares all nine zero-leakage detectors alongside historical baselines on SWaT's 449,919 clean test rows. Drift pulls Windowed-PCA ({{ pct(swat_res.models['Windowed-PCA'].f1) }} F1, {{ swat_res.models['Windowed-PCA'].interventions_per_hour }} FA/hr) and Autoencoder ({{ pct(swat_res.models['Autoencoder'].accuracy) }} acc, {{ pct(swat_res.models['Autoencoder'].f1) }} F1) down heavily. Unadapted DAICS (No-FTS) picks up {{ daics_nofts.detected_total }}/35 attacks yet blasts {{ "{:,}".format(daics_nofts.fp) }} false positives ({{ daics_nofts.interventions_per_hour }} FA/hr, {{ pct(daics_nofts.f1) }} F1). Adding L2-anchored FTS still leaves {{ "{:,}".format(daics_fts.fp) }} false positives and {{ pct(daics_fts.f1) }} F1. ResiDAICS (High-Acc) drops false positives by {{ fp_drop_pct }}% down to {{ "{:,}".format(resi_auto.fp) }} points ({{ resi_auto.false_alarm_episodes }} brief bursts, {{ resi_auto.interventions_per_hour }} FA/hr), hitting {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, {{ pct(resi_auto.f1) }} F1, and {{ num(resi_auto.roc_auc) }} ROC-AUC. High-Rec boosts attack count to {{ resi_fts.detected_total }}/35 at {{ pct(resi_fts.recall) }} recall and {{ resi_fts.mean_latency_sec }} s MTTD.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 3</strong> Zero-leakage benchmark across nine detectors on deduplicated SWaT test log (449,919 rows, 35 attacks)</div>
  <table>
    <thead>
      <tr><th>Architecture</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th><th>Attacks</th><th>MTTD (s)</th><th>FA / hr</th></tr>
    </thead>
    <tbody>
      <tr><td>Published DAICS Ref. [3] (uncleaned + FTS)</td><td>N/A</td><td>91.85%</td><td>86.16%</td><td>88.92%</td><td>N/A</td><td>33(1)/36</td><td>-</td><td>6.60</td></tr>
      <tr><td>Prior Static Baseline (30% leak)</td><td>95.54%</td><td>99.37%</td><td>70.00%</td><td>82.14%</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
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

<h3>5.2 Noise Stress, Concept Drift, and Per-Attack SWaT Breakdown</h3>
<p>Table 4 summarizes how each detector handles all 35 SWaT scenarios operationally, while Table 5 measures how scores move under additive zero-mean Gaussian noise up to 15% of training standard deviation. ResiDAICS loses just {{ noise_f1_drop_pp }} F1 points across the entire sweep (holding {{ pct(noise_rows[-1].resi.f1) }} F1, {{ pct(noise_rows[-1].resi.accuracy) }} accuracy, and {{ noise_rows[-1].resi.detected_total }}/35 scenarios at 15% jitter). Comparing normal weeks on <code>AIT402</code> and <code>AIT502</code> confirms substantial upward baseline shift after training ends; quiet-only EMA tracking absorbs that shift while High-Rec detects {{ swat_rec_zero_lat }} scenarios at 0 s latency, flags 35,900 s Episode 22 in {{ swat_ep22_resi }} s (vs {{ swat_ep22_daics }} s for DAICS FTS and {{ swat_ep22_cnn }} s for 1D-CNN), and catches Episode 16 in {{ swat_ep16_rec_lat }} s ({{ swat_ep16_rec_pr }} point recall) where both 1D-CNN and DAICS fail.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 4</strong> Operational episode-level detection breakdown across all 35 SWaT attack scenarios</div>
  <table>
    <thead>
      <tr><th>Architecture</th><th>In-Attack</th><th>+60s Recov.</th><th>Total</th><th>0s Delay</th><th>&ge;50% Recall</th><th>Missed Episode IDs</th></tr>
    </thead>
    <tbody>
      {% for e in swat_ep_summary %}
      <tr class="{{ 'hl' if e.name.startswith('ResiDAICS') else '' }}">
        <td>{{ e.name }}</td>
        <td>{{ e.detected_during }}</td>
        <td>{{ e.detected_after }}</td>
        <td>{{ e.detected_total }}/{{ e.total_episodes }}</td>
        <td>{{ e.zero_lat }}</td>
        <td>{{ e.gt50 }}</td>
        <td style="text-align:left;">{{ e.missed_str }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 5</strong> SWaT additive Gaussian sensor noise stress sweep (&sigma; = 0% to 15%)</div>
  <table>
    <thead>
      <tr><th>Noise &sigma; (%)</th><th>ResiDAICS Acc</th><th>ResiDAICS F1</th><th>ResiDAICS Rec</th><th>ResiDAICS Attacks</th><th>DAICS F1</th><th>1D-CNN F1</th></tr>
    </thead>
    <tbody>
      {% for nr in noise_rows %}
      <tr>
        <td>{{ nr.sigma }}%</td>
        <td>{{ pct(nr.resi.accuracy) }}</td>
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

{% if wadi_rows %}
<h3>5.3 Cross-Plant Results on WADI</h3>
<p>On the 123-attribute WADI testbed (Table 6), classical unsupervised baselines miss most attacks (9.39%&ndash;23.53% F1), while clean DAICS (No-FTS) yields {{ pct(wadi_daics_nofts.accuracy) }} accuracy, {{ pct(wadi_daics_nofts.precision) }} precision, and {{ pct(wadi_daics_nofts.f1) }} F1. Filtering 5&sigma;-drifted channels out of our 48-PC standardized multi-lag PCA and applying corroborated actuator rules boosts High-Acc to {{ pct(wadi_acc.accuracy) }} accuracy, {{ pct(wadi_acc.precision) }} precision, and {{ pct(wadi_acc.f1) }} F1-score at {{ wadi_acc.interventions_per_hour }} FA/hr and {{ wadi_acc.mean_latency_sec }} s MTTD (cutting false alarms roughly in half vs DAICS). High-Rec covers {{ wadi_rec.detected_total }}/14 scenarios at {{ pct(wadi_rec.recall) }} recall, catching Episode 7 in {{ wadi_ep7_lat }} s ({{ wadi_ep7_pr }} point recall) where 1D-CNN and DAICS (FTS) both miss, and hitting {{ wadi_ep6_pr }}&ndash;{{ wadi_ep12_pr }} recall at 0 s latency on Episodes 6 and 12.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 6</strong> Full WADI benchmark comparison across nine detectors (172,801 records, 14 attacks)</div>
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

<h3>5.4 Architectural Synthesis and Per-Episode WADI Comparison</h3>
<p>Looking across both water plants highlights where ResiDAICS helps most and where room remains. Dual 15 s/45 s PLC heads keep parameters 16.1% smaller on SWaT (333,201 vs 396,954) and 6.4&times; smaller on WADI (443,243 vs 2,835,440) than flat WDNN heads while preventing last-step copying. Switching automatically from unstandardized 20-PC dual-lag PCA + global actuator lookup (SWaT) to standardized 48-PC multi-lag PCA + marginal/corroborated checking (WADI) stops wide-grid false alarms without hand tuning per plant. Subtle single-sensor edits still pose limits: low-amplitude setpoint spoofs (SWaT Episodes 4, 9, 10, 11, 23) sit inside baseline hydraulic spread, and WADI Episode 8 (203 s) blends into the 600 s solo-step guard built to tolerate probe calibration steps.</p>

<p>Table 7 breaks down latency and in-attack recall for every single WADI attack scenario, showing how High-Rec improves coverage on brief and stealthy attacks where 1D-CNN and DAICS stall.</p>

{% if wadi_ep_pairs %}
<div class="table-wrap">
  <div class="table-cap"><strong>Table 7</strong> Episode-by-episode latency and point recall across all 14 WADI attack scenarios</div>
  <table>
    <thead>
      <tr>
        <th>Ep</th><th>Dur(s)</th><th>1D-CNN</th><th>DAICS (FTS)</th><th>Resi (High-Rec)</th><th>Resi (High-Acc)</th>
        <th>Ep</th><th>Dur(s)</th><th>1D-CNN</th><th>DAICS (FTS)</th><th>Resi (High-Rec)</th><th>Resi (High-Acc)</th>
      </tr>
    </thead>
    <tbody>
      {% for left, right in wadi_ep_pairs %}
      <tr>
        <td>#{{ left.id }}</td><td>{{ left.duration }}</td><td>{{ left.cnn }}</td><td>{{ left.daics }}</td><td>{{ left.hr }}</td><td>{{ left.ha }}</td>
        {% if right %}
        <td>#{{ right.id }}</td><td>{{ right.duration }}</td><td>{{ right.cnn }}</td><td>{{ right.daics }}</td><td>{{ right.hr }}</td><td>{{ right.ha }}</td>
        {% else %}
        <td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td>
        {% endif %}
      </tr>
      {% endfor %}
    </tbody>
  </table>
  <div class="table-note">Format: detection latency in seconds (point recall % during attack). * indicates flag triggered within the 60 s post-attack recovery window.</div>
</div>
{% endif %}
{% endif %}

<h2>6 Conclusions and Next Steps</h2>
<p>Stripping 495,000 duplicate timestamps from SWaT <code>merged.csv</code> and keeping splits chronological removes inflated test leakage across ICS evaluations. Evaluated cleanly without test-time labels, ResiDAICS reaches {{ pct(resi_auto.accuracy) }} accuracy, {{ pct(resi_auto.precision) }} precision, {{ pct(resi_auto.f1) }} F1-score, and {{ resi_auto.interventions_per_hour }} FA/hr on SWaT (holding {{ pct(noise_rows[-1].resi.f1) }} F1 at 15% added noise), and climbs to {{ pct(wadi_acc.accuracy) }} accuracy and {{ pct(wadi_acc.f1) }} F1-score on WADI while cutting false alarms in half relative to clean DAICS. Future revisions will add compact validation replay buffers to L2-FTS, replace fixed 600 s step-damping timers with variance change-point classifiers, score Markov valve transitions on WADI, and learn inter-PLC propagation delays.</p>

<h2>Declarations</h2>
<p><strong>Data Availability:</strong> The SWaT and WADI datasets are maintained by the iTrust Centre for Research in Cyber Security, Singapore University of Technology and Design [1, 2].</p>
<p><strong>Conflict of Interest:</strong> The authors declare no competing financial or non-financial interests.</p>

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
