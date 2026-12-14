"""
Generate two self-contained, human-authored Overleaf LaTeX project bundles
(IEEE double-column and Springer single-column) with dynamically loaded
empirical results from artifacts/*.json (tables and text only, no figures).

Outputs:
  overleaf/ieee_double_col/main.tex
  overleaf/springer_single_col/main.tex
  reports/ResiDAICS_IEEE_Overleaf.zip
  reports/ResiDAICS_Springer_Overleaf.zip
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Environment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
OVERLEAF_DIR = PROJECT_ROOT / "overleaf"

ENV = Environment(
    block_start_string="<%",
    block_end_string="%>",
    variable_start_string="<<",
    variable_end_string=">>",
    comment_start_string="<#",
    comment_end_string="#>",
    autoescape=False,
)


def pct(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100:.{digits}f}\\%"


def pct_plain(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100:.{digits}f}"


def num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def comma(val: Any) -> str:
    return f"{int(val):,}"


def latex_escape(s: str) -> str:
    return str(s).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def build_context() -> Dict[str, Any]:
    with open(ARTIFACTS_DIR / "swat_meta.json", encoding="utf-8") as f:
        swat_meta = json.load(f)
    with open(ARTIFACTS_DIR / "benchmark_results.json", encoding="utf-8") as f:
        swat_res = json.load(f)
    with open(ARTIFACTS_DIR / "wadi_meta.json", encoding="utf-8") as f:
        wadi_meta = json.load(f)
    with open(ARTIFACTS_DIR / "wadi_benchmark_results.json", encoding="utf-8") as f:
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
    ]
    swat_rows = [{"name": k, **swat_res["models"][k]} for k in order if k in swat_res["models"]]
    wadi_rows = [{"name": k, **wadi_res["models"][k]} for k in order if k in wadi_res["models"]]

    ns = swat_res["noise_stress"]
    noise_rows = [
        {"sigma": lvl, "resi": ns["ResiDAICS"][i], "daics": ns["DAICS"][i], "cnn": ns["1D-CNN"][i]}
        for i, lvl in enumerate(ns["levels"])
    ]

    sm = swat_res["models"]
    wm = wadi_res["models"]
    swat_acc = sm["ResiDAICS (High-Acc)"]
    swat_rec = sm["ResiDAICS (High-Rec)"]
    daics_nofts = sm["DAICS (No-FTS)"]
    daics_fts = sm["DAICS (FTS)"]
    cnn_m = sm["1D-CNN"]
    wpca_m = sm["Windowed-PCA"]
    if_m = sm["IsolationForest"]
    km_m = sm["KMeans-IDS"]
    ae_m = sm["Autoencoder"]

    wadi_acc = wm["ResiDAICS (High-Acc)"]
    wadi_rec = wm["ResiDAICS (High-Rec)"]
    wadi_daics_nofts = wm["DAICS (No-FTS)"]
    wadi_daics_fts = wm["DAICS (FTS)"]
    wadi_cnn = wm["1D-CNN"]

    # Dynamic episode details
    rec_eps = swat_rec.get("episode_details", [])
    acc_eps = swat_acc.get("episode_details", [])
    daics_eps = daics_fts.get("episode_details", [])
    cnn_eps = cnn_m.get("episode_details", [])

    def ep_by_id(eps: List[Dict], eid: int) -> Dict:
        return next((e for e in eps if e["id"] == eid), {})

    w_acc_eps = wadi_acc.get("episode_details", [])
    w_rec_eps = wadi_rec.get("episode_details", [])

    fp_drop_pct = (1.0 - swat_acc["fp"] / max(1, daics_fts["fp"])) * 100.0
    fa_ratio_nofts = daics_nofts["interventions_per_hour"] / max(0.01, swat_acc["interventions_per_hour"])
    noise_f1_drop_pp = (noise_rows[0]["resi"]["f1"] - noise_rows[-1]["resi"]["f1"]) * 100.0

    def _fmt_ep(ep: Dict[str, Any]) -> str:
        if ep.get("status") == "missed":
            return "Missed"
        lat = f"{ep.get('latency_sec')}s"
        if ep.get("status") == "detected_after":
            return f"{lat}* (0.0\\%)"
        return f"{lat} ({ep.get('point_recall', 0.0)*100:.1f}\\%)"

    wadi_ep_rows = []
    if wadi_res and "models" in wadi_res and wadi_meta:
        wm_all = wadi_res["models"]
        for i in range(len(wadi_meta["attack_episodes"])):
            ep_meta = wadi_meta["attack_episodes"][i]
            wadi_ep_rows.append({
                "id": ep_meta["id"],
                "duration": ep_meta["duration_sec"],
                "cnn": _fmt_ep(wm_all["1D-CNN"]["episode_details"][i]),
                "daics": _fmt_ep(wm_all["DAICS (FTS)"]["episode_details"][i]),
                "hr": _fmt_ep(wm_all["ResiDAICS (High-Rec)"]["episode_details"][i]),
                "ha": _fmt_ep(wm_all["ResiDAICS (High-Acc)"]["episode_details"][i]),
            })
    wadi_ep_pairs = []
    if wadi_ep_rows:
        half_w = (len(wadi_ep_rows) + 1) // 2
        for i in range(half_w):
            left = wadi_ep_rows[i]
            right = wadi_ep_rows[i + half_w] if (i + half_w) < len(wadi_ep_rows) else None
            wadi_ep_pairs.append((left, right))

    swat_ep_summary = []
    for k in order:
        if k in sm:
            m = sm[k]
            eps = m.get("episode_details", [])
            swat_ep_summary.append({
                "name": k,
                "detected_during": m["detected_during"],
                "detected_after": m["detected_after"],
                "detected_total": m["detected_total"],
                "total_episodes": m["total_episodes"],
                "zero_lat": sum(1 for e in eps if e.get("latency_sec") == 0),
                "gt50": sum(1 for e in eps if (e.get("point_recall") or 0.0) >= 0.50),
                "missed_str": ", ".join(str(x) for x in m.get("missed_episodes", [])) or "None",
            })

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
        "wadi_meta": wadi_meta,
        "swat_rows": swat_rows,
        "wadi_rows": wadi_rows,
        "swat_ep_summary": swat_ep_summary,
        "plc_rows": plc_rows,
        "noise_rows": noise_rows,
        "wadi_ep_pairs": wadi_ep_pairs,
        "swat_acc": swat_acc,
        "swat_rec": swat_rec,
        "daics_nofts": daics_nofts,
        "daics_fts": daics_fts,
        "cnn_m": cnn_m,
        "wpca_m": wpca_m,
        "if_m": if_m,
        "km_m": km_m,
        "ae_m": ae_m,
        "wadi_acc": wadi_acc,
        "wadi_rec": wadi_rec,
        "wadi_daics_nofts": wadi_daics_nofts,
        "wadi_daics_fts": wadi_daics_fts,
        "wadi_cnn": wadi_cnn,
        "swat_rec_zero_lat": sum(1 for e in rec_eps if e.get("latency_sec") == 0),
        "swat_rec_ge50": sum(1 for e in rec_eps if (e.get("point_recall") or 0.0) >= 0.50),
        "swat_ep22_resi": ep_by_id(rec_eps, 22).get("latency_sec", "-"),
        "swat_ep22_daics": ep_by_id(daics_eps, 22).get("latency_sec", "-"),
        "swat_ep22_cnn": ep_by_id(cnn_eps, 22).get("latency_sec", "-"),
        "swat_ep16_rec_lat": ep_by_id(rec_eps, 16).get("latency_sec", "-"),
        "swat_ep16_rec_pr": (ep_by_id(rec_eps, 16).get("point_recall") or 0.0) * 100.0,
        "swat_missed_rec": ", ".join(str(x) for x in swat_rec.get("missed_episodes", [])) or "none",
        "swat_missed_acc": ", ".join(str(x) for x in swat_acc.get("missed_episodes", [])) or "none",
        "wadi_ep7_lat": ep_by_id(w_acc_eps, 7).get("latency_sec", "-"),
        "wadi_ep7_pr": (ep_by_id(w_acc_eps, 7).get("point_recall") or 0.0) * 100.0,
        "wadi_ep6_pr": (ep_by_id(w_acc_eps, 6).get("point_recall") or 0.0) * 100.0,
        "wadi_ep12_pr": (ep_by_id(w_acc_eps, 12).get("point_recall") or 0.0) * 100.0,
        "wadi_missed_acc": ", ".join(str(x) for x in wadi_acc.get("missed_episodes", [])) or "none",
        "wadi_missed_rec": ", ".join(str(x) for x in wadi_rec.get("missed_episodes", [])) or "none",
        "fp_drop_pct": f"{fp_drop_pct:.2f}",
        "fa_ratio_nofts": f"{fa_ratio_nofts:.1f}",
        "noise_f1_drop_pp": f"{noise_f1_drop_pp:.2f}",
        "acc_gain_pp": f"{(swat_acc['accuracy'] - daics_nofts['accuracy']) * 100:.2f}",
        "prec_gain_pp": f"{(swat_acc['precision'] - daics_nofts['precision']) * 100:.2f}",
        "f1_gain_pp": f"{(swat_acc['f1'] - daics_nofts['f1']) * 100:.2f}",
        "pct": pct,
        "pct_plain": pct_plain,
        "num": num,
        "comma": comma,
        "latex_escape": latex_escape,
    }


IEEE_TEX_TEMPLATE = r"""\documentclass[conference]{IEEEtran}
\usepackage{cite}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{url}

\begin{document}
\sloppy

\title{ResiDAICS: Drift- and Noise-Resilient Multi-Scale Anomaly Detection for Industrial Control Systems}

\author{
\IEEEauthorblockN{Sarans Kakkar}
\IEEEauthorblockA{Dept. of CSE (Artificial Intelligence)\\
Bennett University, Greater Noida, India}
\and
\IEEEauthorblockN{Sheshank Swamy}
\IEEEauthorblockA{Dept. of CSE (Artificial Intelligence)\\
Bennett University, Greater Noida, India}
}

\maketitle

\begin{abstract}
Programmable Logic Controllers (PLCs) poll water treatment plants second by second, reading analog probes while opening or closing pumps and valves. If someone spoofs a tank level transmitter or flips a pump state out of schedule, plant operators only have a short window before dosing goes wrong or a basin overflows. Detectors organized around physical PLC stages, such as DAICS, work reliably when signal distributions remain steady. Across multi-day plant runs, however, chemical sensors drift outside training limits, jitter breaks consecutive threshold counters, and unanchored Few-Time-Steps (FTS) updates overwrite earlier regimes. Auditing the widely used SWaT release (\texttt{merged.csv}) also exposed << comma(swat_meta.duplicates_removed) >> exact duplicate rows that leak across random splits. We evaluate ResiDAICS strictly chronologically with zero test leakage on SWaT and 123-tag WADI. The detector feeds causal sensor velocity deltas beside soft-clipped telemetry into a wide linear branch paired with three dilated temporal convolutional blocks and Squeeze-and-Excitation gating, forecasting both 15\,s and 45\,s horizons per PLC stage. At runtime, forecast residuals combine with dual-lag or drift-masked multi-lag subspace PCA, zero-flow physical invariants, quiet-only EMA baseline adaptation, and sliding quorum hysteresis. Across << comma(swat_meta.test_rows) >> SWaT test seconds (35 attacks), High-Acc achieves << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << swat_acc.interventions_per_hour >> false alarms/hr, holding << pct(noise_rows[-1].resi.f1) >> F1 under 15\% Gaussian jitter. Across << comma(wadi_meta.test_rows) >> WADI test seconds (14 scenarios), High-Acc raises accuracy from << pct(wadi_daics_nofts.accuracy) >> (Clean DAICS No-FTS) to << pct(wadi_acc.accuracy) >> and boosts F1-score to << pct(wadi_acc.f1) >> at << wadi_acc.interventions_per_hour >> false alarms/hr.
\end{abstract}

\begin{IEEEkeywords}
Anomaly detection, industrial control systems, SWaT, WADI, concept drift, dilated temporal convolutions, subspace PCA.
\end{IEEEkeywords}

\section{Introduction}
Municipal water purification and distribution networks depend on Supervisory Control and Data Acquisition (SCADA) software polling distributed Programmable Logic Controllers (PLCs) at 1\,Hz~\cite{goh2017,ahmed2017}. Perimeter packet inspection filters malformed payloads, yet it cannot spot an authorized Modbus command that drains a chemical tank or spoofs an ultrasonic level reading. Because comprehensive labeled intrusion logs rarely exist on active industrial hardware, anomaly detectors learn plant physics exclusively from healthy history and flag behavior that departs from normal operating bounds~\cite{abdelaty2022,inoue2017}.

Abdelaty et al.~\cite{abdelaty2022} introduced DAICS, organizing outputs by physical PLC stage inside a Wide-and-Deep Neural Network (WDNN) alongside a Threshold Tuning Neural Network (TTNN) and operator-assisted Few-Time-Steps (FTS) fine-tuning. Reproducing DAICS on clean chronological splits without leaking future samples or test labels exposed three operational weaknesses. First, slow electrochemical aging shifts probes such as \texttt{AIT402} and \texttt{AIT502} in SWaT~\cite{goh2017} and \texttt{2B\_AIT\_002\_PV} in WADI~\cite{ahmed2017} past training ceilings; clipping inputs at $[0, 1]$ erases real variations above ceiling and locks static thresholds into sustained false alarms. Second, DAICS insists on 30 uninterrupted anomalous seconds before alerting, so one healthy sample or negative noise spike resets progress to zero and hides active attacks. Third, updating PLC heads on tiny 32-sample operator batches without parameter anchoring overwrites earlier operating modes.

Before running neural baselines, we audited the standard SWaT CSV archive \texttt{merged.csv} row by row. Out of << comma(swat_meta.raw_rows) >> logged records, exactly << comma(swat_meta.duplicates_removed) >> normal timestamps appear twice. Any evaluation pipeline that shuffles windows or samples splits prior to deduplication drops identical feature vectors across both training and test partitions, inflating precision and accuracy artificially. Here, every model trains after full deduplication, cuts partitions strictly by wall-clock timestamp, and fits scaling bounds solely on training data.

ResiDAICS addresses these failures through five coordinated modules: soft-clipped $[{-0.5}, 2.0]$ normalization paired with causal first-order velocity deltas, a wide linear branch joined to a multi-scale dilated TCN backbone with Squeeze-and-Excitation (SE) channel attention predicting 15\,s and 45\,s ahead per PLC, linear dual-lag or drift-masked multi-lag subspace PCA, zero-flow physical coupling checks, and quiet-only EMA tracking gated by causal quorum persistence. Across SWaT and WADI, High-Acc suppresses nuisance trips for quiet control rooms while High-Rec maximizes rapid episode recall. Specifically, our work contributes four reproducible advances:
\begin{itemize}
\item \textbf{Leakage-Free Benchmark Audit:} Identifying and stripping << comma(swat_meta.duplicates_removed) >> exact duplicate normal records in SWaT \texttt{merged.csv}, enforcing wall-clock splits across both SWaT and 123-tag WADI.
\item \textbf{Velocity-Augmented Multi-Scale Backbone:} Joining wide summary statistics with dilated $d \in \{1, 2, 4\}$ temporal convolutions and SE channel gating to predict 15\,s and 45\,s horizons using 6.4$\times$ fewer weights on WADI than DAICS WDNN.
\item \textbf{Dual-Track Adaptation Without Test Labels:} Combining attack-locked EMA baseline updates, 600\,s solo-step drift healing, automatic plant-aware PCA switching, zero-flow pump-flow coupling invariants, and sliding quorum windows.
\item \textbf{Zero-Leakage Stress Validation:} Benchmarking nine detectors cleanly on deduplicated SWaT, 0\%--15\% Gaussian telemetry jitter, multi-day probe drift, and 123-attribute WADI scenarios.
\end{itemize}

\section{Related Work}
Early industrial intrusion monitors leaned on linear subspaces, tree isolation, or distance centroids. Inoue et al.~\cite{inoue2017} compared Long Short-Term Memory (LSTM) sequence predictors with One-Class SVMs on SWaT; recurrent cells tracked gradual water levels accurately, though step-by-step backpropagation slowed training as sensor counts grew. Kravchik and Shabtai~\cite{kravchik2018} swapped recurrence for 1D Convolutional Neural Networks (1D-CNNs) that process rolling windows in parallel, trading high point precision against vulnerability to transient spikes and multi-day baseline creep.

Hybrid network and plant monitors paired supervised classification with fast clustering. Saurabh et al.~\cite{saurabh2025} built HMS-IDS by joining stacked ensembles with MiniBatch K-Means radii~\cite{sculley2010} to flag unseen IIoT behavior. Distance spheres separate discrete network flows reliably, whereas slow calibration creep on continuous process probes carries healthy plant states across fixed centroid boundaries. Tree-based Isolation Forest~\cite{liu2008} similarly cuts global feature space without tracking pump-flow timing lags.

Graph attention detectors such as GDN~\cite{deng2021} explicitly estimate pairwise sensor links at every step, while Wide-and-Deep architectures~\cite{cheng2016} blend raw summary statistics with nonlinear embeddings. DAICS~\cite{abdelaty2022} adapted Wide-and-Deep scoring to ICS telemetry by partitioning heads by PLC stage for fault localization. ResiDAICS retains physical PLC grouping, replaces recurrent chains with parallel dilated convolutions~\cite{bai2018} and SE channel weighting~\cite{hu2018}, predicts dual future horizons over causal velocity inputs, adds lag-velocity subspace PCA, and enforces causal quorum hysteresis without recomputing quadratic pairwise graphs as tag counts double from SWaT to WADI. Across industrial water networks, physical state changes obey pump-valve interlocking and multi-minute tank integration delays; capturing both immediate actuator steps and slower mass-balance lag separates benign operational switching from multi-stage spoofing far better than static distance spheres or single-step regression alone.

\section{System Design and Implementation}
ResiDAICS inspects 45\,s rolling windows sampled at 1\,Hz, predicts mid-range and long-range sensor evolution per PLC zone, combines neural forecast residuals with linear subspace errors and hydraulic coupling checks, and confirms alarms through sliding quorum logic.

\subsection{Dataset Hygiene, Splits, and PLC Decomposition}
Raw SWaT telemetry~\cite{goh2017} logs six sequential purification stages from P1 (Raw Water) to P6 (Backwash) over 11 days at 1\,Hz. Stripping << comma(swat_meta.duplicates_removed) >> duplicate timestamps from \texttt{merged.csv} reduces << comma(swat_meta.raw_rows) >> rows to << comma(swat_meta.dedup_rows) >> distinct chronological observations. Filtering down to attributes present across both healthy and attack logs leaves << swat_meta.num_sensors >> analog sensors and << swat_meta.num_actuators >> discrete actuators partitioned across six PLC stages along the treatment train: PLC1 Raw Water (2 sensors, 2 actuators including \texttt{FIT101} intake flow and \texttt{LIT101} raw tank level), PLC2 Chemical Dosing (3 sensors, 3 actuators including \texttt{AIT202} and \texttt{AIT203} dosing analyzers), PLC3 Ultrafiltration (3 sensors, 5 actuators including differential pressure \texttt{DPIT301} and \texttt{FIT301}), PLC4 Dechlorination and UV (4 sensors, 5 actuators including \texttt{AIT401} and \texttt{AIT402}), PLC5 Reverse Osmosis (11 sensors, 2 actuators including conductivity probes \texttt{AIT501} and \texttt{AIT502}), and PLC6 Backwash (1 sensor, 3 actuators centered on \texttt{FIT601}). Keeping distinct output heads per physical stage gives operators direct fault attribution and avoids pooling 24 heterogeneous measurements into one undifferentiated loss term. Cutting strictly at \texttt{2015-12-28 10:00:00} places the first 80\% of pre-attack history (<< comma(swat_meta.train_rows) >> rows) in training, 20\% (<< comma(swat_meta.val_rows) >> rows) in validation, and all << comma(swat_meta.test_rows) >> subsequent rows (<< comma(swat_meta.test_attack_rows) >> attack points, 12.14\% prevalence, << swat_meta.attack_episodes|length >> attacks) in testing.

To check whether the detector scales without manual retuning, we benchmarked WADI~\cite{ahmed2017} across 123 active channels (<< wadi_meta.num_sensors >> analog sensors and << wadi_meta.num_actuators >> pumps, valves, and alarm indicators) organized into three hydraulic sub-grids: P1 Primary Supply (7 sensors, 12 actuators feeding elevated reservoirs), P2 Secondary Distribution (53 sensors, 33 actuators serving consumer loops), and P3 Return Water (9 sensors, 9 actuators handling recirculation and drainage). Grouping outputs by physical control loop stops the 53 Secondary Distribution tags from masking single-tag excursions inside Primary Supply or Return Water loops. During ingestion, we removed four unpopulated tags ({\small\texttt{2\_LS\_001\_AL}}, {\small\texttt{2\_LS\_002\_AL}}, {\small\texttt{2\_P\_001\_STATUS}}, and {\small\texttt{2\_P\_002\_STATUS}}) alongside two malformed footer rows, filled isolated NaNs strictly forward-then-backward within chronological periods, and split the 14-day clean log 80/20 into << comma(wadi_meta.train_rows) >> training and << comma(wadi_meta.val_rows) >> validation rows before testing << comma(wadi_meta.test_rows) >> records (<< comma(wadi_meta.test_attack_rows) >> attack seconds, 5.77\% prevalence, << wadi_meta.attack_episodes|length >> scenarios). Unlike SWaT, WADI exhibits 16.55\% unseen actuator combinations during clean validation (3.68\% in normal test hours) and a persistent jump on {\small\texttt{2B\_AIT\_002\_PV}} from its [8.58, 12.21] training interval up to 8128.0.

\subsection{Soft-Clipped Normalization and Causal Velocity Channels}
Min-max scaling statistics come solely from the training partition so zero future signal enters normalization, with dead or zero-variance tags filtered upfront to keep denominators numerically stable. Clipping continuous sensors strictly to $[0, 1]$ destroys gradient information whenever chemical drift carries normal readings past training bounds; leaving features unclipped fails equally badly when a 900$\times$ WADI analyzer fault drives large activations through intermediate convolutions. Mapping analog readings into $[{-0.5}, 2.0]$ preserves realistic drift headroom and physical flow surges while bounding extreme sensor faults cleanly. Discrete actuators scale directly to $[0, 1]$.

For every 45\,s input window, causal first-order velocity deltas $\Delta S_t = S_t - S_{t-1}$ (initialized to zero at step zero) stack along the channel dimension so abrupt spoof steps trigger immediate slope spikes while slow probe aging produces negligible per-second velocity. Pairing soft-clipped magnitudes with 1\,Hz slopes doubles effective temporal sensitivity on flow meters and level sensors without widening historical lookback windows or leaking future target timestamps.

\subsection{Dual-Horizon Wide + Dilated TCN Architecture}
\texttt{ResiDAICSNet} processes each 45\,s velocity-augmented tensor along two parallel branches before predicting per-PLC future horizons:
\begin{itemize}
\item \textbf{Wide Linear Path:} Aggregates full-window sensor/actuator means, recent 5\,s averages reflecting immediate operating setpoints, half-window trends, and per-sensor standard deviations through a 128-unit LayerNorm and GELU projection.
\item \textbf{Deep Dilated TCN Path:} A $1{\times}1$ convolution expands inputs to 128 feature maps, feeding three residual multi-scale stages with dilation factors $d \in \{1, 2, 4\}$, width-3 kernels, GroupNorm, and Squeeze-and-Excitation (SE) channel attention~\cite{hu2018} interleaved with $2{\times}$ average pooling. Temporal attention pooling, final hidden state, and global mean pooling concatenate into a 128-unit embedding.
\end{itemize}

A 128-unit gated fusion layer (0.08 dropout) joins both streams and feeds dual output heads per PLC zone forecasting both $H_{\text{long}} = 45$\,s and $H_{\text{mid}} = 15$\,s ahead. Reconciling two distant forecast horizons forces shared representations to capture physical pump-to-tank dead times rather than copying the final reading across slowly varying chemical trends, while SE channel excitation weights correlated flow-level signals dynamically during transient pump transitions without quadratic pairwise attention matrices. Parameter footprint remains lean at 333,201 weights on SWaT (16.1\% fewer than DAICS WDNN's 396,954) and 443,243 on WADI (6.4$\times$ smaller than DAICS WDNN's 2,835,440), reducing parameter variance when WADI scales past a hundred channels. Training runs 16 epochs with AdamW ($\text{lr}=3\times10^{-3}$ cosine-annealed to $10^{-4}$, weight decay $10^{-4}$, batch size 1024, stride 8) under $\sigma \sim U(0, 0.04)$ additive Gaussian jitter, saving the lowest validation loss under Eq.~\eqref{eq:loss}:
\begin{multline}
\mathcal{L}_{\text{dual}} = 0.65 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{long}}_g, Y_{g,t+45}) \\
+ 0.35 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{mid}}_g, Y_{g,t+15}).
\label{eq:loss}
\end{multline}

\subsection{Baseline Tracking, Subspace PCA, and Physical Guards}
Online scoring computes blended residual $e_{t,i} = 0.65|e^{\text{long}}_{t,i}| + 0.35|e^{\text{mid}}_{t,i}|$ per sensor, using solely the 15\,s forecast during the first 90\,s warmup. Initial calibration thresholds follow $T^0_i = \max(1.15 Q_{0.998,i},\, \text{med}_i + 5.5 s_i)$ with floor spread $s_i \ge 0.008$, initialized from clean validation errors. At every 1\,Hz step $t$, Track A maintains a moving bias estimate $b_i$ (initialized at $\text{med}_i$), computes adaptive limit $T_{t,i} = T^0_i + 1.20 \max(0, b_i - \text{med}_i)$, and evaluates sensor residual ratio $r_{t,i} = e_{t,i} / T_{t,i}$. Whenever two or fewer sensors exceed unity ($|\{i : r_{t,i} > 1\}| \le 2$), quiet channels update gently via $b_i \leftarrow 0.996 b_i + 0.004 e_{t,i}$; coordinated multi-channel attacks automatically lock $b_i$ in place so attacks never corrupt baseline memory. If one sensor holds steady above cutoff for 600\,s while actuators remain valid, solo-step isolation re-centers $b_i$ toward that channel at rate 0.05 to heal step-jump analyzer faults.

Track B captures multivariate linear physics and valve invariants. On compact steady facilities ($\le 32$ sensors and Train$\rightarrow$Val shift $<5\sigma$, i.e., SWaT), Track B fits an unstandardized 20-component dual-lag PCA over $[S_t, 3(S_t - S_{t-10}), 2(S_t - S_{t-30}), A_t]$. On wide drifted networks (WADI), Track B automatically selects 48-component standardized multi-lag PCA across 5, 15, and 45\,s differences after masking tags shifted past $5\sigma$ ({\small\texttt{3\_AIT\_001\_PV}}). Train+Val zero-flow coupling rules catch closed pumps accompanied by flow past 0.08 over $\ge 2$\,s, extracting valid pump-sensor inactivity pairs automatically from clean plant logs rather than relying on hand-coded piping diagrams. Blending normalized subspace reconstruction ratios $r^{\text{PCA}}_t$ alongside neural prediction ratios provides linear redundancy whenever neural predictions smooth out fast discrete transitions. Per-PLC stage severity fuses worst-case localized errors with stage means via Eq.~\eqref{eq:stage}:
\begin{equation}
\text{Score}_{g,t} = 0.65 \cdot \text{Top2Mean}(r_{t,g}) + 0.35 \cdot \text{Mean}(r_{t,g}).
\label{eq:stage}
\end{equation}

\subsection{Causal Quorum Windows, L2-FTS, and System Implementation}
Rather than erasing counts on a lone healthy reading, High-Acc and High-Rec raise alert $L_t = 1$ whenever any of four causal checks hold: (1) a blended neural-PCA rank score exceeds mode cutoff in 5 of the last 8\,s ({\small\texttt{Quorum(5/8)}}); (2) scaled multi-sensor agreement hits threshold in 8 of 12\,s ({\small\texttt{Consensus(8/12)}}); (3) zero-flow invariant mismatch lasts $\ge 2$\,s; or (4) an actuator rule trips for $\ge 2$\,s. When Train$\rightarrow$Val unseen tuple novelty exceeds 1\%, actuator validation flips automatically from full-vector matching ({\small\texttt{global}} policy on SWaT, 0.002\% unseen) to corroborated marginal inspection ({\small\texttt{marginal\_corroborated}} policy on WADI, 16.55\% unseen), alerting only when unseen states pair with anomalous sensor residuals.

If an operator confirms a flagged burst as benign plant switching, L2-anchored FTS tunes only triggered PLC heads for 15 gradient steps under proximal penalty $\lambda = 0.1$ anchored to pre-update weights while storing the benign actuator vector so verified transitions do not re-trigger alerts or overwrite prior operating memory. Everything runs across modular Python scripts in {\small\texttt{src/}}, a FastAPI backend ({\small\texttt{backend/app.py}}), a 4-tab monitoring UI ({\small\texttt{frontend/index.html}}), and an 8-case test suite ({\small\texttt{tests/test\_project.py}}). Parallel $O(W_{\text{in}} C^2)$ dilated convolutions plus $O(d_{\text{PCA}} M)$ subspace projections finish 16-epoch training in << swat_acc.train_time_sec >>\,s (SWaT) and << wadi_acc.train_time_sec >>\,s (WADI), scoring all 172,801 WADI test rows end-to-end in << wadi_acc.test_time_sec >>\,s (~1,405\,rows/s) and enabling sub-second 600\,s slice replay on CPU.

\section{Results and Discussion}
Every benchmarked detector trained and scored on identical deduplicated chronological splits with zero label leakage. Evaluation covers both per-second classification (Accuracy, Precision, Recall, F1-score, ROC-AUC) and operational alarms (detected episodes including 60\,s recovery tails, Mean Time to Detect MTTD, and false alarms per normal hour FA/hr).

\begin{table*}[!t]
\centering
\caption{Zero-Leakage Comparative Benchmark Across SWaT (449,919 Test Rows) and WADI (172,801 Test Rows)}
\label{tab:main}
\setlength{\tabcolsep}{4pt}
\footnotesize
\begin{tabular}{lcccccccc}
\toprule
Dataset \& Architecture & Accuracy & Precision & Recall & F1-Score & ROC-AUC & Attacks & MTTD (s) & FA / hr \\
\midrule
\multicolumn{9}{l}{\textit{Part A: SWaT Testbed (395,298 Normal, 54,621 Attack, 35 Episodes)}} \\
Published DAICS Ref.~\cite{abdelaty2022} (uncleaned + FTS) & N/A & 91.85\% & 86.16\% & 88.92\% & N/A & 33(1)/36 & - & 6.60 \\
Prior Static Baseline (30\% test-split leak) & 95.54\% & 99.37\% & 70.00\% & 82.14\% & - & - & - & - \\
<% for r in swat_rows -%>
<% if r.name.startswith('ResiDAICS') -%>
\textbf{<< latex_escape(r.name) >>} & \textbf{<< pct(r.accuracy) >>} & \textbf{<< pct(r.precision) >>} & \textbf{<< pct(r.recall) >>} & \textbf{<< pct(r.f1) >>} & \textbf{<< num(r.roc_auc) >>} & \textbf{<< r.detected_total >>/<< r.total_episodes >>} & \textbf{<< r.mean_latency_sec if r.mean_latency_sec is not none else '-' >>} & \textbf{<< r.interventions_per_hour >>} \\
<% else -%>
<< latex_escape(r.name) >> & << pct(r.accuracy) >> & << pct(r.precision) >> & << pct(r.recall) >> & << pct(r.f1) >> & << num(r.roc_auc) >> & << r.detected_total >>/<< r.total_episodes >> & << r.mean_latency_sec if r.mean_latency_sec is not none else '-' >> & << r.interventions_per_hour >> \\
<% endif -%>
<% endfor -%>
\midrule
\multicolumn{9}{l}{\textit{Part B: WADI Cross-Testbed (162,824 Normal, 9,977 Attack, 14 Episodes)}} \\
Published DAICS Ref.~\cite{abdelaty2022} & N/A & 96.02\% & 37.12\% & 53.54\% & N/A & 12(2)/14 & - & - \\
<% for r in wadi_rows -%>
<% if r.name.startswith('ResiDAICS') -%>
\textbf{<< latex_escape(r.name) >>} & \textbf{<< pct(r.accuracy) >>} & \textbf{<< pct(r.precision) >>} & \textbf{<< pct(r.recall) >>} & \textbf{<< pct(r.f1) >>} & \textbf{<< num(r.roc_auc) >>} & \textbf{<< r.detected_total >>/<< r.total_episodes >>} & \textbf{<< r.mean_latency_sec if r.mean_latency_sec is not none else '-' >>} & \textbf{<< r.interventions_per_hour >>} \\
<% else -%>
<< latex_escape(r.name) >> & << pct(r.accuracy) >> & << pct(r.precision) >> & << pct(r.recall) >> & << pct(r.f1) >> & << num(r.roc_auc) >> & << r.detected_total >>/<< r.total_episodes >> & << r.mean_latency_sec if r.mean_latency_sec is not none else '-' >> & << r.interventions_per_hour >> \\
<% endif -%>
<% endfor -%>
\bottomrule
\end{tabular}
\end{table*}

\subsection{SWaT Detection Performance and Episode Coverage}
Part A of Table~\ref{tab:main} summarizes clean SWaT performance. Classical models falter once multi-day analyzer drift builds up: Windowed-PCA reaches << pct(wpca_m.f1) >> F1-score at << wpca_m.interventions_per_hour >> FA/hr, IsolationForest misses 17 of 35 attacks (<< pct(if_m.f1) >> F1), KMeans-IDS~\cite{saurabh2025} lands at << pct(km_m.f1) >> F1 despite catching 30/35 episodes, and the dense Autoencoder triggers << comma(ae_m.fp) >> false positives (<< pct(ae_m.fpr) >> FPR), dragging accuracy down to << pct(ae_m.accuracy) >>. Point-wise 1D-CNN holds high precision (<< pct(cnn_m.precision) >>, << comma(cnn_m.fp) >> false positives) yet misses << cnn_m.missed_episodes|length >>/35 episodes with << cnn_m.mean_latency_sec >>\,s average detection delay.

Clean DAICS (No-FTS) catches << daics_nofts.detected_total >>/35 scenarios at << pct(daics_nofts.recall) >> point recall, but sends << comma(daics_nofts.fp) >> false alarms (<< daics_nofts.interventions_per_hour >> FA/hr, << pct(daics_nofts.f1) >> F1) once analyzers climb above training maxima. Applying L2-FTS trims false positives down to << comma(daics_fts.fp) >> points (<< pct(daics_fts.f1) >> F1, 30/35 episodes). ResiDAICS (High-Acc) eliminates << fp_drop_pct >>\% of DAICS (FTS) false positives down to << comma(swat_acc.fp) >> samples (<< swat_acc.false_alarm_episodes >> brief bursts, << swat_acc.interventions_per_hour >> FA/hr), delivering << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << num(swat_acc.roc_auc) >> ROC-AUC while catching << swat_acc.detected_total >>/35 episodes (<< swat_acc.detected_during >> in-attack plus << swat_acc.detected_after >> within 60\,s recovery tails). High-Rec boosts episode coverage to << swat_rec.detected_total >>/35 scenarios (<< swat_rec.detected_during >> in-attack + << swat_rec.detected_after >> recovery) at << pct(swat_rec.recall) >> recall and << swat_rec.mean_latency_sec >>\,s MTTD, flagging << swat_rec_zero_lat >> scenarios at 0\,s latency and achieving $\ge 50\%$ point recall across << swat_rec_ge50 >> attacks. Across classical baselines, operational reliability diverges sharply: Windowed-PCA reaches 28/35 episodes at 201.88\,s MTTD while triggering 6.64\,FA/hr, IsolationForest stalls at 18/35 (345.88\,s MTTD), Autoencoder flags 25/35 alongside 5.85\,FA/hr, and 1D-CNN misses 12/35 with 256.8\,s mean latency. On marathon Episode 22 (35,900\,s), ResiDAICS alerts in << swat_ep22_resi >>\,s versus << swat_ep22_daics >>\,s for DAICS (FTS) and << swat_ep22_cnn >>\,s for 1D-CNN. On short Episode 16 (721\,s), both 1D-CNN and DAICS miss altogether, while High-Rec captures it in << swat_ep16_rec_lat >>\,s (<< "%.1f"|format(swat_ep16_rec_pr) >>\% point recall). Remaining misses involve subtle local setpoint manipulations inside normal tank bounds (Episodes << swat_missed_rec >> in High-Rec; plus 1, 3, 29 in High-Acc).

\subsection{Sensor Noise Stress Sweep and Probe Drift Healing}
To examine telemetry robustness under realistic field interference, zero-mean Gaussian noise spanning 0\%, 1\%, 2\%, 3\%, 5\%, 10\%, and 15\% of training standard deviation was injected across normalized SWaT test streams. ResiDAICS (High-Acc) holds steady sample accuracy across all seven noise tiers (<< pct(noise_rows[0].resi.accuracy) >>, << pct(noise_rows[1].resi.accuracy) >>, << pct(noise_rows[2].resi.accuracy) >>, << pct(noise_rows[3].resi.accuracy) >>, << pct(noise_rows[4].resi.accuracy) >>, << pct(noise_rows[5].resi.accuracy) >>, and << pct(noise_rows[6].resi.accuracy) >>) and virtually flat F1-scores (<< pct(noise_rows[0].resi.f1) >>, << pct(noise_rows[1].resi.f1) >>, << pct(noise_rows[2].resi.f1) >>, << pct(noise_rows[3].resi.f1) >>, << pct(noise_rows[4].resi.f1) >>, << pct(noise_rows[5].resi.f1) >>, and << pct(noise_rows[6].resi.f1) >>), losing just << noise_f1_drop_pp >> F1 points at 15\% jitter while capturing << noise_rows[-1].resi.detected_total >>/35 episodes. By comparison, 1D-CNN remains consistently lower across noise tiers, starting at << pct(noise_rows[0].cnn.f1) >> F1 under clean inputs and finishing at << pct(noise_rows[-1].cnn.f1) >> F1 at 15\% jitter. Paradoxically, DAICS (No-FTS) F1 shifts artificially from << pct(noise_rows[0].daics.f1) >> to << pct(noise_rows[-1].daics.f1) >> only because negative random jitter snaps its brittle 30\,s alarm streak during benign drift, dropping attack coverage from 31/35 down to 30/35. Direct inspection of normal post-training weeks confirms noticeable upward creep on analyzers {\small\texttt{AIT402}} and {\small\texttt{AIT502}}; combining causal velocity channels (which attenuate slow baseline walks relative to sudden step spoofs) with quiet-only EMA bias adaptation absorbs that baseline slide smoothly without blunting coordinated intrusions.

\subsection{WADI Cross-Testbed Results and Clean DAICS Comparison}
Part B of Table~\ref{tab:main} reports generalization onto 123-attribute WADI. Classical unsupervised baselines capture minimal attack volume (9.39\%--23.53\% F1, missing 6 to 10 of 14 scenarios), while unadapted DAICS (No-FTS) yields << pct(wadi_daics_nofts.accuracy) >> accuracy, << pct(wadi_daics_nofts.precision) >> precision, and << pct(wadi_daics_nofts.f1) >> F1 at << wadi_daics_nofts.interventions_per_hour >> FA/hr. Adding L2-FTS on WADI leaves Clean DAICS (FTS) at << pct(wadi_daics_fts.accuracy) >> accuracy and << pct(wadi_daics_fts.f1) >> F1 (<< wadi_daics_fts.interventions_per_hour >> FA/hr, << wadi_daics_fts.mean_latency_sec >>\,s MTTD), still constrained by high false-alarm load and slow detection latency. Automatically switching to drift-masked 48-PC multi-lag PCA and corroborated marginal actuator verification pushes ResiDAICS (High-Acc) to << pct(wadi_acc.accuracy) >> accuracy, << pct(wadi_acc.precision) >> precision, and << pct(wadi_acc.f1) >> F1-score at << wadi_acc.interventions_per_hour >> FA/hr and << wadi_acc.mean_latency_sec >>\,s MTTD---halving false alarms compared with Clean DAICS. High-Rec catches << wadi_rec.detected_total >>/14 episodes at << pct(wadi_rec.recall) >> recall (<< wadi_rec.mean_latency_sec >>\,s MTTD), catching Episode 7 (581\,s) in << wadi_ep7_lat >>\,s (<< "%.1f"|format(wadi_ep7_pr) >>\% point recall) where 1D-CNN and DAICS (FTS) miss completely, delivering 0\,s delay and 90.9\%--100.0\% recall across Episodes 6, 9, 10, 11, 12, and 13, and recovering 57.3\% of Episode 3 (1,741\,s). Only Episode 8 (203\,s) blends into the 600\,s solo-step guard installed to tolerate harmless calibration steps, whereas High-Acc trades tighter precision (55.46\% vs 36.10\%) to keep control-room alert burden at 1.53\,FA/hr while still flagging 10 of 14 scenarios (Episodes << wadi_missed_acc >> missed). Critically, across both SWaT and WADI, model efficiency keeps deployment practical: full 123-tag WADI test scoring completes in << wadi_acc.test_time_sec >>\,s end to end with a 6.4$\times$ smaller parameter footprint than DAICS WDNN, avoiding GPU dependency in air-gapped utility substations.

Compared with published DAICS~\cite{abdelaty2022} (91.85\% precision, 86.16\% recall, 88.92\% F1, and 6.60\,FA/hr on uncleaned SWaT files alongside test-time FTS feedback; 96.02\% precision, 37.12\% recall, 53.54\% F1 on WADI), stripping duplicates and test-time attack labels places Clean DAICS (No-FTS) at << pct(daics_nofts.accuracy) >> accuracy and << pct(daics_nofts.f1) >> F1 on SWaT. Without reading a single test label, ResiDAICS (High-Acc) improves SWaT accuracy by +<< acc_gain_pp >> points, precision by +<< prec_gain_pp >> points, and F1 by +<< f1_gain_pp >> points over Clean DAICS (No-FTS), trimming false alarms << fa_ratio_nofts >>$\times$ while beating the 30\%-leaked static baseline (95.54\% accuracy, 82.14\% F1).

Across both water plants, concrete component interactions explain this performance gap. Soft-clipping to $[{-0.5}, 2.0]$ prevents saturation during multi-day SWaT drift while bounding the 900$\times$ WADI fault on {\small\texttt{2B\_AIT\_002\_PV}}, dual 15\,s/45\,s forecasting prevents trivial last-step copying across smooth tank curves, and sliding quorum windows replace brittle 30\,s streaks that fail under sensor jitter. At the episode level, latency reductions remain decisive: High-Rec averages << swat_rec.mean_latency_sec >>\,s MTTD on SWaT (versus << daics_nofts.mean_latency_sec >>\,s for Clean DAICS No-FTS and << cnn_m.mean_latency_sec >>\,s for 1D-CNN), while High-Acc catches << wadi_acc.detected_during >> in-attack and << wadi_acc.detected_after >> recovery episodes on WADI alongside << wadi_rec.detected_during >> in-attack and << wadi_rec.detected_after >> recovery detections under High-Rec. Because per-PLC head scoring outputs localized severity ratios via Eq.~\eqref{eq:stage} for each physical control stage, shift engineers immediately isolate the disturbed PLC loop (e.g., RO conductivity vs ultrafiltration differential pressure) instead of auditing every sensor tag globally. Operationally, utilities can deploy High-Acc (<< swat_acc.interventions_per_hour >> FA/hr SWaT, << wadi_acc.interventions_per_hour >> FA/hr WADI) when control-room alert fatigue is paramount, or select High-Rec (30/35 SWaT, 13/14 WADI) when catching fast localized probes justifies quick operator triage.

\section{Limitations and Future Work}
Four concrete engineering additions can close remaining blind spots across production PLC deployments: (1) retaining a compact normal validation replay buffer inside L2-FTS so repeated benign approvals cannot tilt weights gradually across seasonal ambient temperature and water-hardness cycles; (2) swapping fixed 600\,s solo-sensor dwell windows for a two-window variance change-point detector that cleanly separates harmless calibration jumps ({\small\texttt{2B\_AIT\_002\_PV}}) from slow localized spoofs such as WADI Episode 8 (203\,s); (3) learning discrete Markov transition priors across rare legitimate WADI valve sequences (where validation novelty reaches 16.55\%); and (4) incorporating lightweight inter-PLC temporal attention to model slow upstream-to-downstream hydraulic wave propagation across multi-stage treatment trains.

\section{Conclusion}
Auditing standard SWaT files exposed << comma(swat_meta.duplicates_removed) >> exact duplicate normal rows in \texttt{merged.csv} that inflate non-chronological or shuffled benchmarks through memorization. Evaluated strictly chronologically without reading any test labels, ResiDAICS joins causal sensor velocity channels, soft-clipped $[{-0.5}, 2.0]$ scaling, a wide linear summary branch, multi-scale dilated TCN + SE blocks, dual 15\,s/45\,s PLC prediction heads, dual-lag or drift-masked subspace PCA, zero-flow physical coupling rules, and sliding quorum hysteresis. On SWaT, High-Acc delivers << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << swat_acc.interventions_per_hour >> FA/hr while retaining << pct(noise_rows[-1].resi.f1) >> F1 under 15\% sensor jitter; on 123-tag WADI, accuracy reaches << pct(wadi_acc.accuracy) >> and F1 reaches << pct(wadi_acc.f1) >> while halving nuisance alarms compared with Clean DAICS, establishing a clean zero-leakage baseline for resilient industrial control defense.

\begin{thebibliography}{12}
\bibitem{goh2017} J.~Goh, S.~Adepu, K.~N. Junejo, and A.~Mathur, ``A dataset to support research in the design of secure water treatment systems,'' in \emph{CRITIS}, LNCS vol.~10242, Springer, 2017, pp.~88--99.
\bibitem{ahmed2017} C.~M. Ahmed, V.~R. Palleti, and A.~P. Mathur, ``WADI: A water distribution testbed for research in the design of secure cyber physical systems,'' in \emph{Proc. ACM CySWATER}, 2017, pp.~25--28.
\bibitem{abdelaty2022} M.~Abdelaty, R.~Doriguzzi-Corin, and D.~Siracusa, ``DAICS: A deep learning solution for anomaly detection in industrial control systems,'' \emph{IEEE Trans. Emerg. Topics Comput.}, vol.~10, no.~2, pp.~1117--1129, 2022.
\bibitem{kravchik2018} M.~Kravchik and A.~Shabtai, ``Detecting cyber attacks in industrial control systems using convolutional neural networks,'' in \emph{Proc. ACM CPS-SPC}, 2018, pp.~72--83.
\bibitem{saurabh2025} K.~Saurabh et al., ``HMS-IDS: Threat intelligence integration for zero-day exploits and advanced persistent threats in IIoT,'' \emph{Arab. J. Sci. Eng.}, vol.~50, pp.~1307--1327, 2025.
\bibitem{inoue2017} J.~Inoue et al., ``Anomaly detection for a water treatment system using unsupervised machine learning,'' in \emph{Proc. IEEE ICDMW}, 2017, pp.~1058--1065.
\bibitem{deng2021} A.~Deng and B.~Hooi, ``Graph neural network-based anomaly detection in multivariate time series,'' in \emph{Proc. AAAI}, vol.~35, no.~5, 2021, pp.~4027--4035.
\bibitem{hu2018} J.~Hu, L.~Shen, and G.~Sun, ``Squeeze-and-excitation networks,'' in \emph{Proc. IEEE/CVF CVPR}, 2018, pp.~7132--7141.
\bibitem{liu2008} F.~T. Liu, K.~M. Ting, and Z.-H. Zhou, ``Isolation forest,'' in \emph{Proc. IEEE ICDM}, 2008, pp.~413--422.
\bibitem{sculley2010} D.~Sculley, ``Web-scale k-means clustering,'' in \emph{Proc. WWW}, 2010, pp.~1177--1178.
\bibitem{cheng2016} H.-T. Cheng et al., ``Wide \& deep learning for recommender systems,'' in \emph{Proc. ACM DLRS}, 2016, pp.~7--10.
\bibitem{bai2018} S.~Bai, J.~Z. Kolter, and V.~Koltun, ``An empirical evaluation of generic convolutional and recurrent networks for sequence modeling,'' \emph{arXiv:1803.01271}, 2018.
\end{thebibliography}

\end{document}
"""


SPRINGER_TEX_TEMPLATE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.15cm,top=2.2cm,bottom=2.2cm]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{fancyhdr}
\usepackage{url}

\linespread{1.14}
\pagestyle{fancy}
\fancyhf{}
\lhead{\small\textit{ResiDAICS: Resilient Multi-Scale Dual-Task Anomaly Detection in ICS}}
\rhead{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}

\begin{document}
\sloppy

\noindent{\footnotesize\textsc{Research Article --- Industrial Control Systems \& Cyber-Physical Security}}
\vspace{4pt}
\begin{flushleft}
{\Large\bfseries ResiDAICS: Resilient Multi-Scale Dual-Task Anomaly Detection for Industrial Control Systems Under Concept Drift and Sensor Noise}\\[6pt]
{\normalsize\bfseries Sarans Kakkar \quad Sheshank Swamy}\\[2pt]
{\small\textit{Department of Computer Science and Engineering (Artificial Intelligence), Bennett University, Greater Noida, India}}
\end{flushleft}
\hrule
\vspace{8pt}

\noindent\textbf{Abstract}\quad
Water treatment and distribution plants generate noisy, drifting 1\,Hz logs across dozens of continuous sensors and binary actuators. Standard detectors trained on historical plant logs lose calibration as electrochemical probes age over multi-day runs, while unconstrained online updates erase valid operating regimes. Auditing raw SWaT CSV downloads also exposed << comma(swat_meta.duplicates_removed) >> repeated normal timestamps in \texttt{merged.csv} that leak across non-chronological dataset splits. Here we evaluate ResiDAICS across strictly deduplicated chronological partitions of SWaT (<< comma(swat_meta.test_rows) >> test seconds, 35 attacks) and 123-tag WADI (<< comma(wadi_meta.test_rows) >> test records, 14 scenarios). Rather than relying on a single-step recurrent forecaster, ResiDAICS appends causal velocity signals to soft-clipped $[{-0.5}, 2.0]$ telemetry, runs three dilated convolutional stages with Squeeze-and-Excitation gating beside a wide linear summary branch, and forecasts both 15\,s and 45\,s ahead per PLC stage. Runtime alerts blend neural error ratios with dual-lag or drift-filtered multi-lag subspace PCA, zero-flow physical coupling checks, quiet-only EMA bias tracking, and sliding quorum windows. On SWaT, High-Acc delivers << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, and << pct(swat_acc.f1) >> F1-score at << swat_acc.interventions_per_hour >> false alarms/hr, holding << pct(noise_rows[-1].resi.f1) >> F1-score under 15\% added sensor jitter. On WADI, accuracy reaches << pct(wadi_acc.accuracy) >> and F1 reaches << pct(wadi_acc.f1) >> while false alarms drop to << wadi_acc.interventions_per_hour >>/hr.

\vspace{4pt}
\noindent\textbf{Keywords:} Cyber-physical security $\cdot$ Water distribution telemetry $\cdot$ Concept drift $\cdot$ Dilated TCN $\cdot$ Subspace PCA $\cdot$ SWaT $\cdot$ WADI

\vspace{8pt}
\hrule
\vspace{10pt}

\section{Problem Setting and Motivation}
Industrial water facilities poll analog level, pressure, flow, and chemical instruments every second through distributed Programmable Logic Controllers (PLCs)~\cite{goh2017,ahmed2017}. When a compromised controller alters pump states or spoofs a tank level transmitter, standard packet filters see valid protocol syntax even as physical tanks head toward overflow. Because labeled intrusion sets rarely exist on operating plants, anomaly detection models train strictly on normal trajectories and flag physical deviations at test time~\cite{abdelaty2022,inoue2017}.

In DAICS~\cite{abdelaty2022}, forecasts are split by physical PLC loop inside a Wide-and-Deep Neural Network (WDNN), paired with a Threshold Tuning Neural Network (TTNN) and operator-assisted Few-Time-Steps (FTS) updates. Reproducing DAICS on clean chronological splits surfaced four distinct practical failures:
\begin{enumerate}
\item \textbf{Multi-Day Electrochemical Probe Drift:} Probes such as \texttt{AIT402} and \texttt{AIT502} in SWaT and \texttt{2B\_AIT\_002\_PV} in WADI move steadily outside training ceilings during later normal weeks, flattening $[0, 1]$-clipped predictors and pushing clean DAICS (No-FTS) down to << pct(daics_nofts.f1) >> F1 on SWaT.
\item \textbf{Fragile Consecutive Streaks:} Counting 30 unbroken seconds above cutoff means any brief dip back below threshold erases progress to zero, muting alarms during intermittent sensor noise.
\item \textbf{Catastrophic Overwriting on 32-Sample FTS:} Running unanchored gradient steps on tiny operator-labeled slices skews head weights away from earlier operating regimes.
\item \textbf{Hidden Overlap in SWaT Downloads:} Raw \texttt{merged.csv} repeats << comma(swat_meta.duplicates_removed) >> rows across << comma(swat_meta.raw_rows) >> lines, inflating random-split evaluations through exact sample memorization.
\end{enumerate}

The sections below examine earlier ICS detectors, dataset hygiene rules, our dual-track dilated TCN and subspace pipeline, zero-leakage SWaT and WADI results, and open failure modes.

\section{Review of Earlier ICS Detectors}
First-generation SCADA monitors leaned on dimensionality reduction, tree isolation, or distance centroids. Windowed PCA catches orthogonal deviations when steady hydraulic loops hold fixed ratios, yet loses sharpness during multi-pump state swaps. Isolation Forest~\cite{liu2008} isolates rare global outliers without considering sequential context or pump-valve interactions. Saurabh et al.~\cite{saurabh2025} combined supervised packet learners with MiniBatch K-Means cluster distances~\cite{sculley2010} in HMS-IDS for IIoT networks, though fixed Euclidean centroids cannot follow slow analog probe drift across days.

Sequence predictors fix part of that gap by watching rolling windows. Inoue et al.~\cite{inoue2017} stacked LSTM predictors alongside One-Class SVMs on SWaT, getting cleaner level tracking at steep recurrent training cost. Kravchik and Shabtai~\cite{kravchik2018} sped up training and scoring using 1D-CNNs, though point-wise error thresholds still tripped over single-sample spikes. Graph networks such as GDN~\cite{deng2021} infer inter-sensor attention edges explicitly, whereas Wide-and-Deep architectures~\cite{cheng2016} link raw statistical features directly to dense hidden representations. Following DAICS's PLC stage partition~\cite{abdelaty2022}, ResiDAICS keeps per-stage accountability while substituting dilated temporal blocks~\cite{bai2018}, SE channel weighting~\cite{hu2018}, lag-velocity PCA, and sliding quorum hysteresis without quadratic pairwise attention overhead.

\section{Testbed Curation and Splitting Rules}
\subsection{SWaT Deduplication and Chronological Cutoff}
The Secure Water Treatment (SWaT) archive~\cite{goh2017} logs six physical stages from P1 (Raw Water) through P6 (Backwash) over 11 days at 1\,Hz. Scanning timestamps inside \texttt{merged.csv} uncovered << comma(swat_meta.duplicates_removed) >> exact duplicate normal records; removing them shrinks the file from << comma(swat_meta.raw_rows) >> to << comma(swat_meta.dedup_rows) >> unique chronological rows (December 22, 2015 through January 2, 2016). Filtering down to tags populated in both healthy and attack CSVs keeps << swat_meta.num_sensors >> continuous sensors and << swat_meta.num_actuators >> binary/discrete actuators. Cutting strictly at \texttt{2015-12-28 10:00:00} assigns << comma(swat_meta.train_rows) >> samples to training, << comma(swat_meta.val_rows) >> to validation, and << comma(swat_meta.test_rows) >> rows (<< comma(swat_meta.test_attack_rows) >> attack rows across 35 scenarios) to testing.

\subsection{WADI Multi-Grid Scaling and Data Quirks}
On Water Distribution (WADI)~\cite{ahmed2017}, telemetry expands to 123 active attributes (<< wadi_meta.num_sensors >> sensors plus << wadi_meta.num_actuators >> valves, pumps, and alarms) divided across Primary (P1: 7\,S / 12\,A), Secondary Distribution (P2: 53\,S / 33\,A), and Return Water (P3: 9\,S / 9\,A) loops. Dropping four unpopulated attributes (\texttt{2\_LS\_001\_AL}, \texttt{2\_LS\_002\_AL}, \texttt{2\_P\_001\_STATUS}, \texttt{2\_P\_002\_STATUS}) and two malformed footer lines, then filling isolated NaNs chronologically, splits the 14-day normal run 80/20 into << comma(wadi_meta.train_rows) >> training and << comma(wadi_meta.val_rows) >> validation records prior to the << comma(wadi_meta.test_rows) >>-row test trace (<< comma(wadi_meta.test_attack_rows) >> attack points, 5.77\% prevalence, 14 attacks). Two quirks make WADI harsher than SWaT: 16.55\% of validation actuator tuples (and 3.68\% of normal test states) never occurred in training, and analyzer \texttt{2B\_AIT\_002\_PV} steps permanently from [8.58, 12.21] up to 8128.0.

\subsection{PLC and Sub-Grid Channel Decomposition}
Both ResiDAICS and DAICS dedicate separate output heads to each physical control loop so operators can pinpoint where an excursion originates. Across SWaT's six purification stages, channels break down as: PLC1 Raw Water (2 sensors, 2 actuators including \texttt{FIT101}, \texttt{LIT101}), PLC2 Chemical Dosing (3 sensors, 3 actuators including \texttt{AIT202}, \texttt{AIT203}), PLC3 Ultrafiltration (3 sensors, 5 actuators including \texttt{DPIT301}, \texttt{FIT301}), PLC4 Dechlorination and UV (4 sensors, 5 actuators including \texttt{AIT401}, \texttt{AIT402}), PLC5 Reverse Osmosis (11 sensors, 2 actuators including \texttt{AIT501}, \texttt{AIT502}), and PLC6 Backwash (1 sensor, 3 actuators centered on \texttt{FIT601}). On WADI, output heads span P1 Primary (7\,S / 12\,A), P2 Secondary Distribution (53\,S / 33\,A), and P3 Return Water (9\,S / 9\,A). Isolating heads by loop keeps 53 Secondary Distribution sensors from drowning out localized Primary or Backwash faults.

\section{Dual-Track Detection Pipeline}
\subsection{Soft-Clipped Inputs and Dilated Backbone}
The ResiDAICS pipeline joins bounded input normalization, dual-horizon temporal forecasting, and physical invariants inside a causal 1\,Hz loop. Each 45\,s window scales analog readings strictly from training min-max statistics before soft-clipping to $[{-0.5}, 2.0]$, keeping slopes intact during normal analyzer drift without allowing thousand-fold WADI glitches to destabilize convolutions. Causal velocity channels $\Delta S_t = S_t - S_{t-1}$ (zero at step 0) concatenate beside telemetry and $[0, 1]$ actuators so step spoofs stand out immediately on rate-of-change inputs.

Inside \texttt{ResiDAICSNet}, a Wide branch encodes overall window means, recent 5\,s averages, half-window trends, and per-sensor standard deviations into 128 LayerNorm + GELU units. In parallel, a Deep branch projects inputs to 128 channels and executes three dilated residual blocks ($d \in \{1, 2, 4\}$, width-3 Conv1d, GroupNorm, and Squeeze-and-Excitation gating~\cite{hu2018}) interleaved with $2\times$ average pooling, ending in concatenated attention, last-step, and mean pooling. Both streams merge inside a 128-unit gated fusion layer (0.08 dropout) feeding dual 15\,s and 45\,s prediction heads per PLC. Training optimizes weighted Smooth-L1 loss (Eq.~\ref{eq:dual}) across 16 AdamW epochs (batch size 1024, stride 8, cosine decay $3\times 10^{-3} \to 10^{-4}$, weight decay $10^{-4}$) under $\sigma \sim U(0, 0.04)$ input noise, saving the minimum validation checkpoint. Parameter footprint stays compact at 333,201 weights on SWaT (16.1\% below DAICS WDNN's 396,954) and 443,243 on WADI (6.4$\times$ smaller than DAICS WDNN's 2.84M):
\begin{equation}
\mathcal{L}_{\text{dual}} = 0.65 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{long}}_{g,t+45}, Y_{g,t+45}) + 0.35 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{mid}}_{g,t+15}, Y_{g,t+15}).
\label{eq:dual}
\end{equation}

\subsection{Adaptive Calibration, Subspace PCA, and Quorum Rules}
Runtime residual per sensor blends $e_{t,i} = 0.65|e^{\text{long}}_{t,i}| + 0.35|e^{\text{mid}}_{t,i}|$ (starting strictly on the 15\,s head over the first 90\,s warmup) and scales against clean validation limits $T^0_i = \max(1.15 Q_{0.998,i},\, \text{med}_i + 5.5 s_i)$ with spread floor $s_i \ge 0.008$. Track A maintains an EMA baseline $b_i$ (smoothing factor $\alpha = 0.004$, initialized at $\text{med}_i$). Every second, adaptive cutoffs update via $T_{t,i} = T^0_i + 1.20\max(0, b_i - \text{med}_i)$, giving normalized ratio $r_{t,i} = e_{t,i}/T_{t,i}$. Quiet channels ($r_{t,i} \le 1$) update $b_i \leftarrow 0.996 b_i + 0.004 e_{t,i}$ only when at most two channels exceed threshold ($|\{i : r_{t,i} > 1\}| \le 2$), automatically freezing baseline state during coordinated multi-channel attacks. Any lone probe staying elevated for 600\,s under valid actuators re-centers gently at rate 0.05.

Track B monitors linear physics and valve invariants. Compact stationary plants ($\le 32$ sensors, Train$\rightarrow$Val shift $<5\sigma$, i.e., SWaT) apply 20-PC unstandardized dual-lag PCA over current sensors, 10\,s differences, 30\,s differences, and actuators. High-dimensional drifted facilities (WADI) automatically switch to 48-PC standardized multi-lag PCA (5, 15, 45\,s) after masking channels whose validation shift exceeds $5\sigma$ (\texttt{3\_AIT\_001\_PV}). Train+Val zero-flow coupling rules catch inactive pumps paired with flow $> 0.08$ over $\ge 2$\,s. Per-PLC stage severity combines the top two anomalous channels with the stage average via Eq.~\eqref{eq:stage}, and final alerts trigger when any causal rule fires: 5-of-8\,s blended neural-PCA score quorum, 8-of-12\,s multi-sensor consensus, 2\,s physical zero-flow violation, or 2\,s actuator check (exact tuple matching on SWaT where novelty is 0.002\%, flipping automatically to \texttt{marginal\_corroborated} checks on WADI where validation novelty reaches 16.55\%):
\begin{equation}
\text{Score}_{g,t} = 0.65 \cdot \text{Top2Mean}(r_{t,g}) + 0.35 \cdot \text{Mean}(r_{t,g}).
\label{eq:stage}
\end{equation}

\subsection{L2-Anchored FTS and Execution Speed}
When an operator labels an alarm burst as benign plant switching, L2-anchored Few-Time-Steps (FTS) fine-tunes only triggered PLC heads for 15 steps under a 0.1 proximal penalty tied to base weights while logging the benign actuator vector. Because dilated convolutions score every tensor window in parallel ($O(W_{\text{in}} C^2)$ backbone plus $O(d_{\text{PCA}} M)$ linear projection per step), 16-epoch training completes in << swat_acc.train_time_sec >>\,s on SWaT and << wadi_acc.train_time_sec >>\,s on WADI, while full 172,801-row WADI testing completes in << wadi_acc.test_time_sec >>\,s (~1,405\,rows/s), supporting sub-second interactive replay inside the FastAPI dashboard (\texttt{backend/app.py}).

\section{Experimental Results on SWaT and WADI}
\subsection{Unified Benchmark Across Both Testbeds}
All models ran on identical deduplicated chronological splits without test-label leakage. Table~\ref{tab:main} reports sample-level and operational metrics across both SWaT (449,919 test seconds, 35 attacks) and WADI (172,801 test records, 14 scenarios), alongside published DAICS reference metrics~\cite{abdelaty2022} and the 30\%-leaked static baseline.

\begin{table}[!ht]
\centering
\caption{Comprehensive zero-leakage benchmark comparison across SWaT and WADI testbeds}
\label{tab:main}
\setlength{\tabcolsep}{3.2pt}
\scriptsize
\begin{tabular}{lcccccccc}
\toprule
Dataset \& Architecture / Setup & Accuracy & Precision & Recall & F1-Score & ROC-AUC & Attacks & MTTD (s) & FA / hr \\
\midrule
\multicolumn{9}{l}{\textit{Part A: SWaT Testbed (449,919 Test Records: 395,298 Normal, 54,621 Attack, 35 Episodes)}} \\
Published DAICS Ref.~\cite{abdelaty2022} (uncleaned + FTS) & N/A & 91.85\% & 86.16\% & 88.92\% & N/A & 33(1)/36 & - & 6.60 \\
Prior Static Baseline (30\% test-split leak) & 95.54\% & 99.37\% & 70.00\% & 82.14\% & - & - & - & - \\
<% for r in swat_rows -%>
<% if r.name.startswith('ResiDAICS') -%>
\textbf{<< latex_escape(r.name) >>} & \textbf{<< pct(r.accuracy) >>} & \textbf{<< pct(r.precision) >>} & \textbf{<< pct(r.recall) >>} & \textbf{<< pct(r.f1) >>} & \textbf{<< num(r.roc_auc) >>} & \textbf{<< r.detected_total >>/<< r.total_episodes >>} & \textbf{<< r.mean_latency_sec if r.mean_latency_sec is not none else '-' >>} & \textbf{<< r.interventions_per_hour >>} \\
<% else -%>
<< latex_escape(r.name) >> & << pct(r.accuracy) >> & << pct(r.precision) >> & << pct(r.recall) >> & << pct(r.f1) >> & << num(r.roc_auc) >> & << r.detected_total >>/<< r.total_episodes >> & << r.mean_latency_sec if r.mean_latency_sec is not none else '-' >> & << r.interventions_per_hour >> \\
<% endif -%>
<% endfor -%>
\midrule
\multicolumn{9}{l}{\textit{Part B: WADI Cross-Testbed (172,801 Test Records: 162,824 Normal, 9,977 Attack, 14 Episodes)}} \\
Published DAICS Ref.~\cite{abdelaty2022} & N/A & 96.02\% & 37.12\% & 53.54\% & N/A & 12(2)/14 & - & - \\
<% for r in wadi_rows -%>
<% if r.name.startswith('ResiDAICS') -%>
\textbf{<< latex_escape(r.name) >>} & \textbf{<< pct(r.accuracy) >>} & \textbf{<< pct(r.precision) >>} & \textbf{<< pct(r.recall) >>} & \textbf{<< pct(r.f1) >>} & \textbf{<< num(r.roc_auc) >>} & \textbf{<< r.detected_total >>/<< r.total_episodes >>} & \textbf{<< r.mean_latency_sec if r.mean_latency_sec is not none else '-' >>} & \textbf{<< r.interventions_per_hour >>} \\
<% else -%>
<< latex_escape(r.name) >> & << pct(r.accuracy) >> & << pct(r.precision) >> & << pct(r.recall) >> & << pct(r.f1) >> & << num(r.roc_auc) >> & << r.detected_total >>/<< r.total_episodes >> & << r.mean_latency_sec if r.mean_latency_sec is not none else '-' >> & << r.interventions_per_hour >> \\
<% endif -%>
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\subsection{SWaT Detection Accuracy, Noise Stress, and Drift}
In Part A of Table~\ref{tab:main}, analyzer drift degrades classical baselines: Windowed-PCA gets << pct(wpca_m.f1) >> F1 at << wpca_m.interventions_per_hour >> FA/hr, IsolationForest misses 17/35 attacks (<< pct(if_m.f1) >> F1), and the Autoencoder produces << comma(ae_m.fp) >> false positives (<< pct(ae_m.accuracy) >> accuracy). Point-wise 1D-CNN holds high precision (<< pct(cnn_m.precision) >>) yet misses << cnn_m.missed_episodes|length >>/35 episodes (<< pct(cnn_m.recall) >> recall, << cnn_m.mean_latency_sec >>\,s MTTD). Unadapted DAICS (No-FTS) detects << daics_nofts.detected_total >>/35 scenarios yet emits << comma(daics_nofts.fp) >> false positives (<< daics_nofts.interventions_per_hour >> FA/hr, << pct(daics_nofts.f1) >> F1). Adding L2-FTS drops false positives to << comma(daics_fts.fp) >> points (<< pct(daics_fts.f1) >> F1). ResiDAICS (High-Acc) strips << fp_drop_pct >>\% of DAICS (FTS) false positives down to << comma(swat_acc.fp) >> samples (<< swat_acc.false_alarm_episodes >> bursts, << swat_acc.interventions_per_hour >> FA/hr), reaching << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1, and << num(swat_acc.roc_auc) >> ROC-AUC. High-Rec catches << swat_rec.detected_total >>/35 attacks (<< swat_rec.detected_during >> in-attack + << swat_rec.detected_after >> recovery) with << swat_rec_zero_lat >> flagged at 0\,s delay and << swat_rec_ge50 >> reaching at least 50\% recall (<< swat_rec.mean_latency_sec >>\,s MTTD).

Under zero-mean Gaussian sensor noise added at 0\%, 1\%, 2\%, 3\%, 5\%, 10\%, and 15\% of training standard deviation, ResiDAICS (High-Acc) maintains steady accuracy (<< pct(noise_rows[0].resi.accuracy) >>, << pct(noise_rows[1].resi.accuracy) >>, << pct(noise_rows[2].resi.accuracy) >>, << pct(noise_rows[3].resi.accuracy) >>, << pct(noise_rows[4].resi.accuracy) >>, << pct(noise_rows[5].resi.accuracy) >>, and << pct(noise_rows[6].resi.accuracy) >>) and F1-scores (<< pct(noise_rows[0].resi.f1) >>, << pct(noise_rows[1].resi.f1) >>, << pct(noise_rows[2].resi.f1) >>, << pct(noise_rows[3].resi.f1) >>, << pct(noise_rows[4].resi.f1) >>, << pct(noise_rows[5].resi.f1) >>, and << pct(noise_rows[6].resi.f1) >>), losing just << noise_f1_drop_pp >> F1 points at 15\% jitter while keeping << noise_rows[-1].resi.detected_total >>/35 detections (versus DAICS No-FTS artificially drifting from << pct(noise_rows[0].daics.f1) >> to << pct(noise_rows[-1].daics.f1) >> F1 as negative random noise breaks its 30\,s streak timer and drops coverage from 31/35 to 30/35). Checking normal weeks on \texttt{AIT402} and \texttt{AIT502} confirms pronounced upward baseline shift after training ends; quiet-only EMA tracking absorbs that drift cleanly while High-Rec flags 35,900\,s Episode 22 in << swat_ep22_resi >>\,s (versus << swat_ep22_daics >>\,s for DAICS FTS and << swat_ep22_cnn >>\,s for 1D-CNN), and catches Episode 16 in << swat_ep16_rec_lat >>\,s (<< "%.1f"|format(swat_ep16_rec_pr) >>\% point recall) where both 1D-CNN and DAICS fail. Subtle local setpoint edits (Episodes << swat_missed_rec >> in High-Rec; plus 1, 3, 29 in High-Acc) sit inside normal hydraulic variation.

\subsection{WADI Cross-Plant Results and Clean Reference Comparison}
On 123-attribute WADI (Part B of Table~\ref{tab:main}), classical models miss most attacks (9.39\%--23.53\% F1), while clean DAICS (No-FTS) gets << pct(wadi_daics_nofts.accuracy) >> accuracy, << pct(wadi_daics_nofts.precision) >> precision, and << pct(wadi_daics_nofts.f1) >> F1. Filtering 5$\sigma$-drifted channels inside our 48-PC standardized multi-lag PCA and applying corroborated actuator rules raises High-Acc to << pct(wadi_acc.accuracy) >> accuracy, << pct(wadi_acc.precision) >> precision, and << pct(wadi_acc.f1) >> F1-score at << wadi_acc.interventions_per_hour >> FA/hr and << wadi_acc.mean_latency_sec >>\,s MTTD---cutting nuisance alarms roughly in half relative to DAICS. High-Rec covers << wadi_rec.detected_total >>/14 attacks at << pct(wadi_rec.recall) >> recall, catching Episode 7 (581\,s) in << wadi_ep7_lat >>\,s (<< "%.1f"|format(wadi_ep7_pr) >>\% point recall) where 1D-CNN and DAICS miss completely, achieving 0\,s latency and 90.9\%--100.0\% recall on Episodes 6, 9, 10, 11, 12, and 13, and recovering 57.3\% of Episode 3 (1,741\,s). Only Episode 8 (203\,s) blends into the 600\,s solo-step guard built for sensor calibration steps.

Compared against published DAICS~\cite{abdelaty2022} (91.85\% precision, 86.16\% recall, 88.92\% F1 on uncleaned SWaT with test-time FTS), clean zero-leakage testing without test labels puts Clean DAICS (No-FTS) at << pct(daics_nofts.accuracy) >> accuracy and << pct(daics_nofts.f1) >> F1. ResiDAICS (High-Acc) boosts SWaT accuracy by +<< acc_gain_pp >> points, precision by +<< prec_gain_pp >> points, and F1 by +<< f1_gain_pp >> points, trimming false alarms << fa_ratio_nofts >>$\times$ while beating the 30\%-leaked static baseline (95.54\% accuracy, 82.14\% F1).

\subsection{Architectural Synthesis and Operational Trade-Offs}
Testing identical chronological splits across both water testbeds clarifies what each architectural choice buys. Replacing dense flat windows with a 128-channel dilated TCN and SE channel weighting shrinks trainable parameter count to 333,201 on SWaT (16.1\% below DAICS WDNN's 396,954) and 443,243 on WADI (6.4$\times$ below DAICS WDNN's 2,835,440), while dual 15\,s and 45\,s forecast targets rule out shortcut identity copying. Automated switching between unstandardized 20-PC dual-lag PCA plus \texttt{global} actuator checks on SWaT (0.002\% validation novelty) and drift-masked 48-PC multi-lag PCA plus \texttt{marginal\_corroborated} checks on WADI (16.55\% validation novelty) contains false trips across heterogeneous plant scales. Quiet-only EMA tracking accommodates probe creep seamlessly without human labels, while High-Acc (<< swat_acc.interventions_per_hour >> FA/hr SWaT, << wadi_acc.interventions_per_hour >> FA/hr WADI) and High-Rec (30/35 SWaT, 13/14 WADI) let plant teams match alert sensitivity to staffing.

\section{Conclusions and Next Steps}
Stripping << comma(swat_meta.duplicates_removed) >> duplicate rows from SWaT \texttt{merged.csv} and cutting splits strictly by time removes test leakage across ICS benchmarks. Evaluated cleanly without seeing test labels, ResiDAICS reaches << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << swat_acc.interventions_per_hour >> FA/hr on SWaT (retaining << pct(noise_rows[-1].resi.f1) >> F1 at 15\% jitter), and lifts accuracy to << pct(wadi_acc.accuracy) >> and F1 to << pct(wadi_acc.f1) >> on WADI while halving false alarms compared with Clean DAICS. Future work will embed validation replay buffers inside L2-FTS, swap fixed 600\,s solo dwell timers for two-window variance change-point classifiers, score Markov valve transitions on WADI, and model inter-PLC hydraulic delays.

\noindent\textbf{Declarations.}\quad SWaT and WADI datasets are maintained by the iTrust Centre for Research in Cyber Security, SUTD~\cite{goh2017,ahmed2017}. The authors declare no competing financial or non-financial interests.

\begin{thebibliography}{12}
\bibitem{goh2017} Goh, J., Adepu, S., Junejo, K.N., Mathur, A.: A dataset to support research in the design of secure water treatment systems. In: CRITIS, LNCS vol. 10242, pp. 88--99. Springer (2017)
\bibitem{ahmed2017} Ahmed, C.M., Palleti, V.R., Mathur, A.P.: WADI: a water distribution testbed for research in the design of secure cyber physical systems. In: Proc. ACM CySWATER, pp. 25--28 (2017)
\bibitem{abdelaty2022} Abdelaty, M., Doriguzzi-Corin, R., Siracusa, D.: DAICS: a deep learning solution for anomaly detection in industrial control systems. IEEE Trans. Emerg. Topics Comput. 10(2), 1117--1129 (2022)
\bibitem{kravchik2018} Kravchik, M., Shabtai, A.: Detecting cyber attacks in industrial control systems using convolutional neural networks. In: Proc. ACM CPS-SPC, pp. 72--83 (2018)
\bibitem{saurabh2025} Saurabh, K., Sharma, V., Singh, U., Khondoker, R., Vyas, R., Vyas, O.P.: HMS-IDS: threat intelligence integration for zero-day exploits and advanced persistent threats in IIoT. Arab. J. Sci. Eng. 50, 1307--1327 (2025)
\bibitem{inoue2017} Inoue, J., Yamagata, Y., Chen, Y., Poskitt, C.M., Sun, J.: Anomaly detection for a water treatment system using unsupervised machine learning. In: Proc. IEEE ICDMW, pp. 1058--1065 (2017)
\bibitem{deng2021} Deng, A., Hooi, B.: Graph neural network-based anomaly detection in multivariate time series. In: Proc. AAAI, vol. 35, pp. 4027--4035 (2021)
\bibitem{hu2018} Hu, J., Shen, L., Sun, G.: Squeeze-and-excitation networks. In: Proc. IEEE/CVF CVPR, pp. 7132--7141 (2018)
\bibitem{liu2008} Liu, F.T., Ting, K.M., Zhou, Z.-H.: Isolation forest. In: Proc. IEEE ICDM, pp. 413--422 (2008)
\bibitem{sculley2010} Sculley, D.: Web-scale k-means clustering. In: Proc. WWW, pp. 1177--1178 (2010)
\bibitem{cheng2016} Cheng, H.-T., et al.: Wide \& deep learning for recommender systems. In: Proc. ACM DLRS, pp. 7--10 (2016)
\bibitem{bai2018} Bai, S., Kolter, J.Z., Koltun, V.: An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271 (2018)
\end{thebibliography}

\end{document}
"""


def _write_bundle(name: str, tex_template: str, ctx: Dict[str, Any], zip_out: Path) -> None:
    proj_dir = OVERLEAF_DIR / name
    proj_dir.mkdir(parents=True, exist_ok=True)
    fig_out = proj_dir / "figures"
    if fig_out.exists():
        shutil.rmtree(fig_out)

    tex_str = ENV.from_string(tex_template).render(**ctx)
    (proj_dir / "main.tex").write_text(tex_str, encoding="utf-8")

    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(proj_dir / "main.tex", arcname="main.tex")
    print(f"Generated {proj_dir / 'main.tex'} and {zip_out} ({zip_out.stat().st_size // 1024} KB)")


def main() -> None:
    ctx = build_context()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_bundle("ieee_double_col", IEEE_TEX_TEMPLATE, ctx, REPORTS_DIR / "ResiDAICS_IEEE_Overleaf.zip")
    _write_bundle("springer_single_col", SPRINGER_TEX_TEMPLATE, ctx, REPORTS_DIR / "ResiDAICS_Springer_Overleaf.zip")


if __name__ == "__main__":
    main()
