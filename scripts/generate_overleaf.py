"""
Generate two self-contained, human-authored Overleaf LaTeX project bundles
(IEEE double-column and Springer single-column) with dynamically loaded
empirical results from artifacts/*.json and copies of all figures.

Outputs:
  overleaf/ieee_double_col/main.tex + figures/*.png
  overleaf/springer_single_col/main.tex + figures/*.png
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

    return {
        "swat_meta": swat_meta,
        "wadi_meta": wadi_meta,
        "swat_rows": swat_rows,
        "wadi_rows": wadi_rows,
        "noise_rows": noise_rows,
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
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{url}

\begin{document}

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
Programmable Logic Controllers (PLCs) govern continuous physical telemetry and discrete valve states across water treatment plants. When an attacker spoofs sensor readings or switches pumps out of sequence, operators have limited time to react before equipment wear or unsafe dosing occurs. Existing PLC-grouped predictors such as DAICS work well on stationary logs, yet break down under multi-day chemical sensor drift, electromagnetic interference, or unregularized Few-Time-Steps (FTS) updates. Auditing standard SWaT archives also exposed << comma(swat_meta.duplicates_removed) >> duplicate rows in \texttt{merged.csv} that leak normal samples across random splits. We present ResiDAICS, an unsupervised detector built on strictly deduplicated chronological partitions of SWaT and WADI. The model appends sensor velocity channels, replaces recurrent loops with three parallel dilated convolution stages and Squeeze-and-Excitation attention, and forecasts 15\,s and 45\,s horizons per PLC. Runtime scoring pairs neural residuals with dual/multi-lag subspace PCA, zero-flow physical invariants, attack-gated baseline tracking, and sliding-window quorum logic. On << comma(swat_meta.test_rows) >> SWaT test records (35 attacks), High-Acc mode reaches << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << swat_acc.interventions_per_hour >> false alarms/hr, retaining << pct(noise_rows[-1].resi.f1) >> F1-score under 15\% additive sensor noise. Across << comma(wadi_meta.test_rows) >> WADI test records (14 attacks), ResiDAICS improves accuracy from << pct(wadi_daics_nofts.accuracy) >> (clean DAICS No-FTS) to << pct(wadi_acc.accuracy) >> and raises F1-score to << pct(wadi_acc.f1) >> while cutting false alarms to << wadi_acc.interventions_per_hour >>/hr.
\end{abstract}

\begin{IEEEkeywords}
Industrial control systems, anomaly detection, SWaT, WADI, concept drift, dilated temporal convolutions, subspace PCA.
\end{IEEEkeywords}

\section{Introduction}
Supervisory Control and Data Acquisition (SCADA) networks poll field instruments at 1\,Hz and drive pumps, motorized valves, and chemical feeders across water utilities~\cite{goh2017,ahmed2017}. Signature rules fail when an adversary manipulates physical setpoints without violating network syntax, making normal-only behavioral modeling the standard defense~\cite{abdelaty2022,inoue2017}.

DAICS~\cite{abdelaty2022} grouped neural forecasts by physical PLC stage inside a Wide-and-Deep Neural Network (WDNN) alongside a Threshold Tuning Neural Network (TTNN) and operator-triggered Few-Time-Steps (FTS) adaptation. Rebuilding DAICS on clean chronological splits exposed three operational bottlenecks. First, chemical probes such as \texttt{AIT402} and \texttt{AIT502} in SWaT and \texttt{2B\_AIT\_002\_PV} in WADI shift gradually after training; hard $[0, 1]$ clipping saturates drifted inputs, leaving static thresholds stuck in continuous alarm. Second, DAICS uses a strict 30\,s consecutive counter that resets on a single sub-threshold point, suppressing detections during noisy attacks. Third, small 32-sample FTS updates without parameter anchoring erase earlier operating regimes.

Before modeling, we inspected the standard SWaT distribution (\texttt{merged.csv}). Out of << comma(swat_meta.raw_rows) >> raw rows, << comma(swat_meta.duplicates_removed) >> normal timestamps appear twice. Any random or non-deduplicated split places identical vectors in both training and test sets, inflating scores artificially. Every experiment reported here strips duplicates first, cuts strictly by timestamp, and fits normalization bounds on training records alone.

ResiDAICS resolves these issues through five coupled choices: soft-clipped $[{-0.5}, 2.0]$ scaling with first-order sensor velocity deltas, a wide-plus-dilated-TCN backbone forecasting 15\,s and 45\,s ahead per PLC, lag-velocity PCA subspace scoring, zero-flow actuator-sensor invariant checks, and attack-gated EMA adaptation with sliding-window quorum confirmation.

\section{Related Work}
Early ICS anomaly detectors relied on linear projections, tree isolation, or cluster radii. Inoue et al.~\cite{inoue2017} benchmarked LSTMs against One-Class SVMs on SWaT, observing better tank-level tracking at the expense of slow recurrent sweeps. Kravchik and Shabtai~\cite{kravchik2018} cut inference latency with 1D-CNN forecasters, though point-wise MSE cutoffs remained sensitive to isolated spikes and long-term drift.

Hybrid intrusion pipelines such as HMS-IDS~\cite{saurabh2025} paired supervised packet classifiers with MiniBatch K-Means~\cite{sculley2010} for unknown traffic, while Isolation Forest~\cite{liu2008} targeted global point outliers. Both assume stationary feature geometry; once continuous transmitters drift across days, static radii flag benign operation. Graph attention networks like GDN~\cite{deng2021} explicitly learn pairwise sensor edges, whereas Wide-and-Deep models~\cite{cheng2016} blend linear memorization with deep nonlinear encoding. ResiDAICS keeps DAICS's PLC stage decomposition~\cite{abdelaty2022} while introducing multi-scale dilated convolutions~\cite{bai2018}, Squeeze-and-Excitation (SE) channel weighting~\cite{hu2018}, subspace PCA fusion, and quorum persistence.

\section{System Design and Implementation}

\subsection{Dataset Hygiene and Chronological Splits}
In SWaT~\cite{goh2017}, removing << comma(swat_meta.duplicates_removed) >> duplicate rows from \texttt{merged.csv} leaves << comma(swat_meta.dedup_rows) >> unique 1\,Hz observations spanning December 22, 2015 to January 2, 2016. Retaining sensors and actuators populated across both normal and attack runs yields << swat_meta.num_sensors >> continuous sensors and << swat_meta.num_actuators >> discrete actuators across six PLCs (2, 3, 3, 4, 11, and 1 sensors in P1--P6). Splitting at \texttt{2015-12-28 10:00:00} allocates << comma(swat_meta.train_rows) >> rows to training, << comma(swat_meta.val_rows) >> to validation, and << comma(swat_meta.test_rows) >> to testing (<< comma(swat_meta.test_attack_rows) >> attack points across << swat_meta.attack_episodes|length >> attacks).

For WADI~\cite{ahmed2017}, we drop four empty columns (\texttt{2\_LS\_001\_AL}, \texttt{2\_LS\_002\_AL}, \texttt{2\_P\_001\_STATUS}, \texttt{2\_P\_002\_STATUS}) and two malformed trailing lines, forward/backward-fill isolated NaNs chronologically, and retain 123 active attributes (<< wadi_meta.num_sensors >> sensors, << wadi_meta.num_actuators >> actuators/alarms) across Primary (7\,S/12\,A), Secondary (53\,S/33\,A), and Return (9\,S/9\,A) grids. An 80/20 split of the 14-day normal run gives << comma(wadi_meta.train_rows) >> training and << comma(wadi_meta.val_rows) >> validation records, evaluated on << comma(wadi_meta.test_rows) >> test rows (<< comma(wadi_meta.test_attack_rows) >> attack points, << wadi_meta.attack_episodes|length >> scenarios). Two traits complicate WADI: 3.68\% of normal test rows (and 16.55\% of validation rows relative to training) contain novel 54-actuator combinations, while \texttt{2B\_AIT\_002\_PV} shifts permanently from [8.58, 12.21] up to 8128.0.

\subsection{Soft-Clipped Scaling and Velocity Channels}
Training-set min-max bounds scale sensors without touching validation or test data. Rather than truncating at $[0, 1]$, normalized sensors are soft-clipped to $[{-0.5}, 2.0]$, keeping benign drift signals intact while preventing calibration jumps from destabilizing activations. Discrete actuators map to $[0, 1]$. Each 45\,s input window concatenates causal first-order velocity deltas $\Delta S_t = S_t - S_{t-1}$ (zero-padded at step 0), giving the network immediate rate-of-change cues.

\subsection{Dual-Horizon Multi-Scale Network}
\texttt{ResiDAICSNet} processes the 45\,s velocity-augmented window along two parallel paths (Fig.~\ref{fig:arch}):
\begin{itemize}
\item \textbf{Wide Memorization Path:} Concatenates full-window feature means, recent 5\,s operating means, half-window sensor trends, and sensor standard deviations into a 128-unit LayerNorm + GELU projection.
\item \textbf{Deep Dilated TCN Path:} A $1{\times}1$ stem projects inputs to 128 channels, feeding three residual multi-scale blocks ($d \in \{1, 2, 4\}$ parallel Conv1d kernels of width 3, GroupNorm, SE channel gating~\cite{hu2018}) separated by $2{\times}$ average pooling. Temporal attention pooling, final state, and global mean pooling concatenate into a 128-unit vector.
\end{itemize}

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig1_system_architecture.png}
\caption{End-to-end ResiDAICS pipeline integrating velocity augmentation, Wide + Dilated TCN + SE blocks, dual PLC heads, subspace PCA, and quorum verification.}
\label{fig:arch}
\end{figure}

Both paths merge through a 128-unit gated layer (dropout 0.08). Every PLC stage owns two output heads predicting $H_{\text{long}} = 45$\,s and $H_{\text{mid}} = 15$\,s horizons simultaneously, eliminating last-step copying and avoiding recurrent loops. Parameter counts remain compact: 333,201 on SWaT (16.1\% below DAICS WDNN's 396,954) and 443,243 on WADI (6.4$\times$ smaller than DAICS WDNN's 2,835,440). Training runs 16 epochs with AdamW ($\text{lr}=3\times10^{-3}$ cosine-annealed to $10^{-4}$, weight decay $10^{-4}$, batch size 1024, stride 8), selecting the best validation-loss checkpoint under $\sigma \sim U(0, 0.04)$ input noise:
\begin{equation}
\mathcal{L}_{\text{dual}} = 0.65 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{long}}_g, Y_{g,t+45}) + 0.35 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{mid}}_g, Y_{g,t+15}).
\end{equation}

\subsection{Baseline Tracking, Subspace PCA, and Guards}
At inference, per-sensor error blends $0.65|e^{\text{long}}| + 0.35|e^{\text{mid}}|$ (using the 15\,s head during the initial 90\,s warmup). Base thresholds take $\max(1.15 Q_{0.998,i},\, \text{med}_i + 5.5 s_i)$ with $s_i \ge 0.008$. An attack-gated EMA ($\alpha = 0.004$) updates only sub-threshold sensors when $\le 2$ channels exceed threshold; if a single channel stays elevated alone for 600\,s while actuators remain normal, solo step isolation gently re-anchors that channel at rate 0.05 (Fig.~\ref{fig:flow}).

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig2_methodology_flowchart.png}
\caption{Dual-track scoring, subspace fusion, physics invariant verification, and L2-anchored FTS workflow.}
\label{fig:flow}
\end{figure}

In Track B, plants with stationary validation profiles ($\le 32$ sensors, max shift $<5\sigma$, i.e., SWaT) run a 20-component dual-lag PCA over $[S_t, 3(S_t - S_{t-10}), 2(S_t - S_{t-30}), A_t]$, while drifted high-dimensional plants (WADI) run a 48-component standardized multi-lag PCA ($5, 15, 45$\,s) that masks channels drifting $>5\sigma$ between Train and Val. Track B also verifies Train+Val zero-flow invariants (e.g., pump off $\Rightarrow$ flow $\le 0.08$ for $\ge 2$\,s). Alarms fire on a 5-of-8\,s blended neural-PCA quorum, a scaled multi-sensor 8-of-12\,s gate, a 2\,s physics violation, or a 2\,s actuator policy check (switching automatically from global tuple matching on SWaT to marginal/corroborated checking when Train$\rightarrow$Val unseen tuple rate exceeds 1\%).

\section{Experimental Results}

All nine detectors ran on identical deduplicated chronological splits. Table~\ref{tab:main} reports Accuracy, Precision, Recall, F1-score, ROC-AUC, detected episodes (including 60\,s post-attack detections), Mean Time to Detect (MTTD), and false alarms per normal hour (FA/hr).

\begin{table*}[!t]
\centering
\caption{Zero-Leakage Comparative Benchmark Across SWaT (449,919 Test Rows) and WADI (172,801 Test Rows)}
\label{tab:main}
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

\subsection{SWaT Accuracy, Precision, and Noise Stress}
Under zero leakage, clean DAICS (No-FTS) flags << daics_nofts.detected_total >>/35 episodes at << pct(daics_nofts.recall) >> recall, but triggers << comma(daics_nofts.fp) >> false positives (<< daics_nofts.interventions_per_hour >> FA/hr, << pct(daics_nofts.f1) >> F1). Adding L2-anchored FTS reduces false positives to << comma(daics_fts.fp) >> (<< pct(daics_fts.f1) >> F1). ResiDAICS (High-Acc) cuts false positives by << fp_drop_pct >>\% relative to DAICS (FTS) down to << comma(swat_acc.fp) >> samples (<< pct(swat_acc.fpr) >> FPR, << pct(swat_acc.specificity) >> specificity) and << swat_acc.false_alarm_episodes >> nuisance bursts (<< swat_acc.interventions_per_hour >> FA/hr). It delivers << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1, and << num(swat_acc.roc_auc) >> ROC-AUC (<< num(swat_acc.pr_auc) >> PR-AUC). High-Rec raises coverage to << swat_rec.detected_total >>/35 attacks at << pct(swat_rec.recall) >> recall (Figs.~\ref{fig:swat_cmp} and~\ref{fig:cm}).

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig3_model_comparison.png}
\caption{SWaT Accuracy, Precision, Recall, and F1-Score across all nine benchmarked detectors.}
\label{fig:swat_cmp}
\end{figure}

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig4_confusion_matrices.png}
\caption{SWaT confusion matrices comparing DAICS (FTS) and ResiDAICS (High-Acc).}
\label{fig:cm}
\end{figure}

Table~\ref{tab:noise} and Fig.~\ref{fig:noise} evaluate additive zero-mean Gaussian telemetry noise from 0\% to 15\% of each sensor's training standard deviation. ResiDAICS shifts by only << noise_f1_drop_pp >> percentage points in F1 across the full sweep (<< pct(noise_rows[0].resi.f1) >> at 0\% to << pct(noise_rows[-1].resi.f1) >> at 15\%, capturing << noise_rows[-1].resi.detected_total >>/35 episodes at 15\% noise), whereas DAICS loses accuracy due to its brittle 30\,s consecutive reset rule.

\begin{table}[!t]
\centering
\caption{SWaT Gaussian Noise Stress Sweep ($\sigma = 0\%$ to $15\%$)}
\label{tab:noise}
\begin{tabular}{cccccc}
\toprule
Noise $\sigma$ & Resi F1 & Resi Rec & Resi Atk & DAICS F1 & 1D-CNN F1 \\
\midrule
<% for nr in noise_rows -%>
<< nr.sigma >>\% & << pct(nr.resi.f1) >> & << pct(nr.resi.recall) >> & << nr.resi.detected_total >>/35 & << pct(nr.daics.f1) >> & << pct(nr.cnn.f1) >> \\
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig5_noise_robustness.png}
\caption{F1-Score and Recall stability under 0\%--15\% additive Gaussian sensor noise.}
\label{fig:noise}
\end{figure}

\subsection{Concept Drift and Episode Coverage}
Figure~\ref{fig:shift} illustrates the benign mean and variance shift in \texttt{AIT402} and \texttt{AIT502} between training and testing weeks. Attack-gated tracking absorbs this drift without masking multi-sensor incidents: in High-Rec mode, ResiDAICS flags << swat_rec_zero_lat >> of 35 episodes at 0\,s latency and exceeds 50\% point recall on << swat_rec_ge50 >> episodes (Fig.~\ref{fig:eps}). On the 35,900\,s Episode 22, detection occurs in << swat_ep22_resi >>\,s versus << swat_ep22_daics >>\,s for DAICS (FTS) and << swat_ep22_cnn >>\,s for 1D-CNN. Subtle low-amplitude setpoint edits (Episodes << swat_missed_rec >> in High-Rec) stay within normal hydraulic variance.

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig6_domain_shift.png}
\caption{Training-normal versus test-normal probability densities on SWaT chemical probes.}
\label{fig:shift}
\end{figure}

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig7_episode_detection.png}
\caption{Per-episode point recall across all 35 SWaT attack scenarios.}
\label{fig:eps}
\end{figure}

\subsection{WADI Cross-Testbed Validation}
Part B of Table~\ref{tab:main} and Fig.~\ref{fig:wadi} evaluate 123-attribute WADI. High actuator dimensionality (54 valves/pumps) and \texttt{2B\_AIT\_002\_PV}'s 900$\times$ jump pull clean DAICS (No-FTS) down to << pct(wadi_daics_nofts.accuracy) >> accuracy, << pct(wadi_daics_nofts.precision) >> precision, and << pct(wadi_daics_nofts.f1) >> F1. Standardized multi-lag PCA with Train$\rightarrow$Val 5$\sigma$ drift masking plus our marginal/corroborated actuator policy lifts ResiDAICS (High-Acc) to << pct(wadi_acc.accuracy) >> accuracy, << pct(wadi_acc.precision) >> precision, and << pct(wadi_acc.f1) >> F1 at << wadi_acc.interventions_per_hour >> FA/hr (cutting false alarms roughly in half vs. DAICS). High-Rec captures << wadi_rec.detected_total >>/14 episodes at << pct(wadi_rec.recall) >> recall, catching Episode 7 in << wadi_ep7_lat >>\,s with << "%.1f"|format(wadi_ep7_pr) >>\% point recall where 1D-CNN and DAICS (FTS) both miss completely, and achieving << "%.1f"|format(wadi_ep6_pr) >>\%--<< "%.1f"|format(wadi_ep12_pr) >>\% recall on Episodes 6 and 12.

\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig8_wadi_comparison.png}
\caption{Nine-model benchmark comparison on the 123-attribute WADI testbed.}
\label{fig:wadi}
\end{figure}

\section{Conclusion and Future Directions}
Auditing SWaT exposed 495,000 duplicate timestamps that contaminate naive benchmarks. Under strict deduplicated chronological evaluation, ResiDAICS combines soft-clipped velocity inputs, multi-scale dilated TCNs with SE gating, dual 15\,s/45\,s PLC heads, subspace lag PCA, physical flow invariants, and adaptive quorum rules. On SWaT, High-Acc achieves << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1, and << swat_acc.interventions_per_hour >> FA/hr while retaining << pct(noise_rows[-1].resi.f1) >> F1 at 15\% sensor noise; on WADI, it raises accuracy to << pct(wadi_acc.accuracy) >>, precision to << pct(wadi_acc.precision) >>, and F1 to << pct(wadi_acc.f1) >>. Next steps include replay-buffered FTS updates, change-point discriminators for single-sensor calibration jumps, Markov transition scoring over discrete actuators, and cross-PLC hydraulic graph attention.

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
\usepackage[margin=2.1cm]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{fancyhdr}
\usepackage{url}

\pagestyle{fancy}
\fancyhf{}
\lhead{\small\textit{ResiDAICS: Multi-Scale Temporal Convolutional Monitoring in ICS}}
\rhead{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}

\begin{document}

\noindent{\footnotesize\textsc{Research Manuscript --- Industrial Cyber-Physical Security}}
\vspace{4pt}
\begin{flushleft}
{\Large\bfseries ResiDAICS: Multi-Scale Temporal Convolutional Monitoring for Non-Stationary Industrial Telemetry}\\[6pt]
{\normalsize\bfseries Sarans Kakkar \quad Sheshank Swamy}\\[2pt]
{\small\textit{Department of Computer Science and Engineering (Artificial Intelligence), Bennett University, Greater Noida, India}}
\end{flushleft}
\hrule
\vspace{8pt}

\noindent\textbf{Abstract}\quad
Operational telemetry inside water purification and distribution networks exhibits non-stationary baseline shifts, sporadic transmitter noise, and discrete switching across dozens of pumps and valves. When intrusion detectors rely on fixed validation limits or unregularized online fine-tuning, benign sensor drift triggers frequent nuisance alarms. Meanwhile, a careful file audit of standard SWaT logs showed << comma(swat_meta.duplicates_removed) >> duplicated rows inside \texttt{merged.csv}, causing naive splits to overstate detection accuracy. This work develops ResiDAICS, an unsupervised monitoring pipeline verified across strictly chronological partitions of SWaT (<< comma(swat_meta.test_rows) >> test rows, 35 scenarios) and WADI (<< comma(wadi_meta.test_rows) >> test rows, 14 scenarios). Input windows carry soft-clipped $[{-0.5}, 2.0]$ values paired with causal velocity deltas and pass through a wide summary encoder alongside three parallel dilated convolutional blocks with Squeeze-and-Excitation weighting. Separate 15\,s and 45\,s prediction heads per PLC eliminate single-step identity copying. Online decisions combine neural errors, dual/multi-lag subspace PCA reconstruction ratios, zero-flow physical coupling checks, attack-gated baseline tracking, and sliding quorum confirmation. On SWaT, High-Acc mode delivers << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, and << pct(swat_acc.f1) >> F1-score at << swat_acc.interventions_per_hour >> false alarms/hr, holding << pct(noise_rows[-1].resi.f1) >> F1-score under 15\% Gaussian jitter. On 123-attribute WADI, ResiDAICS raises accuracy to << pct(wadi_acc.accuracy) >> and F1-score to << pct(wadi_acc.f1) >> while halving false alarms relative to clean DAICS.

\vspace{4pt}
\noindent\textbf{Keywords:} Cyber-physical security $\cdot$ Water distribution telemetry $\cdot$ Concept drift $\cdot$ Dilated TCN $\cdot$ Subspace PCA $\cdot$ SWaT $\cdot$ WADI

\vspace{8pt}
\hrule
\vspace{10pt}

\section{Background and Motivation}
Continuous process plants depend on distributed Programmable Logic Controllers (PLCs) polling level, pressure, flow, and chemical transmitters once per second~\cite{goh2017,ahmed2017}. Malicious packet injection or unauthorized actuator commands can drive tanks toward overflow or alter dosing ratios without tripping traditional network firewalls. Unsupervised behavioral monitors address this gap by learning normal process trajectories and flagging structural deviations~\cite{abdelaty2022,inoue2017}.

In the DAICS architecture~\cite{abdelaty2022}, a Wide-and-Deep Neural Network (WDNN) forecasts multi-step telemetry grouped by PLC stage, while a Threshold Tuning Neural Network (TTNN) adjusts limits and Few-Time-Steps (FTS) updates refine head weights during operation. Testing a clean chronological reproduction revealed four concrete hurdles:
\begin{enumerate}
\item \textbf{Multi-Day Baseline Drift:} Electrochemical analyzers (\texttt{AIT402}, \texttt{AIT502} in SWaT; \texttt{2B\_AIT\_002\_PV} in WADI) wander outside training bounds during later normal operation, saturating $[0, 1]$-clipped predictors and forcing clean DAICS (No-FTS) down to << pct(daics_nofts.f1) >> F1-score on SWaT.
\item \textbf{Fragile Consecutive Counters:} Requiring 30 uninterrupted anomalous samples means one noisy timestamp resets progress to zero, delaying or hiding active attacks.
\item \textbf{Unconstrained Head Updates:} Updating small 32-sample batches without proximal regularization degrades previously valid operating regimes.
\item \textbf{Duplicate Records in Public Archives:} Raw SWaT \texttt{merged.csv} repeats << comma(swat_meta.duplicates_removed) >> normal timestamps across << comma(swat_meta.raw_rows) >> entries, creating leakage whenever random or uncleaned splits are used.
\end{enumerate}

The sections below cover related literature, clean testbed curation, the ResiDAICS neural and subspace design, empirical evaluations across SWaT and WADI, and remaining research avenues.

\section{Literature Context}
Classical anomaly monitors apply distance or subspace geometry directly to logged vectors. Windowed PCA flags orthogonal deviations in steady flows yet misses nonlinear pump transitions. Isolation Forest~\cite{liu2008} partitions point-wise anomalies without temporal context. Saurabh et al.~\cite{saurabh2025} combined supervised classifiers with MiniBatch K-Means~\cite{sculley2010} in HMS-IDS for network threats, but fixed cluster centers fail as analog transmitters drift.

Sequence models address temporal structure explicitly. Inoue et al.~\cite{inoue2017} evaluated LSTMs and one-class SVMs on SWaT, noting strong temporal modeling paired with high training cost. Kravchik and Shabtai~\cite{kravchik2018} adopted 1D-CNNs for faster inference, though raw MSE thresholding still reacts poorly to brief jitter. GDN~\cite{deng2021} introduces learned sensor graphs, while Wide-and-Deep designs~\cite{cheng2016} blend linear and deep paths. Building on DAICS's PLC modularity~\cite{abdelaty2022}, ResiDAICS integrates dilated convolutions~\cite{bai2018}, SE channel attention~\cite{hu2018}, subspace PCA, and causal quorum persistence.

\section{Experimental Testbeds}
Table~\ref{tab:splits} lists the exact partition sizes after timestamp deduplication and schema cleanup. For SWaT~\cite{goh2017}, dropping duplicate timestamps reduces << comma(swat_meta.raw_rows) >> rows to << comma(swat_meta.dedup_rows) >> chronological samples across << swat_meta.num_sensors >> continuous sensors and << swat_meta.num_actuators >> discrete actuators grouped into six PLCs. Everything before \texttt{2015-12-28 10:00:00} splits 80/20 into training and validation; the remaining << comma(swat_meta.test_rows) >> rows carry << swat_meta.attack_episodes|length >> attack scenarios.

On WADI~\cite{ahmed2017}, removing four unpopulated tags and two corrupted lines yields 123 active channels (<< wadi_meta.num_sensors >> sensors, << wadi_meta.num_actuators >> actuators/alarms) across Primary, Secondary, and Return Water sub-processes. Normal 14-day telemetry splits 80/20 into training and validation, followed by << comma(wadi_meta.test_rows) >> test rows spanning << wadi_meta.attack_episodes|length >> attacks. Notably, WADI exhibits 16.55\% unseen actuator combinations from training to validation (3.68\% on normal test rows) and large calibration jumps on \texttt{2B\_AIT\_002\_PV} and \texttt{3\_AIT\_001\_PV}.

\begin{table}[!h]
\centering
\caption{Deduplicated chronological partitions across SWaT and WADI testbeds}
\label{tab:splits}
\begin{tabular}{lcccccc}
\toprule
Testbed & Train (Normal) & Val (Normal) & Test Total & Attack Pts & Sensors / Act & PLCs / Episodes \\
\midrule
SWaT & << comma(swat_meta.train_rows) >> & << comma(swat_meta.val_rows) >> & << comma(swat_meta.test_rows) >> & << comma(swat_meta.test_attack_rows) >> & << swat_meta.num_sensors >> / << swat_meta.num_actuators >> & 6 PLCs / << swat_meta.attack_episodes|length >> \\
WADI & << comma(wadi_meta.train_rows) >> & << comma(wadi_meta.val_rows) >> & << comma(wadi_meta.test_rows) >> & << comma(wadi_meta.test_attack_rows) >> & << wadi_meta.num_sensors >> / << wadi_meta.num_actuators >> & 3 Grids / << wadi_meta.attack_episodes|length >> \\
\bottomrule
\end{tabular}
\end{table}

\section{Detection Architecture}

\subsection{Soft-Clipped Normalization and Network Structure}
Training-only min-max limits scale sensors to $[{-0.5}, 2.0]$ so drifting analyzers retain signal slope while extreme transmitter faults stay bounded. Each 45\,s input window appends causal 1\,s velocity channels ($\Delta S_t$) and feeds two parallel encoders inside \texttt{ResiDAICSNet} (Fig.~\ref{fig:arch}):
\begin{enumerate}
\item A \textbf{Wide path} projecting window mean, recent 5\,s mean, half-window trend, and per-sensor standard deviation into 128 normalized units.
\item A \textbf{Deep TCN path} mapping inputs into 128 channels followed by three multi-scale dilated residual blocks (dilations 1, 2, 4 with GroupNorm and SE attention~\cite{hu2018}), $2\times$ average pooling, and combined attention, last-step, and mean pooling.
\end{enumerate}

\begin{figure}[!h]
\centering
\includegraphics[width=0.95\linewidth]{figures/fig1_system_architecture.png}
\caption{ResiDAICS three-stage pipeline covering ingestion, dual-horizon forecasting, subspace scoring, and quorum verification.}
\label{fig:arch}
\end{figure}

Fused representations drive dual PLC heads forecasting both 15\,s and 45\,s horizons, preventing trivial identity copying while keeping parameter counts at 333,201 on SWaT and 443,243 on WADI. Training uses AdamW for 16 epochs (batch size 1024, stride 8, cosine decay $3\times 10^{-3} \to 10^{-4}$), adding up to 4\% Gaussian input jitter and checkpointing at minimal validation Smooth-L1 loss:
\begin{equation}
\mathcal{L}_{\text{dual}} = 0.65 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{long}}_g, Y_{g,t+45}) + 0.35 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{mid}}_g, Y_{g,t+15}).
\end{equation}

\subsection{Adaptive Calibration, Subspace PCA, and Quorum Rules}
Blended inference errors $e_{t,i} = 0.65|e^{\text{long}}_{t,i}| + 0.35|e^{\text{mid}}_{t,i}|$ are normalized by validation thresholds $T^0_i = \max(1.15 Q_{0.998,i},\, \text{med}_i + 5.5 s_i)$. To track slow drift without masking coordinated attacks, a quiet-only EMA ($\alpha=0.004$) updates only when $\le 2$ sensors exceed threshold; single-sensor step faults lasting 600\,s under normal actuators re-anchor at rate 0.05 (Fig.~\ref{fig:flow}).

\begin{figure}[!h]
\centering
\includegraphics[width=0.90\linewidth]{figures/fig2_methodology_flowchart.png}
\caption{Dual-track neural/subspace scoring, actuator policy guard, and L2-anchored online FTS flow.}
\label{fig:flow}
\end{figure}

In Track B, stationary compact plants ($\le 32$ sensors, shift $<5\sigma$) pair neural scores with a 20-PC dual-lag PCA ($10$\,s and $30$\,s differences), whereas high-dimensional drifted plants (WADI) automatically switch to a 48-PC standardized multi-lag PCA ($5, 15, 45$\,s) that filters $>5\sigma$ drifted tags. Train+Val zero-flow coupling rules check pump-off/zero-flow invariants over 2\,s spans. Alerts require either a 5-of-8\,s blended score quorum, an 8-of-12\,s multi-sensor consensus, a 2\,s physical invariant break, or a 2\,s actuator policy fault (global tuple on SWaT; marginal/corroborated on WADI). When operators mark false alarms as normal, L2-anchored FTS updates only triggered PLC heads with a 0.1 proximal penalty.

\section{Empirical Findings}

\subsection{SWaT Comparative Performance and Noise Stress}
Table~\ref{tab:swat} summarizes all nine zero-leakage detectors on SWaT alongside historical references. Classical baselines struggle with drift (Windowed-PCA << pct(wpca_m.f1) >> F1, KMeans-IDS << pct(km_m.f1) >> F1, Autoencoder << pct(ae_m.f1) >> F1). Clean DAICS (No-FTS) catches << daics_nofts.detected_total >>/35 episodes at << pct(daics_nofts.recall) >> recall yet suffers << comma(daics_nofts.fp) >> false positives (<< daics_nofts.interventions_per_hour >> FA/hr). ResiDAICS (High-Acc) eliminates << fp_drop_pct >>\% of DAICS (FTS) false positives, lowering benign alerts to << comma(swat_acc.fp) >> points and << swat_acc.interventions_per_hour >> FA/hr while raising accuracy to << pct(swat_acc.accuracy) >>, precision to << pct(swat_acc.precision) >>, and F1-score to << pct(swat_acc.f1) >> (Figs.~\ref{fig:swat_cmp} and~\ref{fig:cm}). High-Rec raises coverage to << swat_rec.detected_total >>/35 attacks at << pct(swat_rec.recall) >> recall.

\begin{table}[!h]
\centering
\caption{Benchmark comparison on deduplicated SWaT test set (449,919 records, 35 attacks)}
\label{tab:swat}
\begin{tabular}{lcccccccc}
\toprule
Architecture & Accuracy & Precision & Recall & F1-Score & ROC-AUC & Attacks & MTTD (s) & FA / hr \\
\midrule
<% for r in swat_rows -%>
<% if r.name.startswith('ResiDAICS') -%>
\textbf{<< latex_escape(r.name) >>} & \textbf{<< pct(r.accuracy) >>} & \textbf{<< pct(r.precision) >>} & \textbf{<< pct(r.recall) >>} & \textbf{<< pct(r.f1) >>} & \textbf{<< num(r.roc_auc) >>} & \textbf{<< r.detected_total >>/<< r.total_episodes >>} & \textbf{<< r.mean_latency_sec if r.mean_latency_sec is not none else '-' >>} & \textbf{<< r.interventions_per_hour >>} \\
<% else -%>
<< latex_escape(r.name) >> & << pct(r.accuracy) >> & << pct(r.precision) >> & << pct(r.recall) >> & << pct(r.f1) >> & << num(r.roc_auc) >> & << r.detected_total >>/<< r.total_episodes >> & << r.mean_latency_sec if r.mean_latency_sec is not none else '-' >> & << r.interventions_per_hour >> \\
<% endif -%>
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!h]
\centering
\includegraphics[width=0.95\linewidth]{figures/fig3_model_comparison.png}
\caption{SWaT benchmark comparison across nine unsupervised models.}
\label{fig:swat_cmp}
\end{figure}

\begin{figure}[!h]
\centering
\includegraphics[width=0.88\linewidth]{figures/fig4_confusion_matrices.png}
\caption{Confusion matrices comparing DAICS (FTS) and ResiDAICS (High-Acc) on SWaT.}
\label{fig:cm}
\end{figure}

Table~\ref{tab:noise} and Fig.~\ref{fig:noise} present results under 0\%--15\% additive Gaussian sensor noise. ResiDAICS retains << pct(noise_rows[-1].resi.f1) >> F1-score and << noise_rows[-1].resi.detected_total >>/35 detections even at 15\% jitter, losing only << noise_f1_drop_pp >> percentage points across the noise sweep. Figures~\ref{fig:shift} and~\ref{fig:eps} depict the chemical drift on \texttt{AIT402}/\texttt{AIT502} and episode-level recall across all 35 SWaT incidents (with << swat_rec_zero_lat >> instant 0\,s detections in High-Rec mode and << swat_ep22_resi >>\,s latency on Episode 22 versus << swat_ep22_daics >>\,s for DAICS).

\begin{table}[!h]
\centering
\caption{Additive Gaussian noise stress test on SWaT ($\sigma = 0\%$ to $15\%$)}
\label{tab:noise}
\begin{tabular}{cccccc}
\toprule
Noise $\sigma$ & ResiDAICS F1 & ResiDAICS Recall & ResiDAICS Attacks & DAICS F1 & 1D-CNN F1 \\
\midrule
<% for nr in noise_rows -%>
<< nr.sigma >>\% & << pct(nr.resi.f1) >> & << pct(nr.resi.recall) >> & << nr.resi.detected_total >>/35 & << pct(nr.daics.f1) >> & << pct(nr.cnn.f1) >> \\
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!h]
\centering
\includegraphics[width=0.92\linewidth]{figures/fig5_noise_robustness.png}
\caption{F1-Score and Recall stability under 0\%--15\% additive Gaussian noise on SWaT.}
\label{fig:noise}
\end{figure}

\begin{figure}[!h]
\centering
\includegraphics[width=0.92\linewidth]{figures/fig6_domain_shift.png}
\caption{Training-normal vs. test-normal distribution shift on SWaT chemical analyzers.}
\label{fig:shift}
\end{figure}

\begin{figure}[!h]
\centering
\includegraphics[width=0.95\linewidth]{figures/fig7_episode_detection.png}
\caption{Per-episode point recall across all 35 SWaT attack scenarios.}
\label{fig:eps}
\end{figure}

\subsection{WADI Generalization}
Table~\ref{tab:wadi} and Fig.~\ref{fig:wadi} evaluate the 123-attribute WADI testbed. By masking 5$\sigma$-drifted channels and curbing combinatorial false alarms across 54 discrete actuators, ResiDAICS (High-Acc) reaches << pct(wadi_acc.accuracy) >> accuracy, << pct(wadi_acc.precision) >> precision, and << pct(wadi_acc.f1) >> F1-score at << wadi_acc.interventions_per_hour >> FA/hr—outperforming clean DAICS (No-FTS) at << pct(wadi_daics_nofts.accuracy) >> accuracy and << pct(wadi_daics_nofts.f1) >> F1. High-Rec covers << wadi_rec.detected_total >>/14 scenarios at << pct(wadi_rec.recall) >> recall, catching Episode 7 in << wadi_ep7_lat >>\,s (<< "%.1f"|format(wadi_ep7_pr) >>\% recall) where 1D-CNN and DAICS (FTS) both miss.

\begin{table}[!h]
\centering
\caption{Cross-testbed evaluation on full WADI test set (172,801 records, 14 attacks)}
\label{tab:wadi}
\begin{tabular}{lcccccccc}
\toprule
Architecture & Accuracy & Precision & Recall & F1-Score & ROC-AUC & Attacks & MTTD (s) & FA / hr \\
\midrule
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

\begin{figure}[!h]
\centering
\includegraphics[width=0.95\linewidth]{figures/fig8_wadi_comparison.png}
\caption{Benchmark comparison across nine detectors on 123-attribute WADI.}
\label{fig:wadi}
\end{figure}

\section{Closing Remarks}
Enforcing duplicate removal and strict chronological splits eliminates evaluation inflation across SWaT and WADI benchmarks. Pairing soft-clipped velocity windows, dilated SE convolutions, dual 15\,s/45\,s PLC heads, subspace PCA, physical flow invariants, and quorum persistence lifts SWaT High-Acc performance to << pct(swat_acc.accuracy) >> accuracy and << pct(swat_acc.f1) >> F1-score at << swat_acc.interventions_per_hour >> FA/hr while improving WADI accuracy to << pct(wadi_acc.accuracy) >> and F1 to << pct(wadi_acc.f1) >>. Planned extensions include validation-replay FTS buffers, change-point calibration guards, Markov actuator priors, and cross-PLC graph attention.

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
    fig_out = proj_dir / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)
    for png in sorted(FIG_DIR.glob("fig*.png")):
        shutil.copy2(png, fig_out / png.name)

    tex_str = ENV.from_string(tex_template).render(**ctx)
    (proj_dir / "main.tex").write_text(tex_str, encoding="utf-8")

    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(proj_dir / "main.tex", arcname="main.tex")
        for png in sorted(fig_out.glob("fig*.png")):
            zf.write(png, arcname=f"figures/{png.name}")
    print(f"Generated {proj_dir / 'main.tex'} and {zip_out} ({zip_out.stat().st_size // 1024} KB)")


def main() -> None:
    ctx = build_context()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_bundle("ieee_double_col", IEEE_TEX_TEMPLATE, ctx, REPORTS_DIR / "ResiDAICS_IEEE_Overleaf.zip")
    _write_bundle("springer_single_col", SPRINGER_TEX_TEMPLATE, ctx, REPORTS_DIR / "ResiDAICS_Springer_Overleaf.zip")


if __name__ == "__main__":
    main()
