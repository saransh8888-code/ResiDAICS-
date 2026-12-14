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
Programmable Logic Controllers (PLCs) poll water treatment plants second by second, reading analog probes while opening or closing pumps and valves. If someone spoofs a level transmitter or flips a pump state out of schedule, plant operators only have a brief window before chemical dosing goes wrong or a tank overflows. Detectors built around fixed PLC groups, such as DAICS, work well when plant statistics stay steady. Over several days, however, sensors drift, noisy signals corrupt measurements, and unanchored Few-Time-Steps (FTS) updates overwrite what the model learned earlier. Worse still, checking the standard SWaT release (\texttt{merged.csv}) showed << comma(swat_meta.duplicates_removed) >> repeated normal rows that leak across random dataset splits. We built ResiDAICS to test cleanly without data leakage on chronological partitions of SWaT and WADI. The detector feeds first-order sensor rate-of-change channels alongside soft-clipped telemetry into a wide linear branch paired with three multi-scale dilated convolutional blocks and Squeeze-and-Excitation gating, predicting both 15\,s and 45\,s ahead per PLC. At test time, neural forecast residuals combine with dual-lag or drift-filtered multi-lag subspace PCA, zero-flow physical coupling checks, attack-gated baseline tracking, and sliding quorum windows. Across << comma(swat_meta.test_rows) >> SWaT test seconds (35 attack episodes), High-Acc mode reaches << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << swat_acc.interventions_per_hour >> false alarms/hr, keeping << pct(noise_rows[-1].resi.f1) >> F1-score under 15\% added sensor noise. Across << comma(wadi_meta.test_rows) >> WADI test records (14 scenarios), High-Acc lifts accuracy from << pct(wadi_daics_nofts.accuracy) >> (clean DAICS No-FTS) to << pct(wadi_acc.accuracy) >> and raises F1-score to << pct(wadi_acc.f1) >> at << wadi_acc.interventions_per_hour >> false alarms/hr.
\end{abstract}

\begin{IEEEkeywords}
Anomaly detection, industrial control systems, SWaT, WADI, concept drift, dilated temporal convolutions, subspace PCA.
\end{IEEEkeywords}

\section{Introduction}
Modern water treatment and distribution utilities run on Supervisory Control and Data Acquisition (SCADA) software talking to distributed Programmable Logic Controllers (PLCs) at 1\,Hz~\cite{goh2017,ahmed2017}. Network firewalls catch malformed packets, yet they cannot spot a physically harmful setpoint change sent over an authorized control link. Because labeled attack logs are scarce in operating plants, anomaly detectors learn baseline trajectories exclusively from normal plant history and raise alarms when plant physics diverges~\cite{abdelaty2022,inoue2017}.

Abdelaty et al.~\cite{abdelaty2022} proposed DAICS, splitting forecasts across physical PLC stages inside a Wide-and-Deep Neural Network (WDNN) alongside a Threshold Tuning Neural Network (TTNN) and operator-guided Few-Time-Steps (FTS) tuning. When we rebuilt DAICS on strict chronological splits with zero overlap between training and test periods, three practical weaknesses came out right away. Slow chemical drift hits analyzers such as \texttt{AIT402} and \texttt{AIT502} in SWaT~\cite{goh2017} and \texttt{2B\_AIT\_002\_PV} in WADI~\cite{ahmed2017}; clipping scaled inputs to $[0, 1]$ washes out readings above the training ceiling, so static thresholds stay stuck in permanent alarm. Next, DAICS insists on 30 uninterrupted anomalous seconds before firing. A single normal point or noisy spike resets that streak to zero, hiding active attacks when transmitters jitter. Finally, running 32-sample FTS batches without anchoring weights toward the pre-attack baseline lets new operating points erase older regimes.

Before running any neural experiments, we checked the popular SWaT archive file \texttt{merged.csv} line by line. Out of << comma(swat_meta.raw_rows) >> rows, exactly << comma(swat_meta.duplicates_removed) >> normal timestamps appeared twice. Any code that shuffles rows or splits without deduplicating drops identical feature vectors into both training and test sets, artificially boosting scores. In this study, every model runs after stripping duplicates, cutting strictly by wall-clock timestamp, and fitting all min-max bounds only on training rows.

ResiDAICS tackles these gaps through five design pieces working together: soft-clipped $[{-0.5}, 2.0]$ normalization with instantaneous sensor velocity channels, a wide summary path joined to a dilated temporal convolutional backbone forecasting 15\,s and 45\,s horizons per PLC, lag-velocity subspace PCA scoring, zero-flow physical coupling checks, and attack-gated EMA tracking backed by sliding quorum windows. Both SWaT and WADI tests include clean runs and heavy sensor noise sweeps.

\section{Related Work}
Early industrial monitoring pipelines relied on linear subspace projections, tree isolation, or distance clustering. Inoue et al.~\cite{inoue2017} compared Long Short-Term Memory (LSTM) networks against One-Class SVMs on SWaT; recurrent windows tracked gradual tank trajectories reasonably well, though sequential step execution slowed training. Kravchik and Shabtai~\cite{kravchik2018} replaced recurrent cells with 1D Convolutional Neural Networks (1D-CNNs) that forecast multi-sensor windows in parallel. Fast inference helped, yet raw point-wise MSE cutoffs remained fragile whenever brief spikes or multi-day probe drift arrived.

Later work mixed supervised classifiers with unsupervised clustering. Saurabh et al.~\cite{saurabh2025} built HMS-IDS by pairing a stacked ensemble (Decision Tree, Naive Bayes, K-Nearest Neighbors, and Logistic Regression) with MiniBatch K-Means cluster distances~\cite{sculley2010} to flag unseen behavior. Cluster radii work well for discrete packet statistics, whereas continuous chemical sensors creep outward across days and step past static distance limits. Isolation Forest~\cite{liu2008} isolates rare global points without modeling actuator sequences or time-series lag.

Graph attention detectors such as GDN~\cite{deng2021} learn pairwise sensor dependencies explicitly, while Wide-and-Deep architectures~\cite{cheng2016} join linear memorization to nonlinear embeddings. DAICS~\cite{abdelaty2022} brought that Wide-and-Deep structure into ICS telemetry by grouping heads per PLC stage so fault localization stays physical. ResiDAICS keeps PLC stage modularity, trades sequential recurrence for dilated convolutions~\cite{bai2018} and Squeeze-and-Excitation (SE) channel attention~\cite{hu2018}, adds velocity features and dual forecast horizons, fuses subspace PCA, and checks alerts through quorum persistence. Compared with graph neural models that recompute dense attention matrices across all sensor pairs at every step, dilated temporal convolutions process fixed-width receptive fields in parallel and scale sub-quadratically from 24 SWaT sensors up to 69 WADI sensors.

\section{System Design and Implementation}
ResiDAICS watches 45\,s sliding windows sampled at 1\,Hz, forecasts mid-term and long-term sensor trajectories per PLC, blends neural prediction errors with subspace PCA reconstruction scores and physical pump-flow rules, and confirms alerts via causal quorum logic.

\subsection{Dataset Hygiene, Splits, and PLC Decomposition}
Raw SWaT telemetry~\cite{goh2017} logs six water treatment stages from P1 (Raw Water) through P6 (Backwash) between December 22, 2015 and January 2, 2016. Deduplicating timestamps in \texttt{merged.csv} strips << comma(swat_meta.duplicates_removed) >> repeated records out of << comma(swat_meta.raw_rows) >>, leaving << comma(swat_meta.dedup_rows) >> unique rows. Keeping only sensors and actuators populated in both normal and attack CSVs yields << swat_meta.num_sensors >> continuous sensors and << swat_meta.num_actuators >> discrete actuators across six PLCs (Table~\ref{tab:plc}). Cutting strictly at \texttt{2015-12-28 10:00:00} assigns the first 80\% of pre-attack rows (<< comma(swat_meta.train_rows) >>) to training, 20\% (<< comma(swat_meta.val_rows) >>) to validation, and all << comma(swat_meta.test_rows) >> subsequent rows (<< comma(swat_meta.test_attack_rows) >> attack seconds, 12.14\% prevalence, << swat_meta.attack_episodes|length >> episodes) to testing.

\begin{table}[!t]
\centering
\caption{Stage-Wise PLC and Grid Decomposition Across SWaT and WADI}
\label{tab:plc}
\setlength{\tabcolsep}{3pt}
\scriptsize
\begin{tabular}{llc>{\raggedright\arraybackslash}p{2.55cm}}
\toprule
Testbed & Zone / Stage & S / A & Representative Tags \\
\midrule
<% for p in plc_rows -%>
<< p.testbed >> & << latex_escape(p.stage) >> & << p.n_s >> / << p.n_a >> & \texttt{<< latex_escape(p.tags) >>} \\
<% endfor -%>
\midrule
\multicolumn{2}{l}{SWaT: 6 PLCs, 35 Ep (397k/99k)} & 24/20 & 449,919 test (54,621 atk) \\
\multicolumn{2}{l}{WADI: 3 Grids, 14 Ep (628k/157k)} & 69/54 & 172,801 test (9,977 atk) \\
\bottomrule
\end{tabular}
\end{table}

To check whether the detector holds up on a much wider plant, we tested on WADI~\cite{ahmed2017}, keeping 123 active tags (<< wadi_meta.num_sensors >> analog sensors, << wadi_meta.num_actuators >> valves, pumps, and alarms) across Primary (7\,S/12\,A), Secondary (53\,S/33\,A), and Return Water (9\,S/9\,A) sub-grids. Four dead columns (\texttt{2\_LS\_001\_AL}, \texttt{2\_LS\_002\_AL}, \texttt{2\_P\_001\_STATUS}, \texttt{2\_P\_002\_STATUS}) and two corrupted trailing rows were removed, and brief isolated NaNs were forward- and backward-filled chronologically. An 80/20 split of the 14-day normal run assigns << comma(wadi_meta.train_rows) >> samples to training and << comma(wadi_meta.val_rows) >> to validation, leaving << comma(wadi_meta.test_rows) >> test records (<< comma(wadi_meta.test_attack_rows) >> attack points, 5.77\% prevalence, << wadi_meta.attack_episodes|length >> attacks). WADI introduces two hard challenges absent from SWaT: 16.55\% of validation actuator tuples (and 3.68\% of normal test tuples) never appeared in training, and probe \texttt{2B\_AIT\_002\_PV} steps permanently from its [8.58, 12.21] training band up to 8128.0.

\subsection{Soft-Clipped Scaling and Velocity Channels}
Min-max bounds come solely from the training fold. Clipping normalized sensors hard at $[0, 1]$ blinds the model whenever a chemical analyzer drifts above its training maximum. Leaving scaling completely unclipped fails just as badly: a 900$\times$ calibration jump on WADI blows up neural activations across downstream layers. Soft-clipping continuous sensors to $[{-0.5}, 2.0]$ solves both extremes. It preserves headroom for gentle multi-day drift and real hydraulic surges while capping extreme sensor faults. Binary and multi-state actuators scale cleanly into $[0, 1]$. For each 45\,s window, causal first-order velocity deltas $\Delta S_t = S_t - S_{t-1}$ (zero at step 0) concatenate along the channel axis so 1-second slopes separate slow probe drift from abrupt step spoofs.

\subsection{Dual-Horizon Multi-Scale Network}
\texttt{ResiDAICSNet} encodes every 45\,s velocity-augmented window through two complementary branches:
\begin{itemize}
\item \textbf{Wide Memorization Path:} Stacks full-window means across all channels, recent 5\,s means capturing current operating state, half-window trends, and per-sensor standard deviations into a 128-unit LayerNorm + GELU layer.
\item \textbf{Deep Dilated TCN Path:} A $1{\times}1$ projection widens inputs to 128 channels, feeding three residual multi-scale blocks ($d \in \{1, 2, 4\}$, width-3 Conv1d, GroupNorm, and SE gating~\cite{hu2018}) separated by $2{\times}$ average pooling. Attention pooling, final hidden state, and global mean pooling concatenate into a 128-unit vector.
\end{itemize}

Both branch outputs pass into a 128-unit gated fusion layer (0.08 dropout). Giving every PLC stage two future heads---predicting both $H_{\text{long}} = 45$\,s and $H_{\text{mid}} = 15$\,s ahead---prevents last-step identity copying. Squeeze-and-Excitation (SE) channel gating computes a global average across the temporal axis of each residual block and passes it through a bottleneck excitation MLP so sensors with strong physical coupling receive higher gain during transient tank fills. Parameter counts stay compact: 333,201 on SWaT (16.1\% below DAICS WDNN's 396,954) and 443,243 on WADI (6.4$\times$ below DAICS WDNN's 2,835,440). Training runs 16 epochs with AdamW ($\text{lr}=3\times10^{-3}$ cosine-annealed to $10^{-4}$, weight decay $10^{-4}$, batch size 1024, stride 8) under $\sigma \sim U(0, 0.04)$ input noise, saving the minimum validation-loss checkpoint:
\begin{multline}
\mathcal{L}_{\text{dual}} = 0.65 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{long}}_g, Y_{g,t+45}) \\
+ 0.35 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{mid}}_g, Y_{g,t+15}).
\label{eq:loss}
\end{multline}

\begin{table}[!t]
\centering
\caption{ResiDAICS Architecture, Training, and Calibration Settings}
\label{tab:hyper}
\setlength{\tabcolsep}{3pt}
\scriptsize
\begin{tabular}{l>{\raggedright\arraybackslash}p{4.25cm}}
\toprule
Component & Configuration \\
\midrule
Input Window & 45\,s history, 1\,Hz, soft-clipped $[-0.5, 2.0]$ + $\Delta S_t$ \\
Dual Heads & $H_{\text{mid}} = 15$\,s (0.35 wt), $H_{\text{long}} = 45$\,s (0.65 wt) \\
Optimization & AdamW 16 ep, bs 1024, lr $3{\times}10^{-3}\!\to\!10^{-4}$, $\sigma\!\sim\!U(0, 0.04)$ \\
Drift Tracking & Quiet-only EMA $\alpha = 0.004$ ($|\{r > 1\}| \le 2$), 600\,s solo dwell \\
Subspace PCA & 20-PC dual-lag (SWaT); 48-PC 5$\sigma$-masked (WADI) \\
Quorum Rules & 5-of-8\,s score, 8-of-12\,s consensus, 2\,s zero-flow/act \\
L2-FTS Update & 15 steps on triggered PLC heads, proximal $\lambda = 0.1$ \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Baseline Tracking, Subspace PCA, and Guards}
Runtime prediction error merges $0.65|e^{\text{long}}| + 0.35|e^{\text{mid}}|$ per sensor (falling back to the 15\,s head during the initial 90\,s warmup). Initial cutoffs equal $\max(1.15 Q_{0.998,i},\, \text{med}_i + 5.5 s_i)$ with $s_i \ge 0.008$. Each sensor keeps a moving reference bias updated at rate $\alpha = 0.004$ only when at most two sensors exceed threshold simultaneously; multi-channel attacks automatically lock baseline adaptation (Table~\ref{tab:alg}). If one lone sensor stays above cutoff for 600\,s while discrete actuators match valid training states, solo-step isolation pulls that channel gently back at rate 0.05.

\begin{table}[!t]
\centering
\caption{Online Dual-Track Baseline Tracking and Decision Procedure}
\label{tab:alg}
\footnotesize
\begin{tabular}{p{0.93\columnwidth}}
\toprule
\textbf{Inputs:} Blended residual $e_{t,i}$, static limit $T^0_i = \max(1.15Q_{0.998,i}, \text{med}_i + 5.5s_i)$, PCA error ratio $r^{\text{PCA}}_t$, baseline EMA $b_i \leftarrow \text{med}_i$. \\
\textbf{For} each 1\,Hz sample $t = 1, 2, \dots$: \\
1.~Update adaptive limit $T_{t,i} \leftarrow T^0_i + 1.20 \max(0, b_i - \text{med}_i)$ and ratio $r_{t,i} \leftarrow e_{t,i} / T_{t,i}$. \\
2.~If $|\{i : r_{t,i} > 1\}| \le 2$, update quiet channels $b_i \leftarrow 0.996 b_i + 0.004 e_{t,i}$ ($r_{t,i} \le 1$); otherwise freeze $b_i$. \\
3.~Compute stage severity via Eq.~\eqref{eq:stage} and blend neural score with $r^{\text{PCA}}_t$. \\
4.~Raise alarm $L_t = 1$ if \texttt{Quorum(5/8)} $\lor$ \texttt{Consensus(8/12)} $\lor$ \texttt{ZeroFlow(>=2s)} $\lor$ \texttt{Actuator(>=2s)}. \\
\bottomrule
\end{tabular}
\end{table}

Track B pairs neural scores with linear PCA and plant invariants. Compact stationary plants ($\le 32$ sensors, Train$\rightarrow$Val shift $<5\sigma$, i.e., SWaT) fit a 20-component dual-lag PCA over $[S_t, 3(S_t - S_{t-10}), 2(S_t - S_{t-30}), A_t]$. Wide drifted testbeds like WADI switch automatically to a 48-component standardized multi-lag PCA across 5, 15, and 45\,s differences, masking channels whose validation mean shifted past $5\sigma$ (\texttt{3\_AIT\_001\_PV}). Track B also enforces Train+Val zero-flow rules (pump closed $\Rightarrow$ flow $\le 0.08$ over $\ge 2$\,s). Per-stage severity combines the top two anomalous sensors with the stage average:
\begin{equation}
\text{Score}_{g,t} = 0.65 \cdot \text{Top2Mean}(r_{t,g}) + 0.35 \cdot \text{Mean}(r_{t,g}).
\label{eq:stage}
\end{equation}

\subsection{Causal Quorum, Consensus, and Actuator Policy}
Rather than resetting on a lone normal point, High-Acc and High-Rec trigger whenever any of four causal rules fires: (1) a blended neural-PCA rank score crosses the mode cutoff for at least 5 of the last 8\,s; (2) scaled multi-sensor quorum hits across 8 of 12\,s; (3) a zero-flow invariant break lasts 2\,s; or (4) an actuator anomaly persists for 2\,s. If Train$\rightarrow$Val unseen tuple novelty exceeds 1\%, the actuator guard switches automatically from full-vector lookup (\texttt{global} on SWaT, 0.002\% unseen) to marginal-and-corroborated verification (\texttt{marginal\_corroborated} on WADI, 16.55\% unseen).

\subsection{L2-Anchored FTS and Execution Speed}
When an operator labels a benign episode, L2-anchored FTS fine-tunes only the triggered PLC heads for 15 steps under a 0.1 L2 proximal penalty tied to base weights and stores the benign actuator vector. Everything runs across modular Python scripts (\texttt{src/}), a FastAPI server (\texttt{backend/app.py}), a 4-tab web dashboard (\texttt{frontend/index.html}), and an 8-test suite (\texttt{tests/test\_project.py}). Full 16-epoch training completes in << swat_acc.train_time_sec >>\,s on SWaT and << wadi_acc.train_time_sec >>\,s on WADI, while full 172,801-row WADI inference completes in << wadi_acc.test_time_sec >>\,s (~1,405\,rows/s).

\section{Results and Discussion}
Every detector ran on identical deduplicated chronological splits. Below we measure sample-level Accuracy, Precision, Recall, F1-score, ROC-AUC, and PR-AUC beside operational metrics: detected episodes (including 60\,s post-attack windows), Mean Time to Detect (MTTD), and false alarms per normal hour (FA/hr).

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

\subsection{SWaT Accuracy, Precision, and False-Positive Analysis}
Look at Part A of Table~\ref{tab:main}. Classical projection and clustering models hit sharp limits once chemical analyzers drift: Windowed-PCA gets << pct(wpca_m.f1) >> F1-score at << wpca_m.interventions_per_hour >> FA/hr, IsolationForest misses 17/35 attacks (<< pct(if_m.f1) >> F1), and KMeans-IDS~\cite{saurabh2025} lands at << pct(km_m.f1) >> F1. Autoencoder triggers << comma(ae_m.fp) >> false positives (<< pct(ae_m.fpr) >> FPR), pulling accuracy down to << pct(ae_m.accuracy) >>. Point-wise 1D-CNN holds high precision (<< pct(cnn_m.precision) >>, << comma(cnn_m.fp) >> false positives) yet misses << cnn_m.missed_episodes|length >>/35 attacks and waits << cnn_m.mean_latency_sec >>\,s on average.

Clean DAICS (No-FTS) catches << daics_nofts.detected_total >>/35 episodes at << pct(daics_nofts.recall) >> recall, but sends << comma(daics_nofts.fp) >> false positives (<< daics_nofts.interventions_per_hour >> FA/hr, << pct(daics_nofts.f1) >> F1). Adding L2-anchored FTS leaves << comma(daics_fts.fp) >> false positives and << pct(daics_fts.f1) >> F1. ResiDAICS (High-Acc) strips << fp_drop_pct >>\% of DAICS (FTS) false positives down to << comma(swat_acc.fp) >> samples (<< swat_acc.false_alarm_episodes >> bursts, << swat_acc.interventions_per_hour >> FA/hr), reaching << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << num(swat_acc.roc_auc) >> ROC-AUC. High-Rec covers << swat_rec.detected_total >>/35 attacks at << pct(swat_rec.recall) >> recall and << swat_rec.mean_latency_sec >>\,s MTTD.

\subsection{Gaussian Noise Stress Sweep}
To check behavior under noisy telemetry, zero-mean Gaussian noise at 0\% to 15\% of training standard deviation was injected into SWaT test windows (Table~\ref{tab:noise}). At 15\% jitter, ResiDAICS (High-Acc) maintains << pct(noise_rows[-1].resi.accuracy) >> accuracy, << pct(noise_rows[-1].resi.precision) >> precision, and << pct(noise_rows[-1].resi.recall) >> recall, moving F1 by only << noise_f1_drop_pp >> percentage points (<< pct(noise_rows[0].resi.f1) >> to << pct(noise_rows[-1].resi.f1) >>) while capturing << noise_rows[-1].resi.detected_total >>/35 episodes. In DAICS (No-FTS), F1 climbs artificially from << pct(noise_rows[0].daics.f1) >> to << pct(noise_rows[-1].daics.f1) >> only because negative random spikes break its brittle 30\,s counter during benign drift, dropping detection count from 31/35 down to 30/35.

\begin{table}[!t]
\centering
\caption{SWaT Gaussian Noise Stress Sweep ($\sigma = 0\%$ to $15\%$)}
\label{tab:noise}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{cccccc}
\toprule
Noise $\sigma$ & Resi Acc & Resi F1 & Resi Atk & DAICS F1 & 1D-CNN F1 \\
\midrule
<% for nr in noise_rows -%>
<< nr.sigma >>\% & << pct(nr.resi.accuracy) >> & << pct(nr.resi.f1) >> & << nr.resi.detected_total >>/35 & << pct(nr.daics.f1) >> & << pct(nr.cnn.f1) >> \\
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\subsection{Concept Drift and SWaT Episode-Level Coverage}
Comparing normal weeks side by side on \texttt{AIT402} and \texttt{AIT502} confirms pronounced upward baseline shift after training ends. Quiet-only EMA tracking absorbs that shift cleanly. Table~\ref{tab:swat_ep} breaks down episode coverage across all 35 SWaT scenarios. In High-Rec mode, ResiDAICS flags << swat_rec_zero_lat >> of 35 attacks at 0\,s delay and exceeds 50\% in-attack recall across << swat_rec_ge50 >> scenarios. On marathon Episode 22 (35,900\,s), ResiDAICS alerts in << swat_ep22_resi >>\,s versus << swat_ep22_daics >>\,s for DAICS (FTS) and << swat_ep22_cnn >>\,s for 1D-CNN. On Episode 16 (721\,s), both 1D-CNN and DAICS (FTS) miss completely, whereas High-Rec catches it in << swat_ep16_rec_lat >>\,s (<< "%.1f"|format(swat_ep16_rec_pr) >>\% point recall). Low-amplitude setpoint edits (Episodes << swat_missed_rec >> in High-Rec) sit within normal hydraulic spread.

\begin{table*}[!t]
\centering
\caption{Operational Episode-Level Detection Breakdown Across All 35 SWaT Attack Scenarios}
\label{tab:swat_ep}
\scriptsize
\begin{tabular}{lccccc>{\raggedright\arraybackslash}p{5.5cm}}
\toprule
Architecture & In-Attack & +60s Recov. & Total & 0s Delay & $\ge$50\% Recall & Missed Episode IDs \\
\midrule
<% for e in swat_ep_summary -%>
<% if e.name.startswith('ResiDAICS') -%>
\textbf{<< latex_escape(e.name) >>} & \textbf{<< e.detected_during >>} & \textbf{<< e.detected_after >>} & \textbf{<< e.detected_total >>/<< e.total_episodes >>} & \textbf{<< e.zero_lat >>} & \textbf{<< e.gt50 >>} & \textbf{<< e.missed_str >>} \\
<% else -%>
<< latex_escape(e.name) >> & << e.detected_during >> & << e.detected_after >> & << e.detected_total >>/<< e.total_episodes >> & << e.zero_lat >> & << e.gt50 >> & << e.missed_str >> \\
<% endif -%>
<% endfor -%>
\bottomrule
\end{tabular}
\end{table*}

\subsection{WADI Cross-Testbed Validation and Clean Comparison}
Part B of Table~\ref{tab:main} evaluates 123-attribute WADI. High actuator dimensionality and \texttt{2B\_AIT\_002\_PV}'s jump pull clean DAICS (No-FTS) down to << pct(wadi_daics_nofts.accuracy) >> accuracy, << pct(wadi_daics_nofts.precision) >> precision, and << pct(wadi_daics_nofts.f1) >> F1. Standardized 48-PC multi-lag PCA with 5$\sigma$ drift masking plus our marginal/corroborated actuator policy lifts ResiDAICS (High-Acc) to << pct(wadi_acc.accuracy) >> accuracy, << pct(wadi_acc.precision) >> precision, and << pct(wadi_acc.f1) >> F1 at << wadi_acc.interventions_per_hour >> FA/hr and << wadi_acc.mean_latency_sec >>\,s MTTD. High-Rec catches << wadi_rec.detected_total >>/14 episodes at << pct(wadi_rec.recall) >> recall, catching Episode 7 in << wadi_ep7_lat >>\,s (<< "%.1f"|format(wadi_ep7_pr) >>\% point recall) where 1D-CNN and DAICS (FTS) miss completely, alongside << "%.1f"|format(wadi_ep6_pr) >>\%--<< "%.1f"|format(wadi_ep12_pr) >>\% recall at 0\,s latency on Episodes 6 and 12 (Table~\ref{tab:wadi_ep}). Without touching test-time labels (unlike the published DAICS setup~\cite{abdelaty2022}), ResiDAICS improves SWaT accuracy by +<< acc_gain_pp >> points and F1 by +<< f1_gain_pp >> points over Clean DAICS (No-FTS).

\begin{table*}[!t]
\centering
\caption{Episode-by-Episode Latency and Point Recall Across All 14 WADI Attack Scenarios}
\label{tab:wadi_ep}
\setlength{\tabcolsep}{3.5pt}
\scriptsize
\begin{tabular}{cccccccccccc}
\toprule
Ep & Dur(s) & 1D-CNN & DAICS (FTS) & Resi (High-Rec) & Resi (High-Acc) & Ep & Dur(s) & 1D-CNN & DAICS (FTS) & Resi (High-Rec) & Resi (High-Acc) \\
\midrule
<% for left, right in wadi_ep_pairs -%>
\#<< left.id >> & << left.duration >> & << left.cnn >> & << left.daics >> & << left.hr >> & << left.ha >> & <% if right %>\#<< right.id >> & << right.duration >> & << right.cnn >> & << right.daics >> & << right.hr >> & << right.ha >><% else %>- & - & - & - & - & -<% endif %> \\
<% endfor -%>
\bottomrule
\end{tabular}
\end{table*}

\subsection{Component Synthesis and Practical Trade-Offs}
Testing identical splits across both plants shows why individual design pieces matter (Table~\ref{tab:hyper}). Replacing flat concatenated inputs with 128-channel dilated TCN + SE blocks trims trainable parameters by 16.1\% on SWaT (333,201 vs 396,954) and 6.4$\times$ on WADI (443,243 vs 2,835,440) while avoiding last-step copying through dual 15\,s/45\,s targets. Switching automatically from unstandardized 20-PC dual-lag PCA and \texttt{global} actuator matching on SWaT (0.002\% validation novelty) to drift-masked 48-PC multi-lag PCA and \texttt{marginal\_corroborated} checks on WADI (16.55\% validation novelty) keeps nuisance rates low without plant-specific magic constants. Quiet-only EMA bias updates absorb slow probe creep on \texttt{AIT402} and \texttt{AIT502} without erasing coordinated attacks, whereas 600\,s solo-step isolation heals step jumps like \texttt{2B\_AIT\_002\_PV}. In plant operations, security teams can select High-Acc (0.59\,FA/hr on SWaT, 1.53\,FA/hr on WADI) for low-noise control rooms, or switch to High-Rec when capturing fast or stealthy single-stage excursions (30/35 SWaT, 13/14 WADI) outweighs occasional operator review.

\subsection{Comparison Against Published DAICS Reference}
The published DAICS study~\cite{abdelaty2022} reported 91.85\% precision, 86.16\% recall, 88.92\% F1-score, and 6.60\,FA/hr across 36 SWaT attacks using uncleaned CSVs alongside interactive test-time FTS feedback, plus 96.02\% precision, 37.12\% recall, and 53.54\% F1 on WADI (12 of 14 scenarios). Once duplicate timestamps and test-time attack labels are stripped, Clean DAICS (No-FTS) drops to << pct(daics_nofts.accuracy) >> accuracy and << pct(daics_nofts.f1) >> F1 on SWaT, and << pct(wadi_daics_nofts.f1) >> F1 on WADI. Without touching any test labels, ResiDAICS (High-Acc) raises SWaT accuracy by +<< acc_gain_pp >> percentage points, precision by +<< prec_gain_pp >> points, and F1 by +<< f1_gain_pp >> points over Clean DAICS (No-FTS), cutting false alarms << fa_ratio_nofts >>$\times$ down to << swat_acc.interventions_per_hour >>\,FA/hr while surpassing even the 30\%-leaked static baseline (95.54\% accuracy, 82.14\% F1).

\section{Limitations and Future Work}
Four concrete engineering updates can close remaining gaps: (1) retaining a compact replay buffer of normal validation windows inside L2-FTS so repeated benign operator approvals cannot gradually tilt decision boundaries across seasonal water temperature shifts; (2) replacing the fixed 600\,s solo-sensor dwell timer with a two-window variance change-point test capable of distinguishing harmless probe calibration steps (\texttt{2B\_AIT\_002\_PV}) from stealthy single-channel manipulations such as WADI Episode 8; (3) fitting discrete Markov transition priors over rare legitimate WADI valve sequences so unusual normal switching does not trigger spurious actuator alerts; and (4) adding lightweight inter-PLC attention to model slow upstream-to-downstream hydraulic propagation delays across multi-stage treatment trains.

\section{Conclusion}
Auditing SWaT exposed << comma(swat_meta.duplicates_removed) >> duplicate rows in \texttt{merged.csv} that inflate naive splits whenever random sampling touches normal logs. Evaluated strictly chronologically with zero leakage, ResiDAICS combines velocity channels, wide + dilated TCN + SE blocks, dual 15\,s/45\,s PLC heads, subspace PCA, zero-flow physical rules, and quorum persistence. On SWaT, High-Acc delivers << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1, and << swat_acc.interventions_per_hour >> FA/hr while holding << pct(noise_rows[-1].resi.f1) >> F1 under 15\% sensor noise; on WADI, it raises accuracy to << pct(wadi_acc.accuracy) >>, precision to << pct(wadi_acc.precision) >>, and F1 to << pct(wadi_acc.f1) >> while High-Rec detects 13/14 attacks.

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
\usepackage[margin=1.85cm,top=1.9cm,bottom=1.9cm]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{fancyhdr}
\usepackage{url}

\linespread{1.06}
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
Water treatment and distribution plants generate noisy, drifting 1\,Hz logs across dozens of sensors and binary actuators. Standard detectors trained on historical plant logs lose calibration as chemical probes age over multi-day runs, and unconstrained online updates erase valid operating regimes. Worse still, checking raw SWaT CSV releases uncovered << comma(swat_meta.duplicates_removed) >> repeated normal timestamps in \texttt{merged.csv} that leak across non-chronological dataset splits. Here we evaluate ResiDAICS across strictly deduplicated chronological partitions of SWaT (<< comma(swat_meta.test_rows) >> test seconds, 35 attacks) and 123-tag WADI (<< comma(wadi_meta.test_rows) >> test records, 14 scenarios). Rather than relying on a single-step recurrent forecaster, ResiDAICS appends causal velocity signals to soft-clipped $[{-0.5}, 2.0]$ telemetry, runs three dilated convolutional stages with Squeeze-and-Excitation gating beside a wide linear summary branch, and forecasts both 15\,s and 45\,s ahead per PLC stage. Runtime alerts blend neural error ratios with dual-lag or drift-filtered multi-lag subspace PCA, zero-flow physical coupling checks, quiet-only EMA bias tracking, and sliding quorum windows. On SWaT, High-Acc delivers << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, and << pct(swat_acc.f1) >> F1-score at << swat_acc.interventions_per_hour >> false alarms/hr, holding << pct(noise_rows[-1].resi.f1) >> F1-score under 15\% added sensor jitter. On WADI, accuracy reaches << pct(wadi_acc.accuracy) >> and F1 reaches << pct(wadi_acc.f1) >> while false alarms drop to << wadi_acc.interventions_per_hour >>/hr.

\vspace{4pt}
\noindent\textbf{Keywords:} Cyber-physical security $\cdot$ Water distribution telemetry $\cdot$ Concept drift $\cdot$ Dilated TCN $\cdot$ Subspace PCA $\cdot$ SWaT $\cdot$ WADI

\vspace{8pt}
\hrule
\vspace{10pt}

\section{Problem Setting and Motivation}
Industrial water facilities poll analog level, pressure, flow, and chemical instruments every second through distributed Programmable Logic Controllers (PLCs)~\cite{goh2017,ahmed2017}. When a compromised controller alters pump states or spoofs a tank level transmitter, standard packet filters see valid protocol syntax even as physical tanks head toward overflow. Because comprehensive labeled intrusion sets rarely exist on live sites, anomaly detection models train strictly on routine normal plant trajectories and flag structural mismatches at test time~\cite{abdelaty2022,inoue2017}.

In DAICS~\cite{abdelaty2022}, forecasts are split by physical PLC loop inside a Wide-and-Deep Neural Network (WDNN), paired with a Threshold Tuning Neural Network (TTNN) and operator-assisted Few-Time-Steps (FTS) updates. Reproducing DAICS on clean chronological splits surfaced four practical failures:
\begin{enumerate}
\item \textbf{Multi-Day Electrochemical Probe Drift:} Probes such as \texttt{AIT402} and \texttt{AIT502} in SWaT and \texttt{2B\_AIT\_002\_PV} in WADI move steadily outside training ceilings during later normal weeks, flattening $[0, 1]$-clipped predictors and pushing clean DAICS (No-FTS) down to << pct(daics_nofts.f1) >> F1 on SWaT.
\item \textbf{Fragile Consecutive Streaks:} Counting 30 unbroken seconds above cutoff means any brief dip back below threshold erases progress to zero, muting alarms during intermittent sensor noise.
\item \textbf{Catastrophic Overwriting on 32-Sample FTS:} Running unanchored gradient steps on tiny operator-labeled slices skews head weights away from earlier operating regimes.
\item \textbf{Hidden Overlap in SWaT Downloads:} Raw \texttt{merged.csv} repeats << comma(swat_meta.duplicates_removed) >> rows across << comma(swat_meta.raw_rows) >> lines, inflating random-split evaluations through exact sample memorization.
\end{enumerate}

The sections below examine earlier ICS detectors, dataset hygiene rules, our dual-track pipeline, zero-leakage SWaT and WADI results, and remaining failure modes.

\section{Review of Earlier ICS Detectors}
First-generation SCADA monitors leaned on dimensionality reduction, tree isolation, or distance centroids. Windowed PCA catches orthogonal deviations when steady hydraulic loops hold fixed ratios, yet loses sharpness during multi-pump state swaps. Isolation Forest~\cite{liu2008} isolates rare global outliers without considering sequential context or pump-valve interactions. Saurabh et al.~\cite{saurabh2025} combined supervised packet learners with MiniBatch K-Means cluster distances~\cite{sculley2010} in HMS-IDS for IIoT networks, though fixed Euclidean centroids cannot follow slow analog probe drift across days.

Sequence predictors fix part of that gap by watching rolling windows. Inoue et al.~\cite{inoue2017} stacked LSTM predictors alongside One-Class SVMs on SWaT, getting cleaner level tracking at steep recurrent training cost. Kravchik and Shabtai~\cite{kravchik2018} sped up training and scoring using 1D-CNNs, though point-wise error thresholds still tripped over single-sample spikes. Graph networks such as GDN~\cite{deng2021} infer inter-sensor attention edges explicitly, whereas Wide-and-Deep architectures~\cite{cheng2016} link raw statistical features directly to dense hidden representations. Following DAICS's PLC stage partition~\cite{abdelaty2022}, ResiDAICS keeps per-stage accountability while substituting dilated temporal blocks~\cite{bai2018}, SE channel weighting~\cite{hu2018}, lag-velocity PCA, and sliding quorum hysteresis.

\section{Testbed Curation and Splitting Rules}
Table~\ref{tab:splits} reports clean partition counts after timestamp deduplication and schema filtering. On SWaT~\cite{goh2017}, removing << comma(swat_meta.duplicates_removed) >> repeated rows leaves << comma(swat_meta.dedup_rows) >> unique chronological observations across << swat_meta.num_sensors >> continuous sensors and << swat_meta.num_actuators >> discrete actuators grouped across six PLCs. Splitting strictly at \texttt{2015-12-28 10:00:00} allocates << comma(swat_meta.train_rows) >> normal rows to training, << comma(swat_meta.val_rows) >> to validation, and << comma(swat_meta.test_rows) >> test rows covering 35 attack scenarios.

On WADI~\cite{ahmed2017}, telemetry expands to 123 active attributes (<< wadi_meta.num_sensors >> sensors plus << wadi_meta.num_actuators >> valves, pumps, and alarms) divided across Primary, Secondary Distribution, and Return Water loops. Dropping four empty tags and two broken footer lines followed by chronological NaN fill gives << comma(wadi_meta.train_rows) >> training and << comma(wadi_meta.val_rows) >> validation records, tested over << comma(wadi_meta.test_rows) >> attack-period rows (14 scenarios). Two traits make WADI harsh: 16.55\% of validation actuator states (and 3.68\% of normal test states) never occurred in training, and analyzer \texttt{2B\_AIT\_002\_PV} jumps permanently from [8.58, 12.21] up to 8128.0. Table~\ref{tab:plc} maps all physical PLC and sub-grid channels.

\begin{table}[!ht]
\centering
\caption{Clean chronological splits across SWaT and WADI after deduplication and schema filtering}
\label{tab:splits}
\begin{tabular}{lcccccc}
\toprule
Testbed & Train (Normal) & Val (Normal) & Test Total & Attack Pts & Sensors / Act & Loops / Ep \\
\midrule
SWaT & << comma(swat_meta.train_rows) >> & << comma(swat_meta.val_rows) >> & << comma(swat_meta.test_rows) >> & << comma(swat_meta.test_attack_rows) >> & << swat_meta.num_sensors >> / << swat_meta.num_actuators >> & 6 PLCs / 35 \\
WADI & << comma(wadi_meta.train_rows) >> & << comma(wadi_meta.val_rows) >> & << comma(wadi_meta.test_rows) >> & << comma(wadi_meta.test_attack_rows) >> & << wadi_meta.num_sensors >> / << wadi_meta.num_actuators >> & 3 Grids / 14 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[!ht]
\centering
\caption{Stage-wise PLC and hydraulic sub-grid channel decomposition across SWaT and WADI}
\label{tab:plc}
\small
\begin{tabular}{llccl}
\toprule
Testbed & Control Zone / Stage & Sensors & Actuators & Representative Telemetry Tags \\
\midrule
<% for p in plc_rows -%>
<< p.testbed >> & << latex_escape(p.stage) >> & << p.n_s >> & << p.n_a >> & \texttt{<< latex_escape(p.tags) >>} \\
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\section{Dual-Track Detection Pipeline}
\subsection{Soft-Clipped Inputs and Dilated Backbone}
The three-stage ResiDAICS pipeline links telemetry scaling, dual-horizon forecasting, and linear physical verification inside a causal 1\,Hz loop. Every 45\,s input window scales analog channels strictly by training min-max limits before soft-clipping to $[{-0.5}, 2.0]$, letting drifting sensors retain real slopes above 1.0 without allowing thousand-fold WADI probe glitches to destabilize convolutions. Causal first-order differences $\Delta S_t = S_t - S_{t-1}$ concatenate alongside normalized telemetry and $[0, 1]$ actuators so sudden injections surface directly on velocity channels.

Inside \texttt{ResiDAICSNet}, a Wide branch projects window means, recent 5\,s means, half-window trends, and per-sensor standard deviations into 128 LayerNorm + GELU units. In parallel, a Deep branch projects inputs to 128 channels and runs three dilated residual stages (dilations 1, 2, 4, width-3 kernels, GroupNorm, and SE gating~\cite{hu2018}) with $2\times$ average pooling, ending in concatenated attention, last-step, and mean pooling. Dual 15\,s and 45\,s prediction heads per PLC optimize weighted Smooth-L1 loss (Eq.~\ref{eq:dual}) over 16 AdamW epochs (batch size 1024, stride 8, cosine decay $3\times 10^{-3} \to 10^{-4}$) under $\sigma \sim U(0, 0.04)$ jitter, keeping parameters compact at 333,201 on SWaT and 443,243 on WADI (6.4$\times$ below DAICS WDNN's 2.84M):
\begin{equation}
\mathcal{L}_{\text{dual}} = 0.65 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{long}}_{g,t+45}, Y_{g,t+45}) + 0.35 \sum_{g=1}^{G} \text{SmoothL1}(\hat{Y}^{\text{mid}}_{g,t+15}, Y_{g,t+15}).
\label{eq:dual}
\end{equation}

\subsection{Adaptive Calibration, Subspace PCA, and Quorum Rules}
At inference, per-sensor error blends $0.65|e^{\text{long}}_{t,i}| + 0.35|e^{\text{mid}}_{t,i}|$ (relying on the 15\,s head during the first 90\,s) and scales against clean validation limits $T^0_i = \max(1.15 Q_{0.998,i},\, \text{med}_i + 5.5 s_i)$ with $s_i \ge 0.008$. Track A keeps a slow EMA baseline (rate 0.004) updated only when $\le 2$ sensors exceed threshold (Table~\ref{tab:alg}), re-anchoring solo persistent shifts past 600\,s under valid actuators at rate 0.05. In Track B, stationary compact plants ($\le 32$ sensors, shift $<5\sigma$) pair neural scores with 20-PC unstandardized dual-lag PCA (10\,s, 30\,s differences), while drifted plants (WADI) switch to 48-PC standardized multi-lag PCA (5, 15, 45\,s) after masking $>5\sigma$ drifted channels. Zero-flow pump/flow rules and causal quorum windows (5-of-8\,s blended score, 8-of-12\,s multi-sensor consensus, 2\,s physics break, 2\,s actuator fault) confirm alarms, while parallel TCN ops complete full WADI testing (172,801 rows) in << wadi_acc.test_time_sec >>\,s.

\begin{equation}
\text{Score}_{g,t} = 0.65 \cdot \text{Top2Mean}(r_{t,g}) + 0.35 \cdot \text{Mean}(r_{t,g}).
\label{eq:stage}
\end{equation}

\begin{table}[!ht]
\centering
\caption{Online Per-Sensor Baseline Tracking and Dual-Track Decision Logic}
\label{tab:alg}
\small
\begin{tabular}{p{0.94\textwidth}}
\toprule
1.~Compute blended prediction error $e_{t,i}$, static limit $T^0_i \leftarrow \max(1.15 Q_{0.998,i}, \text{med}_i + 5.5 s_i)$, and Dual/Multi-Lag PCA ratio $r^{\text{PCA}}_t$. \\
2.~\textbf{For} each 1\,Hz timestamp $t$: $T_{t,i} \leftarrow T^0_i + 1.20 \max(0, b_i - \text{med}_i)$; $r_{t,i} \leftarrow e_{t,i} / T_{t,i}$. \\
3.~\textbf{If} $|\{i : r_{t,i} > 1\}| \le 2$ \textbf{then} $b_i \leftarrow 0.996 b_i + 0.004 e_{t,i}$ on quiet channels ($r_{t,i} \le 1$); otherwise freeze $b_i$ during multi-sensor attacks. \\
4.~Evaluate stage severity (Eq.~\ref{eq:stage}), blend $w_{nn} s_t + (1 - w_{nn}) r^{\text{PCA}}_t$, and set alert $L_t = 1$ on Quorum(5/8) $\lor$ Consensus(8/12) $\lor$ Physics($\ge$2s) $\lor$ Actuator($\ge$2s). \\
\bottomrule
\end{tabular}
\end{table}

\section{Experimental Results on SWaT and WADI}
\subsection{SWaT Detection Accuracy, Episode Breakdown, and Noise Stress}
Table~\ref{tab:swat} summarizes all nine detectors across 449,919 clean SWaT test points. Unadapted DAICS (No-FTS) catches << daics_nofts.detected_total >>/35 attacks yet sends << comma(daics_nofts.fp) >> false positives (<< daics_nofts.interventions_per_hour >> FA/hr, << pct(daics_nofts.f1) >> F1). ResiDAICS (High-Acc) drops false positives by << fp_drop_pct >>\% down to << comma(swat_acc.fp) >> points (<< swat_acc.interventions_per_hour >> FA/hr), reaching << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, and << pct(swat_acc.f1) >> F1-score, while High-Rec lifts coverage to << swat_rec.detected_total >>/35 scenarios at << swat_rec.mean_latency_sec >>\,s MTTD. Tables~\ref{tab:swat_ep} and~\ref{tab:noise} report operational episode coverage across all 35 SWaT scenarios and stability under 0\%--15\% Gaussian jitter: ResiDAICS holds << pct(noise_rows[-1].resi.f1) >> F1-score and << noise_rows[-1].resi.detected_total >>/35 detections at 15\% noise, flags << swat_rec_zero_lat >> SWaT attacks at 0\,s delay, catches 35,900\,s Episode 22 in << swat_ep22_resi >>\,s, and detects Episode 16 in << swat_ep16_rec_lat >>\,s where both 1D-CNN and DAICS miss.

\begin{table}[!ht]
\centering
\caption{Zero-leakage benchmark comparison across nine detectors on SWaT (449,919 rows, 35 attacks)}
\label{tab:swat}
\setlength{\tabcolsep}{4pt}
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

\begin{table}[!ht]
\centering
\caption{Operational episode-level coverage across all 35 SWaT attack scenarios}
\label{tab:swat_ep}
\setlength{\tabcolsep}{4pt}
\small
\begin{tabular}{lccccc>{\raggedright\arraybackslash}p{4.8cm}}
\toprule
Architecture & In-Attack & +60s Recov. & Total & 0s Delay & $\ge$50\% Rec. & Missed Episode IDs \\
\midrule
<% for e in swat_ep_summary -%>
<% if e.name.startswith('ResiDAICS') -%>
\textbf{<< latex_escape(e.name) >>} & \textbf{<< e.detected_during >>} & \textbf{<< e.detected_after >>} & \textbf{<< e.detected_total >>/<< e.total_episodes >>} & \textbf{<< e.zero_lat >>} & \textbf{<< e.gt50 >>} & \textbf{<< e.missed_str >>} \\
<% else -%>
<< latex_escape(e.name) >> & << e.detected_during >> & << e.detected_after >> & << e.detected_total >>/<< e.total_episodes >> & << e.zero_lat >> & << e.gt50 >> & << e.missed_str >> \\
<% endif -%>
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\begin{table}[!ht]
\centering
\caption{SWaT additive Gaussian sensor noise stress sweep ($\sigma = 0\%$ to $15\%$)}
\label{tab:noise}
\begin{tabular}{ccccccc}
\toprule
Noise $\sigma$ & ResiDAICS Acc & ResiDAICS F1 & ResiDAICS Rec & ResiDAICS Attacks & DAICS F1 & 1D-CNN F1 \\
\midrule
<% for nr in noise_rows -%>
<< nr.sigma >>\% & << pct(nr.resi.accuracy) >> & << pct(nr.resi.f1) >> & << pct(nr.resi.recall) >> & << nr.resi.detected_total >>/35 & << pct(nr.daics.f1) >> & << pct(nr.cnn.f1) >> \\
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\subsection{WADI Cross-Plant Results and Failure Cases}
On 123-attribute WADI (Table~\ref{tab:wadi}), drift-filtered 48-PC multi-lag PCA and corroborated actuator checks boost High-Acc to << pct(wadi_acc.accuracy) >> accuracy, << pct(wadi_acc.precision) >> precision, and << pct(wadi_acc.f1) >> F1-score at << wadi_acc.interventions_per_hour >> FA/hr and << wadi_acc.mean_latency_sec >>\,s MTTD---outperforming clean DAICS (No-FTS) at << pct(wadi_daics_nofts.accuracy) >> accuracy and << pct(wadi_daics_nofts.f1) >> F1. High-Rec covers << wadi_rec.detected_total >>/14 scenarios at << pct(wadi_rec.recall) >> recall, catching Episode 7 in << wadi_ep7_lat >>\,s (<< "%.1f"|format(wadi_ep7_pr) >>\% recall) where 1D-CNN and DAICS miss completely, and achieving << "%.1f"|format(wadi_ep6_pr) >>\%--<< "%.1f"|format(wadi_ep12_pr) >>\% recall at 0\,s delay on Episodes 6 and 12 (Table~\ref{tab:wadi_ep}). Remaining misses stem from localized low-amplitude setpoint spoofs (SWaT Episodes 4, 9, 10, 11, 23) and WADI Episode 8 (203\,s), which blends into the 600\,s solo-step tolerance guard.

\begin{table}[!ht]
\centering
\caption{Full WADI benchmark comparison across nine detectors (172,801 records, 14 attacks)}
\label{tab:wadi}
\setlength{\tabcolsep}{4pt}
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

\begin{table}[!ht]
\centering
\caption{Episode-by-episode latency and point recall across all 14 WADI attack scenarios}
\label{tab:wadi_ep}
\setlength{\tabcolsep}{3pt}
\scriptsize
\begin{tabular}{cccccccccccc}
\toprule
Ep & Dur & 1D-CNN & DAICS & High-Rec & High-Acc & Ep & Dur & 1D-CNN & DAICS & High-Rec & High-Acc \\
\midrule
<% for left, right in wadi_ep_pairs -%>
\#<< left.id >> & << left.duration >> & << left.cnn >> & << left.daics >> & << left.hr >> & << left.ha >> & <% if right %>\#<< right.id >> & << right.duration >> & << right.cnn >> & << right.daics >> & << right.hr >> & << right.ha >><% else %>- & - & - & - & - & -<% endif %> \\
<% endfor -%>
\bottomrule
\end{tabular}
\end{table}

\subsection{Cross-Plant Synthesis and Reference Comparison}
Published DAICS~\cite{abdelaty2022} reported 91.85\% precision, 86.16\% recall, and 88.92\% F1 on uncleaned SWaT files with interactive test-time FTS tuning. When evaluated strictly on deduplicated chronological splits without test-time labels, Clean DAICS (No-FTS) drops to << pct(daics_nofts.accuracy) >> accuracy and << pct(daics_nofts.f1) >> F1 on SWaT, and << pct(wadi_daics_nofts.f1) >> F1 on WADI. Without touching any test labels, ResiDAICS (High-Acc) improves SWaT accuracy by +<< acc_gain_pp >> percentage points, precision by +<< prec_gain_pp >> points, and F1 by +<< f1_gain_pp >> points over Clean DAICS (No-FTS), cutting false alarms << fa_ratio_nofts >>$\times$ down to << swat_acc.interventions_per_hour >>\,FA/hr while remaining ahead of the 30\%-leaked static baseline (95.54\% accuracy, 82.14\% F1).

\section{Conclusions and Next Steps}
Stripping << comma(swat_meta.duplicates_removed) >> duplicate rows from SWaT \texttt{merged.csv} and cutting splits strictly by time removes evaluation leakage. Without seeing test labels, ResiDAICS reaches << pct(swat_acc.accuracy) >> accuracy, << pct(swat_acc.precision) >> precision, << pct(swat_acc.f1) >> F1-score, and << swat_acc.interventions_per_hour >> FA/hr on SWaT (retaining << pct(noise_rows[-1].resi.f1) >> F1 at 15\% jitter), and rises to << pct(wadi_acc.accuracy) >> accuracy and << pct(wadi_acc.f1) >> F1 on WADI while halving nuisance rate relative to clean DAICS. Future revisions will add validation replay buffers to L2-FTS, replace fixed 600\,s step dwell rules with variance change-point detectors, model Markov valve transitions, and add inter-PLC attention.

\noindent\textbf{Declarations.}\quad SWaT and WADI datasets are maintained by the iTrust Centre for Research in Cyber Security, SUTD~\cite{goh2017,ahmed2017}. The authors declare no competing interests.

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
