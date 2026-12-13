"""
Generates 100% original, publication-grade (300 DPI) architecture diagrams, flowcharts,
and empirical evaluation figures for the IEEE Two-Column Paper, Springer One-Column Paper,
and Project Evaluation Report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def _box(ax, x, y, w, h, title, subtitle="", fc="#ffffff", ec="#111111", tc="#000000", lw=1.3, fs=8.5):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(p)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=fs - 1.3, color="#333333", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#111111", lw=1.3, ls="-"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=lw, linestyle=ls, shrinkA=2, shrinkB=2),
        zorder=5
    )


def draw_architecture_diagram():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.2, 5.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background stage containers (monochrome)
    ax.add_patch(FancyBboxPatch((0.01, 0.07), 0.175, 0.85, boxstyle="round,pad=0.006", fc="#fafafa", ec="#555555", lw=1.1, ls="--"))
    ax.text(0.0975, 0.945, "1. Telemetry Ingestion", ha="center", fontsize=9, fontweight="bold", color="#111111")

    ax.add_patch(FancyBboxPatch((0.205, 0.07), 0.35, 0.85, boxstyle="round,pad=0.006", fc="#fafafa", ec="#555555", lw=1.1, ls="--"))
    ax.text(0.38, 0.945, "2. MS-AT-WDNN Dual-Task Engine", ha="center", fontsize=9, fontweight="bold", color="#111111")

    ax.add_patch(FancyBboxPatch((0.575, 0.07), 0.415, 0.85, boxstyle="round,pad=0.006", fc="#fafafa", ec="#555555", lw=1.1, ls="--"))
    ax.text(0.7825, 0.945, "3. Conformal Scoring, Hysteresis & Guard", ha="center", fontsize=9, fontweight="bold", color="#111111")

    # Column 1: Inputs
    _box(ax, 0.022, 0.65, 0.15, 0.20, "SWaT / WADI PLCs", "24 Sensors + 20 Actuators\n(Deduplicated 1 Hz)", fc="#ffffff", ec="#111111")
    _box(ax, 0.022, 0.37, 0.15, 0.19, "Velocity & Scaling", r"$\Delta X_t$ + Soft-Clip" + "\n[-0.5, 2.0] Norm", fc="#ffffff", ec="#111111")
    _box(ax, 0.022, 0.11, 0.15, 0.17, "Discrete Actuators", r"20-Tuple State $v_t$" + "\n& Flow Coupling", fc="#f4f4f5", ec="#222222")

    _arrow(ax, 0.097, 0.646, 0.097, 0.564)

    # Column 2: Dual Branch Network
    _box(ax, 0.22, 0.65, 0.145, 0.20, "Wide Branch", "Linear Cross-Feature\nMean + Trend + Std", fc="#ffffff", ec="#111111")
    _box(ax, 0.22, 0.35, 0.145, 0.22, "Multi-Scale Deep", "3-Stage Dilated TCN\n+ SE + Temporal Attn", fc="#ffffff", ec="#111111")
    _box(ax, 0.40, 0.51, 0.14, 0.20, "Gated Fusion", "Concat + LayerNorm\n+ GELU (d=128)", fc="#e5e7eb", ec="#111111")
    _box(ax, 0.40, 0.20, 0.14, 0.22, "G=6 PLC Heads", "Dual-Horizon Forecast\n(H=15s & H=45s)", fc="#ffffff", ec="#111111")

    _arrow(ax, 0.176, 0.49, 0.216, 0.74)
    _arrow(ax, 0.176, 0.44, 0.216, 0.46)
    _arrow(ax, 0.369, 0.74, 0.396, 0.64)
    _arrow(ax, 0.369, 0.46, 0.396, 0.58)
    _arrow(ax, 0.47, 0.506, 0.47, 0.424)

    # Column 3: Scoring, Adaptive Threshold, Actuator Guard
    _box(ax, 0.59, 0.65, 0.165, 0.20, "Per-Sensor Drift", "Val Median / IQR\nAttack-Gated EMA", fc="#ffffff", ec="#111111")
    _box(ax, 0.59, 0.37, 0.165, 0.20, "Subspace Lag PCA", "Dual/Multi-Lag PCA\n+ Neural & Physics", fc="#ffffff", ec="#111111")
    _box(ax, 0.59, 0.11, 0.165, 0.18, "Actuator DB Guard", r"Debounced Tuple $A$" + "\n" + r"($\geq 2$s Sustained)", fc="#f4f4f5", ec="#222222")

    _box(ax, 0.805, 0.46, 0.17, 0.27, "Causal Quorum", "5/8s Sliding Quorum\n+ 2-Sensor Consensus\n" + r"$\rightarrow$ Alert $L_t \in \{0,1\}$", fc="#e5e7eb", ec="#000000", lw=1.7, tc="#000000")
    _box(ax, 0.805, 0.12, 0.17, 0.22, "Few-Time-Steps", "L2-Anchored Head\nFine-Tune & DB A\nUpdate (<50 ms)", fc="#f4f4f5", ec="#333333", tc="#000000")

    _arrow(ax, 0.544, 0.33, 0.586, 0.74)
    _arrow(ax, 0.176, 0.195, 0.586, 0.195, color="#333333")
    _arrow(ax, 0.6725, 0.646, 0.6725, 0.574)
    _arrow(ax, 0.759, 0.74, 0.801, 0.63)
    _arrow(ax, 0.759, 0.47, 0.801, 0.57)
    _arrow(ax, 0.759, 0.20, 0.801, 0.50, color="#333333")
    _arrow(ax, 0.89, 0.456, 0.89, 0.344, color="#333333")
    ax.plot([0.801, 0.77, 0.77, 0.51, 0.51], [0.16, 0.16, 0.045, 0.045, 0.195], color="#333333", lw=1.3, ls="--", zorder=5)
    _arrow(ax, 0.51, 0.18, 0.51, 0.20, color="#333333", ls="--")

    ax.set_title("ResiDAICS: Resilient Multi-Scale Dual-Task Architecture for Industrial Control Systems", fontsize=11, fontweight="bold", pad=8)
    plt.tight_layout()
    out = FIG_DIR / "fig1_system_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def draw_methodology_flowchart():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.8, 5.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.33, 0.86, 0.34, 0.10, "Incoming 1-Hz PLC Telemetry Window", r"$W_{in}=45$s (24 Sensors + 20 Actuators)", fc="#f4f4f5", ec="#111111")
    _box(ax, 0.04, 0.63, 0.39, 0.14, "Track A: Dual-Horizon MS-AT-WDNN", r"Forecast $H=15$s & $H=45$s Residuals" + "\nPer-Sensor Val Median/IQR + Attack-Gated EMA", fc="#ffffff", ec="#111111")
    _box(ax, 0.57, 0.63, 0.39, 0.14, "Track B: Subspace & Physics Guard", r"Dual/Multi-Lag PCA & Flow Invariants" + "\n" + r"+ Actuator Policy Guard ($v_t \in A$)", fc="#ffffff", ec="#111111")

    _box(ax, 0.04, 0.41, 0.39, 0.13, "Neural + Subspace Score Fusion", r"$\mathrm{Blend}_t = (1-w_p)\max_i r_{t,i} + w_p r^{\mathrm{PCA}}_t$" + "\nCross-Sensor Consensus & Sustained Gate", fc="#ffffff", ec="#111111")
    _box(ax, 0.04, 0.19, 0.39, 0.13, "Causal Sliding-Window Quorum", r"5/8s Blend Quorum OR 8/12s Consensus" + "\nZero Hangover Tail After Attack Ends", fc="#e5e7eb", ec="#000000", lw=1.6)

    _box(ax, 0.57, 0.30, 0.39, 0.16, "Logical OR Fusion & Attribution", r"$L_t = 1$ if Sensor Quorum OR Actuator Alert" + "\nEmit PLC Stage + Top Sensor Z-Scores", fc="#e5e7eb", ec="#000000", lw=1.6)
    _box(ax, 0.57, 0.06, 0.39, 0.15, "False Alarm? -> L2-Anchored FTS", r"Operator Marks Normal: Add $v_t$ to $A$ &" + "\nFine-Tune Head g with Proximal Anchor", fc="#f4f4f5", ec="#333333")

    _arrow(ax, 0.45, 0.856, 0.235, 0.774)
    _arrow(ax, 0.55, 0.856, 0.765, 0.774)
    _arrow(ax, 0.235, 0.626, 0.235, 0.544)
    _arrow(ax, 0.235, 0.406, 0.235, 0.324)
    _arrow(ax, 0.434, 0.255, 0.566, 0.36)
    _arrow(ax, 0.765, 0.626, 0.765, 0.464)
    _arrow(ax, 0.765, 0.296, 0.765, 0.214)
    _arrow(ax, 0.566, 0.135, 0.434, 0.47, ls="--", color="#333333")

    ax.set_title("ResiDAICS Dual-Track Detection, Localization, and Online Adaptation Flowchart", fontsize=11, fontweight="bold", pad=8)
    plt.tight_layout()
    out = FIG_DIR / "fig2_methodology_flowchart.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def draw_evaluation_figures():
    res_path = ARTIFACTS_DIR / "benchmark_results.json"
    if not res_path.exists():
        print("benchmark_results.json not ready yet; skipping eval figures.")
        return

    with open(res_path) as f:
        data = json.load(f)

    from data_pipeline import load_cached_data
    meta, npz = load_cached_data()

    models = data["models"]
    # Monochrome/hatched palette helper for grouped 4-metric bar charts
    bar_styles = [
        ("Accuracy (%)", "#18181b", ""),
        ("Precision (%)", "#71717a", "///"),
        ("Recall (%)", "#d4d4d8", "..."),
        ("F1-Score (%)", "#ffffff", "xxx"),
    ]

    # Fig 3: Model comparison grouped bars (Monochrome)
    order = ["Windowed-PCA", "IsolationForest", "KMeans-IDS", "Autoencoder", "1D-CNN", "DAICS (No-FTS)", "DAICS (FTS)", "ResiDAICS (High-Rec)", "ResiDAICS (High-Acc)"]
    names = [m for m in order if m in models]
    acc = [models[m]["accuracy"] * 100 for m in names]
    prec = [models[m]["precision"] * 100 for m in names]
    rec = [models[m]["recall"] * 100 for m in names]
    f1 = [models[m]["f1"] * 100 for m in names]

    x = np.arange(len(names))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=300)
    for idx_s, (vals, (lbl, col, hatch)) in enumerate(zip([acc, prec, rec, f1], bar_styles)):
        offset = (-1.5 + idx_s) * w
        ax.bar(x + offset, vals, w, label=lbl, color=col, edgecolor="#111111", linewidth=0.75, hatch=hatch)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Benchmark Evaluation on Full SWaT Test Set (449,919 Records, 35 Attack Episodes)", fontweight="bold")
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6)
    ax.legend(ncol=4, loc="upper left", fontsize=8.5, frameon=True, edgecolor="#333333")
    for i, v in enumerate(f1):
        ax.text(x[i] + 1.5 * w, v + 1.4, f"{v:.1f}", ha="center", fontsize=7, fontweight="bold", color="#000000")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Confusion matrices (Grayscale)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300)
    for ax, key, title in [
        (axes[0], "DAICS (FTS)", "Baseline DAICS (FTS)"),
        (axes[1], "ResiDAICS (High-Acc)", "Proposed ResiDAICS (High-Acc)"),
    ]:
        m = models[key]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm_norm, cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Attack"], fontsize=9)
        ax.set_yticklabels(["True Normal", "True Attack"], fontsize=9)
        ax.set_title(f"{title}\nAcc={m['accuracy']*100:.2f}% | Prec={m['precision']*100:.2f}% | Rec={m['recall']*100:.2f}% | F1={m['f1']*100:.2f}%", fontsize=8.8, fontweight="bold")
        for r in range(2):
            for c in range(2):
                col = "white" if cm_norm[r, c] > 0.55 else "#000000"
                ax.text(c, r, f"{cm[r,c]:,}\n({cm_norm[r,c]*100:.2f}%)", ha="center", va="center", color=col, fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Additive Gaussian Noise Stress Test (Monochrome line styles)
    ns = data["noise_stress"]
    levels = ns["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    for ax, metric, ylabel, title in [
        (axes[0], "f1", "F1-Score", "(a) F1-Score vs. Gaussian Noise Level"),
        (axes[1], "recall", "Recall (Detection Rate)", "(b) Recall vs. Gaussian Noise Level"),
    ]:
        for model_key, color, marker, ls in [
            ("ResiDAICS", "#000000", "o", "-"),
            ("DAICS", "#52525b", "s", "--"),
            ("1D-CNN", "#71717a", "^", ":"),
        ]:
            vals = [pt[metric] for pt in ns[model_key]]
            ax.plot(levels, vals, marker=marker, linestyle=ls, lw=2.0, markersize=5.5, color=color, label=model_key)
        ax.set_xlabel("Additive Gaussian Noise σ (% of Sensor Std)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(color="#cccccc", linestyle="--", linewidth=0.6)
        ax.legend(fontsize=8.5, frameon=True, edgecolor="#333333")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_noise_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Domain Shift Analysis on AIT402 & AIT502 (Monochrome hatched)
    sens_cols = meta["sensor_cols"]
    s_tr = npz["X_sens_tr_raw"]
    s_te_norm = npz["X_sens_te_raw"][npz["y_test"] == 0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    for ax, s_name, unit in [(axes[0], "AIT402", "mV"), (axes[1], "AIT502", "mV")]:
        idx = sens_cols.index(s_name)
        v_tr = s_tr[:, idx]
        v_te = s_te_norm[:, idx]
        lo = min(v_tr.min(), v_te.min())
        hi = max(v_tr.max(), v_te.max())
        bins = np.linspace(lo, hi, 40)
        ax.hist(v_tr, bins=bins, density=True, color="#d4d4d8", edgecolor="#3f3f46", hatch="///", alpha=0.8, label="Training Set (Normal)")
        ax.hist(v_te, bins=bins, density=True, color="#27272a", edgecolor="#000000", alpha=0.45, label="Test Set (Normal)")
        ax.set_title(f"Domain Shift on Sensor {s_name}", fontweight="bold", fontsize=10)
        ax.set_xlabel(f"Sensor Value ({unit})")
        ax.set_ylabel("Probability Density")
        ax.grid(color="#cccccc", linestyle="--", linewidth=0.6)
        ax.legend(fontsize=8.5, frameon=True, edgecolor="#333333")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_domain_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 7: Per-Episode Point Recall Comparison (Monochrome)
    r_eps = models["ResiDAICS (High-Rec)"]["episode_details"]
    d_eps = models["DAICS (FTS)"]["episode_details"]
    ep_ids = [e["id"] for e in r_eps]
    r_rec = [e["point_recall"] * 100 for e in r_eps]
    d_rec = [e["point_recall"] * 100 for e in d_eps]

    fig, ax = plt.subplots(figsize=(12.0, 4.0), dpi=300)
    ex = np.arange(len(ep_ids))
    ax.bar(ex - 0.18, d_rec, 0.36, label="DAICS (FTS) Episode Recall %", color="#d4d4d8", edgecolor="#111111", linewidth=0.6, hatch="///")
    ax.bar(ex + 0.18, r_rec, 0.36, label="ResiDAICS (High-Rec) Episode Recall %", color="#18181b", edgecolor="#000000", linewidth=0.6)
    ax.set_xticks(ex)
    ax.set_xticklabels([f"#{i}" for i in ep_ids], fontsize=7.5)
    ax.set_xlabel("SWaT Attack Episode ID")
    ax.set_ylabel("Point-Wise Recall (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Per-Episode Detection Recall Across All 35 SWaT Attack Scenarios", fontweight="bold")
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6)
    ax.legend(fontsize=8.5, frameon=True, edgecolor="#333333")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_episode_detection.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated all SWaT evaluation figures in", FIG_DIR)

    # Fig 8: WADI comparison (Monochrome)
    wadi_res_path = ARTIFACTS_DIR / "wadi_benchmark_results.json"
    if wadi_res_path.exists():
        with open(wadi_res_path) as f:
            w_data = json.load(f)
        w_models = w_data["models"]
        wadi_order = ["Windowed-PCA", "IsolationForest", "KMeans-IDS", "Autoencoder", "1D-CNN", "DAICS (No-FTS)", "DAICS (FTS)", "ResiDAICS (High-Rec)", "ResiDAICS (High-Acc)", "ResiDAICS (Auto)", "ResiDAICS (FTS)"]
        w_names = [m for m in wadi_order if m in w_models]
        w_acc = [w_models[m]["accuracy"] * 100 for m in w_names]
        w_prec = [w_models[m]["precision"] * 100 for m in w_names]
        w_rec = [w_models[m]["recall"] * 100 for m in w_names]
        w_f1 = [w_models[m]["f1"] * 100 for m in w_names]

        wx = np.arange(len(w_names))
        fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=300)
        for idx_s, (vals, (lbl, col, hatch)) in enumerate(zip([w_acc, w_prec, w_rec, w_f1], bar_styles)):
            offset = (-1.5 + idx_s) * w
            ax.bar(wx + offset, vals, w, label=lbl, color=col, edgecolor="#111111", linewidth=0.75, hatch=hatch)
        ax.set_xticks(wx)
        ax.set_xticklabels(w_names, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Benchmark Evaluation on Full WADI Test Set (172,801 Records, 123 Attributes, 14 Attacks)", fontweight="bold")
        ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6)
        ax.legend(ncol=4, loc="upper left", fontsize=8.5, frameon=True, edgecolor="#333333")
        for i, v in enumerate(w_f1):
            ax.text(wx[i] + 1.5 * w, v + 1.4, f"{v:.1f}", ha="center", fontsize=7, fontweight="bold", color="#000000")
        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig8_wadi_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Generated WADI evaluation figure in", FIG_DIR)

    # Fig 9: Dedicated Head-to-Head Monochrome Comparison (Ours vs Original/Published DAICS)
    comp_names = [
        "Static DAICS-Net\n(30% Leaked)",
        "Published DAICS\n(Paper [3])",
        "Clean DAICS\n(No-FTS)",
        "Clean DAICS\n(FTS)",
        "ResiDAICS\n(High-Rec)",
        "ResiDAICS\n(High-Acc)",
    ]
    comp_acc = [95.54, 0.0, models["DAICS (No-FTS)"]["accuracy"] * 100, models["DAICS (FTS)"]["accuracy"] * 100, models["ResiDAICS (High-Rec)"]["accuracy"] * 100, models["ResiDAICS (High-Acc)"]["accuracy"] * 100]
    comp_prec = [99.37, 91.85, models["DAICS (No-FTS)"]["precision"] * 100, models["DAICS (FTS)"]["precision"] * 100, models["ResiDAICS (High-Rec)"]["precision"] * 100, models["ResiDAICS (High-Acc)"]["precision"] * 100]
    comp_rec = [70.00, 86.16, models["DAICS (No-FTS)"]["recall"] * 100, models["DAICS (FTS)"]["recall"] * 100, models["ResiDAICS (High-Rec)"]["recall"] * 100, models["ResiDAICS (High-Acc)"]["recall"] * 100]
    comp_f1 = [82.14, 88.92, models["DAICS (No-FTS)"]["f1"] * 100, models["DAICS (FTS)"]["f1"] * 100, models["ResiDAICS (High-Rec)"]["f1"] * 100, models["ResiDAICS (High-Acc)"]["f1"] * 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})
    cx = np.arange(len(comp_names))
    cw = 0.20
    for idx_s, (vals, (lbl, col, hatch)) in enumerate(zip([comp_acc, comp_prec, comp_rec, comp_f1], bar_styles)):
        offset = (-1.5 + idx_s) * cw
        bars = ax1.bar(cx + offset, vals, cw, label=lbl, color=col, edgecolor="#111111", linewidth=0.75, hatch=hatch)
        for bi, val in enumerate(vals):
            if val > 0:
                ax1.text(cx[bi] + offset, val + 1.2, f"{val:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", rotation=90)
    ax1.text(1 - 1.5 * cw, 4.0, "N/A", ha="center", va="bottom", fontsize=6.5, fontweight="bold", rotation=90, color="#333333")
    ax1.set_xticks(cx)
    ax1.set_xticklabels(comp_names, fontsize=7.6)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) SWaT: Original / Clean DAICS vs. ResiDAICS", fontweight="bold", fontsize=9.8)
    ax1.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6)
    ax1.legend(ncol=2, loc="upper right", fontsize=7.4, frameon=True, edgecolor="#333333")

    fa_names = ["Published\nDAICS [3]", "Clean DAICS\n(No-FTS)", "Clean DAICS\n(FTS)", "ResiDAICS\n(High-Rec)", "ResiDAICS\n(High-Acc)"]
    fa_vals = [
        6.60,
        models["DAICS (No-FTS)"]["interventions_per_hour"],
        models["DAICS (FTS)"]["interventions_per_hour"],
        models["ResiDAICS (High-Rec)"]["interventions_per_hour"],
        models["ResiDAICS (High-Acc)"]["interventions_per_hour"],
    ]
    fa_cols = ["#d4d4d8", "#a1a1aa", "#71717a", "#3f3f46", "#18181b"]
    fa_hatches = ["///", "...", "xxx", "", ""]
    fx = np.arange(len(fa_names))
    for i, (val, col, ht) in enumerate(zip(fa_vals, fa_cols, fa_hatches)):
        ax2.bar(fx[i], val, 0.56, color=col, edgecolor="#000000", linewidth=0.8, hatch=ht)
        ax2.text(fx[i], val + 0.16, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(fx)
    ax2.set_xticklabels(fa_names, fontsize=7.6)
    ax2.set_ylim(0, 7.6)
    ax2.set_ylabel("False Alarms / Hour (Lower is Better)")
    ax2.set_title("(b) False Alarm Rate on SWaT", fontweight="bold", fontsize=9.8)
    ax2.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig9_ours_vs_original.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig9_ours_vs_original.png in", FIG_DIR)


if __name__ == "__main__":
    draw_architecture_diagram()
    draw_methodology_flowchart()
    draw_evaluation_figures()
