"""
Evaluation metrics for ICS anomaly detection (point-level and episode-level).
Aligned with DAICS (Abdelaty et al., IEEE TETC 2022) Section VII-B & C,
extended with Accuracy, Specificity, FPR, PR-AUC, ROC-AUC, MTTD, and False Alarm Rate.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    episodes: List[Dict],
    scores: np.ndarray | None = None,
    sample_rate_hz: float = 1.0,
) -> Dict:
    """Compute comprehensive point-level and attack-episode-level detection metrics."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc = None
    pr_auc = None
    if scores is not None and len(np.unique(y_true)) == 2:
        clean_scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=0.0)
        roc_auc = float(roc_auc_score(y_true, clean_scores))
        pr_auc = float(average_precision_score(y_true, clean_scores))

    # Episode-level evaluation
    detected_during = 0
    detected_after = 0
    missed_episodes = []
    latencies = []
    episode_details = []

    for ep in episodes:
        s, e = ep["start_idx"], ep["end_idx"]
        seg_pred = y_pred[s : e + 1]
        pos_offsets = np.where(seg_pred == 1)[0]
        if len(pos_offsets) > 0:
            detected_during += 1
            first_hit = int(pos_offsets[0])
            latencies.append(first_hit / sample_rate_hz)
            ep_rec = float(seg_pred.mean())
            status = "detected"
        else:
            # Check up to 60s post-attack window for delayed detection (as in DAICS Table 5)
            post_end = min(len(y_pred), e + 61)
            post_hits = np.where(y_pred[e + 1 : post_end] == 1)[0]
            if len(post_hits) > 0:
                detected_after += 1
                first_hit = int((e - s + 1) + post_hits[0])
                ep_rec = 0.0
                status = "detected_after"
            else:
                missed_episodes.append(ep["id"])
                first_hit = None
                ep_rec = 0.0
                status = "missed"

        episode_details.append(
            {
                "id": ep["id"],
                "duration_sec": ep["duration_sec"],
                "status": status,
                "latency_sec": first_hit,
                "point_recall": round(ep_rec, 4),
            }
        )

    # Count false-alarm contiguous episodes on ground-truth normal periods
    fa_mask = (y_pred == 1) & (y_true == 0)
    fa_starts = np.where((fa_mask[1:] == 1) & (fa_mask[:-1] == 0))[0] + 1
    if len(fa_mask) > 0 and fa_mask[0]:
        fa_starts = np.r_[0, fa_starts]
    normal_hours = float((y_true == 0).sum()) / (3600.0 * sample_rate_hz)
    fa_episodes = int(len(fa_starts))
    interventions_per_hour = float(fa_episodes / normal_hours) if normal_hours > 0 else 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "specificity": round(spec, 4),
        "fpr": round(fpr, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "total_episodes": len(episodes),
        "detected_during": detected_during,
        "detected_after": detected_after,
        "detected_total": detected_during + detected_after,
        "missed_episodes": missed_episodes,
        "mean_latency_sec": round(float(np.mean(latencies)), 2) if latencies else None,
        "false_alarm_episodes": fa_episodes,
        "interventions_per_hour": round(interventions_per_hour, 2),
        "episode_details": episode_details,
    }
