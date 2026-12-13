"""
End-to-end training and evaluation on the WADI (Water Distribution) testbed
(69 sensors + 54 actuators across 3 sub-processes, 14 attack episodes)
for Classical Baselines, Autoencoder, 1D-CNN, DAICS (No-FTS & FTS), and ResiDAICS v2 (Auto & FTS).
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict

import joblib
import numpy as np
import torch

from data_pipeline import ARTIFACTS_DIR
from metrics import compute_all_metrics
from train_and_eval import (
    SEED,
    compute_pca_lag_ratio,
    detect_daics,
    detect_residaics,
    determine_actuator_policy,
    fit_multilag_pca_model,
    fit_physics_invariants,
    infer_daics_mse,
    infer_pointwise_cnn,
    infer_residaics_sensor_errors,
    run_classical_baselines,
    score_baseline_ae,
    simulate_daics_fts,
    train_baseline_ae,
    train_baseline_cnn,
    train_daics,
    train_residaics,
)
from wadi_support import WADI_PLC_NAMES, load_cached_wadi

WADI_RESULTS_PATH = ARTIFACTS_DIR / "wadi_benchmark_results.json"
WADI_MODELS_DIR = ARTIFACTS_DIR / "models" / "wadi"
WADI_TRACES_PATH = ARTIFACTS_DIR / "wadi_test_traces.npz"

torch.manual_seed(SEED)
np.random.seed(SEED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-baselines", action="store_true")
    args = parser.parse_args()

    WADI_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta, npz = load_cached_wadi()

    plc_indices = [meta["plc_sensor_indices"][p] for p in WADI_PLC_NAMES]
    episodes = meta["attack_episodes"]
    y_test = npz["y_test"]

    S_tr_d = npz["X_sens_tr_daics"]
    S_va_d = npz["X_sens_va_daics"]
    S_te_d = npz["X_sens_te_daics"]
    X_tr_d = np.concatenate([S_tr_d, npz["X_act_tr_norm"]], axis=1)
    X_va_d = np.concatenate([S_va_d, npz["X_act_va_norm"]], axis=1)
    X_te_d = np.concatenate([S_te_d, npz["X_act_te_norm"]], axis=1)

    S_tr_r = np.clip(npz["X_sens_tr_norm"], -0.5, 2.0)
    S_va_r = np.clip(npz["X_sens_va_norm"], -0.5, 2.0)
    S_te_r = np.clip(npz["X_sens_te_norm"], -0.5, 2.0)
    X_tr_r = np.concatenate([S_tr_r, npz["X_act_tr_norm"]], axis=1)
    X_va_r = np.concatenate([S_va_r, npz["X_act_va_norm"]], axis=1)
    X_te_r = np.concatenate([S_te_r, npz["X_act_te_norm"]], axis=1)

    act_tr = npz["X_act_tr"]
    act_va = npz["X_act_va"]
    act_te = npz["X_act_te"]
    act_db = set(map(tuple, act_tr)) | set(map(tuple, act_va))
    print(f"[WADI] Normal Actuator Database |A| = {len(act_db)} unique state tuples.")

    all_results: Dict[str, Dict] = {}
    prev_traces = np.load(WADI_TRACES_PATH) if (args.reuse_baselines and WADI_TRACES_PATH.exists()) else None
    prev_art = joblib.load(WADI_MODELS_DIR / "artifacts.joblib") if (args.reuse_baselines and (WADI_MODELS_DIR / "artifacts.joblib").exists()) else {}

    if args.reuse_baselines and WADI_RESULTS_PATH.exists():
        print("[WADI] Reusing pre-computed baseline results (PCA, IF, KMeans, AE, 1D-CNN, DAICS)...")
        with open(WADI_RESULTS_PATH) as f:
            prev = json.load(f)
        for k in ["Windowed-PCA", "IsolationForest", "KMeans-IDS", "Autoencoder", "1D-CNN", "DAICS (No-FTS)", "DAICS (FTS)"]:
            if k in prev["models"]:
                all_results[k] = prev["models"][k]
        t_bases = prev_art.get("t_bases", [])
        cnn_thr = prev_art.get("cnn_thr", 0.0)
        y_daics_nofts = prev_traces["daics_pred"] if prev_traces is not None else np.zeros_like(y_test)
        y_daics_fts = prev_traces["daics_fts_pred"] if prev_traces is not None else np.zeros_like(y_test)
        wdnn_state = torch.load(WADI_MODELS_DIR / "daics_wdnn.pt", map_location="cpu")
    else:
        # 1. Classical Baselines
        all_results.update(run_classical_baselines(X_tr_d, X_va_d, X_te_d, y_test, episodes))

        # 2. Baseline Autoencoder
        print("[WADI] Training Baseline Autoencoder...")
        t0 = time.time()
        ae_model, ae_thr = train_baseline_ae(X_tr_d, S_tr_d, S_va_d, X_va_d)
        ae_scores = score_baseline_ae(ae_model, X_te_d, S_te_d)
        y_ae = (ae_scores > ae_thr).astype(np.int32)
        m_ae = compute_all_metrics(y_test, y_ae, episodes, scores=ae_scores)
        m_ae["train_time_sec"] = round(time.time() - t0, 2)
        all_results["Autoencoder"] = m_ae

        # 3. Baseline 1D-CNN
        print("[WADI] Training Baseline 1D-CNN...")
        t0 = time.time()
        cnn_model, cnn_thr = train_baseline_cnn(X_tr_d, S_tr_d, X_va_d, S_va_d)
        cnn_scores = infer_pointwise_cnn(cnn_model, X_te_d, S_te_d)
        y_cnn = (cnn_scores > cnn_thr).astype(np.int32)
        m_cnn = compute_all_metrics(y_test, y_cnn, episodes, scores=cnn_scores)
        m_cnn["train_time_sec"] = round(time.time() - t0, 2)
        all_results["1D-CNN"] = m_cnn

        # 4. DAICS (Faithful Reproduction)
        print("[WADI] Training DAICS (WDNN + TTNN)...")
        t0 = time.time()
        wdnn, ttnn_models, t_bases = train_daics(X_tr_d, S_tr_d, X_va_d, S_va_d, plc_indices)
        daics_train_sec = round(time.time() - t0, 2)

        t_inf = time.time()
        daics_mse = infer_daics_mse(wdnn, X_te_d, S_te_d, plc_indices)
        y_daics_nofts, score_daics_nofts, _ = detect_daics(daics_mse, ttnn_models, t_bases, act_te, act_db)
        daics_inf_sec = round(time.time() - t_inf, 2)
        m_daics_nofts = compute_all_metrics(y_test, y_daics_nofts, episodes, scores=score_daics_nofts)
        m_daics_nofts["train_time_sec"] = daics_train_sec
        m_daics_nofts["test_time_sec"] = daics_inf_sec
        all_results["DAICS (No-FTS)"] = m_daics_nofts
        print(f"  [WADI DAICS No-FTS] Acc={m_daics_nofts['accuracy']:.4f} Rec={m_daics_nofts['recall']:.4f} F1={m_daics_nofts['f1']:.4f} Det={m_daics_nofts['detected_total']}/14")

        y_daics_fts, score_daics_fts, daics_fts_updates = simulate_daics_fts(
            wdnn, X_te_d, S_te_d, act_te, y_test, ttnn_models, t_bases, act_db, plc_indices
        )
        m_daics_fts = compute_all_metrics(y_test, y_daics_fts, episodes, scores=score_daics_fts)
        m_daics_fts["fts_updates"] = daics_fts_updates
        m_daics_fts["train_time_sec"] = daics_train_sec
        all_results["DAICS (FTS)"] = m_daics_fts
        print(f"  [WADI DAICS FTS]    Acc={m_daics_fts['accuracy']:.4f} Rec={m_daics_fts['recall']:.4f} F1={m_daics_fts['f1']:.4f} Det={m_daics_fts['detected_total']}/14")
        wdnn_state = wdnn.state_dict()

    # 5. Proposed ResiDAICS v2.1 + Standardized Multi-Lag Subspace PCA + Actuator Generalization Guard
    print("[WADI] Training Proposed ResiDAICS v2.1...")
    t0 = time.time()
    resi_model, resi_calib = train_residaics(X_tr_r, S_tr_r, X_va_r, S_va_r, plc_indices)
    resi_train_sec = round(time.time() - t0, 2)

    pca_lag, pca_q995 = fit_multilag_pca_model(S_tr_r, npz["X_act_tr_norm"], S_va_r, npz["X_act_va_norm"])
    act_policy = determine_actuator_policy(act_tr, act_va)
    pca_topk = pca_lag.get("topk")
    pca_lag_ratio = compute_pca_lag_ratio(pca_lag, pca_q995, S_te_r, npz["X_act_te_norm"])
    physics = fit_physics_invariants(
        np.concatenate([S_tr_d, S_va_d], axis=0),
        np.concatenate([act_tr, act_va], axis=0),
        meta["sensor_cols"],
        meta["actuator_cols"],
    )

    t_inf = time.time()
    resi_err = infer_residaics_sensor_errors(resi_model, X_te_r, S_te_r, plc_indices)
    y_resi_rec, score_resi_rec, _, _ = detect_residaics(
        resi_err, resi_calib, act_te, act_db, plc_indices, pca_lag_ratio=pca_lag_ratio, mode="high_rec", enable_drift_adapt=True, act_policy=act_policy, physics=physics, S_te_d=S_te_d
    )
    y_resi_acc, score_resi_acc, resi_plc_scores, resi_thr_trace = detect_residaics(
        resi_err, resi_calib, act_te, act_db, plc_indices, pca_lag_ratio=pca_lag_ratio, mode="high_acc", enable_drift_adapt=True, act_policy=act_policy, physics=physics, S_te_d=S_te_d
    )
    resi_inf_sec = round(time.time() - t_inf, 2)
    m_resi_rec = compute_all_metrics(y_test, y_resi_rec, episodes, scores=score_resi_rec)
    m_resi_rec["train_time_sec"] = resi_train_sec
    m_resi_rec["test_time_sec"] = resi_inf_sec
    all_results["ResiDAICS (High-Rec)"] = m_resi_rec
    print(f"  [WADI ResiDAICS High-Rec] Acc={m_resi_rec['accuracy']:.4f} Prec={m_resi_rec['precision']:.4f} Rec={m_resi_rec['recall']:.4f} F1={m_resi_rec['f1']:.4f} Det={m_resi_rec['detected_total']}/14")

    m_resi_acc = compute_all_metrics(y_test, y_resi_acc, episodes, scores=score_resi_acc)
    m_resi_acc["train_time_sec"] = resi_train_sec
    m_resi_acc["test_time_sec"] = resi_inf_sec
    all_results["ResiDAICS (High-Acc)"] = m_resi_acc
    print(f"  [WADI ResiDAICS High-Acc] Acc={m_resi_acc['accuracy']:.4f} Prec={m_resi_acc['precision']:.4f} Rec={m_resi_acc['recall']:.4f} F1={m_resi_acc['f1']:.4f} Det={m_resi_acc['detected_total']}/14")

    torch.save(resi_model.state_dict(), WADI_MODELS_DIR / "residaics.pt")
    torch.save(wdnn_state, WADI_MODELS_DIR / "daics_wdnn.pt")
    joblib.dump(
        {
            "calib": resi_calib,
            "act_db": act_db,
            "act_policy": act_policy,
            "t_bases": t_bases,
            "cnn_thr": cnn_thr,
            "pca_lag": pca_lag,
            "pca_q995": pca_q995,
            "pca_topk": pca_topk,
            "physics": physics,
        },
        WADI_MODELS_DIR / "artifacts.joblib",
    )
    np.savez_compressed(
        WADI_TRACES_PATH,
        resi_plc_scores=resi_plc_scores.astype(np.float32),
        resi_thr_trace=resi_thr_trace.astype(np.float32),
        resi_pred=y_resi_acc.astype(np.int8),
        resi_rec_pred=y_resi_rec.astype(np.int8),
        daics_pred=y_daics_nofts.astype(np.int8),
        daics_fts_pred=y_daics_fts.astype(np.int8),
    )

    payload = {
        "dataset": "WADI (Water Distribution)",
        "models": all_results,
        "published_daics_reference": {
            "precision": 0.9602,
            "recall": 0.3712,
            "f1": 0.5354,
            "detected_attacks": "12(2)/14",
        },
    }
    with open(WADI_RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n=== WADI SUMMARY COMPARISON TABLE ===")
    for name, m in all_results.items():
        print(
            f"{name:18s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1']:.4f} | Det={m['detected_total']}/14 | "
            f"MTTD={m['mean_latency_sec']}s | FA/hr={m['interventions_per_hour']}"
        )


if __name__ == "__main__":
    main()
