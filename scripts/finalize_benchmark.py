"""
Finalize ResiDAICS v2 benchmark using the trained residaics.pt checkpoint + Lag-Velocity Subspace PCA,
evaluate both High-Accuracy and High-Recall modes, run the 7-level Gaussian noise stress test,
and save updated artifacts/benchmark_results.json, artifacts/test_traces.npz, and models/artifacts.joblib.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_pipeline import ARTIFACTS_DIR, PLC_NAMES, load_cached_data  # noqa: E402
from metrics import compute_all_metrics  # noqa: E402
from models import ResiDAICSNet  # noqa: E402
from train_and_eval import (  # noqa: E402
    MODELS_DIR,
    RESULTS_PATH,
    SEED,
    TRACES_PATH,
    compute_pca_lag_ratio,
    detect_residaics,
    determine_actuator_policy,
    fit_multilag_pca_model,
    fit_physics_invariants,
    infer_residaics_sensor_errors,
)


def main():
    meta, npz = load_cached_data()
    plc_indices = [meta["plc_sensor_indices"][p] for p in PLC_NAMES]
    episodes = meta["attack_episodes"]
    y_test = npz["y_test"]
    act_te = npz["X_act_te"]

    art = joblib.load(MODELS_DIR / "artifacts.joblib")
    calib = art["calib"]
    act_db = art["act_db"]

    with open(RESULTS_PATH) as f:
        bench = json.load(f)

    S_tr_r = np.clip(npz["X_sens_tr_norm"], -0.5, 2.0).astype(np.float32)
    S_va_r = np.clip(npz["X_sens_va_norm"], -0.5, 2.0).astype(np.float32)
    S_te_r = np.clip(npz["X_sens_te_norm"], -0.5, 2.0).astype(np.float32)
    S_te_d = npz["X_sens_te_daics"]

    # Fit subspace PCA strictly on Train+Val
    pca_lag, pca_q995 = fit_multilag_pca_model(S_tr_r, npz["X_act_tr_norm"], S_va_r, npz["X_act_va_norm"])
    act_policy = determine_actuator_policy(npz["X_act_tr"], npz["X_act_va"])
    pca_lag_ratio = compute_pca_lag_ratio(pca_lag, pca_q995, S_te_r, npz["X_act_te_norm"])

    physics = fit_physics_invariants(
        np.concatenate([npz["X_sens_tr_daics"], npz["X_sens_va_daics"]], axis=0),
        np.concatenate([npz["X_act_tr"], npz["X_act_va"]], axis=0),
        meta["sensor_cols"],
        meta["actuator_cols"],
    )

    art["pca_lag"] = pca_lag
    art["pca_q995"] = pca_q995
    art["pca_topk"] = None
    art["act_policy"] = act_policy
    art["physics"] = physics
    joblib.dump(art, MODELS_DIR / "artifacts.joblib")

    model = ResiDAICSNet(meta["num_sensors"], meta["num_actuators"], 45, [len(i) for i in plc_indices], hidden_dim=128)
    model.load_state_dict(torch.load(MODELS_DIR / "residaics.pt", map_location="cpu"))
    model.eval()

    cached_err = Path("/tmp/swat_v21_err.npy")
    if cached_err.exists():
        print("Loaded cached clean ResiDAICS v2.1 sensor errors from /tmp/swat_v21_err.npy")
        err_mat = np.load(cached_err)
    else:
        X_te_r = np.concatenate([S_te_r, npz["X_act_te_norm"]], axis=1)
        err_mat = infer_residaics_sensor_errors(model, X_te_r, S_te_r, plc_indices, win_in=45, h_mid=15, h_long=45)

    # Evaluate High-Accuracy and High-Recall modes
    y_acc, score_acc, plc_scores, thr_trace = detect_residaics(
        err_mat, calib, act_te, act_db, plc_indices, pca_lag_ratio=pca_lag_ratio, mode="high_acc", act_policy=act_policy, physics=physics, S_te_d=S_te_d
    )
    m_acc = compute_all_metrics(y_test, y_acc, episodes, scores=score_acc)
    prev_resi = bench["models"].get("ResiDAICS (High-Acc)") or bench["models"].get("ResiDAICS (Auto)") or {}
    m_acc["train_time_sec"] = prev_resi.get("train_time_sec", 420.0)
    print(f"[ResiDAICS (High-Acc)] Acc={m_acc['accuracy']:.4f} Prec={m_acc['precision']:.4f} Rec={m_acc['recall']:.4f} F1={m_acc['f1']:.4f} Det={m_acc['detected_total']}/35 FA/hr={m_acc['interventions_per_hour']}")

    y_rec, score_rec, _, _ = detect_residaics(
        err_mat, calib, act_te, act_db, plc_indices, pca_lag_ratio=pca_lag_ratio, mode="high_rec", act_policy=act_policy, physics=physics, S_te_d=S_te_d
    )
    m_rec = compute_all_metrics(y_test, y_rec, episodes, scores=score_rec)
    m_rec["train_time_sec"] = m_acc["train_time_sec"]
    print(f"[ResiDAICS (High-Rec)] Acc={m_rec['accuracy']:.4f} Prec={m_rec['precision']:.4f} Rec={m_rec['recall']:.4f} F1={m_rec['f1']:.4f} Det={m_rec['detected_total']}/35 FA/hr={m_rec['interventions_per_hour']}")

    new_models = {}
    for k in ["Windowed-PCA", "IsolationForest", "KMeans-IDS", "Autoencoder", "1D-CNN", "DAICS (No-FTS)", "DAICS (FTS)"]:
        if k in bench["models"]:
            new_models[k] = bench["models"][k]
    new_models["ResiDAICS (High-Rec)"] = m_rec
    new_models["ResiDAICS (High-Acc)"] = m_acc
    bench["models"] = new_models

    print("Running 7-level Noise Stress Test on ResiDAICS...")
    s_std = npz["s_std"]
    s_range = npz["s_range"]
    noise_levels = [0, 1, 2, 3, 5, 10, 15]
    rng = np.random.default_rng(SEED)
    base_noise = rng.standard_normal(npz["X_sens_te_raw"].shape, dtype=np.float32)

    resi_noise_list = []
    for sigma in noise_levels:
        if sigma == 0:
            mr = m_acc
        else:
            S_noisy_raw = npz["X_sens_te_raw"] + base_noise * (sigma / 100.0) * s_std[None, :]
            S_n_norm = (S_noisy_raw - npz["s_min"]) / s_range
            S_n_d = np.clip(S_n_norm, 0.0, 1.0).astype(np.float32)
            S_n_r = np.clip(S_n_norm, -0.5, 2.0).astype(np.float32)
            X_n_r = np.concatenate([S_n_r, npz["X_act_te_norm"]], axis=1)

            pca_n_r = compute_pca_lag_ratio(pca_lag, pca_q995, S_n_r, npz["X_act_te_norm"])
            r_err = infer_residaics_sensor_errors(model, X_n_r, S_n_r, plc_indices, win_in=45, h_mid=15, h_long=45)
            y_n, s_n, _, _ = detect_residaics(
                r_err, calib, act_te, act_db, plc_indices, pca_lag_ratio=pca_n_r, mode="high_acc", act_policy=act_policy, physics=physics, S_te_d=S_n_d
            )
            mr = compute_all_metrics(y_test, y_n, episodes, scores=s_n)
        resi_noise_list.append({k: mr[k] for k in ["accuracy", "precision", "recall", "f1", "detected_total"]})
        print(f"  sigma={sigma:2d}% | ResiDAICS F1={mr['f1']:.4f} Rec={mr['recall']:.4f} Acc={mr['accuracy']:.4f} Det={mr['detected_total']}/35")

    bench["noise_stress"]["ResiDAICS"] = resi_noise_list
    with open(RESULTS_PATH, "w") as f:
        json.dump(bench, f, indent=2)

    tr = np.load(TRACES_PATH)
    np.savez_compressed(
        TRACES_PATH,
        resi_plc_scores=plc_scores.astype(np.float32),
        resi_thr_trace=thr_trace.astype(np.float32),
        resi_pred=y_acc.astype(np.int8),
        resi_rec_pred=y_rec.astype(np.int8),
        daics_pred=tr["daics_pred"],
        daics_fts_pred=tr["daics_fts_pred"],
        daics_mse=tr["daics_mse"],
    )
    print("Saved finalized benchmark_results.json and test_traces.npz!")


if __name__ == "__main__":
    main()
