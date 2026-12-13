"""
FastAPI backend for ResiDAICS — Real-Time IIoT/ICS Anomaly Detection & Monitoring.
Serves:
- SWaT and WADI model benchmarks, attack episodes, and noise-robustness curves
- Real-time PyTorch + Subspace PCA inference replay on SWaT & WADI telemetry (with interactive Gaussian noise)
- Live L2-anchored Few-Time-Steps (FTS) technician adaptation & reset on selected PLC output heads
- Custom CSV telemetry batch prediction with per-PLC alerts, Top-10 sensor attribution, and anomaly intervals
- Static frontend dashboard
"""

from __future__ import annotations

import io
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_pipeline import ARTIFACTS_DIR, PLC_NAMES, extract_attack_episodes, load_cached_data  # noqa: E402
from models import ResiDAICSNet  # noqa: E402
from train_and_eval import (  # noqa: E402
    RESULTS_PATH,
    TRACES_PATH,
    compute_pca_lag_ratio,
    detect_residaics,
    infer_residaics_sensor_errors,
)
from wadi_support import WADI_PLC_NAMES, load_cached_wadi  # noqa: E402

FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

app = FastAPI(title="ResiDAICS ICS Anomaly Detection API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass
class DatasetBundle:
    name: str
    meta: Dict
    npz: np.lib.npyio.NpzFile
    plc_names: List[str]
    plc_indices: List[List[int]]
    traces: Optional[np.lib.npyio.NpzFile] = None
    benchmarks: Dict = field(default_factory=dict)
    resi_model: Optional[ResiDAICSNet] = None
    ckpt_path: Optional[Path] = None
    art_path: Optional[Path] = None
    calib: Dict = field(default_factory=dict)
    physics: List[Dict] = field(default_factory=list)
    act_db: set = field(default_factory=set)
    act_policy: Optional[Dict] = None
    pca_lag: object = None
    pca_q995: float = 1.0
    pca_topk: Optional[int] = None


class StateContainer:
    loaded: bool = False
    bundles: Dict[str, DatasetBundle] = {}
    meta: Dict = {}
    npz = None
    traces = None
    benchmarks: Dict = {}
    resi_model: Optional[ResiDAICSNet] = None
    calib: Dict = {}
    physics: List[Dict] = []
    act_db: set = set()
    pca_lag = None
    pca_q995: float = 1.0
    plc_indices: List[List[int]] = []
    fts_history: List[Dict] = []
    wadi_meta: Dict = {}
    wadi_benchmarks: Dict = {}


STATE = StateContainer()


def _load_bundle(
    name: str,
    meta: Dict,
    npz: np.lib.npyio.NpzFile,
    plc_names: List[str],
    ckpt_path: Path,
    art_path: Path,
    traces_path: Path,
    results_path: Path,
) -> DatasetBundle:
    plc_indices = [meta["plc_sensor_indices"][p] for p in plc_names]
    bundle = DatasetBundle(
        name=name,
        meta=meta,
        npz=npz,
        plc_names=plc_names,
        plc_indices=plc_indices,
        ckpt_path=ckpt_path,
        art_path=art_path,
    )
    if results_path.exists():
        with open(results_path) as f:
            bundle.benchmarks = json.load(f)
    if traces_path.exists():
        bundle.traces = np.load(traces_path, allow_pickle=False)
    if ckpt_path.exists() and art_path.exists():
        art = joblib.load(art_path)
        bundle.calib = art["calib"]
        bundle.physics = art.get("physics", [])
        bundle.act_db = set(art["act_db"])
        bundle.act_policy = art.get("act_policy")
        bundle.pca_lag = art.get("pca_lag")
        bundle.pca_q995 = float(art.get("pca_q995", 1.0))
        bundle.pca_topk = art.get("pca_topk")
        model = ResiDAICSNet(
            num_sensors=meta["num_sensors"],
            num_actuators=meta["num_actuators"],
            win_in=45,
            plc_sensor_counts=[len(i) for i in plc_indices],
            hidden_dim=128,
        )
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model.eval()
        bundle.resi_model = model
    return bundle


def ensure_loaded() -> None:
    if STATE.loaded:
        return

    swat_meta, swat_npz = load_cached_data()
    swat_bundle = _load_bundle(
        name="swat",
        meta=swat_meta,
        npz=swat_npz,
        plc_names=PLC_NAMES,
        ckpt_path=MODELS_DIR / "residaics.pt",
        art_path=MODELS_DIR / "artifacts.joblib",
        traces_path=TRACES_PATH,
        results_path=RESULTS_PATH,
    )
    STATE.bundles["swat"] = swat_bundle
    STATE.meta = swat_bundle.meta
    STATE.npz = swat_bundle.npz
    STATE.traces = swat_bundle.traces
    STATE.benchmarks = swat_bundle.benchmarks
    STATE.resi_model = swat_bundle.resi_model
    STATE.calib = swat_bundle.calib
    STATE.physics = swat_bundle.physics
    STATE.act_db = swat_bundle.act_db
    STATE.pca_lag = swat_bundle.pca_lag
    STATE.pca_q995 = swat_bundle.pca_q995
    STATE.plc_indices = swat_bundle.plc_indices

    wadi_cache = ARTIFACTS_DIR / "wadi_processed.npz"
    wadi_meta_path = ARTIFACTS_DIR / "wadi_meta.json"
    if wadi_cache.exists() and wadi_meta_path.exists():
        wadi_meta, wadi_npz = load_cached_wadi()
        wadi_bundle = _load_bundle(
            name="wadi",
            meta=wadi_meta,
            npz=wadi_npz,
            plc_names=WADI_PLC_NAMES,
            ckpt_path=MODELS_DIR / "wadi" / "residaics.pt",
            art_path=MODELS_DIR / "wadi" / "artifacts.joblib",
            traces_path=ARTIFACTS_DIR / "wadi_test_traces.npz",
            results_path=ARTIFACTS_DIR / "wadi_benchmark_results.json",
        )
        STATE.bundles["wadi"] = wadi_bundle
        STATE.wadi_meta = wadi_bundle.meta
        STATE.wadi_benchmarks = wadi_bundle.benchmarks

    STATE.loaded = True


def _get_bundle(dataset: str) -> DatasetBundle:
    ensure_loaded()
    key = dataset.lower().strip()
    if key not in STATE.bundles:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset}' is not loaded or cached.")
    b = STATE.bundles[key]
    if b.resi_model is None:
        raise HTTPException(status_code=503, detail=f"ResiDAICS checkpoint for '{dataset}' is not available.")
    return b


def _run_residaics_inference(
    b: DatasetBundle, S_raw: np.ndarray, act_raw: np.ndarray, act_norm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared live ResiDAICS + Subspace PCA inference for replay and CSV scanning."""
    S_norm = np.clip((S_raw - b.npz["s_min"]) / b.npz["s_range"], -0.5, 2.0).astype(np.float32)
    S_d = np.clip((S_raw - b.npz["s_min"]) / b.npz["s_range"], 0.0, 1.0).astype(np.float32)
    X_in = np.concatenate([S_norm, act_norm], axis=1)
    err_mat = infer_residaics_sensor_errors(b.resi_model, X_in, S_norm, b.plc_indices, win_in=45, h_mid=15, h_long=45)
    pca_ratio = None
    if b.pca_lag is not None:
        pca_in = S_norm if isinstance(b.pca_lag, dict) else S_d
        pca_ratio = compute_pca_lag_ratio(b.pca_lag, b.pca_q995, pca_in, act_norm, lag=10, topk=b.pca_topk)
    y_pred, comb_score, plc_scores, thr_trace = detect_residaics(
        err_mat,
        b.calib,
        act_raw,
        b.act_db,
        b.plc_indices,
        pca_lag_ratio=pca_ratio,
        win_in=45,
        h_long=45,
        act_policy=b.act_policy,
        physics=b.physics,
        S_te_d=S_d,
    )
    return y_pred, comb_score, plc_scores, thr_trace, err_mat


def _top_sensor_attribution(b: DatasetBundle, err_slice: np.ndarray, limit: int = 10) -> List[Dict]:
    z_sens = np.maximum(0.0, (err_slice - b.calib["sens_med"][None, :]) / b.calib["sens_scale"][None, :])
    scores = [
        {
            "sensor": name,
            "max_z": round(float(z_sens[:, idx_s].max()), 3),
            "mean_z": round(float(z_sens[:, idx_s].mean()), 3),
        }
        for idx_s, name in enumerate(b.meta["sensor_cols"])
    ]
    scores.sort(key=lambda d: d["max_z"], reverse=True)
    return scores[:limit]


@app.on_event("startup")
def on_startup() -> None:
    ensure_loaded()


@app.get("/", response_class=HTMLResponse)
def serve_home():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/overview")
def get_overview():
    ensure_loaded()
    wadi_b = STATE.bundles.get("wadi")
    return {
        "available_datasets": list(STATE.bundles.keys()),
        "dataset": {
            "name": "SWaT (Secure Water Treatment)",
            "raw_rows": STATE.meta["raw_rows"],
            "dedup_rows": STATE.meta["dedup_rows"],
            "duplicates_removed": STATE.meta["duplicates_removed"],
            "train_rows": STATE.meta["train_rows"],
            "val_rows": STATE.meta["val_rows"],
            "test_rows": STATE.meta["test_rows"],
            "test_normal_rows": STATE.meta["test_normal_rows"],
            "test_attack_rows": STATE.meta["test_attack_rows"],
            "num_sensors": STATE.meta["num_sensors"],
            "num_actuators": STATE.meta["num_actuators"],
            "plc_names": PLC_NAMES,
            "sensors_by_plc": STATE.meta["sensors_by_plc"],
            "actuators_by_plc": STATE.meta["actuators_by_plc"],
            "attack_episodes": STATE.meta["attack_episodes"],
        },
        "wadi_status": {
            "available": wadi_b is not None,
            "wadi_dir": str(PROJECT_ROOT / "extracted" / "WADI"),
        },
        "wadi_meta": {
            "name": "WADI (Water Distribution)",
            "train_rows": wadi_b.meta.get("train_rows"),
            "val_rows": wadi_b.meta.get("val_rows"),
            "test_rows": wadi_b.meta.get("test_rows"),
            "num_sensors": wadi_b.meta.get("num_sensors"),
            "num_actuators": wadi_b.meta.get("num_actuators"),
            "plc_names": wadi_b.meta.get("plc_names", []),
            "sensors_by_plc": wadi_b.meta.get("sensors_by_plc", {}),
            "actuators_by_plc": wadi_b.meta.get("actuators_by_plc", {}),
            "attack_episodes_count": len(wadi_b.meta.get("attack_episodes", [])),
            "attack_episodes": wadi_b.meta.get("attack_episodes", []),
        } if wadi_b else None,
        "wadi_benchmarks": STATE.wadi_benchmarks,
        "benchmarks": STATE.benchmarks,
        "fts_history": STATE.fts_history,
        "original_project_baseline": {
            "name": "Previous DAICS-Net (Static)",
            "accuracy": 0.9554,
            "precision": 0.9937,
            "recall": 0.7000,
            "f1": 0.8214,
            "note": "Evaluated in DAICS_Net_Final_Report.pdf (required 30% test split leakage in train_push_metrics.py)",
        },
    }


@app.get("/api/domain_shift")
def get_domain_shift(dataset: str = Query("swat")):
    """Return histogram bins and shift statistics for key drifted sensors on SWaT or WADI."""
    b = _get_bundle(dataset)
    sens_cols = b.meta["sensor_cols"]
    s_tr = b.npz["X_sens_tr_raw"]
    s_te = b.npz["X_sens_te_raw"]
    y_te = b.npz["y_test"]
    s_te_norm = s_te[y_te == 0]

    if b.name == "swat":
        target_sensors = ["AIT402", "AIT502", "AIT202", "AIT501", "LIT101", "FIT401"]
    else:
        z_shifts = [
            (name, float(abs(s_te_norm[:, i].mean() - s_tr[:, i].mean()) / (s_tr[:, i].std() + 1e-6)))
            for i, name in enumerate(sens_cols)
        ]
        z_shifts.sort(key=lambda x: x[1], reverse=True)
        target_sensors = [x[0] for x in z_shifts[:6]]

    out = []
    for name in target_sensors:
        idx = sens_cols.index(name)
        tr_vals = s_tr[:, idx]
        te_vals = s_te_norm[:, idx]
        lo = float(min(tr_vals.min(), te_vals.min()))
        hi = float(max(tr_vals.max(), te_vals.max()))
        if hi - lo < 1e-6:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, 26)
        h_tr, _ = np.histogram(tr_vals, bins=bins, density=True)
        h_te, _ = np.histogram(te_vals, bins=bins, density=True)
        out.append(
            {
                "sensor": name,
                "train_range": [round(float(tr_vals.min()), 2), round(float(tr_vals.max()), 2)],
                "test_normal_range": [round(float(te_vals.min()), 2), round(float(te_vals.max()), 2)],
                "z_shift": round(float(abs(te_vals.mean() - tr_vals.mean()) / (tr_vals.std() + 1e-6)), 2),
                "bin_centers": [round(float((bins[i] + bins[i + 1]) / 2), 2) for i in range(len(h_tr))],
                "train_pdf": [round(float(x), 5) for x in h_tr],
                "test_normal_pdf": [round(float(x), 5) for x in h_te],
            }
        )
    return {"dataset": b.name, "sensors": out}


@app.get("/api/replay")
def replay_window(
    dataset: str = Query("swat"),
    start_idx: int = Query(1500, ge=0),
    length: int = Query(600, ge=60, le=3600),
    noise_sigma: float = Query(0.0, ge=0.0, le=20.0),
):
    """Run live PyTorch + Subspace PCA ResiDAICS inference on a chronological slice of SWaT or WADI test telemetry."""
    b = _get_bundle(dataset)
    n_test = b.meta["test_rows"]
    if start_idx >= n_test:
        start_idx = max(0, n_test - length)
    end_idx = min(n_test, start_idx + length)
    pad_left = min(start_idx, 90)
    slice_start = start_idx - pad_left

    S_raw = b.npz["X_sens_te_raw"][slice_start:end_idx].copy()
    if noise_sigma > 0:
        rng = np.random.default_rng(1234 + start_idx)
        S_raw = S_raw + rng.standard_normal(S_raw.shape, dtype=np.float32) * (noise_sigma / 100.0) * b.npz["s_std"][None, :]

    act_raw = b.npz["X_act_te"][slice_start:end_idx]
    act_norm = b.npz["X_act_te_norm"][slice_start:end_idx]

    t0 = time.perf_counter()
    y_pred, comb_score, plc_scores, thr_trace, err_mat = _run_residaics_inference(b, S_raw, act_raw, act_norm)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    y_pred = y_pred[pad_left:]
    comb_score = comb_score[pad_left:]
    plc_scores_trim = plc_scores[pad_left:]
    thr_trim = thr_trace[pad_left:]
    err_trim = err_mat[pad_left:]
    y_true = b.npz["y_test"][start_idx:end_idx]
    ts = b.npz["ts_test"][start_idx:end_idx]
    daics_pred = (
        b.traces["daics_fts_pred"][start_idx:end_idx]
        if b.traces is not None and "daics_fts_pred" in b.traces
        else np.zeros_like(y_true)
    )

    step = max(1, len(y_true) // 300)
    idx_ds = np.arange(0, len(y_true), step)

    return {
        "dataset": b.name,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "inference_ms": round(infer_ms, 2),
        "noise_sigma_pct": noise_sigma,
        "slice_metrics": {
            "true_attack_points": int(y_true.sum()),
            "residaics_detected_points": int((y_pred & y_true).sum()),
            "daics_detected_points": int((daics_pred & y_true).sum()),
            "residaics_false_positives": int((y_pred & (1 - y_true)).sum()),
        },
        "plc_status": [
            {
                "plc": p_name,
                "max_score": round(float(plc_scores_trim[:, g].max()), 3),
                "threshold": round(float(thr_trim[:, g].mean()), 3),
                "alert": bool((plc_scores_trim[:, g] > thr_trim[:, g]).sum() >= 4),
            }
            for g, p_name in enumerate(b.plc_names)
        ],
        "top_sensors": _top_sensor_attribution(b, err_trim, limit=10),
        "series": {
            "indices": [int(start_idx + i) for i in idx_ds],
            "timestamps": [str(ts[i]) for i in idx_ds],
            "y_true": [int(y_true[i]) for i in idx_ds],
            "residaics_pred": [int(y_pred[i]) for i in idx_ds],
            "daics_pred": [int(daics_pred[i]) for i in idx_ds],
            "anomaly_score": [round(float(comb_score[i]), 3) for i in idx_ds],
            "plc_scores": {
                p_name: [round(float(plc_scores_trim[i, g]), 3) for i in idx_ds]
                for g, p_name in enumerate(b.plc_names)
            },
            "plc_thresholds": {
                p_name: [round(float(thr_trim[i, g]), 3) for i in idx_ds]
                for g, p_name in enumerate(b.plc_names)
            },
        },
    }


class FTSRequest(BaseModel):
    dataset: str = "swat"
    start_idx: int
    plc_index: int = 3
    epochs: int = 25


class FTSResetRequest(BaseModel):
    dataset: str = "swat"


@app.post("/api/fts_adapt")
def trigger_fts_adaptation(req: FTSRequest):
    """Execute real L2-anchored Few-Time-Steps online fine-tuning on the selected PLC output head."""
    b = _get_bundle(req.dataset)
    g = max(0, min(len(b.plc_names) - 1, req.plc_index))
    win_in, h_mid, h_long = 45, 15, 45
    n_test = b.meta["test_rows"]
    s0 = max(win_in + h_long, min(n_test - 60, req.start_idx))

    S_raw = b.npz["X_sens_te_raw"][s0 - 95 : s0 + 60]
    S_norm = np.clip((S_raw - b.npz["s_min"]) / b.npz["s_range"], -0.5, 2.0).astype(np.float32)
    act_raw = b.npz["X_act_te"][s0 - 95 : s0 + 60]
    act_norm = b.npz["X_act_te_norm"][s0 - 95 : s0 + 60]
    X_in = np.concatenate([S_norm, act_norm], axis=1)

    added_act = 0
    for row in act_raw[-32:]:
        t = tuple(row)
        if t not in b.act_db:
            b.act_db.add(t)
            added_act += 1

    b_starts = np.arange(0, len(X_in) - win_in - h_long)
    offs = np.arange(win_in)[None, :]
    xb = torch.from_numpy(X_in[b_starts[:, None] + offs])
    y_mid = torch.from_numpy(S_norm[b_starts + win_in - 1 + h_mid])
    y_long = torch.from_numpy(S_norm[b_starts + win_in - 1 + h_long])
    idxs = b.plc_indices[g]

    b.resi_model.eval()
    with torch.inference_mode():
        lp0, mp0 = b.resi_model(xb)
        loss_before = float(
            0.65 * F.smooth_l1_loss(lp0[g], y_long[:, idxs], beta=0.05)
            + 0.35 * F.smooth_l1_loss(mp0[g], y_mid[:, idxs], beta=0.05)
        )

    params = list(b.resi_model.long_heads[g].parameters()) + list(b.resi_model.mid_heads[g].parameters())
    anchor = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=8e-4)
    t0 = time.perf_counter()
    b.resi_model.train()
    for _ in range(req.epochs):
        lp, mp = b.resi_model(xb)
        prox = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, anchor))
        loss = (
            0.65 * F.smooth_l1_loss(lp[g], y_long[:, idxs], beta=0.05)
            + 0.35 * F.smooth_l1_loss(mp[g], y_mid[:, idxs], beta=0.05)
            + 0.05 * prox
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    b.resi_model.eval()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    with torch.inference_mode():
        lp1, mp1 = b.resi_model(xb)
        loss_after = float(
            0.65 * F.smooth_l1_loss(lp1[g], y_long[:, idxs], beta=0.05)
            + 0.35 * F.smooth_l1_loss(mp1[g], y_mid[:, idxs], beta=0.05)
        )

    event = {
        "dataset": b.name,
        "plc": b.plc_names[g],
        "start_idx": req.start_idx,
        "epochs": req.epochs,
        "actuators_added": added_act,
        "loss_before": round(loss_before, 5),
        "loss_after": round(loss_after, 5),
        "elapsed_ms": round(elapsed_ms, 2),
    }
    STATE.fts_history.append(event)
    return event


@app.post("/api/fts_reset")
def reset_fts_weights(req: FTSResetRequest):
    """Restore original ResiDAICS checkpoint weights and actuator DB for a dataset."""
    b = _get_bundle(req.dataset)
    if b.ckpt_path is None or b.art_path is None:
        raise HTTPException(status_code=500, detail="Checkpoint paths unavailable.")
    b.resi_model.load_state_dict(torch.load(b.ckpt_path, map_location="cpu"))
    b.resi_model.eval()
    art = joblib.load(b.art_path)
    b.act_db = set(art["act_db"])
    event = {"dataset": b.name, "reset": True, "act_db_size": len(b.act_db)}
    STATE.fts_history.append(event)
    return event


@app.post("/api/predict_csv")
async def predict_csv(file: UploadFile = File(...), dataset: str = Query("swat")):
    """Run live ResiDAICS inference on an uploaded SWaT- or WADI-formatted CSV telemetry file."""
    b = _get_bundle(dataset)
    raw_bytes = await file.read()
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in b.meta["sensor_cols"] + b.meta["actuator_cols"] if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required {b.name.upper()} columns: {missing[:8]}")
    if len(df) < 95:
        raise HTTPException(status_code=400, detail="CSV must contain at least 95 rows for temporal windowing.")

    S_raw = df[b.meta["sensor_cols"]].astype(np.float32).ffill().bfill().values
    act_raw = df[b.meta["actuator_cols"]].ffill().bfill().astype(np.int16).values
    act_norm = act_raw.astype(np.float32) / 2.0

    y_pred, comb_score, plc_scores, thr_trace, err_mat = _run_residaics_inference(b, S_raw, act_raw, act_norm)
    ts_col = df["Timestamp"].astype(str).values if "Timestamp" in df.columns else None
    intervals = extract_attack_episodes(y_pred, ts_col)

    return {
        "dataset": b.name,
        "rows": int(len(df)),
        "anomaly_count": int(y_pred.sum()),
        "anomaly_rate_pct": round(float(y_pred.mean() * 100.0), 2),
        "max_score": round(float(comb_score.max()), 3),
        "plc_status": [
            {
                "plc": p_name,
                "max_score": round(float(plc_scores[:, g].max()), 3),
                "alert": bool((plc_scores[:, g] > thr_trace[:, g]).sum() >= 4),
            }
            for g, p_name in enumerate(b.plc_names)
        ],
        "top_sensors": _top_sensor_attribution(b, err_mat, limit=10),
        "anomaly_intervals": intervals[:25],
        "predictions": [int(x) for x in y_pred[:500]],
    }


@app.get("/api/download/paper")
def download_research_paper():
    """Download the consolidated 6-page IEEE two-column research paper PDF."""
    paper_path = REPORTS_DIR / "ResiDAICS_IEEE_Paper.pdf"
    if not paper_path.exists():
        raise HTTPException(status_code=404, detail="Research paper PDF not generated yet.")
    return FileResponse(
        path=paper_path,
        media_type="application/pdf",
        filename="ResiDAICS_IEEE_Paper.pdf",
    )
