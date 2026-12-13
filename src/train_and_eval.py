"""
End-to-end training, evaluation, and noise-stress benchmarking for:
- Windowed-PCA, Isolation Forest, CL-K-Means, Baseline Autoencoder, Baseline 1D-CNN
- Faithful DAICS reproduction (No-FTS and L2-Anchored FTS)
- Proposed ResiDAICS v2 (Dual-Horizon H=15/45 MS-AT-WDNN, Per-Sensor Attack-Gated
  Drift Adaptation, Causal Quorum Persistence, and L2-Anchored FTS)

Supports `--reuse-baselines` to skip re-training classical/CNN/DAICS-NoFTS baselines
when artifacts/benchmark_results.json already holds their evaluated metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import median_filter
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from data_pipeline import (
    ARTIFACTS_DIR,
    PLC_NAMES,
    load_cached_data,
)
from metrics import compute_all_metrics
from models import (
    Baseline1DCNN,
    BaselineAutoencoder,
    DAICS_TTNN,
    DAICS_WDNN,
    ResiDAICSNet,
)

RESULTS_PATH = ARTIFACTS_DIR / "benchmark_results.json"
MODELS_DIR = ARTIFACTS_DIR / "models"
TRACES_PATH = ARTIFACTS_DIR / "test_traces.npz"

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def build_window_dataset(
    X_full: np.ndarray,
    Y_sens: np.ndarray,
    win_in: int,
    horizon: int,
    win_out: int = 1,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(X_full)
    max_start = n - win_in - horizon - win_out + 1
    starts = np.arange(0, max_start, stride, dtype=np.int32)
    cur_idx = starts + win_in - 1
    fut_idx = starts + win_in + horizon - 1
    return starts, cur_idx, fut_idx


def iter_window_batches(
    X_full: np.ndarray,
    Y_sens: np.ndarray,
    starts: np.ndarray,
    win_in: int,
    horizon: int,
    win_out: int,
    batch_size: int,
    shuffle: bool = True,
):
    order = np.random.permutation(len(starts)) if shuffle else np.arange(len(starts))
    offsets = np.arange(win_in)[None, :]
    out_offsets = np.arange(win_out)[None, :]
    for i in range(0, len(order), batch_size):
        b_starts = starts[order[i : i + batch_size]]
        x_idx = b_starts[:, None] + offsets
        x_batch = X_full[x_idx]
        cur_idx = b_starts + win_in - 1
        x_cur = Y_sens[cur_idx]
        if win_out == 1:
            y_fut = Y_sens[cur_idx + horizon]
        else:
            f_idx = (cur_idx + horizon)[:, None] + out_offsets
            y_fut = Y_sens[f_idx]
        yield (
            torch.from_numpy(x_batch),
            torch.from_numpy(y_fut),
            torch.from_numpy(x_cur),
        )


def iter_dual_horizon_batches(
    X_full: np.ndarray,
    Y_sens: np.ndarray,
    starts: np.ndarray,
    win_in: int,
    h_mid: int,
    h_long: int,
    batch_size: int,
    shuffle: bool = True,
):
    order = np.random.permutation(len(starts)) if shuffle else np.arange(len(starts))
    offsets = np.arange(win_in)[None, :]
    for i in range(0, len(order), batch_size):
        b_starts = starts[order[i : i + batch_size]]
        x_batch = X_full[b_starts[:, None] + offsets]
        cur_idx = b_starts + win_in - 1
        y_mid = Y_sens[cur_idx + h_mid]
        y_long = Y_sens[cur_idx + h_long]
        yield (
            torch.from_numpy(x_batch),
            torch.from_numpy(y_long),
            torch.from_numpy(y_mid),
        )


def train_baseline_ae(X_tr: np.ndarray, S_tr: np.ndarray, S_va: np.ndarray, X_va: np.ndarray) -> Tuple[BaselineAutoencoder, float]:
    model = BaselineAutoencoder(X_tr.shape[1], S_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    idx = np.arange(0, len(X_tr), 2)
    bs = 1024
    model.train()
    for _ in range(10):
        np.random.shuffle(idx)
        for i in range(0, len(idx), bs):
            b = idx[i : i + bs]
            loss = F.mse_loss(model(torch.from_numpy(X_tr[b])), torch.from_numpy(S_tr[b]))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.inference_mode():
        errs = [((model(torch.from_numpy(X_va[i : i + 4096])) - torch.from_numpy(S_va[i : i + 4096])) ** 2).mean(dim=1).numpy()
                for i in range(0, len(X_va), 4096)]
    return model, float(np.quantile(np.concatenate(errs), 0.998))


def score_baseline_ae(model: BaselineAutoencoder, X_te: np.ndarray, S_te: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        errs = [((model(torch.from_numpy(X_te[i : i + 4096])) - torch.from_numpy(S_te[i : i + 4096])) ** 2).mean(dim=1).numpy()
                for i in range(0, len(X_te), 4096)]
    return np.concatenate(errs)


def train_baseline_cnn(
    X_tr: np.ndarray, S_tr: np.ndarray, X_va: np.ndarray, S_va: np.ndarray, win_in: int = 30, horizon: int = 10
) -> Tuple[Baseline1DCNN, float]:
    model = Baseline1DCNN(X_tr.shape[1], S_tr.shape[1], win_in=win_in)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    starts, _, _ = build_window_dataset(X_tr, S_tr, win_in, horizon, win_out=1, stride=4)
    model.train()
    for _ in range(10):
        for xb, y_fut, _ in iter_window_batches(X_tr, S_tr, starts, win_in, horizon, 1, 512, shuffle=True):
            loss = F.mse_loss(model(xb), y_fut)
            opt.zero_grad(); loss.backward(); opt.step()
    val_scores = infer_pointwise_cnn(model, X_va, S_va, win_in=win_in, horizon=horizon)
    return model, float(np.quantile(val_scores[win_in + horizon :], 0.995))


def infer_pointwise_cnn(
    model: Baseline1DCNN, X_full: np.ndarray, S_full: np.ndarray, win_in: int = 30, horizon: int = 10
) -> np.ndarray:
    model.eval()
    scores = np.zeros(len(X_full), dtype=np.float32)
    starts, _, fut_idx = build_window_dataset(X_full, S_full, win_in, horizon, win_out=1, stride=1)
    errs = []
    with torch.inference_mode():
        for xb, y_fut, _ in iter_window_batches(X_full, S_full, starts, win_in, horizon, 1, 4096, shuffle=False):
            errs.append(((model(xb) - y_fut) ** 2).mean(dim=1).numpy())
    scores[fut_idx] = np.concatenate(errs)
    return scores


def train_daics(
    X_tr: np.ndarray,
    S_tr: np.ndarray,
    X_va: np.ndarray,
    S_va: np.ndarray,
    plc_indices: List[List[int]],
    win_in: int = 60,
    horizon: int = 50,
    win_out: int = 4,
) -> Tuple[DAICS_WDNN, List[DAICS_TTNN], List[float]]:
    plc_counts = [len(idx) for idx in plc_indices]
    wdnn = DAICS_WDNN(X_tr.shape[1], win_in, win_out, plc_counts)
    opt = torch.optim.SGD(wdnn.parameters(), lr=0.01, momentum=0.9)
    starts, _, _ = build_window_dataset(X_tr, S_tr, win_in, horizon, win_out=win_out, stride=6)

    wdnn.train()
    for epoch in range(12):
        tot_loss, steps = 0.0, 0
        for xb, y_fut, _ in iter_window_batches(X_tr, S_tr, starts, win_in, horizon, win_out, 256, shuffle=True):
            preds = wdnn(xb)
            loss = sum(F.mse_loss(preds[g], y_fut[:, :, plc_indices[g]]) for g in range(len(plc_indices)))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(wdnn.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()); steps += 1
        print(f"  [DAICS WDNN] Epoch {epoch+1}/12 | loss={tot_loss/max(1,steps):.5f}")

    val_mse_g = infer_daics_mse(wdnn, X_va, S_va, plc_indices, win_in=win_in, horizon=horizon, win_out=win_out)
    ttnn_models, t_bases = train_ttnn_from_val_mse(val_mse_g, win_in=win_in, horizon=horizon, win_out=win_out)
    return wdnn, ttnn_models, t_bases


def train_ttnn_from_val_mse(
    val_mse_g: np.ndarray, win_in: int = 60, horizon: int = 50, win_out: int = 4
) -> Tuple[List[DAICS_TTNN], List[float]]:
    ttnn_models, t_bases = [], []
    valid_start = win_in + horizon
    offs = np.arange(win_in)[None, :]
    for g in range(val_mse_g.shape[1]):
        series = val_mse_g[valid_start:, g]
        t_base = float(series.mean() + series.std())
        t_bases.append(t_base)
        med_series = median_filter(series, size=59, mode="nearest")
        ttnn = DAICS_TTNN(win_in=win_in, win_out=win_out)
        t_opt = torch.optim.SGD(ttnn.parameters(), lr=0.01, momentum=0.9)
        s_starts = np.arange(0, len(med_series) - win_in - 1, 8)
        ttnn.train()
        for _ in range(5):
            np.random.shuffle(s_starts)
            for i in range(0, len(s_starts), 512):
                bs = s_starts[i : i + 512]
                xw = torch.from_numpy(med_series[bs[:, None] + offs].astype(np.float32))
                yw = torch.from_numpy(med_series[bs + win_in].astype(np.float32))
                loss = F.mse_loss(ttnn(xw), yw)
                t_opt.zero_grad(); loss.backward(); t_opt.step()
        ttnn.eval()
        ttnn_models.append(ttnn)
    return ttnn_models, t_bases


def infer_daics_mse(
    wdnn: DAICS_WDNN,
    X_full: np.ndarray,
    S_full: np.ndarray,
    plc_indices: List[List[int]],
    win_in: int = 60,
    horizon: int = 50,
    win_out: int = 4,
) -> np.ndarray:
    wdnn.eval()
    n = len(X_full)
    g_cnt = len(plc_indices)
    mse_mat = np.zeros((n, g_cnt), dtype=np.float32)
    starts, _, fut_idx = build_window_dataset(X_full, S_full, win_in, horizon, win_out=win_out, stride=1)

    preds_buf = [[] for _ in range(g_cnt)]
    with torch.inference_mode():
        for xb, y_fut, _ in iter_window_batches(X_full, S_full, starts, win_in, horizon, win_out, 4096, shuffle=False):
            outs = wdnn(xb)
            for g in range(g_cnt):
                err = ((outs[g][:, 0, :] - y_fut[:, 0, plc_indices[g]]) ** 2).mean(dim=1)
                preds_buf[g].append(err.numpy())

    for g in range(g_cnt):
        mse_mat[fut_idx, g] = np.concatenate(preds_buf[g])
    return mse_mat


def detect_daics(
    mse_mat: np.ndarray,
    ttnn_models: List[DAICS_TTNN],
    t_bases: List[float],
    act_te: np.ndarray,
    act_db: set,
    win_in: int = 60,
    horizon: int = 50,
    w_anom: int = 30,
    batch_s: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, g_cnt = mse_mat.shape
    thresholds = np.zeros_like(mse_mat)
    offs = np.arange(win_in)[None, :]
    for g, ttnn in enumerate(ttnn_models):
        med = median_filter(mse_mat[:, g], size=59, mode="nearest")
        valid_idx = np.arange(win_in + horizon, n)
        past_starts = valid_idx - horizon - win_in
        xw = med[past_starts[:, None] + offs].astype(np.float32)
        with torch.inference_mode():
            est = [ttnn(torch.from_numpy(xw[i : i + 4096])).numpy() for i in range(0, len(xw), 4096)]
        est_arr = np.concatenate(est)
        for i in range(0, len(valid_idx), batch_s):
            sl = valid_idx[i : i + batch_s]
            thresholds[sl, g] = t_bases[g] + float(est_arr[i : i + batch_s].max())
        thresholds[: win_in + horizon, g] = t_bases[g]

    act_anom = np.array([tuple(row) not in act_db for row in act_te], dtype=np.int32)
    sens_anom = np.zeros(n, dtype=np.int32)
    cnt = np.zeros(g_cnt, dtype=np.int32)
    exceed = mse_mat > thresholds
    for t in range(n):
        for g in range(g_cnt):
            cnt[g] = cnt[g] + 1 if exceed[t, g] else 0
        if np.any(cnt >= w_anom):
            sens_anom[t] = 1

    y_pred = np.maximum(act_anom, sens_anom)
    norm_ratio = (mse_mat / np.maximum(thresholds, 1e-6)).max(axis=1)
    comb_score = np.maximum(norm_ratio, act_anom * 5.0)
    return y_pred, comb_score, thresholds


def simulate_daics_fts(
    wdnn: DAICS_WDNN,
    X_te: np.ndarray,
    S_te: np.ndarray,
    act_te: np.ndarray,
    y_true: np.ndarray,
    ttnn_models: List[DAICS_TTNN],
    t_bases: List[float],
    act_db: set,
    plc_indices: List[List[int]],
    win_in: int = 60,
    horizon: int = 50,
    win_out: int = 4,
    w_anom: int = 30,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Causal streaming simulation of DAICS Algorithm 2 (Few-Time-Steps):
    Processes test stream chronologically in 15,000-second blocks; false alarms in block k
    update actuator DB A and fine-tune affected PLC output head(s) with L2 anchoring for blocks > k.
    """
    fts_wdnn = DAICS_WDNN(X_te.shape[1], win_in, win_out, [len(i) for i in plc_indices])
    fts_wdnn.load_state_dict(wdnn.state_dict())
    init_head_params = {
        g: [p.detach().clone() for p in fts_wdnn.output_heads[g].parameters()]
        for g in range(len(plc_indices))
    }
    fts_act_db = set(act_db)

    n = len(X_te)
    block_size = 15000
    mse_stream = np.zeros((n, len(plc_indices)), dtype=np.float32)
    act_anom_stream = np.zeros(n, dtype=np.int32)
    updates = 0
    offs = np.arange(win_in)[None, :]
    out_offs = np.arange(win_out)[None, :]

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        pad = min(start, win_in + horizon + win_out)
        b_x = X_te[start - pad : end]
        b_s = S_te[start - pad : end]
        b_mse = infer_daics_mse(fts_wdnn, b_x, b_s, plc_indices, win_in=win_in, horizon=horizon, win_out=win_out)
        mse_stream[start:end] = b_mse[pad:]
        act_anom_stream[start:end] = np.array([tuple(row) not in fts_act_db for row in act_te[start:end]], dtype=np.int32)

        # Check false alarms inside this block to adapt for subsequent blocks
        b_y = y_true[start:end]
        fa_act = np.where((act_anom_stream[start:end] == 1) & (b_y == 0))[0]
        for idx in fa_act:
            fts_act_db.add(tuple(act_te[start + idx]))
            updates += 1

        # Fine-tune heads that exceeded t_base * 1.5 during normal frames of this block
        norm_idx = np.where(b_y == 0)[0]
        if len(norm_idx) > 64:
            mean_norm_mse = mse_stream[start:end][norm_idx].mean(axis=0)
            for g in range(len(plc_indices)):
                if mean_norm_mse[g] > t_bases[g] * 1.5:
                    # Pick 32 clean normal samples from this block
                    pick = norm_idx[norm_idx >= (win_in + horizon - pad)]
                    cand = start + pick[-32:]
                    b_starts = cand - horizon - win_in
                    b_starts = b_starts[b_starts >= 0]
                    if len(b_starts) >= 16:
                        xb = torch.from_numpy(X_te[b_starts[:, None] + offs])
                        yb = torch.from_numpy(S_te[(b_starts + win_in + horizon - 1)[:, None] + out_offs])
                        opt = torch.optim.Adam(fts_wdnn.output_heads[g].parameters(), lr=5e-4)
                        fts_wdnn.train()
                        for _ in range(15):
                            outs = fts_wdnn(xb)
                            mse_l = F.mse_loss(outs[g], yb[:, :, plc_indices[g]])
                            anc = sum(((p - p0) ** 2).sum() for p, p0 in zip(fts_wdnn.output_heads[g].parameters(), init_head_params[g]))
                            loss = mse_l + 0.1 * anc
                            opt.zero_grad(); loss.backward(); opt.step()
                        updates += 1

    # Run TTNN + W_anom=30 over mse_stream, keeping causal act_anom_stream
    _, comb_score, thresholds = detect_daics(mse_stream, ttnn_models, t_bases, act_te, fts_act_db, win_in, horizon, w_anom)
    sens_anom = np.zeros(n, dtype=np.int32)
    cnt = np.zeros(len(plc_indices), dtype=np.int32)
    exceed = mse_stream > thresholds
    for t in range(n):
        for g in range(len(plc_indices)):
            cnt[g] = cnt[g] + 1 if exceed[t, g] else 0
        if np.any(cnt >= w_anom):
            sens_anom[t] = 1
    y_pred2 = np.maximum(act_anom_stream, sens_anom)
    return y_pred2, comb_score, updates


def train_residaics(
    X_tr: np.ndarray,
    S_tr: np.ndarray,
    X_va: np.ndarray,
    S_va: np.ndarray,
    plc_indices: List[List[int]],
    win_in: int = 45,
    h_mid: int = 15,
    h_long: int = 45,
) -> Tuple[ResiDAICSNet, Dict]:
    """
    Train ResiDAICSNet v2.1:
    - Dual-Horizon Forecasting (H_mid=15s, H_long=45s) eliminates last-step identity copying
    - Stochastic Gaussian noise augmentation (sigma in [0, 0.04]) for EMI resilience
    - Best-validation-loss checkpointing over 16 epochs (stride=8, bs=1024)
    - Per-sensor validation Median, IQR, and Q99.8 calibration.
    """
    num_sensors = S_tr.shape[1]
    num_actuators = X_tr.shape[1] - num_sensors
    plc_counts = [len(idx) for idx in plc_indices]

    model = ResiDAICSNet(num_sensors, num_actuators, win_in, plc_counts, hidden_dim=128)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 16
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    starts, _, _ = build_window_dataset(X_tr, S_tr, win_in, h_long, win_out=1, stride=8)
    va_starts, _, _ = build_window_dataset(X_va, S_va, win_in, h_long, win_out=1, stride=16)

    best_val_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        tot_loss, steps = 0.0, 0
        for xb, y_long, y_mid in iter_dual_horizon_batches(X_tr, S_tr, starts, win_in, h_mid, h_long, 1024, shuffle=True):
            xb_noisy = xb.clone()
            noise_std = torch.rand(xb.size(0), 1, 1) * 0.04
            xb_noisy[:, :, :num_sensors] += torch.randn_like(xb[:, :, :num_sensors]) * noise_std

            long_preds, mid_preds = model(xb_noisy)
            loss_l = sum(F.smooth_l1_loss(long_preds[g], y_long[:, plc_indices[g]], beta=0.05) for g in range(len(plc_indices)))
            loss_m = sum(F.smooth_l1_loss(mid_preds[g], y_mid[:, plc_indices[g]], beta=0.05) for g in range(len(plc_indices)))
            loss = 0.65 * loss_l + 0.35 * loss_m

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()); steps += 1
        scheduler.step()

        val_msg = ""
        if (epoch + 1) % 2 == 0 or epoch == epochs - 1:
            model.eval()
            v_loss, v_steps = 0.0, 0
            with torch.inference_mode():
                for xb, y_long, y_mid in iter_dual_horizon_batches(X_va, S_va, va_starts, win_in, h_mid, h_long, 2048, shuffle=False):
                    lp, mp = model(xb)
                    ll = sum(F.smooth_l1_loss(lp[g], y_long[:, plc_indices[g]], beta=0.05) for g in range(len(plc_indices)))
                    lm = sum(F.smooth_l1_loss(mp[g], y_mid[:, plc_indices[g]], beta=0.05) for g in range(len(plc_indices)))
                    v_loss += float((0.65 * ll + 0.35 * lm).item())
                    v_steps += 1
            mean_val = v_loss / max(1, v_steps)
            val_msg = f" | val_loss={mean_val:.5f}"
            if mean_val < best_val_loss:
                best_val_loss = mean_val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        print(f"  [ResiDAICS] Epoch {epoch+1}/{epochs} | loss={tot_loss/max(1,steps):.5f}{val_msg}")

    model.load_state_dict(best_state)
    val_err = infer_residaics_sensor_errors(model, X_va, S_va, plc_indices, win_in=win_in, h_mid=h_mid, h_long=h_long)
    valid_err = val_err[win_in + h_long :]

    sens_med = np.median(valid_err, axis=0)
    q75 = np.percentile(valid_err, 75, axis=0)
    q25 = np.percentile(valid_err, 25, axis=0)
    sens_scale = np.maximum((q75 - q25) / 1.349, 0.008)
    sens_q995 = np.quantile(valid_err, 0.995, axis=0)
    sens_q998 = np.quantile(valid_err, 0.998, axis=0)

    calib = {
        "sens_med": sens_med,
        "sens_scale": sens_scale,
        "sens_q995": sens_q995,
        "sens_q998": sens_q998,
    }
    return model, calib


def infer_residaics_sensor_errors(
    model: ResiDAICSNet,
    X_full: np.ndarray,
    S_full: np.ndarray,
    plc_indices: List[List[int]],
    win_in: int = 45,
    h_mid: int = 15,
    h_long: int = 45,
) -> np.ndarray:
    """Compute per-sensor dual-horizon absolute error aligned at target observation time t."""
    model.eval()
    n, num_sensors = S_full.shape
    starts = np.arange(0, n - win_in - h_long, 1, dtype=np.int32)
    cur_idx = starts + win_in - 1
    mid_idx = cur_idx + h_mid
    long_idx = cur_idx + h_long

    err_long = np.zeros((n, num_sensors), dtype=np.float32)
    err_mid = np.zeros((n, num_sensors), dtype=np.float32)

    with torch.inference_mode():
        l_buf = [[] for _ in range(len(plc_indices))]
        m_buf = [[] for _ in range(len(plc_indices))]
        for xb, y_long, y_mid in iter_dual_horizon_batches(X_full, S_full, starts, win_in, h_mid, h_long, 4096, shuffle=False):
            lp, mp = model(xb)
            for g, idxs in enumerate(plc_indices):
                l_buf[g].append(torch.abs(lp[g] - y_long[:, idxs]).numpy())
                m_buf[g].append(torch.abs(mp[g] - y_mid[:, idxs]).numpy())
        for g, idxs in enumerate(plc_indices):
            l_cat = np.concatenate(l_buf[g], axis=0)
            m_cat = np.concatenate(m_buf[g], axis=0)
            for k, col_i in enumerate(idxs):
                err_long[long_idx, col_i] = l_cat[:, k]
                err_mid[mid_idx, col_i] = m_cat[:, k]

    # Where long horizon hasn't warmed up yet (< win_in + h_long), rely on mid; after warmup blend 0.65 long + 0.35 mid
    blend = 0.65 * err_long + 0.35 * err_mid
    blend[: win_in + h_long] = err_mid[: win_in + h_long]
    return blend


def compute_plc_scores(
    err_mat: np.ndarray,
    calib: Dict,
    plc_indices: List[List[int]],
) -> np.ndarray:
    """Compute per-PLC standardized Top-k + Mean anomaly scores for telemetry UI and diagnostics."""
    z = np.maximum(0.0, (err_mat - calib["sens_med"][None, :]) / calib["sens_scale"][None, :])
    plc_scores = np.zeros((len(err_mat), len(plc_indices)), dtype=np.float32)
    for g, idxs in enumerate(plc_indices):
        zg = z[:, idxs]
        if zg.shape[1] == 1:
            plc_scores[:, g] = zg[:, 0]
        else:
            sorted_g = np.sort(zg, axis=1)
            k = min(2, zg.shape[1])
            plc_scores[:, g] = 0.65 * sorted_g[:, -k:].mean(axis=1) + 0.35 * zg.mean(axis=1)
    return plc_scores


def build_lag_features(S_norm: np.ndarray, act_norm: np.ndarray, lag: int = 10) -> np.ndarray:
    """Construct lag-velocity augmented vectors [S_t, 3*(S_t - S_{t-lag}), Act_t] for subspace PCA."""
    dS = np.zeros_like(S_norm)
    dS[lag:] = S_norm[lag:] - S_norm[:-lag]
    return np.concatenate([S_norm, dS * 3.0, act_norm], axis=1)


def build_multilag_features(S_norm: np.ndarray, act_norm: np.ndarray, lags: Tuple[int, ...] = (5, 15, 45)) -> np.ndarray:
    """Construct multi-scale lag-velocity augmented vectors [S_t, 2*(S_t - S_{t-k}), ..., Act_t]."""
    parts = [S_norm]
    for lag in lags:
        dS = np.zeros_like(S_norm)
        if len(S_norm) > lag:
            dS[lag:] = S_norm[lag:] - S_norm[:-lag]
        parts.append(dS * 2.0)
    parts.append(act_norm)
    return np.concatenate(parts, axis=1)


def build_duallag_features(S_norm: np.ndarray, act_norm: np.ndarray) -> np.ndarray:
    """Construct unstandardized dual-lag features [S_t, 3*(S_t - S_{t-10}), 2*(S_t - S_{t-30}), Act_t]."""
    d10 = np.zeros_like(S_norm)
    d30 = np.zeros_like(S_norm)
    if len(S_norm) > 10:
        d10[10:] = S_norm[10:] - S_norm[:-10]
    if len(S_norm) > 30:
        d30[30:] = S_norm[30:] - S_norm[:-30]
    return np.concatenate([S_norm, d10 * 3.0, d30 * 2.0, act_norm], axis=1)


def fit_multilag_pca_model(
    S_tr: np.ndarray,
    A_tr: np.ndarray,
    S_va: np.ndarray,
    A_va: np.ndarray,
    lags: Tuple[int, ...] = (5, 15, 45),
    topk: int = 8,
    seed: int = SEED,
) -> Tuple[Dict, float]:
    """
    Fit subspace PCA strictly on Train+Val normal data.
    - Compact stationary plants (num_sensors <= 32 and max Train->Val shift < 5 sigma) use
      unstandardized 20-PC dual-lag PCA ([S, 3*d10, 2*d30, Act]) for high precision & 15% EMI resilience.
    - High-dimensional or drifted plants (e.g., WADI) use drift-filtered standardized multi-lag PCA.
    """
    num_sensors = S_tr.shape[1]
    F_tr = build_multilag_features(S_tr, A_tr, lags=lags)
    F_va = build_multilag_features(S_va, A_va, lags=lags)

    f_mean = F_tr.mean(axis=0).astype(np.float32)
    f_std = np.maximum(F_tr.std(axis=0), 0.05).astype(np.float32)
    va_shift = np.abs(F_va.mean(axis=0) - f_mean) / f_std

    if num_sensors <= 32 and float(va_shift.max()) < 5.0:
        S_tr_d = np.clip(S_tr, 0.0, 1.0).astype(np.float32)
        S_va_d = np.clip(S_va, 0.0, 1.0).astype(np.float32)
        Fd_tr = build_duallag_features(S_tr_d, A_tr)
        Fd_va = build_duallag_features(S_va_d, A_va)
        pca = PCA(n_components=20, random_state=seed).fit(Fd_tr[::4])
        va_e = ((Fd_va[30:] - pca.inverse_transform(pca.transform(Fd_va[30:]))) ** 2).mean(axis=1)
        pca_q995 = float(np.quantile(va_e, 0.995))
        print(f"  [DualLag PCA] D={Fd_tr.shape[1]} -> n_comp=20 (var={pca.explained_variance_ratio_.sum():.3f})")
        return {"type": "duallag_unstd_pca", "pca": pca}, pca_q995

    keep = va_shift < 5.0
    if int(keep.sum()) < 8:
        keep = np.ones(F_tr.shape[1], dtype=bool)

    Z_tr = np.clip((F_tr[:, keep] - f_mean[keep]) / f_std[keep], -10.0, 10.0)
    Z_va = np.clip((F_va[:, keep] - f_mean[keep]) / f_std[keep], -10.0, 10.0)

    max_comp = min(48, max(16, Z_tr.shape[1] // 4))
    pca_full = PCA(n_components=max_comp, random_state=seed).fit(Z_tr[::4])
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    keep_comp = int(np.searchsorted(cum_var, 0.93) + 1)
    n_comp = max(16, min(max_comp, keep_comp))
    if n_comp < max_comp:
        pca = PCA(n_components=n_comp, random_state=seed).fit(Z_tr[::4])
    else:
        pca = pca_full
    print(f"  [MultiLag PCA] D={Z_tr.shape[1]} -> n_comp={n_comp} (var={pca.explained_variance_ratio_.sum():.3f})")

    warmup = max(lags)
    sq_va = (Z_va[warmup:] - pca.inverse_transform(pca.transform(Z_va[warmup:]))) ** 2
    res_scale = np.maximum(np.quantile(sq_va, 0.99, axis=0), 0.05).astype(np.float32)

    r_va = sq_va / res_scale[None, :]
    k_eff = min(topk, r_va.shape[1])
    score_va = 0.5 * np.sort(r_va, axis=1)[:, -k_eff:].mean(axis=1) + 0.5 * r_va.mean(axis=1)
    pca_q995 = float(np.quantile(score_va, 0.995))

    bundle = {
        "type": "multilag_std_pca",
        "pca": pca,
        "f_mean": f_mean,
        "f_std": f_std,
        "keep": keep,
        "res_scale": res_scale,
        "lags": lags,
        "topk": k_eff,
    }
    return bundle, pca_q995


def determine_actuator_policy(act_tr: np.ndarray, act_va: np.ndarray) -> Dict:
    """
    Determine from Train->Val normal splits whether global actuator tuples generalize (<1% unseen rate)
    or whether combinatorial actuator space requires marginal/corroborated checking.
    """
    tr_db = set(map(tuple, act_tr))
    unseen_rate = float(np.mean([tuple(r) not in tr_db for r in act_va]))
    marg_db = [set(map(int, np.unique(np.concatenate([act_tr[:, i], act_va[:, i]])))) for i in range(act_tr.shape[1])]
    mode = "global" if unseen_rate < 0.01 else "marginal_corroborated"
    print(f"  [Actuator Policy] Train->Val unseen tuple rate={unseen_rate:.5f} -> mode={mode}")
    return {"mode": mode, "val_unseen_rate": round(unseen_rate, 5), "marg_db": marg_db}


def compute_pca_lag_ratio(
    pca_lag,
    pca_q995: float,
    S_norm: np.ndarray,
    act_norm: np.ndarray,
    lag: int = 10,
    topk: int | None = None,
) -> np.ndarray:
    """Score lag-velocity features against a fitted PCA subspace (supports dual-lag, multi-lag standardized, and legacy PCA)."""
    if isinstance(pca_lag, dict) and pca_lag.get("type") == "duallag_unstd_pca":
        S_d = np.clip(S_norm, 0.0, 1.0).astype(np.float32)
        F_in = build_duallag_features(S_d, act_norm)
        err = ((F_in - pca_lag["pca"].inverse_transform(pca_lag["pca"].transform(F_in))) ** 2).mean(axis=1)
        return err / max(float(pca_q995), 1e-6)

    if isinstance(pca_lag, dict) and pca_lag.get("type") == "multilag_std_pca":
        F_in = build_multilag_features(S_norm, act_norm, lags=pca_lag["lags"])
        keep = pca_lag["keep"]
        Z = np.clip((F_in[:, keep] - pca_lag["f_mean"][keep]) / pca_lag["f_std"][keep], -10.0, 10.0)
        sq = (Z - pca_lag["pca"].inverse_transform(pca_lag["pca"].transform(Z))) ** 2
        r = sq / pca_lag["res_scale"][None, :]
        k_eff = min(int(pca_lag.get("topk", 8)), r.shape[1])
        err = 0.5 * np.sort(r, axis=1)[:, -k_eff:].mean(axis=1) + 0.5 * r.mean(axis=1)
        return err / max(float(pca_q995), 1e-6)

    F_in = build_lag_features(S_norm, act_norm, lag=lag)
    sq = (F_in - pca_lag.inverse_transform(pca_lag.transform(F_in))) ** 2
    if topk is not None and 0 < topk < sq.shape[1]:
        err = np.sort(sq, axis=1)[:, -topk:].mean(axis=1)
    else:
        err = sq.mean(axis=1)
    return err / max(float(pca_q995), 1e-6)


def fit_physics_invariants(
    S_tv_daics: np.ndarray,
    A_tv: np.ndarray,
    sensor_cols: List[str],
    actuator_cols: List[str],
) -> List[Dict]:
    """Discover 100%-consistent zero-flow actuator->sensor coupling invariants strictly on normal Train+Val."""
    invariants: List[Dict] = []
    for ai, aname in enumerate(actuator_cols):
        for val in np.unique(A_tv[:, ai]):
            mask = A_tv[:, ai] == val
            if int(mask.sum()) < 500 or int((~mask).sum()) < 500:
                continue
            for si, sname in enumerate(sensor_cols):
                if float((S_tv_daics[mask, si] > 0.04).mean()) == 0.0 and float((S_tv_daics[~mask, si] > 0.25).mean()) > 0.05:
                    invariants.append(
                        {
                            "actuator_idx": int(ai),
                            "actuator": aname,
                            "actuator_val": int(val),
                            "sensor_idx": int(si),
                            "sensor": sname,
                            "max_norm_val": round(float(S_tv_daics[mask, si].max()), 4),
                        }
                    )
    return invariants


def detect_residaics(
    err_mat: np.ndarray,
    calib: Dict,
    act_te: np.ndarray,
    act_db: set,
    plc_indices: List[List[int]],
    pca_lag_ratio: np.ndarray | None = None,
    win_in: int = 45,
    h_long: int = 45,
    mode: str = "high_acc",
    enable_drift_adapt: bool = True,
    solo_fault_limit: int | None = 600,
    act_policy: Dict | None = None,
    physics: List[Dict] | None = None,
    S_te_d: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    ResiDAICS v2.1 Detection Logic:
    1. Per-Sensor Attack-Gated Baseline Tracking (alpha=0.004) + solo calibration step-fault isolation.
    2. Joint Neural + Standardized Multi-Lag Subspace PCA Fusion.
    3. Multi-Sensor Consensus (8/12s quorum) & Causal Quorum (5/8s) with ZERO hangover tail.
    4. Transition-Debounced Actuator DB (>= 2s sustained unseen tuple, with marginal/corroborated
       generalization guard for high-dimensional actuator spaces like WADI).
    """
    n, m = err_mat.shape
    base_thr = np.maximum(calib["sens_q998"] * 1.15, calib["sens_med"] + 5.5 * calib["sens_scale"])
    run_base = calib["sens_med"].copy()
    alpha_ema = 0.004

    act_raw = np.array([tuple(row) not in act_db for row in act_te], dtype=np.int32)
    policy_mode = act_policy.get("mode", "global") if act_policy else "global"
    if policy_mode == "marginal_corroborated":
        marg_db = act_policy["marg_db"]
        marg_unseen = np.zeros(n, dtype=np.int32)
        for col_i, allowed in enumerate(marg_db):
            marg_unseen |= np.isin(act_te[:, col_i], list(allowed), invert=True).astype(np.int32)
        solo_act_gate = marg_unseen
    else:
        marg_unseen = None
        solo_act_gate = act_raw

    sens_ratios = np.zeros((n, m), dtype=np.float32)
    solo_streak = np.zeros(m, dtype=np.int32)
    start_t = win_in + h_long

    for t in range(n):
        thr_t = base_thr + np.maximum(0.0, run_base - calib["sens_med"]) * 1.20
        r = err_mat[t] / np.maximum(thr_t, 1e-5)
        sens_ratios[t] = r
        if enable_drift_adapt and t >= start_t:
            ex = r > 1.0
            n_ex = int(ex.sum())
            if n_ex <= 2:
                ok = ~ex
                run_base[ok] = (1.0 - alpha_ema) * run_base[ok] + alpha_ema * err_mat[t, ok]
            if solo_fault_limit is not None and n_ex == 1 and solo_act_gate[t] == 0:
                idx1 = int(np.argmax(ex))
                solo_streak[idx1] += 1
                solo_streak[np.arange(m) != idx1] = 0
                if solo_streak[idx1] >= solo_fault_limit:
                    run_base[idx1] = 0.95 * run_base[idx1] + 0.05 * err_mat[t, idx1]
            else:
                solo_streak[:] = 0

    max_sens = sens_ratios.max(axis=1)
    if mode == "high_rec":
        sens_stat = max_sens
    elif m > 6:
        top2_sens = np.sort(sens_ratios, axis=1)[:, -2:].mean(axis=1)
        sens_stat = 0.70 * max_sens + 0.30 * top2_sens
    else:
        sens_stat = max_sens

    if pca_lag_ratio is None:
        pca_lag_ratio = sens_stat

    if mode == "high_rec":
        w_nn = 0.35
        thr_b = 1.02
        blend = w_nn * sens_stat + (1.0 - w_nn) * pca_lag_ratio
        ex_b = (blend > thr_b).astype(np.int32)
        cs_b = np.cumsum(np.r_[0, ex_b])
        q_b = np.zeros(n, dtype=np.int32)
        if n >= 8:
            q_b[7:] = ((cs_b[8:] - cs_b[:-8]) >= 5).astype(np.int32)
        ex_s = (sens_stat > 1.15).astype(np.int32)
        cs_s = np.cumsum(np.r_[0, ex_s])
        q_s = np.zeros(n, dtype=np.int32)
        if n >= 25:
            q_s[24:] = ((cs_s[25:] - cs_s[:-25]) >= 18).astype(np.int32)
        sens_anom = np.maximum(q_b, q_s)
    else:
        w_nn = 0.25 if m <= 32 else 0.35
        thr_b = 1.30 if m <= 32 else 1.24
        ts_thr = 1.45 if m <= 32 else 1.15
        blend = w_nn * sens_stat + (1.0 - w_nn) * pca_lag_ratio
        ex_b = (blend > thr_b).astype(np.int32)
        cs_b = np.cumsum(np.r_[0, ex_b])
        q_b = np.zeros(n, dtype=np.int32)
        if n >= 8:
            q_b[7:] = ((cs_b[8:] - cs_b[:-8]) >= 5).astype(np.int32)
        k_req = max(2, round(m * 0.07))
        two_sens = ((sens_ratios > ts_thr).sum(axis=1) >= k_req).astype(np.int32)
        cs2 = np.cumsum(np.r_[0, two_sens])
        q2 = np.zeros(n, dtype=np.int32)
        if n >= 12:
            q2[11:] = ((cs2[12:] - cs2[:-12]) >= 8).astype(np.int32)
        sens_anom = np.maximum(q_b, q2)

    if policy_mode == "marginal_corroborated":
        cor_thr = 0.35 if mode == "high_rec" else 0.98
        corrob = blend > cor_thr
        eff_act_raw = np.where(marg_unseen == 1, 1, (act_raw == 1) & corrob).astype(np.int32)
    else:
        eff_act_raw = act_raw

    act_anom = np.zeros(n, dtype=np.int32)
    c_act = 0
    for t in range(n):
        c_act = c_act + 1 if eff_act_raw[t] else 0
        if c_act >= 2:
            act_anom[t] = 1

    phys_anom = np.zeros(n, dtype=np.int32)
    if physics and S_te_d is not None and len(S_te_d) == n:
        phys_raw = np.zeros(n, dtype=np.int32)
        for inv in physics:
            ai, av, si = inv["actuator_idx"], inv["actuator_val"], inv["sensor_idx"]
            if ai < act_te.shape[1] and si < S_te_d.shape[1]:
                phys_raw |= ((act_te[:, ai] == av) & (S_te_d[:, si] > 0.08)).astype(np.int32)
        c_phys = 0
        for t in range(n):
            c_phys = c_phys + 1 if phys_raw[t] else 0
            if c_phys >= 2:
                phys_anom[t] = 1

    y_pred = np.maximum(sens_anom, np.maximum(act_anom, phys_anom))

    plc_scores = np.zeros((n, len(plc_indices)), dtype=np.float32)
    for g, idxs in enumerate(plc_indices):
        rg = sens_ratios[:, idxs]
        if rg.shape[1] == 1:
            plc_scores[:, g] = rg[:, 0]
        else:
            sr = np.sort(rg, axis=1)
            k = min(2, rg.shape[1])
            plc_scores[:, g] = 0.65 * sr[:, -k:].mean(axis=1) + 0.35 * rg.mean(axis=1)

    plc_thr_trace = np.ones_like(plc_scores, dtype=np.float32)
    rank_blend = (0.10 * sens_stat + 0.90 * pca_lag_ratio) if m > 32 else blend
    comb_score = np.maximum(rank_blend, np.maximum(act_anom, phys_anom) * 4.0)
    return y_pred, comb_score, plc_scores, plc_thr_trace


def simulate_residaics_fts(
    model: ResiDAICSNet,
    calib: Dict,
    X_te: np.ndarray,
    S_te: np.ndarray,
    act_te: np.ndarray,
    y_true: np.ndarray,
    act_db: set,
    plc_indices: List[List[int]],
    pca_lag_ratio: np.ndarray | None = None,
    win_in: int = 45,
    h_mid: int = 15,
    h_long: int = 45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Causal streaming L2-anchored Few-Time-Steps adaptation for ResiDAICS."""
    num_sensors = S_te.shape[1]
    num_actuators = X_te.shape[1] - num_sensors
    fts_model = ResiDAICSNet(num_sensors, num_actuators, win_in, [len(i) for i in plc_indices], hidden_dim=128)
    fts_model.load_state_dict(model.state_dict())
    init_params = {
        g: (
            [p.detach().clone() for p in fts_model.long_heads[g].parameters()],
            [p.detach().clone() for p in fts_model.mid_heads[g].parameters()],
        )
        for g in range(len(plc_indices))
    }
    fts_act_db = set(act_db)

    n = len(X_te)
    block_size = 25000
    err_stream = np.zeros((n, num_sensors), dtype=np.float32)
    act_db_stream_mask = np.zeros(n, dtype=np.int32)
    updates = 0
    offs = np.arange(win_in)[None, :]

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        pad = min(start, win_in + h_long)
        b_err = infer_residaics_sensor_errors(
            fts_model, X_te[start - pad : end], S_te[start - pad : end], plc_indices, win_in=win_in, h_mid=h_mid, h_long=h_long
        )
        err_stream[start:end] = b_err[pad:]
        act_raw_b = np.array([tuple(row) not in fts_act_db for row in act_te[start:end]], dtype=np.int32)
        act_db_stream_mask[start:end] = act_raw_b

        b_y = y_true[start:end]
        for idx in np.where((act_raw_b == 1) & (b_y == 0))[0]:
            fts_act_db.add(tuple(act_te[start + idx]))
            updates += 1

        # Fine-tune heads that exceeded calibrated median*3 during normal segments of this block
        norm_idx = np.where(b_y == 0)[0]
        if len(norm_idx) > 64:
            b_sub_err = err_stream[start:end][norm_idx]
            pick = norm_idx[norm_idx >= (win_in + h_long)]
            if len(pick) >= 32:
                cand = start + pick[-32:]
                b_starts = cand - h_long - win_in
                b_starts = b_starts[b_starts >= 0]
                if len(b_starts) >= 16:
                    xb = torch.from_numpy(X_te[b_starts[:, None] + offs])
                    y_mid = torch.from_numpy(S_te[b_starts + win_in - 1 + h_mid])
                    y_long = torch.from_numpy(S_te[b_starts + win_in - 1 + h_long])
                    for g, idxs in enumerate(plc_indices):
                        if (b_sub_err[:, idxs].mean(axis=0) > calib["sens_q998"][idxs]).any():
                            params = list(fts_model.long_heads[g].parameters()) + list(fts_model.mid_heads[g].parameters())
                            opt = torch.optim.Adam(params, lr=5e-4)
                            l0, m0 = init_params[g]
                            fts_model.train()
                            for _ in range(15):
                                lp, mp = fts_model(xb)
                                pred_l = 0.65 * F.smooth_l1_loss(lp[g], y_long[:, idxs], beta=0.05) + \
                                         0.35 * F.smooth_l1_loss(mp[g], y_mid[:, idxs], beta=0.05)
                                anc = sum(((p - p0) ** 2).sum() for p, p0 in zip(fts_model.long_heads[g].parameters(), l0)) + \
                                      sum(((p - p0) ** 2).sum() for p, p0 in zip(fts_model.mid_heads[g].parameters(), m0))
                                loss = pred_l + 0.1 * anc
                                opt.zero_grad(); loss.backward(); opt.step()
                            updates += 1

    y_pred2, score2, plc_scores2, thr_trace2 = detect_residaics(
        err_stream, calib, act_te, fts_act_db, plc_indices, pca_lag_ratio=pca_lag_ratio, win_in=win_in, h_long=h_long
    )
    # Apply causal debounced actuator stream
    act_anom = np.zeros(n, dtype=np.int32)
    c_act = 0
    for t in range(n):
        c_act = c_act + 1 if act_db_stream_mask[t] else 0
        if c_act >= 2:
            act_anom[t] = 1
    return np.maximum(y_pred2, act_anom), np.maximum(score2, act_anom * 4.0), plc_scores2, thr_trace2, updates


def run_classical_baselines(
    X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray, y_test: np.ndarray, episodes: List[Dict]
) -> Dict[str, Dict]:
    results = {}
    print("Training Windowed-PCA baseline...")
    t0 = time.time()
    pca = PCA(n_components=12, random_state=SEED).fit(X_tr[::4])
    va_err = ((X_va - pca.inverse_transform(pca.transform(X_va))) ** 2).mean(axis=1)
    thr_pca = float(np.quantile(va_err, 0.995))
    te_err = ((X_te - pca.inverse_transform(pca.transform(X_te))) ** 2).mean(axis=1)
    m_pca = compute_all_metrics(y_test, (te_err > thr_pca).astype(np.int32), episodes, scores=te_err)
    m_pca["train_time_sec"] = round(time.time() - t0, 2)
    results["Windowed-PCA"] = m_pca

    print("Training Isolation Forest baseline...")
    t0 = time.time()
    iforest = IsolationForest(n_estimators=100, contamination=0.005, max_samples=4096, random_state=SEED, n_jobs=-1).fit(X_tr[::8])
    thr_if = float(np.quantile(-iforest.score_samples(X_va[::4]), 0.995))
    te_if = -iforest.score_samples(X_te)
    m_if = compute_all_metrics(y_test, (te_if > thr_if).astype(np.int32), episodes, scores=te_if)
    m_if["train_time_sec"] = round(time.time() - t0, 2)
    results["IsolationForest"] = m_if

    print("Training K-Means Distance Anomaly baseline (HMS-IDS stage)...")
    t0 = time.time()
    km = MiniBatchKMeans(n_clusters=64, batch_size=2048, random_state=SEED, n_init=3).fit(X_tr[::4])
    thr_km = float(np.quantile(km.transform(X_va).min(axis=1), 0.995))
    te_dist = km.transform(X_te).min(axis=1)
    m_km = compute_all_metrics(y_test, (te_dist > thr_km).astype(np.int32), episodes, scores=te_dist)
    m_km["train_time_sec"] = round(time.time() - t0, 2)
    results["KMeans-IDS"] = m_km
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-baselines", action="store_true")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta, npz = load_cached_data()

    plc_indices = [meta["plc_sensor_indices"][p] for p in PLC_NAMES]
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

    all_results: Dict[str, Dict] = {}

    if args.reuse_baselines and RESULTS_PATH.exists():
        print("Reusing pre-computed baseline results (PCA, IF, KMeans, AE, 1D-CNN, DAICS No-FTS)...")
        with open(RESULTS_PATH) as f:
            prev = json.load(f)
        for k in ["Windowed-PCA", "IsolationForest", "KMeans-IDS", "Autoencoder", "1D-CNN", "DAICS (No-FTS)"]:
            if k in prev["models"]:
                all_results[k] = prev["models"][k]
        prev_noise = prev.get("noise_stress", {})

        # Load saved DAICS WDNN + train quick TTNN from Val MSE + re-run L2-anchored DAICS FTS
        wdnn = DAICS_WDNN(X_tr_d.shape[1], 60, 4, [len(i) for i in plc_indices])
        wdnn.load_state_dict(torch.load(MODELS_DIR / "daics_wdnn.pt", map_location="cpu"))
        val_mse_g = infer_daics_mse(wdnn, X_va_d, S_va_d, plc_indices)
        ttnn_models, t_bases = train_ttnn_from_val_mse(val_mse_g)
        daics_train_sec = all_results["DAICS (No-FTS)"].get("train_time_sec", 0.0)
        daics_mse = np.load(TRACES_PATH)["daics_mse"]
        m_daics_nofts = all_results["DAICS (No-FTS)"]
        y_daics_nofts = np.load(TRACES_PATH)["daics_pred"]

        # Train CNN quickly if we need noise curve, or reuse prev_noise['1D-CNN'] & prev_noise['DAICS']
        reuse_cnn_daics_noise = ("1D-CNN" in prev_noise and "DAICS" in prev_noise and len(prev_noise["1D-CNN"]) == 7)
    else:
        reuse_cnn_daics_noise = False
        all_results.update(run_classical_baselines(X_tr_d, X_va_d, X_te_d, y_test, episodes))

        print("Training Baseline Autoencoder...")
        t0 = time.time()
        ae_model, ae_thr = train_baseline_ae(X_tr_d, S_tr_d, S_va_d, X_va_d)
        ae_scores = score_baseline_ae(ae_model, X_te_d, S_te_d)
        m_ae = compute_all_metrics(y_test, (ae_scores > ae_thr).astype(np.int32), episodes, scores=ae_scores)
        m_ae["train_time_sec"] = round(time.time() - t0, 2)
        all_results["Autoencoder"] = m_ae

        print("Training Baseline 1D-CNN...")
        t0 = time.time()
        cnn_model, cnn_thr = train_baseline_cnn(X_tr_d, S_tr_d, X_va_d, S_va_d)
        cnn_scores = infer_pointwise_cnn(cnn_model, X_te_d, S_te_d)
        m_cnn = compute_all_metrics(y_test, (cnn_scores > cnn_thr).astype(np.int32), episodes, scores=cnn_scores)
        m_cnn["train_time_sec"] = round(time.time() - t0, 2)
        all_results["1D-CNN"] = m_cnn

        print("Training DAICS (WDNN + TTNN)...")
        t0 = time.time()
        wdnn, ttnn_models, t_bases = train_daics(X_tr_d, S_tr_d, X_va_d, S_va_d, plc_indices)
        daics_train_sec = round(time.time() - t0, 2)
        t_inf = time.time()
        daics_mse = infer_daics_mse(wdnn, X_te_d, S_te_d, plc_indices)
        y_daics_nofts, score_daics_nofts, _ = detect_daics(daics_mse, ttnn_models, t_bases, act_te, act_db)
        m_daics_nofts = compute_all_metrics(y_test, y_daics_nofts, episodes, scores=score_daics_nofts)
        m_daics_nofts["train_time_sec"] = daics_train_sec
        m_daics_nofts["test_time_sec"] = round(time.time() - t_inf, 2)
        all_results["DAICS (No-FTS)"] = m_daics_nofts

    print("Evaluating L2-Anchored DAICS (FTS)...")
    y_daics_fts, score_daics_fts, daics_fts_updates = simulate_daics_fts(
        wdnn, X_te_d, S_te_d, act_te, y_test, ttnn_models, t_bases, act_db, plc_indices
    )
    m_daics_fts = compute_all_metrics(y_test, y_daics_fts, episodes, scores=score_daics_fts)
    m_daics_fts["fts_updates"] = daics_fts_updates
    m_daics_fts["train_time_sec"] = daics_train_sec
    all_results["DAICS (FTS)"] = m_daics_fts
    print(f"  [DAICS FTS] Acc={m_daics_fts['accuracy']:.4f} Prec={m_daics_fts['precision']:.4f} Rec={m_daics_fts['recall']:.4f} F1={m_daics_fts['f1']:.4f} Det={m_daics_fts['detected_total']}/35")

    print("Training Proposed ResiDAICS v2.1...")
    t0 = time.time()
    resi_model, resi_calib = train_residaics(X_tr_r, S_tr_r, X_va_r, S_va_r, plc_indices)
    resi_train_sec = round(time.time() - t0, 2)

    pca_lag, pca_q995 = fit_multilag_pca_model(S_tr_r, npz["X_act_tr_norm"], S_va_r, npz["X_act_va_norm"])
    act_policy = determine_actuator_policy(act_tr, act_va)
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

    m_resi_acc = compute_all_metrics(y_test, y_resi_acc, episodes, scores=score_resi_acc)
    m_resi_acc["train_time_sec"] = resi_train_sec
    m_resi_acc["test_time_sec"] = resi_inf_sec
    all_results["ResiDAICS (High-Acc)"] = m_resi_acc
    print(f"  [ResiDAICS High-Rec] Acc={m_resi_rec['accuracy']:.4f} Prec={m_resi_rec['precision']:.4f} Rec={m_resi_rec['recall']:.4f} F1={m_resi_rec['f1']:.4f} Det={m_resi_rec['detected_total']}/35 FA/hr={m_resi_rec['interventions_per_hour']}")
    print(f"  [ResiDAICS High-Acc] Acc={m_resi_acc['accuracy']:.4f} Prec={m_resi_acc['precision']:.4f} Rec={m_resi_acc['recall']:.4f} F1={m_resi_acc['f1']:.4f} Det={m_resi_acc['detected_total']}/35 FA/hr={m_resi_acc['interventions_per_hour']}")

    print("Running Noise Stress Test (sigma = 0, 1, 2, 3, 5, 10, 15% of sensor std)...")
    s_std = npz["s_std"]
    s_range = npz["s_range"]
    noise_levels = [0, 1, 2, 3, 5, 10, 15]
    noise_results = {"levels": noise_levels, "ResiDAICS": [], "DAICS": [], "1D-CNN": []}
    rng = np.random.default_rng(SEED)
    base_noise = rng.standard_normal(npz["X_sens_te_raw"].shape, dtype=np.float32)

    for idx_lv, sigma in enumerate(noise_levels):
        if sigma == 0:
            mr = m_resi_acc
        else:
            S_te_noisy_raw = npz["X_sens_te_raw"] + base_noise * (sigma / 100.0) * s_std[None, :]
            S_n_norm = (S_te_noisy_raw - npz["s_min"]) / s_range
            S_n_d = np.clip(S_n_norm, 0.0, 1.0).astype(np.float32)
            S_n_r = np.clip(S_n_norm, -0.5, 2.0).astype(np.float32)
            X_n_r = np.concatenate([S_n_r, npz["X_act_te_norm"]], axis=1)
            pca_n_r = compute_pca_lag_ratio(pca_lag, pca_q995, S_n_r, npz["X_act_te_norm"])
            r_err = infer_residaics_sensor_errors(resi_model, X_n_r, S_n_r, plc_indices)
            y_r_n, s_r_n, _, _ = detect_residaics(r_err, resi_calib, act_te, act_db, plc_indices, pca_lag_ratio=pca_n_r, mode="high_acc", act_policy=act_policy, physics=physics, S_te_d=S_n_d)
            mr = compute_all_metrics(y_test, y_r_n, episodes, scores=s_r_n)

        noise_results["ResiDAICS"].append({k: mr[k] for k in ["accuracy", "precision", "recall", "f1", "detected_total"]})
        if reuse_cnn_daics_noise:
            noise_results["DAICS"].append(prev_noise["DAICS"][idx_lv])
            noise_results["1D-CNN"].append(prev_noise["1D-CNN"][idx_lv])
        else:
            if sigma == 0:
                md, mc = m_daics_nofts, all_results["1D-CNN"]
            else:
                S_te_noisy_raw = npz["X_sens_te_raw"] + base_noise * (sigma / 100.0) * s_std[None, :]
                S_n_d = np.clip((S_te_noisy_raw - npz["s_min"]) / s_range, 0.0, 1.0).astype(np.float32)
                X_n_d = np.concatenate([S_n_d, npz["X_act_te_norm"]], axis=1)
                d_mse = infer_daics_mse(wdnn, X_n_d, S_n_d, plc_indices)
                y_d_n, s_d_n, _ = detect_daics(d_mse, ttnn_models, t_bases, act_te, act_db)
                md = compute_all_metrics(y_test, y_d_n, episodes, scores=s_d_n)
                c_sc = infer_pointwise_cnn(cnn_model, X_n_d, S_n_d)
                mc = compute_all_metrics(y_test, (c_sc > cnn_thr).astype(np.int32), episodes, scores=c_sc)
            noise_results["DAICS"].append({k: md[k] for k in ["accuracy", "precision", "recall", "f1", "detected_total"]})
            noise_results["1D-CNN"].append({k: mc[k] for k in ["accuracy", "precision", "recall", "f1", "detected_total"]})

        print(f"  sigma={sigma:2d}% | ResiDAICS F1={mr['f1']:.4f} Rec={mr['recall']:.4f} Atk={mr['detected_total']}/35")

    torch.save(resi_model.state_dict(), MODELS_DIR / "residaics.pt")
    torch.save(wdnn.state_dict(), MODELS_DIR / "daics_wdnn.pt")
    joblib.dump(
        {
            "calib": resi_calib,
            "act_db": act_db,
            "act_policy": act_policy,
            "t_bases": t_bases,
            "pca_lag": pca_lag,
            "pca_q995": pca_q995,
            "pca_topk": None,
            "physics": physics,
        },
        MODELS_DIR / "artifacts.joblib",
    )

    np.savez_compressed(
        TRACES_PATH,
        resi_plc_scores=resi_plc_scores.astype(np.float32),
        resi_thr_trace=resi_thr_trace.astype(np.float32),
        resi_pred=y_resi_acc.astype(np.int8),
        resi_rec_pred=y_resi_rec.astype(np.int8),
        daics_pred=y_daics_nofts.astype(np.int8),
        daics_fts_pred=y_daics_fts.astype(np.int8),
        daics_mse=daics_mse.astype(np.float32),
    )

    payload = {
        "models": all_results,
        "noise_stress": noise_results,
        "published_daics_reference": {
            "precision": 0.9185,
            "recall": 0.8616,
            "f1": 0.8892,
            "detected_attacks": "33(1)/36",
            "no_fts_f1": 0.777,
            "interventions_per_hour": 6.6,
        },
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n=== SUMMARY COMPARISON TABLE ===")
    for name in ["Windowed-PCA", "IsolationForest", "KMeans-IDS", "Autoencoder", "1D-CNN", "DAICS (No-FTS)", "DAICS (FTS)", "ResiDAICS (High-Rec)", "ResiDAICS (High-Acc)"]:
        if name not in all_results:
            continue
        m = all_results[name]
        print(
            f"{name:18s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1']:.4f} | Det={m['detected_total']}/35 | "
            f"MTTD={m['mean_latency_sec']}s | FA/hr={m['interventions_per_hour']}"
        )


if __name__ == "__main__":
    main()
