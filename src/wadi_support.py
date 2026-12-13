"""
WADI (Water Distribution) dataset schema and loader for ResiDAICS.
Supports the 123-attribute WADI testbed (69 sensors + 54 actuators across 3 sub-processes:
Primary Grid, Secondary Distribution Grid, and Return Water Grid) as evaluated in
Abdelaty et al. (IEEE TETC 2022).

To execute live experiments on WADI, place WADI_14days_new.csv and WADI_attackdataLABLE.csv
under: <project_root>/extracted/WADI/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_pipeline import ARTIFACTS_DIR, extract_attack_episodes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WADI_DIR = PROJECT_ROOT / "extracted" / "WADI"
WADI_CACHE_PATH = ARTIFACTS_DIR / "wadi_processed.npz"
WADI_META_PATH = ARTIFACTS_DIR / "wadi_meta.json"

WADI_DROP_COLS = {
    "Row",
    "Date",
    "Time",
    "2_LS_001_AL",
    "2_LS_002_AL",
    "2_P_001_STATUS",
    "2_P_002_STATUS",
}
WADI_PLC_NAMES = ["WADI_P1_Primary", "WADI_P2_Secondary", "WADI_P3_Return"]


def _assign_wadi_plc(col: str) -> str:
    if col.startswith("1_"):
        return "WADI_P1_Primary"
    if col.startswith(("2_", "2A_", "2B_")):
        return "WADI_P2_Secondary"
    return "WADI_P3_Return"


def _is_wadi_actuator(col: str) -> bool:
    return col.endswith(("_STATUS", "_AL", "_AH")) or col == "PLANT_START_STOP_LOG"


def check_wadi_available() -> Dict:
    """Check whether raw WADI CSV files exist in the local workspace."""
    normal_candidates = [
        WADI_DIR / "WADI_14days_new.csv",
        WADI_DIR / "WADI_14days.csv",
    ]
    attack_candidates = [
        WADI_DIR / "WADI_attackdataLABLE.csv",
        WADI_DIR / "WADI_attackdata_LABLE.csv",
        WADI_DIR / "WADI_attackdata.csv",
    ]
    n_path = next((p for p in normal_candidates if p.exists()), None)
    a_path = next((p for p in attack_candidates if p.exists()), None)
    return {
        "available": (n_path is not None and a_path is not None),
        "wadi_dir": str(WADI_DIR),
        "normal_path": str(n_path) if n_path else None,
        "attack_path": str(a_path) if a_path else None,
    }


def load_wadi_datasets() -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Load WADI 14-day normal and 2-day attack CSVs if present on disk."""
    info = check_wadi_available()
    if not info["available"]:
        return None
    df_norm = pd.read_csv(info["normal_path"], low_memory=False)
    df_atk = pd.read_csv(info["attack_path"], skiprows=1, low_memory=False)
    df_norm.columns = [c.strip() for c in df_norm.columns]
    df_atk.columns = [c.strip() for c in df_atk.columns]
    return df_norm, df_atk


def build_and_cache_wadi(force: bool = False) -> Dict:
    """Clean, partition (69 sensors + 54 actuators across 3 sub-processes), scale, and cache WADI."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if WADI_CACHE_PATH.exists() and WADI_META_PATH.exists() and not force:
        with open(WADI_META_PATH) as f:
            return json.load(f)

    loaded = load_wadi_datasets()
    if loaded is None:
        raise FileNotFoundError(f"WADI CSVs not found under {WADI_DIR}")
    df_norm, df_atk = loaded

    # Drop trailing empty/NaN metadata rows in WADI_attackdataLABLE.csv
    df_atk = df_atk.dropna(subset=["Date", "Time"]).reset_index(drop=True)

    lbl_candidates = [c for c in df_atk.columns if "LABLE" in c or "Attack" in c]
    if not lbl_candidates:
        raise ValueError("Could not locate attack label column in WADI attack CSV.")
    lbl_col = lbl_candidates[0]

    feat_cols = [c for c in df_norm.columns if c not in WADI_DROP_COLS]
    sensors_by_plc: Dict[str, List[str]] = {p: [] for p in WADI_PLC_NAMES}
    actuators_by_plc: Dict[str, List[str]] = {p: [] for p in WADI_PLC_NAMES}
    for col in feat_cols:
        plc = _assign_wadi_plc(col)
        if _is_wadi_actuator(col):
            actuators_by_plc[plc].append(col)
        else:
            sensors_by_plc[plc].append(col)

    sensor_cols = [s for p in WADI_PLC_NAMES for s in sensors_by_plc[p]]
    actuator_cols = [a for p in WADI_PLC_NAMES for a in actuators_by_plc[p]]

    # Fill isolated sensor/actuator NaNs chronologically
    df_norm_feat = df_norm[sensor_cols + actuator_cols].ffill().bfill()
    df_atk_feat = df_atk[sensor_cols + actuator_cols].ffill().bfill()

    n_train = int(len(df_norm_feat) * 0.80)
    train_df = df_norm_feat.iloc[:n_train].reset_index(drop=True)
    val_df = df_norm_feat.iloc[n_train:].reset_index(drop=True)

    X_sens_tr = train_df[sensor_cols].astype(np.float32).values
    X_sens_va = val_df[sensor_cols].astype(np.float32).values
    X_sens_te = df_atk_feat[sensor_cols].astype(np.float32).values

    s_min = X_sens_tr.min(axis=0)
    s_max = X_sens_tr.max(axis=0)
    s_range = np.where((s_max - s_min) < 1e-6, 1.0, s_max - s_min)
    s_std = X_sens_tr.std(axis=0)

    X_sens_tr_norm = (X_sens_tr - s_min) / s_range
    X_sens_va_norm = (X_sens_va - s_min) / s_range
    X_sens_te_norm = (X_sens_te - s_min) / s_range

    X_sens_tr_daics = np.clip(X_sens_tr_norm, 0.0, 1.0)
    X_sens_va_daics = np.clip(X_sens_va_norm, 0.0, 1.0)
    X_sens_te_daics = np.clip(X_sens_te_norm, 0.0, 1.0)

    X_act_tr = train_df[actuator_cols].astype(np.int16).values
    X_act_va = val_df[actuator_cols].astype(np.int16).values
    X_act_te = df_atk_feat[actuator_cols].astype(np.int16).values

    X_act_tr_norm = X_act_tr.astype(np.float32) / 2.0
    X_act_va_norm = X_act_va.astype(np.float32) / 2.0
    X_act_te_norm = X_act_te.astype(np.float32) / 2.0

    y_test = (df_atk[lbl_col].astype(int).values == -1).astype(np.int8)
    ts_test = (df_atk["Date"].astype(str).str.strip() + " " + df_atk["Time"].astype(str).str.strip()).to_numpy(dtype=str)
    episodes = extract_attack_episodes(y_test, ts_test)

    plc_sensor_indices: Dict[str, List[int]] = {}
    offset = 0
    for p in WADI_PLC_NAMES:
        cnt = len(sensors_by_plc[p])
        plc_sensor_indices[p] = list(range(offset, offset + cnt))
        offset += cnt

    np.savez_compressed(
        WADI_CACHE_PATH,
        X_sens_tr_raw=X_sens_tr,
        X_sens_va_raw=X_sens_va,
        X_sens_te_raw=X_sens_te,
        X_sens_tr_norm=X_sens_tr_norm.astype(np.float32),
        X_sens_va_norm=X_sens_va_norm.astype(np.float32),
        X_sens_te_norm=X_sens_te_norm.astype(np.float32),
        X_sens_tr_daics=X_sens_tr_daics.astype(np.float32),
        X_sens_va_daics=X_sens_va_daics.astype(np.float32),
        X_sens_te_daics=X_sens_te_daics.astype(np.float32),
        X_act_tr=X_act_tr,
        X_act_va=X_act_va,
        X_act_te=X_act_te,
        X_act_tr_norm=X_act_tr_norm,
        X_act_va_norm=X_act_va_norm,
        X_act_te_norm=X_act_te_norm,
        y_test=y_test,
        ts_test=ts_test,
        s_min=s_min,
        s_max=s_max,
        s_range=s_range,
        s_std=s_std,
    )

    meta = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(df_atk_feat)),
        "test_normal_rows": int((y_test == 0).sum()),
        "test_attack_rows": int((y_test == 1).sum()),
        "num_sensors": len(sensor_cols),
        "num_actuators": len(actuator_cols),
        "sensor_cols": sensor_cols,
        "actuator_cols": actuator_cols,
        "plc_names": WADI_PLC_NAMES,
        "sensors_by_plc": sensors_by_plc,
        "actuators_by_plc": actuators_by_plc,
        "plc_sensor_indices": plc_sensor_indices,
        "attack_episodes": episodes,
    }
    with open(WADI_META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Cached WADI dataset: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(df_atk_feat):,} "
        f"| {len(sensor_cols)}S / {len(actuator_cols)}A | {len(episodes)} episodes ({int(y_test.sum()):,} attack pts)."
    )
    return meta


def load_cached_wadi() -> Tuple[Dict, np.lib.npyio.NpzFile]:
    if not WADI_CACHE_PATH.exists() or not WADI_META_PATH.exists():
        build_and_cache_wadi()
    with open(WADI_META_PATH) as f:
        meta = json.load(f)
    npz = np.load(WADI_CACHE_PATH, allow_pickle=False)
    return meta, npz
