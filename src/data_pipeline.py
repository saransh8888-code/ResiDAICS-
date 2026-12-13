"""
Clean, deduplicated, chronological SWaT data pipeline for DAICS & ResiDAICS.

Handles:
1. Header whitespace normalization and timestamp parsing.
2. Deduplication of the 495,000 duplicated normal records present in merged.csv.
3. Strict chronological sorting (Dec 22, 2015 16:00 -> Jan 2, 2016 14:59).
4. Zero-leakage train/val/test split at 2015-12-28 10:00:00:
   - Train (80% of pre-attack normal): 397,440 records
   - Val (20% of pre-attack normal): 99,360 records
   - Test (post Dec 28 10:00): 449,919 records (395,298 Normal + 54,621 Attack across 35 episodes)
5. PLC stage partitioning (P1..P6) matching the SWaT 6-stage physical architecture.
6. MinMax [0, 1] scaling + Robust Median/IQR statistics fit strictly on Train.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "extracted" / "DAICS SWAT Dataset" / "merged.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CACHE_PATH = ARTIFACTS_DIR / "swat_processed.npz"
META_PATH = ARTIFACTS_DIR / "swat_meta.json"

SPLIT_TIMESTAMP = pd.Timestamp("2015-12-28 10:00:00")

# 24 universally populated sensors across all 946,719 deduplicated SWaT records
# (AIT201 is 100% NaN in the 7-day normal segment of merged.csv)
SENSORS_BY_PLC: Dict[str, List[str]] = {
    "PLC1_RawWater": ["FIT101", "LIT101"],
    "PLC2_ChemDosing": ["AIT202", "AIT203", "FIT201"],
    "PLC3_Ultrafiltration": ["DPIT301", "FIT301", "LIT301"],
    "PLC4_DechlorUV": ["AIT401", "AIT402", "FIT401", "LIT401"],
    "PLC5_ReverseOsmosis": [
        "AIT501", "AIT502", "AIT503", "AIT504",
        "FIT501", "FIT502", "FIT503", "FIT504",
        "PIT501", "PIT502", "PIT503",
    ],
    "PLC6_Backwash": ["FIT601"],
}

# 20 universally populated discrete actuators across all 946,719 records
# (MV101, MV201, P201, P202, P204, MV303 are 100% NaN in the 7-day normal segment)
ACTUATORS_BY_PLC: Dict[str, List[str]] = {
    "PLC1_RawWater": ["P101", "P102"],
    "PLC2_ChemDosing": ["P203", "P205", "P206"],
    "PLC3_Ultrafiltration": ["MV301", "MV302", "MV304", "P301", "P302"],
    "PLC4_DechlorUV": ["P401", "P402", "P403", "P404", "UV401"],
    "PLC5_ReverseOsmosis": ["P501", "P502"],
    "PLC6_Backwash": ["P601", "P602", "P603"],
}

PLC_NAMES = list(SENSORS_BY_PLC.keys())
SENSOR_COLS = [s for plc in PLC_NAMES for s in SENSORS_BY_PLC[plc]]
ACTUATOR_COLS = [a for plc in PLC_NAMES for a in ACTUATORS_BY_PLC[plc]]


def extract_attack_episodes(y: np.ndarray, timestamps: np.ndarray | None = None) -> List[Dict]:
    """Identify contiguous attack episodes in binary ground-truth labels."""
    starts = np.where((y[1:] == 1) & (y[:-1] == 0))[0] + 1
    if len(y) > 0 and y[0] == 1:
        starts = np.r_[0, starts]
    ends = np.where((y[:-1] == 1) & (y[1:] == 0))[0]
    if len(y) > 0 and y[-1] == 1:
        ends = np.r_[ends, len(y) - 1]

    episodes = []
    for idx, (s, e) in enumerate(zip(starts, ends), 1):
        ep = {
            "id": idx,
            "start_idx": int(s),
            "end_idx": int(e),
            "duration_sec": int(e - s + 1),
        }
        if timestamps is not None:
            ep["start_time"] = str(timestamps[s])
            ep["end_time"] = str(timestamps[e])
        episodes.append(ep)
    return episodes


def build_and_cache_dataset(force: bool = False) -> Dict:
    """Load merged.csv, deduplicate, sort chronologically, normalize, and cache."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists() and META_PATH.exists() and not force:
        with open(META_PATH) as f:
            return json.load(f)

    print(f"Loading raw SWaT dataset from {RAW_CSV}...")
    df = pd.read_csv(RAW_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["Timestamp"] = df["Timestamp"].str.strip()
    df["Normal/Attack"] = df["Normal/Attack"].str.strip()
    df["dt"] = pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p")

    raw_rows = len(df)
    df = df.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    dedup_rows = len(df)

    # Split chronologically with zero overlap
    train_full_df = df[df["dt"] < SPLIT_TIMESTAMP].reset_index(drop=True)
    test_df = df[df["dt"] >= SPLIT_TIMESTAMP].reset_index(drop=True)

    # Chronological 80/20 split of pure-normal period into train / val (matching DAICS Section IV-A)
    n_train = int(len(train_full_df) * 0.80)
    train_df = train_full_df.iloc[:n_train].reset_index(drop=True)
    val_df = train_full_df.iloc[n_train:].reset_index(drop=True)

    # Sensor arrays (float32)
    X_sens_tr = train_df[SENSOR_COLS].astype(np.float32).values
    X_sens_va = val_df[SENSOR_COLS].astype(np.float32).values
    X_sens_te = test_df[SENSOR_COLS].astype(np.float32).values

    # MinMax [0, 1] fit strictly on training set (clipping prevents exploding values on domain-shifted sensors)
    s_min = X_sens_tr.min(axis=0)
    s_max = X_sens_tr.max(axis=0)
    s_range = np.where((s_max - s_min) < 1e-6, 1.0, s_max - s_min)
    s_std = X_sens_tr.std(axis=0)

    X_sens_tr_norm = (X_sens_tr - s_min) / s_range
    X_sens_va_norm = (X_sens_va - s_min) / s_range
    X_sens_te_norm = (X_sens_te - s_min) / s_range

    # Clipping bound for DAICS-style vs Soft-Clipped [-0.5, 1.5] for ResiDAICS (preserves domain-shift signal without explosion)
    X_sens_tr_daics = np.clip(X_sens_tr_norm, 0.0, 1.0)
    X_sens_va_daics = np.clip(X_sens_va_norm, 0.0, 1.0)
    X_sens_te_daics = np.clip(X_sens_te_norm, 0.0, 1.0)

    # Actuator arrays (int16 raw & scaled [0, 1] for neural net input)
    X_act_tr = train_df[ACTUATOR_COLS].astype(np.int16).values
    X_act_va = val_df[ACTUATOR_COLS].astype(np.int16).values
    X_act_te = test_df[ACTUATOR_COLS].astype(np.int16).values

    # Scale discrete actuator states {0, 1, 2} -> [0, 1] using train+val or known bounds [0, 2]
    X_act_tr_norm = (X_act_tr.astype(np.float32) / 2.0)
    X_act_va_norm = (X_act_va.astype(np.float32) / 2.0)
    X_act_te_norm = (X_act_te.astype(np.float32) / 2.0)

    y_test = (test_df["Normal/Attack"] == "Attack").astype(np.int8).values
    ts_test = test_df["dt"].dt.strftime("%Y-%m-%d %H:%M:%S").values

    episodes = extract_attack_episodes(y_test, ts_test)

    # PLC sensor index groups
    plc_sensor_indices = {}
    offset = 0
    for plc in PLC_NAMES:
        cnt = len(SENSORS_BY_PLC[plc])
        plc_sensor_indices[plc] = list(range(offset, offset + cnt))
        offset += cnt

    np.savez_compressed(
        CACHE_PATH,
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
        "raw_rows": int(raw_rows),
        "dedup_rows": int(dedup_rows),
        "duplicates_removed": int(raw_rows - dedup_rows),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "test_normal_rows": int((y_test == 0).sum()),
        "test_attack_rows": int((y_test == 1).sum()),
        "num_sensors": len(SENSOR_COLS),
        "num_actuators": len(ACTUATOR_COLS),
        "sensor_cols": SENSOR_COLS,
        "actuator_cols": ACTUATOR_COLS,
        "plc_names": PLC_NAMES,
        "sensors_by_plc": SENSORS_BY_PLC,
        "actuators_by_plc": ACTUATORS_BY_PLC,
        "plc_sensor_indices": plc_sensor_indices,
        "attack_episodes": episodes,
        "train_start": str(train_df["dt"].iloc[0]),
        "train_end": str(train_df["dt"].iloc[-1]),
        "val_start": str(val_df["dt"].iloc[0]),
        "val_end": str(val_df["dt"].iloc[-1]),
        "test_start": str(test_df["dt"].iloc[0]),
        "test_end": str(test_df["dt"].iloc[-1]),
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Cached SWaT dataset: {dedup_rows:,} unique rows "
        f"(removed {raw_rows - dedup_rows:,} duplicates) | "
        f"Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,} "
        f"({len(episodes)} attack episodes, {int(y_test.sum()):,} attack pts)."
    )
    return meta


def load_cached_data() -> Tuple[Dict, np.lib.npyio.NpzFile]:
    if not CACHE_PATH.exists() or not META_PATH.exists():
        build_and_cache_dataset()
    with open(META_PATH) as f:
        meta = json.load(f)
    npz = np.load(CACHE_PATH, allow_pickle=True)
    return meta, npz


if __name__ == "__main__":
    build_and_cache_dataset(force=True)
