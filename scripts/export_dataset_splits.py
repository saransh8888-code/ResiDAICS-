"""Export clean, chronological Train/Validation/Test splits into dataset/."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATASET_DIR = PROJECT_ROOT / "dataset"


def export_testbed(name: str, npz_path: Path, meta_path: Path) -> Dict[str, int]:
    out_dir = DATASET_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = np.load(npz_path, allow_pickle=True)
    sensor_cols = np.asarray(meta["sensor_cols"])
    actuator_cols = np.asarray(meta["actuator_cols"])

    splits = [
        ("train", "X_sens_tr_raw", "X_act_tr", None),
        ("validation", "X_sens_va_raw", "X_act_va", None),
        ("test", "X_sens_te_raw", "X_act_te", "y_test"),
    ]
    counts: Dict[str, int] = {}
    for split_name, sens_key, act_key, y_key in splits:
        payload = {
            "X_sensors": data[sens_key],
            "X_actuators": data[act_key],
            "sensor_cols": sensor_cols,
            "actuator_cols": actuator_cols,
        }
        if y_key is not None:
            payload["y"] = data[y_key]
            if "ts_test" in data:
                payload["timestamps"] = data["ts_test"]

        out_npz = out_dir / f"{split_name}.npz"
        np.savez_compressed(out_npz, **payload)
        counts[split_name] = int(data[sens_key].shape[0])

        # Write a small 25-row CSV preview so GitHub web UI renders schema/values directly.
        preview_csv = out_dir / f"{split_name}_sample.csv"
        header = list(sensor_cols) + list(actuator_cols) + (["label"] if y_key else [])
        with preview_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            s_arr = data[sens_key][:25]
            a_arr = data[act_key][:25]
            y_arr = data[y_key][:25] if y_key else None
            for i in range(len(s_arr)):
                row = [f"{float(v):.6g}" for v in s_arr[i]] + [int(v) for v in a_arr[i]]
                if y_arr is not None:
                    row.append(int(y_arr[i]))
                writer.writerow(row)

    print(f"Exported {name} splits -> {out_dir}: {counts}")
    return counts


def main() -> None:
    swat_counts = export_testbed("swat", ARTIFACTS_DIR / "swat_processed.npz", ARTIFACTS_DIR / "swat_meta.json")
    wadi_counts = export_testbed("wadi", ARTIFACTS_DIR / "wadi_processed.npz", ARTIFACTS_DIR / "wadi_meta.json")
    print("Done:", {"swat": swat_counts, "wadi": wadi_counts})


if __name__ == "__main__":
    main()
