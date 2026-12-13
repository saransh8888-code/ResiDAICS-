"""
Lightweight FastAPI entrypoint for Vercel serverless deployment.
Serves the ResiDAICS interactive dashboard, SWaT/WADI benchmarks, domain-shift
histograms, and precomputed replay traces without PyTorch, large .npz datasets,
or PDF papers/reports (kept within Vercel's 250 MB serverless bundle limit).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = ROOT / "frontend" / "index.html"
ARTIFACTS_DIR = ROOT / "artifacts"
DEMO_DATA_PATH = ROOT / "api" / "demo_data.json"

app = FastAPI(title="ResiDAICS Vercel Dashboard API", version="2.1.0-lite")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_CACHE: Dict = {}


def _load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ensure_data() -> Dict:
    if _CACHE.get("loaded"):
        return _CACHE
    swat_meta = _load_json(ARTIFACTS_DIR / "swat_meta.json") or {}
    swat_bench = _load_json(ARTIFACTS_DIR / "benchmark_results.json") or {}
    wadi_meta = _load_json(ARTIFACTS_DIR / "wadi_meta.json")
    wadi_bench = _load_json(ARTIFACTS_DIR / "wadi_benchmark_results.json") or {}
    demo = _load_json(DEMO_DATA_PATH) or {}
    _CACHE.update(
        {
            "loaded": True,
            "swat_meta": swat_meta,
            "swat_bench": swat_bench,
            "wadi_meta": wadi_meta,
            "wadi_bench": wadi_bench,
            "demo": demo,
        }
    )
    return _CACHE


@app.get("/", response_class=HTMLResponse)
def serve_home():
    if not FRONTEND_HTML.exists():
        return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)
    return HTMLResponse(FRONTEND_HTML.read_text(encoding="utf-8"))


@app.get("/api/overview")
def get_overview():
    d = _ensure_data()
    sm = d["swat_meta"]
    wm = d["wadi_meta"]
    avail = ["swat"] + (["wadi"] if wm else [])
    return {
        "vercel_lite": True,
        "available_datasets": avail,
        "dataset": {
            "name": "SWaT (Secure Water Treatment)",
            "raw_rows": sm.get("raw_rows", 0),
            "dedup_rows": sm.get("dedup_rows", 0),
            "duplicates_removed": sm.get("duplicates_removed", 0),
            "train_rows": sm.get("train_rows", 0),
            "val_rows": sm.get("val_rows", 0),
            "test_rows": sm.get("test_rows", 0),
            "test_normal_rows": sm.get("test_normal_rows", 0),
            "test_attack_rows": sm.get("test_attack_rows", 0),
            "num_sensors": sm.get("num_sensors", 0),
            "num_actuators": sm.get("num_actuators", 0),
            "plc_names": sm.get("plc_names", []),
            "sensors_by_plc": sm.get("sensors_by_plc", {}),
            "actuators_by_plc": sm.get("actuators_by_plc", {}),
            "attack_episodes": sm.get("attack_episodes", []),
        },
        "wadi_status": {
            "available": wm is not None,
            "wadi_dir": "Precomputed on Vercel",
        },
        "wadi_meta": {
            "name": "WADI (Water Distribution)",
            "train_rows": wm.get("train_rows"),
            "val_rows": wm.get("val_rows"),
            "test_rows": wm.get("test_rows"),
            "num_sensors": wm.get("num_sensors"),
            "num_actuators": wm.get("num_actuators"),
            "plc_names": wm.get("plc_names", []),
            "sensors_by_plc": wm.get("sensors_by_plc", {}),
            "actuators_by_plc": wm.get("actuators_by_plc", {}),
            "attack_episodes_count": len(wm.get("attack_episodes", [])),
            "attack_episodes": wm.get("attack_episodes", []),
        } if wm else None,
        "wadi_benchmarks": d["wadi_bench"],
        "benchmarks": d["swat_bench"],
        "fts_history": [],
        "original_project_baseline": {
            "name": "Previous DAICS-Net (Static)",
            "accuracy": 0.9554,
            "precision": 0.9937,
            "recall": 0.7000,
            "f1": 0.8214,
            "note": "Reference baseline from prior evaluation",
        },
    }


@app.get("/api/domain_shift")
def get_domain_shift(dataset: str = Query("swat")):
    d = _ensure_data()
    key = dataset.lower().strip()
    shifts = d["demo"].get("domain_shift", {})
    if key not in shifts:
        raise HTTPException(status_code=404, detail=f"Domain shift data for '{dataset}' not available.")
    return shifts[key]


@app.get("/api/replay")
def replay_window(
    dataset: str = Query("swat"),
    start_idx: int = Query(1500, ge=0),
    length: int = Query(600, ge=60, le=3600),
    noise_sigma: float = Query(0.0, ge=0.0, le=20.0),
):
    d = _ensure_data()
    key = dataset.lower().strip()
    replays = d["demo"].get("replays", {}).get(key)
    if not replays:
        raise HTTPException(status_code=404, detail=f"Replay traces for '{dataset}' not available.")

    # Pick exact or closest precomputed episode slice
    best = min(replays, key=lambda r: abs(int(r["start_idx"]) - start_idx))
    resp = json.loads(json.dumps(best))  # shallow-safe deep copy
    resp["noise_sigma_pct"] = noise_sigma

    if noise_sigma > 0:
        rng = random.Random(1234 + start_idx + int(noise_sigma * 10))
        scale = 0.015 * noise_sigma
        scores = resp["series"]["anomaly_score"]
        resp["series"]["anomaly_score"] = [
            round(max(0.0, v + rng.gauss(0.0, scale * max(0.4, math.sqrt(v)))), 3)
            for v in scores
        ]
    return resp


class FTSRequest(BaseModel):
    dataset: str = "swat"
    start_idx: int = 1500
    plc_index: int = 3
    epochs: int = 25


class FTSResetRequest(BaseModel):
    dataset: str = "swat"


@app.post("/api/fts_adapt")
def trigger_fts_adaptation(_req: FTSRequest):
    raise HTTPException(
        status_code=501,
        detail="Live PyTorch FTS fine-tuning requires running the full local backend (uvicorn backend.app:app).",
    )


@app.post("/api/fts_reset")
def reset_fts_weights(_req: FTSResetRequest):
    raise HTTPException(
        status_code=501,
        detail="Live PyTorch FTS weight reset requires running the full local backend (uvicorn backend.app:app).",
    )


@app.post("/api/predict_csv")
def predict_csv():
    raise HTTPException(
        status_code=501,
        detail="Custom CSV live PyTorch inference requires running the full local backend (uvicorn backend.app:app).",
    )


@app.get("/api/download/paper")
def download_research_paper():
    raise HTTPException(status_code=404, detail="PDF papers are excluded from this Vercel deployment.")
