"""
Build compact precomputed demo_data.json for Vercel lightweight deployment
using the trained local backend (domain shift histograms + episode replay slices
for SWaT and WADI), without bundling PyTorch, .npz files, or PDFs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import app as backend_app  # noqa: E402


def main() -> None:
    backend_app.ensure_loaded()
    demo = {"domain_shift": {}, "replays": {}}

    for ds_key, bundle in backend_app.STATE.bundles.items():
        print(f"[build_vercel_demo] Exporting {ds_key}...")
        demo["domain_shift"][ds_key] = backend_app.get_domain_shift(dataset=ds_key)

        episodes = bundle.meta.get("attack_episodes", [])
        seen_starts = set()
        slices = []
        default_start = 1600 if ds_key == "swat" else 100
        starts = [default_start] + [max(0, int(ep["start_idx"]) - 120) for ep in episodes]
        for s in starts:
            if s in seen_starts:
                continue
            seen_starts.add(s)
            slices.append(backend_app.replay_window(dataset=ds_key, start_idx=s, length=600, noise_sigma=0.0))
        demo["replays"][ds_key] = slices
        print(f"  Exported {len(slices)} replay slices for {ds_key}.")

    out_path = PROJECT_ROOT / "api" / "demo_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(demo, f, separators=(",", ":"))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
