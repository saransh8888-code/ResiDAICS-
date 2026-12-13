"""
Automated verification suite for ResiDAICS (data hygiene, model shapes, detection logic,
FastAPI endpoints for SWaT & WADI, and frontend HTML/JS invariants).
Run with:
  "/Users/saransh/DAICS PROJECT /.venv/bin/python" -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(SRC_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import app as backend_app  # noqa: E402
from models import Baseline1DCNN, BaselineAutoencoder, DAICS_WDNN, ResiDAICSNet  # noqa: E402
from train_and_eval import detect_residaics, fit_physics_invariants  # noqa: E402


class TestModelsAndDetector(unittest.TestCase):
    def test_model_forward_shapes(self):
        net = ResiDAICSNet(num_sensors=6, num_actuators=4, win_in=45, plc_sensor_counts=[2, 4], hidden_dim=32)
        x = torch.randn(3, 45, 10)
        lp, mp = net(x)
        self.assertEqual(len(lp), 2)
        self.assertEqual(lp[0].shape, (3, 2))
        self.assertEqual(mp[1].shape, (3, 4))

        wdnn = DAICS_WDNN(num_features=10, win_in=60, win_out=4, plc_sensor_counts=[2, 4])
        outs = wdnn(torch.randn(2, 60, 10))
        self.assertEqual(outs[0].shape, (2, 4, 2))
        self.assertEqual(outs[1].shape, (2, 4, 4))

        cnn = Baseline1DCNN(num_features=10, num_sensors=6, win_in=30)
        self.assertEqual(cnn(torch.randn(2, 30, 10)).shape, (2, 6))

        ae = BaselineAutoencoder(num_features=10, num_sensors=6)
        self.assertEqual(ae(torch.randn(2, 30, 10)).shape, (2, 6))

    def test_solo_step_fault_isolation_and_physics_guard(self):
        n, m = 1500, 4
        err_mat = np.full((n, m), 0.01, dtype=np.float32)
        # Inject permanent solo calibration jump on sensor 0 after t=120
        err_mat[120:, 0] = 5.0
        calib = {
            "sens_med": np.full(m, 0.01, dtype=np.float32),
            "sens_scale": np.full(m, 0.01, dtype=np.float32),
            "sens_q998": np.full(m, 0.05, dtype=np.float32),
        }
        act_te = np.ones((n, 2), dtype=np.int16)
        act_db = {(1, 1)}
        plc_indices = [[0, 1], [2, 3]]
        y_pred, _, _, _ = detect_residaics(
            err_mat, calib, act_te, act_db, plc_indices, solo_fault_limit=200, mode="high_acc"
        )
        # Early jump triggers alert, then solo isolation re-anchors baseline cleanly before t=1500
        self.assertEqual(int(y_pred[150]), 1)
        self.assertEqual(int(y_pred[-1]), 0)

        # Constant actuator column must not warn or crash in fit_physics_invariants
        s_tv = np.zeros((1000, 2), dtype=np.float32)
        a_tv = np.ones((1000, 1), dtype=np.int16)
        self.assertEqual(fit_physics_invariants(s_tv, a_tv, ["S1", "S2"], ["A1"]), [])


class TestBackendAndFrontend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend_app.ensure_loaded()

    def test_overview_and_domain_shift_swat_wadi(self):
        ov = backend_app.get_overview()
        self.assertIn("swat", ov["available_datasets"])
        self.assertIn("wadi", ov["available_datasets"])
        self.assertIn("noise_stress", ov["benchmarks"])
        self.assertIn("models", ov["wadi_benchmarks"])

        ds_swat = backend_app.get_domain_shift(dataset="swat")
        self.assertEqual(ds_swat["dataset"], "swat")
        self.assertEqual(len(ds_swat["sensors"]), 6)

        ds_wadi = backend_app.get_domain_shift(dataset="wadi")
        self.assertEqual(ds_wadi["dataset"], "wadi")
        self.assertEqual(len(ds_wadi["sensors"]), 6)

    def test_replay_swat_and_wadi(self):
        rep_swat = backend_app.replay_window(dataset="swat", start_idx=2948, length=600, noise_sigma=0.0)
        self.assertEqual(rep_swat["dataset"], "swat")
        self.assertGreater(rep_swat["slice_metrics"]["residaics_detected_points"], 400)

        rep_wadi = backend_app.replay_window(dataset="wadi", start_idx=100, length=240, noise_sigma=0.0)
        self.assertEqual(rep_wadi["dataset"], "wadi")
        self.assertEqual(len(rep_wadi["plc_status"]), 3)

    def test_fts_adapt_and_reset(self):
        ev = backend_app.trigger_fts_adaptation(
            backend_app.FTSRequest(dataset="swat", start_idx=1500, plc_index=3, epochs=3)
        )
        self.assertLessEqual(ev["loss_after"], ev["loss_before"])
        rst = backend_app.reset_fts_weights(backend_app.FTSResetRequest(dataset="swat"))
        self.assertTrue(rst["reset"])

    def test_predict_csv_valid_and_errors(self):
        b = backend_app.STATE.bundles["swat"]
        cols_s = b.meta["sensor_cols"]
        cols_a = b.meta["actuator_cols"]
        df = pd.concat(
            [
                pd.DataFrame(b.npz["X_sens_te_raw"][2950:3150], columns=cols_s),
                pd.DataFrame(b.npz["X_act_te"][2950:3150], columns=cols_a),
            ],
            axis=1,
        )

        class DummyUpload:
            def __init__(self, data: bytes):
                self.data = data

            async def read(self) -> bytes:
                return self.data

        res = asyncio.run(backend_app.predict_csv(DummyUpload(df.to_csv(index=False).encode("utf-8")), dataset="swat"))
        self.assertEqual(res["rows"], 200)
        self.assertIn("plc_status", res)
        self.assertIn("top_sensors", res)
        self.assertIn("anomaly_intervals", res)

        # Too few rows -> HTTP 400
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                backend_app.predict_csv(DummyUpload(df.iloc[:40].to_csv(index=False).encode("utf-8")), dataset="swat")
            )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_frontend_html_invariants(self):
        html = backend_app.serve_home().body.decode("utf-8")
        self.assertEqual(html.count('id="wadi-bench-card"'), 1)
        self.assertEqual(html.count('id="wadi-bench-table"'), 1)
        self.assertIn("OVERVIEW?.benchmarks?.noise_stress", html)
        self.assertIn("replay-dataset", html)
        self.assertIn("/api/fts_reset", html)
        self.assertIn("/api/download/paper", html)
        self.assertIn("&ge; 95 rows", html)

    def test_download_paper_endpoint(self):
        resp = backend_app.download_research_paper()
        self.assertEqual(resp.media_type, "application/pdf")
        self.assertTrue(Path(resp.path).exists())


if __name__ == "__main__":
    unittest.main()
