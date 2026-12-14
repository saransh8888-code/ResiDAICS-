# ResiDAICS — Drift- and Noise-Resilient Multi-Scale Anomaly Detection for Industrial Control Systems

**ResiDAICS** is an unsupervised anomaly detection system for industrial control systems (ICS), evaluated on deduplicated, zero-leakage chronological splits of the **SWaT** (Secure Water Treatment, 6 PLCs, 44 active attributes) and **WADI** (Water Distribution, 3 grids, 123 active attributes) testbeds.

---

## Repository Contents

1. **Final Code (`src/`, `backend/`, `frontend/`, `scripts/`, `tests/`, `api/`)**
   - `src/data_pipeline.py` & `src/wadi_support.py` — Timestamp deduplication (removing 495,000 duplicates in SWaT `merged.csv`), strict chronological Train/Val/Test partitioning, and training-fit soft-clipped `[-0.5, 2.0]` normalization.
   - `src/models.py` — `ResiDAICSNet` (Wide summary + 128-ch 3-stage Multi-Scale Dilated TCN + Squeeze-and-Excitation + Temporal Attention/Mean/Last pooling + Dual `15s`/`45s` PLC heads) and baselines (`DAICS_WDNN`, `DAICS_TTNN`, `Baseline1DCNN`, `BaselineAutoencoder`).
   - `src/train_and_eval.py` & `src/train_wadi.py` — Training, Dual/Multi-Lag Subspace PCA (`20-PC` on SWaT; drift-filtered `48-PC` on WADI), zero-flow physical invariant extraction, adaptive actuator policy guard, and 7-level (`0%–15%`) Gaussian noise stress testing.
   - `backend/app.py` & `frontend/index.html` — Full local FastAPI PyTorch inference server + 4-tab web dashboard.
   - `api/index.py` & `vercel.json` — Live Vercel dashboard (`https://residaics-five.vercel.app/`).
   - `scripts/generate_papers.py`, `scripts/generate_overleaf.py`, & `scripts/export_dataset_splits.py` — Paper/slide generators and Train/Val/Test split exporter.
   - `tests/test_project.py` — Automated verification suite (8 unit and API tests).
2. **Dataset — Train / Validation / Test Splits (`dataset/`, `artifacts/`)**
   - `dataset/swat/` (`train.npz` `397,440` rows, `validation.npz` `99,360` rows, `test.npz` `449,919` rows / `35` attacks + sample CSV previews) & `artifacts/swat_processed.npz` / `artifacts/swat_meta.json`.
   - `dataset/wadi/` (`train.npz` `627,656` rows, `validation.npz` `156,915` rows, `test.npz` `172,801` rows / `14` attacks + sample CSV previews) & `artifacts/wadi_processed.npz` / `artifacts/wadi_meta.json`.
   - `artifacts/models/` — Trained PyTorch checkpoints (`residaics.pt`, `daics_wdnn.pt`) and calibration artifacts (`artifacts.joblib`) for SWaT and WADI.
   - `artifacts/benchmark_results.json` & `artifacts/wadi_benchmark_results.json` — Complete empirical benchmark metrics.
3. **Both Research Papers & Presentation Slides (`reports/`, `overleaf/`)**
   - `reports/ResiDAICS_IEEE_LaTeX.pdf` — IEEE Double-Column Paper (6 pages, single unified benchmark table, compiled on Overleaf: [IEEE Overleaf Share Link](https://www.overleaf.com/project/6b1f05e6e905e8d50506db9b/share#89741cc1603d6af7a36fbfa9467905eb45c260858822a0c2))
   - `reports/ResiDAICS_Springer_LaTeX.pdf` — Springer Single-Column Paper (6 pages, single unified benchmark table, compiled on Overleaf: [Springer Overleaf Share Link](https://www.overleaf.com/project/6b1f06c4acd8efa3ae1d3199/share#ef08b7eb26c0f32d19c6a653557cb2851f3b4406a5f033cc))
   - `reports/ResiDAICS_IEEE_Paper.pdf` & `reports/ResiDAICS_Springer_Paper.pdf` — Alternate HTML-to-PDF editions (6 pages each, single unified benchmark table)
   - `reports/ResiDAICS_Presentation_Slides.pdf` — Presentation Slides (8 pages)
   - `reports/ResiDAICS_Project_Explanation.pdf` — Complete Project Explanation & Defense Guide
   - `reports/ResiDAICS_IEEE_Overleaf.zip` & `reports/ResiDAICS_Springer_Overleaf.zip` — Overleaf-ready LaTeX source bundles (`overleaf/ieee_double_col/main.tex`, `overleaf/springer_single_col/main.tex`).

---

## Verified Benchmark Results (Zero Test Leakage)

### SWaT (449,919 Test Records, 35 Attack Episodes)
| Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Attacks | FA / hr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Windowed-PCA | 94.74% | 85.79% | 67.97% | 75.84% | 0.9084 | 28/35 | 6.64 |
| IsolationForest | 94.08% | 82.66% | 64.85% | 72.68% | 0.8527 | 18/35 | 6.68 |
| KMeans-IDS | 93.43% | 74.68% | 69.36% | 71.92% | 0.9005 | 30/35 | 6.20 |
| Autoencoder | 73.90% | 28.86% | 78.47% | 42.20% | 0.8547 | 25/35 | 5.85 |
| 1D-CNN | 94.98% | 91.71% | 64.49% | 75.73% | 0.8753 | 23/35 | 3.12 |
| DAICS (No-FTS) | 66.99% | 24.76% | 84.35% | 38.29% | 0.8700 | 31/35 | 5.86 |
| DAICS (FTS) | 84.80% | 42.96% | 76.79% | 55.09% | 0.8575 | 30/35 | 5.43 |
| **ResiDAICS (High-Rec)** | **94.33%** | **74.74%** | **80.49%** | **77.51%** | **0.9258** | **30/35** | **1.78** |
| **ResiDAICS (High-Acc)** | **96.14%** | **92.82%** | **73.92%** | **82.30%** | **0.9242** | **27/35** | **0.59** |

Under **15% additive Gaussian sensor noise**, `ResiDAICS (High-Acc)` retains **95.63% accuracy** and **80.58% F1-score** (`30/35` attacks).

### WADI (172,801 Test Records, 14 Attack Episodes)
| Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Attacks | FA / hr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Windowed-PCA | 93.76% | 39.22% | 14.71% | 21.40% | 0.6613 | 8/14 | 2.23 |
| IsolationForest | 93.86% | 31.72% | 5.51% | 9.39% | 0.7101 | 6/14 | 1.57 |
| KMeans-IDS | 94.31% | 52.35% | 15.17% | 23.53% | 0.6825 | 6/14 | 1.53 |
| Autoencoder | 94.45% | 62.44% | 9.93% | 17.14% | 0.6203 | 4/14 | 0.84 |
| 1D-CNN | 94.28% | 52.34% | 10.98% | 18.15% | 0.6297 | 7/14 | 2.65 |
| DAICS (No-FTS) | 88.08% | 23.41% | 46.86% | 31.22% | 0.7305 | 12/14 | 3.01 |
| DAICS (FTS) | 89.03% | 25.43% | 46.53% | 32.88% | 0.7175 | 12/14 | 2.98 |
| **ResiDAICS (High-Rec)** | **92.08%** | **36.10%** | **48.28%** | **41.31%** | **0.7245** | **13/14** | **3.49** |
| **ResiDAICS (High-Acc)** | **94.66%** | **55.46%** | **38.44%** | **45.41%** | **0.7213** | **10/14** | **1.53** |

---

## Local Setup & Execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt

# Run automated verification suite
python -m unittest discover -s tests -v

# Launch FastAPI PyTorch dashboard
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
