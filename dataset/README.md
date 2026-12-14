# Dataset Splits (Chronological, Deduplicated, Zero-Leakage)

Raw upstream CSV releases (`merged.csv` at 407 MB and `WADI_14days_new.csv` / `WADI_attackdataLABLE.csv` at 575 MB combined) exceed GitHub's 100 MB per-file limit, so this directory provides the exact deduplicated chronological **Train**, **Validation**, and **Test** splits used across all experiments in compressed NumPy `.npz` archives (alongside 25-row CSV schema previews).

## 1. SWaT (`dataset/swat/`)
- **Deduplication:** Stripped `495,000` duplicate timestamps from `1,441,719` raw rows -> `946,719` unique 1 Hz steps.
- **Attributes:** `24` continuous analog sensors (`X_sensors`), `20` binary/discrete actuators (`X_actuators`) across 6 PLCs.
- **Files:**
  - `train.npz` — `397,440` normal rows (chronological 80% pre-attack history)
  - `validation.npz` — `99,360` normal rows (chronological 20% pre-attack history)
  - `test.npz` — `449,919` test rows (`395,298` normal, `54,621` attack across `35` episodes, labels in `y`, timestamps in `timestamps`)
  - `train_sample.csv`, `validation_sample.csv`, `test_sample.csv` — 25-row human-readable CSV previews.

## 2. WADI (`dataset/wadi/`)
- **Attributes:** `69` continuous analog sensors (`X_sensors`), `54` discrete actuators/alarms (`X_actuators`) across P1 Primary, P2 Secondary Distribution, and P3 Return Water (`4` dead attributes dropped).
- **Files:**
  - `train.npz` — `627,656` normal rows (80% of 14-day normal run)
  - `validation.npz` — `156,915` normal rows (20% of 14-day normal run)
  - `test.npz` — `172,801` test rows (`162,824` normal, `9,977` attack across `14` episodes, labels in `y`, timestamps in `timestamps`)
  - `train_sample.csv`, `validation_sample.csv`, `test_sample.csv` — 25-row human-readable CSV previews.

## Loading in Python

```python
import numpy as np

tr = np.load("dataset/swat/train.npz", allow_pickle=True)
va = np.load("dataset/swat/validation.npz", allow_pickle=True)
te = np.load("dataset/swat/test.npz", allow_pickle=True)

print(tr["X_sensors"].shape, va["X_sensors"].shape, te["X_sensors"].shape, te["y"].shape)
```
