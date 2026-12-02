# Data Centre Predictive Maintenance Monitor (Project PT276)

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![React](https://img.shields.io/badge/React-18.3-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end **Predictive Maintenance System for Data Centre Servers** (Project ID: **PT276**, School of CSE, IILM University).
It collects S.M.A.R.T. disk health attributes, computes 7-day degradation trend deltas, and predicts hard drive failure within a **72-hour (3-day) forecast horizon** using Random Forest and HistGradientBoosting classifiers.

---

## Key Features

- **Leakage-Free ML Pipeline:** Splits Backblaze daily telemetry by drive `serial_number` (`GroupShuffleSplit`) across train, validation, and test sets so the same drive never spans splits.
- **Two Supervised Classifiers:** Compares `RandomForestClassifier` (`class_weight="balanced_subsample"`) and `HistGradientBoostingClassifier` (`class_weight="balanced"`) with F1-optimal validation thresholding.
- **Consecutive Alert Confirmation:** Requires two consecutive positive readings (`--confirm 2`) above the decision threshold before raising an alert.
- **Real Drive Replay & Simulation:** Supports blind chronological replay of real Backblaze `ST12000NM0008` drives (`--replay`), synthetic drive degradation (`--simulate`), and optional live ATA monitoring (`smartctl`) + BMC Redfish polling.
- **Embedded Python Web Server (`http.server`):** Serves the PT276 enterprise operations console (`frontend/dist/`) with live charts, what-if RUL simulator, rack topology heatmaps, and model benchmark tables.

---

## Project Structure

```
Predictive_Maintenance_PT276/
├── pdm/                        # Modular Python 3.12+ backend package
│   ├── __init__.py
│   ├── config.py               # Shared paths, SMART IDs, and 12-feature definitions
│   ├── data_loader.py          # Two-pass Backblaze CSV loader & synthetic generator
│   ├── preprocessing.py        # Cleaning, 7-day trend deltas, 72h labelling, group splits
│   ├── models.py               # Extensible model registry, threshold selection, metrics, joblib I/O
│   ├── monitoring.py           # smartctl/psutil/Redfish collectors, SimulatedDisk, alert streak rule
│   ├── replay.py               # Real Backblaze drive replay cache builder & session
│   └── server.py               # Built-in ThreadingHTTPServer, API endpoints, worker thread
├── common.py                   # Backward-compatible re-exports from pdm.config
├── train.py                    # CLI entrypoint to train & evaluate RF / HGB models
├── monitor.py                  # CLI telemetry monitor & predictor loop
├── dashboard.py                # Web dashboard launcher (http://localhost:8000)
├── make_synthetic.py           # Synthetic Backblaze-format daily CSV generator
├── requirements.txt            # Python dependencies (no XGBoost or InfluxDB required)
├── replay_cache.csv            # Cached 10 real Backblaze ST12000NM0008 drives
├── models/                     # Persisted joblib bundles & JSON evaluation reports
├── frontend/                   # PT276 React/TypeScript UI source and compiled dist/
├── docs/                       # Technical, dataset, performance, testing reports, and WPRs
└── tests/
    └── test_pipeline.py        # Automated unit & HTTP integration tests
```

---

## Setup Instructions (Python 3.12+)

1. **Create and activate a virtual environment:**
   ```bash
   # macOS / Linux
   python3.12 -m venv .venv
   source .venv/bin/activate

   # Windows
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. *(Optional, Linux/macOS live hardware mode only)* Install `smartmontools` for real SATA/ATA disk polling (`smartctl`).

---

## Training & Running Locally

### 1. Train Models
Place Backblaze daily CSVs (`YYYY-MM-DD.csv`) in `data/` (or generate dry-run data with `python make_synthetic.py`), then run:
```bash
# Train both Random Forest and HistGradientBoosting on the same drive-disjoint splits
python train.py --horizon 3 --algo both --model-filter auto
```
Outputs are saved to `models/model.joblib` (with feature list, threshold, and horizon) and `models/metrics.json` (plus `model_rf.joblib` / `model_hgb.joblib`).

### 2. Launch the Web Dashboard
```bash
# Recommended: blind replay of real Backblaze drives
python dashboard.py --replay

# Simulation mode (no data files or physical disk required)
python dashboard.py --simulate

# Real SATA disk monitoring (requires smartmontools and disk permissions)
sudo python dashboard.py --device /dev/sda
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.

### 3. CLI Monitor Mode
```bash
python monitor.py --simulate --once
python monitor.py --simulate --degrade --interval 5
```

---

## Running Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
