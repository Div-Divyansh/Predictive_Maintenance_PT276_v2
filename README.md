# Data Centre Predictive Maintenance Monitor (Project PT276)

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-18.3-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=flat&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-3.x%20%2F%204.x-38B2AC?style=flat&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Operational-10B981?style=flat)]()
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end, high-availability **Predictive Maintenance System for Data Centre Enterprise Servers** (Project ID: **PT276**, School of Computer Science & Engineering, IILM University).

The system continuously monitors server drive health, correlates S.M.A.R.T. degradation telemetry with temporal trend indicators, and predicts hardware failure probability within a **72-hour forecast horizon** using ensemble machine learning.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Machine Learning Engine](#machine-learning-engine)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation Guide](#installation-guide)
- [How to Run Locally](#how-to-run-locally)
- [Screenshots & UI Walkthrough](#screenshots--ui-walkthrough)
- [Dataset Information](#dataset-information)
- [Testing & Quality Verification](#testing--quality-verification)
- [Contributing & License](#contributing--license)

---

## Project Overview

Traditional data center disk replacement follows either **reactive maintenance** (replacing a drive after it crashes, causing service downtime and RAID rebuild overhead) or **calendar-based scheduled maintenance** (replacing healthy drives prematurely, causing unnecessary CapEx waste).

**Project PT276** implements a predictive paradigm:
- Ingests **raw S.M.A.R.T. counters** and **7-day trend rate-of-change metrics** from live drives, Backblaze test replay, or simulation feeds.
- Computes real-time failure probabilities via a balanced **HistGradientBoosting / Random Forest** ensemble.
- Forecasts **Remaining Useful Life (RUL)** and raises autonomous alerts before catastrophic data loss occurs.
- Renders an interactive, single-pane data center operations console with rack topology heatmaps, what-if degradation simulations, and maintenance work orders.

---

## Key Features

- **Real-Time Telemetry Stream:** Live ingestion of critical S.M.A.R.T. parameters (reallocated sectors, pending sectors, uncorrectable read errors, temperature) and OS metrics (CPU, RAM, load average).
- **72-Hour Failure Forecast:** Flags impending drive failure 3 days in advance, providing ample time for proactive RAID migration or drive hot-swapping.
- **Backblaze Real Drive Replay:** Built-in blind test replay of real Seagate enterprise drives (`ST12000NM0008`) from Backblaze data center operational records.
- **Enterprise Web Dashboard:**
  - **1. Live Monitor:** Real-time metrics chart, fleet health indicators, live telemetry tiles, and maintenance work orders.
  - **2. Failure Predictions & What-If Simulator:** Sliders to model hypothetical sensor stress (thermal, vibration, S.M.A.R.T. wear, ECC error spikes) and observe predicted risk & RUL response in real time.
  - **3. 3D / 2D Rack Topology:** Thermal and risk distribution across Server Racks (A1, A2, B1, B2) with U-slot mapping.
  - **4. Model Benchmark:** Live comparison of Random Forest, HistGradientBoosting, and baseline algorithms with validated confusion matrices on 41,815 test records.
- **Dual Telemetry Modes:** Switch between healthy operational telemetry and simulated progressive failure degradation at the click of a button.
- **Optional Enterprise TSDB Storage:** Ready-to-use `docker-compose.yml` for InfluxDB time-series storage and Grafana visualization.

---

## System Architecture

```
                               +-----------------------------+
                               |     Data Center Servers     |
                               | (SATA / ATA / Redfish BMC)  |
                               +--------------+--------------+
                                              |
                                              v
                              +-------------------------------+
                              |    Telemetry Collector Layer   |
                              |  (smartctl / psutil / sim)    |
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |   Feature Engineering Pipeline |
                              |  - 8 Raw S.M.A.R.T. Features   |
                              |  - 4 7-Day Trend Delta Slopes  |
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |   Ensemble ML Inference Core  |
                              |  - HistGradientBoosting       |
                              |  - Random Forest (200 trees)  |
                              |  - Threshold Optimization     |
                              +---------------+---------------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
                     v                                                 v
      +-------------------------------+                +-------------------------------+
      |    Local Embedded Server      |                |    InfluxDB + Grafana TSDB    |
      |   (dashboard.py - port 8000)  |                |       (docker-compose)        |
      +---------------+---------------+                +-------------------------------+
                      |
                      v
      +-------------------------------+
      |   Enterprise React Frontend   |
      |   - Live Fleet Monitor        |
      |   - What-If RUL Simulator     |
      |   - Rack Topology Heatmap     |
      |   - Validation Metrics Matrix |
      +-------------------------------+
```

---

## Machine Learning Engine

### Features (`common.py`)
| Attribute ID | Name | Role |
|---|---|---|
| **SMART 5** | Reallocated Sectors Count | Critical physical degradation marker |
| **SMART 9** | Power-On Hours | Operational age of spindle / NAND |
| **SMART 187** | Reported Uncorrectable Errors | Unrecovered ECC errors |
| **SMART 188** | Command Timeout | Controller communication integrity |
| **SMART 192** | Power-off Retract Count | Emergency head unload events |
| **SMART 194** | Drive Temperature (°C) | Thermal operating environment |
| **SMART 197** | Current Pending Sector Count | Unstable sectors awaiting remapping |
| **SMART 198** | Offline Uncorrectable Sectors | Uncorrectable read/write defects |
| **Delta 7d** | 7-Day Rolling Trend Counters | Rate-of-change for SMART 5, 187, 197, 198 |

### Model Benchmark (Evaluated on 41,815 Backblaze Test Records)
| Model | Balanced Accuracy | ROC-AUC | Optimal Threshold | True Positives | False Alarms |
|---|---|---|---|---|---|
| **HistGradientBoosting** *(Deployed Default)* | **75.72%** | **0.915** | **0.791** | **57** | 358 |
| **Random Forest** (200 estimators) | 72.65% | 0.912 | 0.299 | 50 | 235 |

---

## Technology Stack

- **Backend:** Python 3.10+, Scikit-Learn, Pandas, NumPy, Joblib, Psutil
- **Frontend:** React 18, TypeScript, Tailwind CSS, Lucide Icons, Pure ES Modules
- **Time-Series Storage (Optional):** InfluxDB 2.7, Grafana
- **Testing:** Python `unittest` suite (6 automated integration tests)

---

## Project Structure

```
Predictive_Maintenance_PT276/
├── common.py                # Single source of truth for features and file paths
├── dashboard.py             # Embedded HTTP server & live telemetry streaming worker
├── monitor.py               # Hardware sensor collector and live prediction loop
├── train.py                 # Multi-algorithm ML model trainer with leakage prevention
├── make_synthetic.py        # 40-day synthetic telemetry dataset generator
├── patch.py                 # Historical patch script for HistGradientBoosting support
├── requirements.txt         # Production Python package requirements
├── docker-compose.yml       # InfluxDB and Grafana service definitions
├── replay_cache.csv         # Real Backblaze drive telemetry cache (10 drives)
├── run.bat                  # One-click launcher for Windows
├── run.sh                   # One-click launcher for Linux / macOS
├── .gitignore               # Clean repository exclude rules
│
├── data/                    # Storage directory for daily Backblaze CSV archives
│   ├── .gitkeep
│   └── 2024-01-01.csv ...   # 40 synthetic daily telemetry datasets
│
├── models/                  # Serialized trained models and validation metrics
│   ├── model.joblib         # Active model bundle (model + features + threshold)
│   ├── model_hgb.joblib     # Pre-trained HistGradientBoosting bundle
│   ├── model_rf.joblib      # Pre-trained Random Forest bundle
│   ├── metrics.json         # Current model validation report and confusion matrix
│   ├── metrics_hgb.json     # HistGradientBoosting benchmark
│   └── metrics_rf.json      # Random Forest benchmark
│
├── frontend/                # Enterprise React + TypeScript user interface
│   ├── dist/                # Pre-compiled static assets (no Node required at runtime)
│   │   ├── index.html
│   │   ├── App.js
│   │   ├── main.js
│   │   └── index.css
│   ├── src/                 # React source code
│   │   ├── App.tsx          # Full dashboard workspace component
│   │   ├── main.tsx
│   │   └── index.css
│   ├── build.cjs            # Zero-native-dependency build compiler
│   └── package.json
│
├── docs/                    # Academic and technical reports
│   ├── Technical_Documentation_Predictive_Maintenance.pdf
│   ├── Dataset_Results_Predictive_Maintenance.pdf
│   ├── Performance_Results_Predictive_Maintenance.pdf
│   ├── Testing_Report_Predictive_Maintenance.pdf
│   ├── WPRs.pdf
│   └── Screenshots.docx
│
└── tests/                   # Automated regression and integration test suite
    └── test_pipeline.py
```

---

## Installation Guide

### Prerequisites
- **Python 3.10+** (Python 3.10, 3.11, or 3.12 recommended)
- *(Optional)* Node.js 18+ (only required if modifying the React frontend source code)
- *(Optional)* Docker (only required if running Grafana / InfluxDB)

### Setup Steps
1. **Clone the repository:**
   ```bash
   git clone https://github.com/Div-Divyansh/Predictive_Maintenance_PT276.git
   cd Predictive_Maintenance_PT276
   ```

2. **Create a virtual environment:**
   ```bash
   # On Windows
   python -m venv venv
   venv\Scripts\activate

   # On Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run Locally

### Method A: One-Click Launcher
- **Windows:** Double-click [`run.bat`](run.bat)
- **Linux / macOS:** Execute `./run.sh`

### Method B: Terminal Command (Recommended)
Launch the integrated dashboard in Replay mode (uses real Backblaze drive data):
```bash
python dashboard.py --replay
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.

### Interactive Dashboard Options:
- **Switch Replay Drives:** Select from Drives 1 through 10 in the top toolbar to see different real hardware degradation lifecycles.
- **Simulate Degraded Drive:** Click **"Simulate Failing"** to watch the ML model detect rising failure risk and trigger an autonomous critical alert.
- **Adjust Alert Threshold:** Move the threshold slider to observe trade-offs between precision and recall.
- **Run Live SATA Disk Monitoring:**
  ```bash
  # Linux server with root privileges
  sudo python dashboard.py --device /dev/sda
  ```

---

## Screenshots & UI Walkthrough

*(Screenshots and visual mockups are documented in [`docs/Screenshots.docx`](docs/Screenshots.docx))*

| View | Description |
|---|---|
| **Live Telemetry & Fleet Overview** | Real-time S.M.A.R.T. trends, core temps, fan RPMs, and active maintenance work orders. |
| **What-If Failure Simulator** | Interactive sensor sliders allowing operators to stress-test failure conditions and inspect RUL decay curves. |
| **Rack Topology Heatmap** | 2D/3D server rack visualization (Racks A1–B2) highlighting thermal hot-spots and high-risk nodes. |
| **Model Benchmark & Architecture** | Full validation confusion matrix, precision/recall comparisons, and SHAP feature importance weights. |

---

## Dataset Information

1. **Test Replay Dataset (`replay_cache.csv`):**
   - Extracted from real enterprise Backblaze operational logs.
   - Covers 10 distinct Seagate enterprise drives (`ST12000NM0008`) across 20–40 operational days each, including both healthy baselines and drives that suffered real failure.
2. **Retraining with Custom Data:**
   - Place daily CSV files from [Backblaze Hard Drive Data](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) into `data/`.
   - Run:
     ```bash
     python train.py --horizon 3 --algo hgb
     ```

---

## Testing & Quality Verification

Run the automated test suite to verify model integrity, feature engineering, and inference pipelines:
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

All 6 automated tests verify:
- Feature vector consistency in `common.py`
- Pre-trained model loading and valid probability output
- Evaluation metrics format and thresholds
- Replay dataset schema integrity
- Sensor telemetry simulation and delta calculators
- Production frontend distribution files

---

## Contributing & License

Contributions, issues, and feature requests are welcome. Feel free to check the [issues page](https://github.com/Div-Divyansh/Predictive_Maintenance_PT276/issues).

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
