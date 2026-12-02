"""Shared project paths and SMART feature configuration."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPLAY_CACHE_PATH = BASE_DIR / "replay_cache.csv"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

DEFAULT_HORIZON_DAYS = 3
DEFAULT_CONFIRM_READINGS = 2

# SMART attribute IDs used across training and live monitoring.
SMART_IDS: list[int] = [5, 9, 187, 188, 192, 194, 197, 198]
RAW_FEATURES: list[str] = [f"smart_{i}_raw" for i in SMART_IDS]

# Error counters tracked over a 7-day rolling window for trend deltas.
TREND_IDS: list[int] = [5, 187, 197, 198]
TREND_WINDOW = 7
TREND_FEATURES: list[str] = [f"smart_{i}_delta{TREND_WINDOW}" for i in TREND_IDS]
FEATURES: list[str] = RAW_FEATURES + TREND_FEATURES
