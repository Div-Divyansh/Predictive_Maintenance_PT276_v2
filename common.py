"""Backward-compatible re-exports of project paths and SMART feature constants."""
from pdm.config import (
    BASE_DIR as BASE,
    DATA_DIR,
    FEATURES,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RAW_FEATURES,
    SMART_IDS,
    TREND_FEATURES,
    TREND_IDS,
    TREND_WINDOW,
)

__all__ = [
    "BASE",
    "DATA_DIR",
    "FEATURES",
    "METRICS_PATH",
    "MODEL_DIR",
    "MODEL_PATH",
    "RAW_FEATURES",
    "SMART_IDS",
    "TREND_FEATURES",
    "TREND_IDS",
    "TREND_WINDOW",
]
