"""Data cleaning, 7-day trend feature engineering, 72h labelling, and group splitting."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from pdm.config import RAW_FEATURES, TREND_IDS, TREND_WINDOW

_DELTA_RE = re.compile(r"^(smart_\d+)_delta\d+$")


@dataclass(frozen=True)
class DatasetSplits:
    """Drive-disjoint training, validation, and test partitions."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def clean_smart_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize date, failure flags, and numeric SMART columns, replacing invalid values."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date", "serial_number"]).copy()
    out["serial_number"] = out["serial_number"].astype(str)
    out["failure"] = (
        pd.to_numeric(out["failure"], errors="coerce").fillna(0).astype(int).clip(0, 1)
    )
    for col in RAW_FEATURES:
        if col not in out.columns:
            out[col] = 0.0
        series = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        out[col] = series.fillna(0.0).astype(float)
    return out


def add_trend_features(
    df: pd.DataFrame,
    trend_ids: Sequence[int] = TREND_IDS,
    window: int = TREND_WINDOW,
) -> pd.DataFrame:
    """Compute per-drive N-day difference features for error counter SMART attributes."""
    out = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
    grouped = out.groupby("serial_number", sort=False)
    for smart_id in trend_ids:
        raw_col = f"smart_{smart_id}_raw"
        delta_col = f"smart_{smart_id}_delta{window}"
        out[delta_col] = grouped[raw_col].diff(window).fillna(0.0)
    return out


def label_failure_horizon(df: pd.DataFrame, horizon_days: int = 3) -> pd.DataFrame:
    """Assign binary label=1 for readings within horizon_days before failure."""
    out = df.copy()
    fail_date = out.loc[out["failure"] == 1].groupby("serial_number")["date"].min()
    out["fail_date"] = out["serial_number"].map(fail_date)
    out["days_to_fail"] = (out["fail_date"] - out["date"]).dt.days
    # Drop any telemetry recorded after the drive's failure event.
    out = out[~(out["days_to_fail"] < 0)].copy()
    out["label"] = (
        (out["days_to_fail"] >= 0) & (out["days_to_fail"] <= horizon_days)
    ).astype(int)
    return out


def split_by_drive(
    df: pd.DataFrame,
    features: Sequence[str],
    test_size: float = 0.25,
    val_size: float = 0.20,
) -> DatasetSplits:
    """Split into train/val/test grouped by drive serial number to prevent leakage."""
    X = df[list(features)]
    y = df["label"]
    groups = df["serial_number"]

    if groups.nunique() < 3:
        raise ValueError("Need at least 3 unique drive serials for train/val/test group split.")

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=1)
    tr_idx, te_idx = next(gss_test.split(X, y, groups))
    X_tr, y_tr, g_tr = X.iloc[tr_idx], y.iloc[tr_idx], groups.iloc[tr_idx]
    X_test, y_test = X.iloc[te_idx], y.iloc[te_idx]

    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=2)
    fit_idx, val_idx = next(gss_val.split(X_tr, y_tr, g_tr))
    return DatasetSplits(
        X_train=X_tr.iloc[fit_idx],
        y_train=y_tr.iloc[fit_idx],
        X_val=X_tr.iloc[val_idx],
        y_val=y_tr.iloc[val_idx],
        X_test=X_test,
        y_test=y_test,
    )


def build_live_feature_frame(
    history: deque[Mapping[str, float]],
    features: Sequence[str],
) -> pd.DataFrame:
    """Build a single-row DataFrame aligned with training feature names from buffered readings."""
    if not history:
        raise ValueError("Telemetry history buffer cannot be empty.")
    latest = history[-1]
    oldest = history[0]
    row: dict[str, float] = {}
    for feat in features:
        match = _DELTA_RE.match(feat)
        if match:
            raw_key = f"{match.group(1)}_raw"
            row[feat] = float(latest.get(raw_key, 0.0)) - float(oldest.get(raw_key, 0.0))
        else:
            row[feat] = float(latest.get(feat, 0.0))
    return pd.DataFrame([row])[list(features)]
