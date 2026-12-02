"""Data loading and synthetic Backblaze-format dataset generation."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config import RAW_FEATURES


def list_daily_csvs(data_dir: Path) -> list[Path]:
    """Return sorted daily CSV paths in data_dir, or raise FileNotFoundError."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. Add Backblaze CSVs or run make_synthetic.py."
        )
    return files


def scan_failed_drives(files: list[Path]) -> tuple[dict[str, str], Counter[str]]:
    """Pass 1: identify every drive serial number that fails and count failures by model."""
    failed: dict[str, str] = {}
    fail_by_model: Counter[str] = Counter()
    for csv_path in files:
        df = pd.read_csv(csv_path, usecols=lambda c: c in {"serial_number", "failure", "model"})
        if not {"serial_number", "failure"}.issubset(df.columns):
            continue
        df = df.dropna(subset=["serial_number"])
        bad = df[pd.to_numeric(df["failure"], errors="coerce") == 1]
        for sn, model in zip(bad["serial_number"].astype(str), bad.get("model", "UNKNOWN").astype(str)):
            failed[sn] = model
            fail_by_model[model] += 1
    return failed, fail_by_model


def _keep_healthy(serial_number: str, healthy_frac: float) -> bool:
    """Deterministic per-drive hash filter so full histories stay intact across days."""
    if healthy_frac >= 1.0:
        return True
    if healthy_frac <= 0.0:
        return False
    bucket = int(hashlib.md5(serial_number.encode("utf-8")).hexdigest(), 16) % 1000
    return bucket < healthy_frac * 1000.0


def load_drive_rows(
    files: list[Path],
    failed_serials: set[str],
    healthy_frac: float = 0.1,
    model_filter: str | None = None,
) -> pd.DataFrame:
    """Pass 2: load all rows for failed drives and a deterministic sample of healthy drives."""
    needed_cols = {"date", "serial_number", "model", "failure", *RAW_FEATURES}
    parts: list[pd.DataFrame] = []
    for csv_path in files:
        df = pd.read_csv(csv_path, usecols=lambda c: c in needed_cols)
        if df.empty or "serial_number" not in df.columns or "date" not in df.columns:
            continue
        df = df.dropna(subset=["serial_number", "date"]).copy()
        df["serial_number"] = df["serial_number"].astype(str)
        if "model" not in df.columns:
            df["model"] = "UNKNOWN"
        if "failure" not in df.columns:
            df["failure"] = 0
        for col in RAW_FEATURES:
            if col not in df.columns:
                df[col] = 0.0
        if model_filter:
            df = df[df["model"].astype(str) == model_filter]
        if df.empty:
            continue
        mask = df["serial_number"].isin(failed_serials) | df["serial_number"].map(
            lambda sn: _keep_healthy(sn, healthy_frac)
        )
        subset = df[mask]
        if not subset.empty:
            parts.append(subset)

    if not parts:
        raise ValueError("No matching drive records were loaded from the CSV files.")
    return pd.concat(parts, ignore_index=True)


def generate_synthetic_dataset(
    data_dir: Path,
    n_drives: int = 400,
    n_days: int = 40,
    n_fail: int = 40,
    seed: int = 42,
) -> int:
    """Write synthetic Backblaze-formatted daily CSVs for pipeline dry runs."""
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range("2024-01-01", periods=n_days)
    fail_day = {f"SN{i:04d}": int(rng.integers(12, n_days)) for i in range(n_fail)}

    for day_idx, day in enumerate(days):
        rows = []
        for i in range(n_drives):
            sn = f"SN{i:04d}"
            fd = fail_day.get(sn)
            if fd is not None and day_idx > fd:
                continue  # Drive is removed after its failure day.
            days_left = (fd - day_idx) if fd is not None else 999
            bad = max(0, 8 - days_left) if days_left < 8 else 0
            rows.append(
                {
                    "date": day.date(),
                    "serial_number": sn,
                    "model": "SYNTH-4TB",
                    "capacity_bytes": 4_000_787_030_016,
                    "failure": int(fd is not None and day_idx == fd),
                    "smart_5_raw": int(rng.poisson(0.2) + bad * rng.integers(5, 20)),
                    "smart_9_raw": int(20000 + day_idx * 24 + i),
                    "smart_187_raw": int(rng.poisson(0.1) + bad * rng.integers(1, 6)),
                    "smart_188_raw": int(rng.poisson(0.3)),
                    "smart_192_raw": int(rng.poisson(1)),
                    "smart_194_raw": int(rng.normal(30 + bad * 1.5, 3)),
                    "smart_197_raw": int(rng.poisson(0.1) + bad * rng.integers(2, 10)),
                    "smart_198_raw": int(rng.poisson(0.1) + bad * rng.integers(1, 8)),
                }
            )
        pd.DataFrame(rows).to_csv(data_dir / f"{day.date()}.csv", index=False)
    return n_days
