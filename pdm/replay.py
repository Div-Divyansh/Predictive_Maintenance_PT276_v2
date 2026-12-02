"""Chronological replay of real Backblaze drives from CSVs or replay_cache.csv."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from pdm.config import RAW_FEATURES
from pdm.data_loader import list_daily_csvs, scan_failed_drives
from pdm.preprocessing import add_trend_features, clean_smart_dataframe


def _spread_indices(length: int, count: int) -> list[int]:
    if length <= count:
        return list(range(length))
    if count == 1:
        return [0]
    return sorted({round(i * (length - 1) / (count - 1)) for i in range(count)})


def build_replay_cache(
    bundle: Mapping[str, Any],
    data_dir: Path,
    cache_path: Path,
    model_filter: str | None = None,
    rebuild: bool = False,
    n_drives: int = 10,
) -> pd.DataFrame:
    """Load cached replay drives or sample n real Backblaze drives from data_dir."""
    if cache_path.exists() and not rebuild:
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        if (
            not cached.empty
            and "drive_id" in cached.columns
            and "req" in cached.columns
            and int(cached["req"].iloc[0]) == n_drives
        ):
            return cached

    files = list_daily_csvs(data_dir)
    failed_map, by_model = scan_failed_drives([Path(f) for f in files])
    if not by_model:
        raise ValueError("No failed drives found in data directory to build replay.")

    target = by_model.most_common(1)[0][0] if model_filter in (None, "auto") else model_filter
    cand_fail = {sn for sn, m in failed_map.items() if m == target}

    last_df = pd.read_csv(files[-1], usecols=lambda c: c in {"serial_number", "failure", "model"})
    cand_ok = set(
        last_df[
            (last_df["model"] == target)
            & (last_df["failure"] == 0)
            & (~last_df["serial_number"].isin(failed_map))
        ]["serial_number"]
        .astype(str)
        .head(60)
    )

    cols = {"date", "serial_number", "model", "failure", *RAW_FEATURES}
    parts = []
    for f in files:
        d = pd.read_csv(f, usecols=lambda c: c in cols)
        for col in RAW_FEATURES:
            if col not in d.columns:
                d[col] = 0.0
        parts.append(d[d["serial_number"].astype(str).isin(cand_fail | cand_ok)])

    df = clean_smart_dataframe(pd.concat(parts, ignore_index=True))
    df = add_trend_features(df)

    clf = bundle["model"]
    feats = list(bundle["features"])
    thr = float(bundle["threshold"])
    df["risk"] = clf.predict_proba(df[feats])[:, 1]

    fails, oks = [], []
    for _, grp in df[df["serial_number"].isin(cand_fail)].groupby("serial_number"):
        grp = grp.sort_values("date").tail(25)
        if len(grp) < 20:
            continue
        r = grp["risk"].values
        late = r[-3:].max()
        early = r[:-8].max() if len(r) > 8 else r[:-3].max()
        fails.append(((late - early) + (1 if early < thr <= late else 0), grp))

    for _, grp in df[df["serial_number"].isin(cand_ok)].groupby("serial_number"):
        grp = grp.sort_values("date")
        if len(grp) >= 40:
            oks.append((grp["risk"].max(), grp.tail(40)))

    if not fails or not oks:
        raise ValueError("Could not find enough suitable failing and healthy drives for replay.")

    fails.sort(key=lambda x: -x[0])
    oks.sort(key=lambda x: x[0])

    nf = max(1, round(n_drives * 0.6))
    no = max(1, n_drives - nf)
    items = [(fails[i][1], "failing") for i in _spread_indices(len(fails), nf)] + [
        (oks[i][1], "healthy") for i in _spread_indices(len(oks), no)
    ]
    random.Random(7).shuffle(items)

    tagged = [grp.assign(kind=kind, drive_id=idx + 1) for idx, (grp, kind) in enumerate(items)]
    out = pd.concat(tagged, ignore_index=True)
    out["req"] = n_drives
    out.to_csv(cache_path, index=False)
    return out


class ReplaySession:
    """Steps chronologically through a set of cached real Backblaze drives."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._drives = {
            int(k): grp.sort_values("date").reset_index(drop=True)
            for k, grp in df.groupby("drive_id")
        }
        self._current_drive: int | None = None
        self._current_seq: int = -1
        self._index: int = 0

    def ids(self) -> list[int]:
        return sorted(self._drives)

    def next_reading(self, drive_id: int, seq: int) -> tuple[dict[str, float], str]:
        if drive_id not in self._drives:
            raise KeyError(f"Unknown replay drive_id: {drive_id}")
        if drive_id != self._current_drive or seq != self._current_seq:
            self._current_drive = drive_id
            self._current_seq = seq
            self._index = 0

        grp = self._drives[drive_id]
        pos = min(self._index, len(grp) - 1)
        row = grp.iloc[pos]
        self._index += 1

        day = f"{row['date']:%Y-%m-%d}"
        if pos == len(grp) - 1:
            outcome = (
                f"this drive failed on {day}."
                if row["kind"] == "failing"
                else "this drive stayed healthy."
            )
            caption = f"Replay finished ({day}). Actual outcome: {outcome}"
        else:
            caption = (
                f"Drive {drive_id} \u00b7 serial {row['serial_number']} "
                f"\u00b7 {day} \u00b7 day {pos + 1} of {len(grp)}"
            )
        return {col: float(row[col]) for col in RAW_FEATURES}, caption
