"""Generate synthetic Backblaze-formatted daily CSVs in data/ for offline dry runs."""
from __future__ import annotations

import argparse

from pdm.config import DATA_DIR
from pdm.data_loader import generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Backblaze daily CSVs.")
    parser.add_argument("--drives", type=int, default=400)
    parser.add_argument("--days", type=int, default=40)
    parser.add_argument("--failures", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    written = generate_synthetic_dataset(
        DATA_DIR,
        n_drives=args.drives,
        n_days=args.days,
        n_fail=args.failures,
        seed=args.seed,
    )
    print(f"Wrote {written} synthetic daily files to {DATA_DIR}")


if __name__ == "__main__":
    main()
