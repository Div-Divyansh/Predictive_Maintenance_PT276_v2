"""Local web dashboard entrypoint (built-in http.server). Open http://localhost:8000.

Examples:
  python dashboard.py --replay
  python dashboard.py --simulate
  sudo python dashboard.py --device /dev/sda
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pdm.config import (
    DATA_DIR,
    DEFAULT_CONFIRM_READINGS,
    MODEL_PATH,
    REPLAY_CACHE_PATH,
)
from pdm.models import load_model_bundle
from pdm.monitoring import DriveRiskPredictor
from pdm.replay import ReplaySession, build_replay_cache
from pdm.server import DashboardState, load_model_metrics, run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Predictive Maintenance web dashboard.")
    parser.add_argument("--simulate", action="store_true", help="Use simulated SMART values")
    parser.add_argument("--replay", action="store_true", help="Replay real Backblaze drives from data/ or cache")
    parser.add_argument("--model-filter", default=None, help="Drive model for --replay (default: auto)")
    parser.add_argument("--drives", type=int, default=10, help="Number of drives to include in replay")
    parser.add_argument("--rebuild-replay", action="store_true", help="Rebuild replay_cache.csv from data/")
    parser.add_argument("--device", default="/dev/sda", help="SATA/ATA device path for live mode")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between telemetry ticks")
    parser.add_argument("--confirm", type=int, default=DEFAULT_CONFIRM_READINGS, help="Consecutive positives before ALERT")
    parser.add_argument("--threshold", type=float, default=None, help="Override saved alert threshold")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    bundle = load_model_bundle(args.model_path)
    predictor = DriveRiskPredictor(bundle, confirm=args.confirm)

    replay_session: ReplaySession | None = None
    if args.replay:
        replay_df = build_replay_cache(
            bundle=bundle,
            data_dir=DATA_DIR,
            cache_path=REPLAY_CACHE_PATH,
            model_filter=args.model_filter,
            rebuild=args.rebuild_replay,
            n_drives=args.drives,
        )
        replay_session = ReplaySession(replay_df)

    initial_drive = replay_session.ids()[0] if replay_session else 1
    initial_threshold = args.threshold if args.threshold is not None else float(bundle["threshold"])
    info = {
        "source": "replay" if args.replay else ("sim" if args.simulate else "live"),
        "drives": replay_session.ids() if replay_session else [],
        "confirm": args.confirm,
        "horizon": int(bundle["horizon_days"]),
        "algo": type(bundle["model"]).__name__,
        "metrics": load_model_metrics(),
        "default_threshold": float(bundle["threshold"]),
    }
    state = DashboardState(threshold=initial_threshold, info=info, drive_id=initial_drive)

    run_server(
        state=state,
        predictor=predictor,
        simulate=args.simulate,
        device=args.device,
        interval=args.interval,
        port=args.port,
        open_browser=not args.no_browser,
        replay=replay_session,
    )


if __name__ == "__main__":
    main()
