"""CLI live monitor: collect SMART/system/Redfish telemetry and evaluate drive failure risk.

Examples:
  python monitor.py --simulate --once
  python monitor.py --simulate --degrade --interval 5
  sudo python monitor.py --device /dev/sda --interval 60
"""
from __future__ import annotations

import argparse
import socket
import time
from pathlib import Path

from pdm.config import DEFAULT_CONFIRM_READINGS, MODEL_PATH
from pdm.models import load_model_bundle
from pdm.monitoring import (
    DriveRiskPredictor,
    SimulatedDisk,
    collect_redfish,
    collect_smart,
    collect_system,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor drive SMART telemetry and predict failure risk.")
    parser.add_argument("--device", default="/dev/sda", help="SATA/ATA device path for smartctl")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between readings")
    parser.add_argument("--simulate", action="store_true", help="Use simulated SMART readings")
    parser.add_argument("--degrade", action="store_true", help="With --simulate: ramp up sector errors")
    parser.add_argument("--confirm", type=int, default=DEFAULT_CONFIRM_READINGS, help="Consecutive positives before alert")
    parser.add_argument("--once", action="store_true", help="Run a single check and exit")
    parser.add_argument("--host", default=socket.gethostname())
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    bundle = load_model_bundle(args.model_path)
    predictor = DriveRiskPredictor(bundle, confirm=args.confirm)
    sim_disk = SimulatedDisk()
    source_tag = "SIMULATED" if args.simulate else f"HARDWARE:{args.device}"

    print(
        f"Loaded {type(bundle['model']).__name__} from {args.model_path} "
        f"(threshold={predictor.default_threshold:.3f}, horizon={predictor.horizon_days}d, "
        f"confirm={args.confirm}, source={source_tag})"
    )

    while True:
        try:
            smart = sim_disk.next_reading(args.degrade) if args.simulate else collect_smart(args.device)
            sys_stats = collect_system()
            bmc_stats = collect_redfish()
            pred = predictor.predict(smart)
            print(
                f"{time.strftime('%H:%M:%S')} [{args.host} | {source_tag}] "
                f"risk={pred.risk:.3f} streak={pred.streak}/{args.confirm} "
                f"alert={'YES' if pred.alert else 'no'} "
                f"smart5={int(smart.get('smart_5_raw', 0))} "
                f"smart197={int(smart.get('smart_197_raw', 0))} "
                f"cpu={sys_stats.get('cpu_percent', 0.0):.1f}% "
                f"mem={sys_stats.get('mem_percent', 0.0):.1f}%"
                + (f" bmc_temp={bmc_stats['bmc_max_temp_c']:.1f}C" if bmc_stats else "")
            )
        except Exception as exc:
            print(f"{time.strftime('%H:%M:%S')} [error] {exc}")

        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
