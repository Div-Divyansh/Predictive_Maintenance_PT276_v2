"""Hardware/simulated telemetry collectors, consecutive-reading alert rule, and live predictor."""
from __future__ import annotations

import json
import os
import random
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import psutil
import requests

from pdm.config import TREND_WINDOW
from pdm.preprocessing import build_live_feature_frame


def collect_smart(device: str) -> dict[str, float]:
    """Read ATA SMART attributes via smartctl (requires smartmontools and disk permissions)."""
    try:
        proc = subprocess.run(
            ["smartctl", "-j", "-A", device],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "smartctl binary not found. Install smartmontools or run with --simulate / --replay."
        ) from exc
    except subprocess.SubprocessError as exc:
        raise RuntimeError(f"smartctl failed for {device}: {exc}") from exc

    if not proc.stdout.strip():
        err = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"smartctl returned no data for {device} ({err}).")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from smartctl for {device}: {exc}") from exc

    table = data.get("ata_smart_attributes", {}).get("table", [])
    if not table:
        raise RuntimeError(
            f"No ATA SMART attribute table found for {device} (drive may be NVMe or virtual)."
        )
    return {f"smart_{int(attr['id'])}_raw": float(attr["raw"]["value"]) for attr in table}


def collect_system() -> dict[str, float]:
    """Collect OS-level CPU, memory, disk, and optional temperature telemetry via psutil."""
    disk_root = Path.home().anchor or "/"
    stats: dict[str, float] = {
        "cpu_percent": float(psutil.cpu_percent(interval=0.2)),
        "mem_percent": float(psutil.virtual_memory().percent),
        "disk_percent": float(psutil.disk_usage(disk_root).percent),
    }
    if hasattr(os, "getloadavg"):
        try:
            stats["load1"] = float(os.getloadavg()[0])
        except OSError:
            pass
    if hasattr(psutil, "sensors_temperatures"):
        try:
            temps = [t.current for lst in psutil.sensors_temperatures().values() for t in lst]
            if temps:
                stats["max_temp_c"] = float(max(temps))
        except Exception:
            pass
    return stats


def collect_redfish(timeout: float = 5.0) -> dict[str, float]:
    """Optionally poll BMC thermal/fan metrics via Redfish when REDFISH_URL is configured."""
    url = os.getenv("REDFISH_URL", "").strip()
    if not url:
        return {}

    thermal_path = os.getenv("REDFISH_THERMAL_PATH", "/redfish/v1/Chassis/1/Thermal")
    endpoint = url.rstrip("/") + "/" + thermal_path.lstrip("/")
    user = os.getenv("REDFISH_USER", "")
    password = os.getenv("REDFISH_PASS", "")
    verify_tls = os.getenv("REDFISH_VERIFY_TLS", "false").lower() == "true"

    try:
        resp = requests.get(
            endpoint,
            auth=(user, password) if user else None,
            verify=verify_tls,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError):
        return {}

    temps = [
        float(t["ReadingCelsius"])
        for t in payload.get("Temperatures", [])
        if t.get("ReadingCelsius") is not None
    ]
    fans = [
        float(f["Reading"])
        for f in payload.get("Fans", [])
        if f.get("Reading") is not None
    ]
    return {
        "bmc_max_temp_c": max(temps) if temps else 0.0,
        "bmc_avg_fan_rpm": (sum(fans) / len(fans)) if fans else 0.0,
    }


class SimulatedDisk:
    """Deterministic/randomized synthetic SMART generator clearly distinct from live hardware."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self.tick = 0
        self.degrade_step = 0

    def reset(self) -> None:
        self.degrade_step = 0

    def next_reading(self, degrade: bool) -> dict[str, float]:
        self.tick += 1
        self.degrade_step = self.degrade_step + 1 if degrade else 0
        n = self.degrade_step
        return {
            "smart_5_raw": float(n * 6 + (self._rng.randint(0, 1) if degrade else 0)),
            "smart_9_raw": float(20000 + self.tick),
            "smart_187_raw": float(n * 2),
            "smart_188_raw": 0.0,
            "smart_192_raw": float(self._rng.randint(0, 2)),
            "smart_194_raw": float(30 + n // 3 + self._rng.randint(0, 1)),
            "smart_197_raw": float(n * 3),
            "smart_198_raw": float(n * 2),
        }


class ConsecutiveAlertRule:
    """Require `confirm` consecutive readings >= threshold before raising an alert."""

    def __init__(self, confirm: int = 2) -> None:
        if confirm < 1:
            raise ValueError("confirm must be at least 1")
        self.confirm = confirm
        self.streak = 0
        self.last_alert = False

    def reset(self) -> None:
        self.streak = 0
        self.last_alert = False

    def update(self, risk: float, threshold: float) -> tuple[bool, bool]:
        """Return (alert_active, newly_triggered) for the current reading."""
        self.streak = self.streak + 1 if risk >= threshold else 0
        alert_active = self.streak >= self.confirm
        newly_triggered = alert_active and not self.last_alert
        self.last_alert = alert_active
        return alert_active, newly_triggered


@dataclass(frozen=True)
class PredictionOutput:
    """Single inference step output."""

    risk: float
    alert: bool
    newly_triggered: bool
    streak: int


class DriveRiskPredictor:
    """Stateful predictor maintaining sliding SMART history and consecutive-alert streak."""

    def __init__(self, bundle: Mapping[str, Any], confirm: int = 2) -> None:
        self.model = bundle["model"]
        self.features: list[str] = list(bundle["features"])
        self.default_threshold = float(bundle["threshold"])
        self.horizon_days = int(bundle["horizon_days"])
        self.history: deque[dict[str, float]] = deque(maxlen=TREND_WINDOW + 1)
        self.alert_rule = ConsecutiveAlertRule(confirm=confirm)

    def reset(self) -> None:
        self.history.clear()
        self.alert_rule.reset()

    def predict(
        self,
        smart_reading: Mapping[str, float],
        threshold: float | None = None,
    ) -> PredictionOutput:
        self.history.append({k: float(v) for k, v in smart_reading.items()})
        X = build_live_feature_frame(self.history, self.features)
        risk = float(self.model.predict_proba(X)[0, 1])
        active_thr = self.default_threshold if threshold is None else float(threshold)
        alert, newly_triggered = self.alert_rule.update(risk, active_thr)
        return PredictionOutput(
            risk=risk,
            alert=alert,
            newly_triggered=newly_triggered,
            streak=self.alert_rule.streak,
        )
