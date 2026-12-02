"""Built-in Python http.server dashboard backend and background telemetry worker."""
from __future__ import annotations

import csv
import json
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pdm.config import FRONTEND_DIST_DIR, LOGS_DIR, METRICS_PATH, MODEL_DIR
from pdm.monitoring import (
    DriveRiskPredictor,
    SimulatedDisk,
    collect_redfish,
    collect_smart,
    collect_system,
)
from pdm.replay import ReplaySession

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class DashboardState:
    """Thread-safe state shared between the telemetry worker and HTTP request handlers."""

    def __init__(self, threshold: float, info: dict[str, Any], drive_id: int = 1) -> None:
        self._lock = threading.Lock()
        self.history: deque[dict[str, Any]] = deque(maxlen=300)
        self.alerts: deque[dict[str, Any]] = deque(maxlen=20)
        self.mode = "healthy"
        self.threshold = float(threshold)
        self.drive = int(drive_id)
        self.seq = 0
        self.error = ""
        self.info = dict(info)

    def snapshot_controls(self) -> tuple[str, float, int, int]:
        with self._lock:
            return self.mode, self.threshold, self.drive, self.seq

    def reset_view(self, clear_history: bool) -> None:
        with self._lock:
            if clear_history:
                self.history.clear()
                self.alerts.clear()

    def record_reading(self, point: dict[str, Any], alert_entry: dict[str, Any] | None) -> None:
        with self._lock:
            self.history.append(point)
            self.error = ""
            if alert_entry is not None:
                self.alerts.appendleft(alert_entry)

    def set_error(self, message: str) -> None:
        with self._lock:
            self.error = message

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.mode = mode

    def set_threshold(self, threshold: float) -> None:
        with self._lock:
            self.threshold = min(0.99, max(0.01, float(threshold)))

    def set_drive(self, drive_id: int) -> None:
        with self._lock:
            self.drive = int(drive_id)
            self.seq += 1

    def to_json(self) -> str:
        with self._lock:
            payload = {
                "history": list(self.history),
                "alerts": list(self.alerts),
                "mode": self.mode,
                "threshold": self.threshold,
                "drive": self.drive,
                "error": self.error,
                **self.info,
            }
        return json.dumps(payload)


def load_model_metrics(
    model_dir: Path = MODEL_DIR,
    fallback_path: Path = METRICS_PATH,
) -> list[dict[str, Any]]:
    """Load evaluated RF and Gradient Boosting metrics for the dashboard comparison table."""
    def _format_row(name: str, data: dict[str, Any]) -> dict[str, Any]:
        pos = data["report"]["1"]
        return {
            "name": name,
            "recall": pos["recall"],
            "precision": pos["precision"],
            "f1": pos["f1-score"],
            "bal_acc": data["balanced_accuracy"],
            "auc": data["roc_auc"],
            "cm": data["confusion_matrix"],
        }

    rows: list[dict[str, Any]] = []
    for label, filename in (
        ("Random Forest", "metrics_rf.json"),
        ("Gradient Boosting", "metrics_hgb.json"),
    ):
        path = model_dir / filename
        if path.exists():
            rows.append(_format_row(label, json.loads(path.read_text(encoding="utf-8"))))

    if not rows and fallback_path.exists():
        data = json.loads(fallback_path.read_text(encoding="utf-8"))
        rows.append(_format_row(data.get("algo", "model"), data))
    return rows


def _append_csv_log(log_path: Path, point: dict[str, Any]) -> None:
    names = sorted(point.keys() - {"t", "risk", "alert", "caption"})
    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["time", "risk", "alert", *names])
        writer.writerow(
            [point["t"], round(point["risk"], 4), int(point["alert"]), *[point[k] for k in names]]
        )


def telemetry_worker(
    state: DashboardState,
    predictor: DriveRiskPredictor,
    *,
    simulate: bool,
    device: str,
    interval: float,
    replay: ReplaySession | None = None,
    log_path: Path = LOGS_DIR / "readings.csv",
) -> None:
    """Continuously collect readings, run ML inference, and update shared dashboard state."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sim_disk = SimulatedDisk()
    prev_key: Any = None

    while True:
        try:
            mode, threshold, drive_id, seq = state.snapshot_controls()
            current_key: Any = (drive_id, seq) if replay is not None else mode
            if current_key != prev_key:
                predictor.reset()
                sim_disk.reset()
                state.reset_view(clear_history=(replay is not None))
                prev_key = current_key

            caption = ""
            if replay is not None:
                smart, caption = replay.next_reading(drive_id, seq)
            elif simulate:
                smart = sim_disk.next_reading(degrade=(mode == "degrade"))
            else:
                smart = collect_smart(device)

            extra = {**collect_system(), **collect_redfish()}
            pred = predictor.predict(smart, threshold=threshold)

            raw_t194 = smart.get("smart_194_raw", 0.0)
            temp_c = float((int(raw_t194) & 0xFF) if raw_t194 > 255 else raw_t194)
            timestamp = time.strftime("%H:%M:%S")
            point = {
                "t": timestamp,
                "risk": pred.risk,
                "alert": pred.alert,
                "caption": caption,
                "smart5": smart.get("smart_5_raw", 0.0),
                "smart187": smart.get("smart_187_raw", 0.0),
                "smart197": smart.get("smart_197_raw", 0.0),
                "smart198": smart.get("smart_198_raw", 0.0),
                "temp": temp_c,
                "cpu": extra.get("cpu_percent", 0.0),
                "mem": extra.get("mem_percent", 0.0),
            }
            alert_entry = (
                {"t": timestamp, "risk": pred.risk, "thr": threshold}
                if pred.newly_triggered
                else None
            )
            state.record_reading(point, alert_entry)
            _append_csv_log(log_path, point)
        except Exception as exc:
            state.set_error(str(exc))

        time.sleep(interval)


def make_handler(
    state: DashboardState,
    dist_dir: Path = FRONTEND_DIST_DIR,
    replay: ReplaySession | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Bind state and static asset root to a request handler class."""
    valid_drives = set(replay.ids()) if replay is not None else set()
    dist_root = dist_dir.resolve()

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, body: str | bytes, content_type: str = "application/json", code: int = 200) -> None:
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            req_path = self.path.split("?", 1)[0]
            if req_path == "/api/state":
                self._send(state.to_json())
                return

            if dist_root.exists():
                rel = req_path.lstrip("/") or "index.html"
                target = (dist_root / rel).resolve()
                if not str(target).startswith(str(dist_root)) or not target.is_file():
                    target = dist_root / "index.html"
                if target.is_file():
                    mime = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                    self._send(target.read_bytes(), mime)
                    return

            self._send(
                "<html><body><h3>Frontend build not found</h3>"
                "<p>Expected compiled assets in frontend/dist/.</p></body></html>",
                "text/html; charset=utf-8",
                code=404,
            )

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8") or "{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object.")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send(json.dumps({"error": str(exc)}), code=400)
                return

            req_path = self.path.split("?", 1)[0]
            if req_path == "/api/mode":
                mode = body.get("mode")
                if mode not in ("healthy", "degrade"):
                    self._send(json.dumps({"error": "Invalid mode"}), code=400)
                    return
                state.set_mode(mode)
            elif req_path == "/api/threshold":
                try:
                    state.set_threshold(float(body["threshold"]))
                except (KeyError, TypeError, ValueError) as exc:
                    self._send(json.dumps({"error": f"Invalid threshold: {exc}"}), code=400)
                    return
            elif req_path == "/api/drive":
                try:
                    drive_id = int(body["id"])
                except (KeyError, TypeError, ValueError) as exc:
                    self._send(json.dumps({"error": f"Invalid drive id: {exc}"}), code=400)
                    return
                if valid_drives and drive_id not in valid_drives:
                    self._send(json.dumps({"error": f"Unknown drive id: {drive_id}"}), code=400)
                    return
                state.set_drive(drive_id)
            else:
                self._send(json.dumps({"error": "Not found"}), code=404)
                return

            self._send("{}")

    return DashboardHandler


def run_server(
    state: DashboardState,
    predictor: DriveRiskPredictor,
    *,
    simulate: bool,
    device: str,
    interval: float,
    port: int,
    open_browser: bool,
    replay: ReplaySession | None = None,
) -> None:
    """Start background telemetry worker and block on ThreadingHTTPServer."""
    worker = threading.Thread(
        target=telemetry_worker,
        args=(state, predictor),
        kwargs={
            "simulate": simulate,
            "device": device,
            "interval": interval,
            "replay": replay,
        },
        daemon=True,
    )
    worker.start()

    url = f"http://localhost:{port}"
    print(f"Dashboard running at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)

    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(state, replay=replay))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
    finally:
        server.server_close()
