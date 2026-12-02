"""Automated test suite for the modular Predictive Maintenance System (PT276)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import common
from pdm.data_loader import generate_synthetic_dataset, list_daily_csvs, load_drive_rows, scan_failed_drives
from pdm.models import evaluate_classifier, load_model_bundle, select_threshold_f1, train_classifier
from pdm.monitoring import (
    ConsecutiveAlertRule,
    DriveRiskPredictor,
    SimulatedDisk,
    collect_redfish,
    collect_smart,
    collect_system,
)
from pdm.preprocessing import add_trend_features, clean_smart_dataframe, label_failure_horizon, split_by_drive
from pdm.replay import ReplaySession
from pdm.server import DashboardState, load_model_metrics, make_handler


class TestPredictiveMaintenance(unittest.TestCase):
    def test_01_feature_configuration(self) -> None:
        """Verify feature definitions in pdm.config and common.py compatibility."""
        self.assertEqual(len(common.SMART_IDS), 8)
        self.assertEqual(len(common.RAW_FEATURES), 8)
        self.assertEqual(len(common.TREND_IDS), 4)
        self.assertEqual(len(common.TREND_FEATURES), 4)
        self.assertEqual(len(common.FEATURES), 12)
        for feat in common.RAW_FEATURES:
            self.assertTrue(feat.startswith("smart_") and feat.endswith("_raw"))
        for feat in common.TREND_FEATURES:
            self.assertTrue(feat.startswith("smart_") and feat.endswith(f"_delta{common.TREND_WINDOW}"))

    def test_02_model_loading_and_inference(self) -> None:
        """Verify persisted Backblaze model bundle loads, validates, and predicts."""
        bundle = load_model_bundle(common.MODEL_PATH)
        self.assertEqual(bundle["horizon_days"], 3)
        self.assertTrue(0.0 < bundle["threshold"] < 1.0)

        predictor = DriveRiskPredictor(bundle, confirm=2)
        sample = {f: 0.0 for f in common.RAW_FEATURES}
        sample["smart_5_raw"] = 10.0
        sample["smart_197_raw"] = 4.0
        out = predictor.predict(sample)
        self.assertTrue(0.0 <= out.risk <= 1.0)
        self.assertFalse(out.alert)  # Single reading cannot trigger confirm=2 alert.

        with self.assertRaises(FileNotFoundError):
            load_model_bundle(BASE_DIR / "models" / "does_not_exist.joblib")

    def test_03_preprocessing_and_leakage_free_split(self) -> None:
        """Verify cleaning, 7-day trend engineering, 72h labelling, and drive-disjoint splits."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            generate_synthetic_dataset(tmp_dir, n_drives=40, n_days=20, n_fail=8, seed=7)
            files = list_daily_csvs(tmp_dir)
            failed_map, _ = scan_failed_drives(files)
            raw_df = load_drive_rows(files, set(failed_map), healthy_frac=0.5)

            # Inject dirty values to verify cleaning handles invalid/inf/NaN safely.
            raw_df["smart_5_raw"] = raw_df["smart_5_raw"].astype(object)
            raw_df.loc[0, "smart_5_raw"] = "invalid"
            raw_df["smart_197_raw"] = raw_df["smart_197_raw"].astype(float)
            raw_df.loc[1, "smart_197_raw"] = np.inf
            cleaned = clean_smart_dataframe(raw_df)
            self.assertFalse(cleaned[common.RAW_FEATURES].isna().any().any())

            featured = add_trend_features(cleaned)
            labelled = label_failure_horizon(featured, horizon_days=3)
            self.assertIn("label", labelled.columns)
            self.assertTrue((labelled["days_to_fail"].dropna() >= 0).all())

            splits = split_by_drive(labelled, common.FEATURES)
            train_sns = set(labelled.loc[splits.X_train.index, "serial_number"])
            val_sns = set(labelled.loc[splits.X_val.index, "serial_number"])
            test_sns = set(labelled.loc[splits.X_test.index, "serial_number"])
            self.assertEqual(len(train_sns & val_sns), 0)
            self.assertEqual(len(train_sns & test_sns), 0)
            self.assertEqual(len(val_sns & test_sns), 0)

            for algo in ("rf", "hgb"):
                clf = train_classifier(algo, splits.X_train, splits.y_train)
                thr = select_threshold_f1(clf, splits.X_val, splits.y_val)
                metrics = evaluate_classifier(clf, splits.X_test, splits.y_test, thr)
                self.assertIn("false_positive_rate", metrics)
                self.assertIn("false_negative_rate", metrics)
                self.assertEqual(len(metrics["confusion_matrix"]), 2)

    def test_04_consecutive_alert_rule(self) -> None:
        """Verify two consecutive positive readings are required before raising an alert."""
        rule = ConsecutiveAlertRule(confirm=2)
        self.assertEqual(rule.update(0.90, 0.70), (False, False))  # 1st above threshold
        self.assertEqual(rule.update(0.40, 0.70), (False, False))  # Dip resets streak
        self.assertEqual(rule.update(0.85, 0.70), (False, False))  # 1st again
        self.assertEqual(rule.update(0.88, 0.70), (True, True))    # 2nd consecutive triggers alert
        self.assertEqual(rule.update(0.91, 0.70), (True, False))   # Remains active, not newly triggered
        self.assertEqual(rule.update(0.20, 0.70), (False, False))  # Recovers

    def test_05_metrics_and_replay_cache(self) -> None:
        """Verify Backblaze metrics JSONs and replay_cache.csv schema."""
        metrics = json.loads(common.METRICS_PATH.read_text(encoding="utf-8"))
        self.assertGreater(metrics["accuracy"], 0.95)
        self.assertGreater(metrics["roc_auc"], 0.85)
        rows = load_model_metrics()
        self.assertEqual({r["name"] for r in rows}, {"Random Forest", "Gradient Boosting"})

        df = pd.read_csv(BASE_DIR / "replay_cache.csv", parse_dates=["date"])
        session = ReplaySession(df)
        self.assertGreaterEqual(len(session.ids()), 5)
        reading, caption = session.next_reading(session.ids()[0], seq=0)
        self.assertTrue(set(common.RAW_FEATURES).issubset(reading.keys()))
        self.assertIn("Drive", caption)

    def test_06_collectors_and_simulator(self) -> None:
        """Verify simulator, psutil system stats, and graceful hardware failure handling."""
        sim = SimulatedDisk()
        healthy = sim.next_reading(degrade=False)
        self.assertEqual(healthy["smart_5_raw"], 0.0)
        degraded = sim.next_reading(degrade=True)
        self.assertGreater(degraded["smart_5_raw"], 0.0)

        sys_stats = collect_system()
        self.assertIn("cpu_percent", sys_stats)
        self.assertIn("mem_percent", sys_stats)

        with patch("pdm.monitoring.subprocess.run", side_effect=FileNotFoundError("no smartctl")):
            with self.assertRaises(RuntimeError):
                collect_smart("/dev/sda")

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(collect_redfish(), {})

    def test_07_http_server_and_frontend_assets(self) -> None:
        """Verify HTTP GET/POST endpoints and compiled frontend assets."""
        dist_dir = BASE_DIR / "frontend" / "dist"
        for asset in ("index.html", "App.js", "main.js", "index.css"):
            self.assertTrue((dist_dir / asset).exists(), f"Missing frontend asset: {asset}")

        df = pd.read_csv(BASE_DIR / "replay_cache.csv", parse_dates=["date"])
        replay = ReplaySession(df)
        state = DashboardState(
            threshold=0.79,
            info={"source": "replay", "drives": replay.ids(), "confirm": 2, "horizon": 3},
            drive_id=replay.ids()[0],
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state, dist_dir, replay))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"

        try:
            with urllib.request.urlopen(f"{base_url}/") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn(b"PT276", resp.read())

            with urllib.request.urlopen(f"{base_url}/api/state") as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["source"], "replay")

            for path, body in (
                ("/api/mode", {"mode": "degrade"}),
                ("/api/threshold", {"threshold": 0.65}),
                ("/api/drive", {"id": replay.ids()[1]}),
            ):
                req = urllib.request.Request(
                    f"{base_url}{path}",
                    data=json.dumps(body).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 200)

            with urllib.request.urlopen(f"{base_url}/api/state") as resp:
                updated = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(updated["mode"], "degrade")
                self.assertAlmostEqual(updated["threshold"], 0.65, places=4)
                self.assertEqual(updated["drive"], replay.ids()[1])

            bad_req = urllib.request.Request(
                f"{base_url}/api/mode",
                data=json.dumps({"mode": "invalid"}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
