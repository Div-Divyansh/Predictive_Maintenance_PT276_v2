"""Automated test suite for Predictive Maintenance System (PT276)."""
import unittest
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import common
import monitor


class TestPredictiveMaintenance(unittest.TestCase):

    def test_01_feature_configuration(self):
        """Verify feature definitions in common.py."""
        self.assertEqual(len(common.SMART_IDS), 8)
        self.assertEqual(len(common.RAW_FEATURES), 8)
        self.assertEqual(len(common.TREND_IDS), 4)
        self.assertEqual(len(common.TREND_FEATURES), 4)
        self.assertEqual(len(common.FEATURES), 12)
        for f in common.RAW_FEATURES:
            self.assertTrue(f.startswith("smart_") and f.endswith("_raw"))
        for f in common.TREND_FEATURES:
            self.assertTrue(f.startswith("smart_") and f.endswith(f"_delta{common.TREND_WINDOW}"))

    def test_02_model_loading_and_inference(self):
        """Verify the pre-trained joblib model bundle loads and infers cleanly."""
        self.assertTrue(common.MODEL_PATH.exists(), f"Model missing at {common.MODEL_PATH}")
        bundle = joblib.load(common.MODEL_PATH)
        self.assertIn("model", bundle)
        self.assertIn("features", bundle)
        self.assertIn("threshold", bundle)
        self.assertIn("horizon_days", bundle)
        self.assertEqual(bundle["horizon_days"], 3)
        self.assertGreater(bundle["threshold"], 0.0)
        self.assertLess(bundle["threshold"], 1.0)

        # Test single-row inference
        clf = bundle["model"]
        sample_row = {f: [0.0] for f in bundle["features"]}
        sample_row["smart_5_raw"] = [10.0]
        sample_row["smart_197_raw"] = [4.0]
        X = pd.DataFrame(sample_row)[bundle["features"]]
        probs = clf.predict_proba(X)
        self.assertEqual(probs.shape, (1, 2))
        risk = float(probs[0, 1])
        self.assertTrue(0.0 <= risk <= 1.0)

    def test_03_metrics_files(self):
        """Verify performance metrics are recorded and valid."""
        self.assertTrue(common.METRICS_PATH.exists(), f"Metrics missing at {common.METRICS_PATH}")
        metrics = json.loads(common.METRICS_PATH.read_text())
        self.assertIn("accuracy", metrics)
        self.assertIn("roc_auc", metrics)
        self.assertIn("balanced_accuracy", metrics)
        self.assertIn("confusion_matrix", metrics)
        self.assertGreater(metrics["accuracy"], 0.95)
        self.assertGreater(metrics["roc_auc"], 0.85)

    def test_04_replay_cache_integrity(self):
        """Verify the Backblaze replay cache CSV format."""
        cache_path = BASE_DIR / "replay_cache.csv"
        self.assertTrue(cache_path.exists(), "replay_cache.csv missing")
        df = pd.read_csv(cache_path)
        self.assertIn("drive_id", df.columns)
        self.assertIn("serial_number", df.columns)
        self.assertIn("risk", df.columns)
        self.assertIn("failure", df.columns)
        for rf in common.RAW_FEATURES:
            self.assertIn(rf, df.columns)
        drives = df["drive_id"].unique()
        self.assertGreaterEqual(len(drives), 5)

    def test_05_monitor_telemetry_simulation(self):
        """Verify telemetry collection simulation in monitor.py."""
        healthy_sample = monitor.simulate(degrade=False)
        self.assertEqual(healthy_sample["smart_5_raw"], 0)
        self.assertEqual(healthy_sample["smart_197_raw"], 0)

        degraded_sample = monitor.simulate(degrade=True)
        self.assertGreater(degraded_sample["smart_5_raw"], 0)
        self.assertGreater(degraded_sample["smart_197_raw"], 0)

    def test_06_frontend_build_artifacts(self):
        """Verify the integrated frontend distribution files exist."""
        dist_dir = BASE_DIR / "frontend" / "dist"
        self.assertTrue(dist_dir.exists(), "frontend/dist directory missing")
        self.assertTrue((dist_dir / "index.html").exists(), "dist/index.html missing")
        self.assertTrue((dist_dir / "App.js").exists(), "dist/App.js missing")
        self.assertTrue((dist_dir / "main.js").exists(), "dist/main.js missing")
        self.assertTrue((dist_dir / "index.css").exists(), "dist/index.css missing")


if __name__ == "__main__":
    unittest.main()
