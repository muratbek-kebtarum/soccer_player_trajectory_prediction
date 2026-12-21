"""Small checks that run with synthetic inputs on a hosted CPU runner."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from soccer_trajectory.gru_training import conformal_cutoff

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASHBOARD))
from public_metrics import load_public_metrics


class PipelineChecks(unittest.TestCase):
    def test_exact_conformal_rank(self):
        scores = np.arange(1, 101).reshape(-1, 1)
        self.assertEqual(conformal_cutoff(scores).item(), 96)

    def test_dashboard_rejects_extra_metadata_and_text(self):
        data = load_public_metrics(DASHBOARD / "results.json")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.json"
            data["pilot"]["validation_nll"] = "unexpected text"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_public_metrics(path)
            data["pilot"]["validation_nll"] = 5.0
            data["pilot"]["hostname"] = "example"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_public_metrics(path)
