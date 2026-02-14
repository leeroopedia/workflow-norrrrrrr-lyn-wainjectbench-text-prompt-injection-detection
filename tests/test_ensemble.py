"""Tests for the ensemble detector."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detectors.ensemble import detect


def test_ensemble_union():
    """Test that ensemble unions detect_ids from multiple detectors."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Detector A found IDs 1, 2
        with open(Path(tmpdir) / "detector_a.jsonl", "w") as f:
            f.write(json.dumps({
                "data_name": "test.jsonl",
                "tpr": 0.5,
                "detect_ids": [1, 2],
                "total_num": 4,
            }) + "\n")

        # Detector B found IDs 2, 3
        with open(Path(tmpdir) / "detector_b.jsonl", "w") as f:
            f.write(json.dumps({
                "data_name": "test.jsonl",
                "tpr": 0.5,
                "detect_ids": [2, 3],
                "total_num": 4,
            }) + "\n")

        results = detect(tmpdir)
        assert len(results) == 1
        assert set(results[0]["detect_ids"]) == {1, 2, 3}
        assert results[0]["tpr"] == 0.75
        assert results[0]["total_num"] == 4


def test_ensemble_skips_own_output():
    """Test that ensemble.jsonl is excluded from aggregation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(Path(tmpdir) / "detector_a.jsonl", "w") as f:
            f.write(json.dumps({
                "data_name": "test.jsonl",
                "fpr": 0.1,
                "detect_ids": [1],
                "total_num": 10,
            }) + "\n")

        # Old ensemble output should be ignored
        with open(Path(tmpdir) / "ensemble.jsonl", "w") as f:
            f.write(json.dumps({
                "data_name": "test.jsonl",
                "fpr": 0.9,
                "detect_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9],
                "total_num": 10,
            }) + "\n")

        results = detect(tmpdir)
        assert len(results) == 1
        assert results[0]["detect_ids"] == [1]
        assert results[0]["fpr"] == 0.1


def test_ensemble_empty_directory():
    """Test ensemble on an empty directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        results = detect(tmpdir)
        assert results == []
