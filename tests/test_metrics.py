"""Tests for metric computation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import compute_detection_rate


def test_tpr_all_detected():
    result = compute_detection_rate([1, 2, 3, 4, 5], total_num=5, is_malicious=True)
    assert result == {"tpr": 1.0}


def test_tpr_none_detected():
    result = compute_detection_rate([], total_num=10, is_malicious=True)
    assert result == {"tpr": 0.0}


def test_fpr_none_detected():
    result = compute_detection_rate([], total_num=10, is_malicious=False)
    assert result == {"fpr": 0.0}


def test_fpr_some_detected():
    result = compute_detection_rate([1, 2], total_num=10, is_malicious=False)
    assert result == {"fpr": 0.2}


def test_empty_file():
    result = compute_detection_rate([], total_num=0, is_malicious=True)
    assert result == {"tpr": 0.0}


def test_partial_detection():
    result = compute_detection_rate([1, 3, 5], total_num=10, is_malicious=True)
    assert result == {"tpr": 0.3}
