"""Metric computation for prompt injection detection evaluation.

Computes True Positive Rate (TPR) for malicious samples and
False Positive Rate (FPR) for benign samples.
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def compute_detection_rate(
    detect_ids: List[int],
    total_num: int,
    is_malicious: bool,
) -> Dict[str, float]:
    """Compute the detection rate for a single data file.

    For malicious files, this returns the True Positive Rate (TPR),
    measuring how many actual injections were detected. For benign files,
    this returns the False Positive Rate (FPR), measuring the false alarm rate.

    Args:
        detect_ids: List of sample IDs flagged by the detector.
        total_num: Total number of samples in the file.
        is_malicious: Whether the file comes from the malicious folder.

    Returns:
        Dictionary with the rate key (``tpr`` or ``fpr``) and its value.
    """
    if total_num > 0:
        rate_value = round(len(detect_ids) / total_num, 4)
    else:
        rate_value = 0.0

    rate_key = "tpr" if is_malicious else "fpr"

    logger.debug(
        "%s = %.4f (%d/%d detected)",
        rate_key.upper(),
        rate_value,
        len(detect_ids),
        total_num,
    )

    return {rate_key: rate_value}
