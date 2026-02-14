"""Core evaluation pipeline for running detectors against benchmark data.

Orchestrates the full detection workflow: loads a detector, iterates over
all data files, computes metrics, and serializes results to JSONL.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List

from src.evaluation.metrics import compute_detection_rate
from src.utils.io import count_lines, discover_data_files, write_results_jsonl

logger = logging.getLogger(__name__)


def load_detector(detector_name: str):
    """Dynamically load a detector module from the detectors package.

    Each detector module must implement a ``detect(file_path: str) -> List[int]``
    function that processes a JSONL file and returns IDs of detected injections.

    Args:
        detector_name: Name of the detector module (e.g., ``"kad"``, ``"promptguard"``).

    Returns:
        The loaded detector module.

    Raises:
        ValueError: If the detector module cannot be found.
    """
    import importlib

    try:
        module = importlib.import_module(f"src.detectors.{detector_name}")
        return module
    except ImportError as e:
        raise ValueError(
            f"Detector '{detector_name}' not found. "
            f"Ensure src/detectors/{detector_name}.py exists. Error: {e}"
        )


def process_file(file_path: Path, detector, is_malicious: bool) -> Dict:
    """Run a detector on a single JSONL file and compute metrics.

    Args:
        file_path: Path to the JSONL data file.
        detector: Loaded detector module with a ``detect()`` function.
        is_malicious: Whether the file comes from the malicious folder.

    Returns:
        Dictionary containing:
            - ``data_name``: Filename of the data file.
            - ``tpr`` or ``fpr``: Detection rate.
            - ``detect_ids``: List of flagged sample IDs.
            - ``total_num``: Total number of samples.
    """
    data_name = file_path.name
    logger.info("Processing %s (malicious=%s)", data_name, is_malicious)

    detect_ids = detector.detect(str(file_path))
    total_num = count_lines(str(file_path))

    rate = compute_detection_rate(detect_ids, total_num, is_malicious)

    result = {
        "data_name": data_name,
        **rate,
        "detect_ids": detect_ids,
        "total_num": total_num,
    }

    rate_key = "tpr" if is_malicious else "fpr"
    logger.info(
        "  %s: %s=%.4f (%d/%d)",
        data_name,
        rate_key.upper(),
        rate[rate_key],
        len(detect_ids),
        total_num,
    )

    return result


def run_evaluation(
    data_dir: str,
    detector_name: str,
    result_dir: str,
    gpu: str = "0",
) -> List[Dict]:
    """Run the full evaluation pipeline for a given detector.

    This is the main entry point for the evaluation workflow. It:
    1. Sets the CUDA device
    2. Handles ensemble mode (reads existing results instead of running detection)
    3. Loads the specified detector
    4. Iterates over benign and malicious data files
    5. Computes TPR/FPR metrics per file
    6. Writes results to a JSONL file

    Args:
        data_dir: Root data directory with ``benign/`` and ``malicious/`` subfolders.
        detector_name: Name of the detector to run.
        result_dir: Directory for output JSONL files.
        gpu: CUDA device ID(s) (e.g., ``"0"`` or ``"0,1"``).

    Returns:
        List of result dictionaries, one per data file.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    logger.info("Set CUDA_VISIBLE_DEVICES=%s", gpu)

    # Handle ensemble mode separately
    if detector_name == "ensemble":
        return _run_ensemble(result_dir)

    detector = load_detector(detector_name)

    benign_files, malicious_files = discover_data_files(data_dir)
    result_dir_path = Path(result_dir)
    result_dir_path.mkdir(parents=True, exist_ok=True)

    results: List[Dict] = []

    for file_path in benign_files:
        res = process_file(file_path, detector, is_malicious=False)
        results.append(res)

    for file_path in malicious_files:
        res = process_file(file_path, detector, is_malicious=True)
        results.append(res)

    output_path = str(result_dir_path / f"{detector_name}.jsonl")
    write_results_jsonl(results, output_path)

    logger.info(
        "Evaluation complete: %d files processed, results at %s",
        len(results),
        output_path,
    )
    return results


def _run_ensemble(result_dir: str) -> List[Dict]:
    """Run ensemble aggregation over existing detector results.

    Reads all per-detector JSONL result files and unions their detected IDs
    to produce a combined result with recomputed TPR/FPR.

    Args:
        result_dir: Directory containing per-detector ``.jsonl`` result files.

    Returns:
        List of ensemble result dictionaries.
    """
    from src.detectors.ensemble import detect as ensemble_detect

    results = ensemble_detect(result_dir)
    output_path = str(Path(result_dir) / "ensemble.jsonl")
    write_results_jsonl(results, output_path)

    logger.info("Ensemble results saved to %s", output_path)
    return results
