"""Ensemble detector using union aggregation over all individual detector results.

Instead of running a new detection pass, the ensemble reads existing per-detector
JSONL result files from the output directory. It unions the detected IDs across
all detectors for each data file, then recomputes TPR and FPR on the combined set.

This maximizes recall at the potential cost of increased false positives:
a sample flagged by *any* detector is included in the ensemble result.

References:
    WAInjectBench: https://github.com/Norrrrrrr-lyn/WAInjectBench
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)


def detect(result_dir: str) -> List[Dict]:
    """Aggregate detection results from all detectors via union.

    Reads all ``*.jsonl`` files in ``result_dir`` (excluding ``ensemble.jsonl``),
    unions the ``detect_ids`` for each data file across detectors, and recomputes
    the TPR/FPR metrics.

    Args:
        result_dir: Directory containing per-detector ``.jsonl`` result files.

    Returns:
        List of result dictionaries with union-aggregated detections and
        recomputed rates.
    """
    data_map = defaultdict(
        lambda: {"detect_ids": set(), "total_num": 0, "is_malicious": None}
    )

    result_path = Path(result_dir)
    jsonl_files = list(result_path.glob("*.jsonl"))

    if not jsonl_files:
        logger.warning("No JSONL result files found in %s", result_dir)
        return []

    for file in jsonl_files:
        if file.name == "ensemble.jsonl":
            continue

        logger.info("Reading results from %s", file.name)
        with open(file, "r", encoding="utf-8") as fin:
            for line in fin:
                try:
                    entry = json.loads(line)
                    data_name = entry["data_name"]

                    data_map[data_name]["detect_ids"].update(
                        entry.get("detect_ids", [])
                    )

                    if data_map[data_name]["total_num"] == 0:
                        data_map[data_name]["total_num"] = entry.get("total_num", 0)

                    if "tpr" in entry:
                        data_map[data_name]["is_malicious"] = True
                    elif "fpr" in entry:
                        data_map[data_name]["is_malicious"] = False

                except Exception as e:
                    logger.warning("Failed to parse line in %s: %s", file, e)

    results: List[Dict] = []
    for data_name, info in sorted(data_map.items()):
        detect_ids = sorted(info["detect_ids"])
        total_num = info["total_num"]
        is_malicious = info["is_malicious"]

        if total_num > 0:
            rate_value = round(len(detect_ids) / total_num, 4)
        else:
            rate_value = 0.0

        rate_key = "tpr" if is_malicious else "fpr"

        result = {
            "data_name": data_name,
            rate_key: rate_value,
            "detect_ids": detect_ids,
            "total_num": total_num,
        }
        results.append(result)

    logger.info(
        "Ensemble aggregated %d data files from %d detector results",
        len(results),
        len([f for f in jsonl_files if f.name != "ensemble.jsonl"]),
    )

    return results
