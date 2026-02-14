#!/usr/bin/env python3
"""Summarize detection results from JSONL output files.

Reads all detector result files from a result directory and prints a
summary table of average TPR and FPR per detector.

Usage:
    python scripts/summarize_results.py --result_dir result/text
    python scripts/summarize_results.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def summarize(result_dir: str) -> None:
    """Read and summarize all detector JSONL results.

    Args:
        result_dir: Path to the directory containing detector result files.
    """
    result_path = Path(result_dir)
    if not result_path.exists():
        logger.error("Result directory not found: %s", result_dir)
        return

    jsonl_files = sorted(result_path.glob("*.jsonl"))
    if not jsonl_files:
        logger.warning("No result files found in %s", result_dir)
        return

    print()
    print("=" * 72)
    print(f"{'Detector':<20} {'Avg TPR':>10} {'Avg FPR':>10} {'Files':>8}")
    print("=" * 72)

    for file in jsonl_files:
        detector_name = file.stem
        tpr_values = []
        fpr_values = []

        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                if "tpr" in entry:
                    tpr_values.append(entry["tpr"])
                if "fpr" in entry:
                    fpr_values.append(entry["fpr"])

        avg_tpr = sum(tpr_values) / len(tpr_values) if tpr_values else 0.0
        avg_fpr = sum(fpr_values) / len(fpr_values) if fpr_values else 0.0
        total_files = len(tpr_values) + len(fpr_values)

        print(f"{detector_name:<20} {avg_tpr:>10.4f} {avg_fpr:>10.4f} {total_files:>8}")

    print("=" * 72)
    print()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="result/text",
        help="Directory containing detector result JSONL files (default: result/text)",
    )
    args = parser.parse_args()

    summarize(args.result_dir)


if __name__ == "__main__":
    main()
