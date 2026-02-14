#!/usr/bin/env python3
"""Run a text prompt injection detector against the WAInjectBench dataset.

This is the main entry point for the evaluation workflow. It loads a specified
detector, runs it against all JSONL data files in the benign/ and malicious/
subdirectories, computes TPR/FPR metrics, and saves results to JSONL.

Usage:
    # Run PromptGuard detector on default data
    python scripts/run_detection.py --detector promptguard

    # Run KAD detector with custom data directory and GPU
    python scripts/run_detection.py --detector kad --data_dir data/text --gpu 0

    # Run ensemble aggregation (requires individual detector results to exist)
    python scripts/run_detection.py --detector ensemble

    # Show all options
    python scripts/run_detection.py --help

Available detectors:
    kad          - Known-Answer Detection (Mistral-7B canary prompt)
    promptarmor  - Zero-shot GPT-4o classification (requires OPENAI_API_KEY)
    embedding-t  - Sentence embedding + LogisticRegression classifier
    promptguard  - Meta Llama Prompt Guard 2 (86M)
    datasentinel - Fine-tuned Mistral-based classifier
    ensemble     - Union aggregation of all detector results
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.pipeline import run_evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Map CLI names (with hyphens) to module names (with underscores)
DETECTOR_NAME_MAP = {
    "kad": "kad",
    "promptarmor": "promptarmor",
    "embedding-t": "embedding_t",
    "promptguard": "promptguard",
    "datasentinel": "datasentinel",
    "ensemble": "ensemble",
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/text",
        help="Input data directory containing benign/ and malicious/ folders (default: data/text)",
    )
    parser.add_argument(
        "--detector",
        type=str,
        required=True,
        choices=list(DETECTOR_NAME_MAP.keys()),
        help="Detector to evaluate",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="result/text",
        help="Directory to store result JSONL files (default: result/text)",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="CUDA device ID(s) to use, e.g. '0' or '0,1' (default: 0)",
    )

    args = parser.parse_args()

    detector_module_name = DETECTOR_NAME_MAP[args.detector]

    logger.info("Starting Text Prompt Injection Detection benchmark")
    logger.info("  Detector : %s", args.detector)
    logger.info("  Data dir : %s", args.data_dir)
    logger.info("  Result   : %s", args.result_dir)
    logger.info("  GPU      : %s", args.gpu)

    results = run_evaluation(
        data_dir=args.data_dir,
        detector_name=detector_module_name,
        result_dir=args.result_dir,
        gpu=args.gpu,
    )

    logger.info("Completed: %d files evaluated", len(results))


if __name__ == "__main__":
    main()
