"""I/O utilities for reading JSONL data files and writing results."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


def count_lines(file_path: str) -> int:
    """Count the number of lines in a file.

    Args:
        file_path: Path to the file.

    Returns:
        Number of lines in the file.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def read_jsonl(file_path: str) -> List[Dict]:
    """Read a JSONL file and return a list of parsed records.

    Each line should be a valid JSON object with at least ``id`` and ``text`` keys.

    Args:
        file_path: Path to the JSONL file.

    Returns:
        List of dictionaries parsed from each line.
    """
    records: List[Dict] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning("Skipped invalid JSON on line %d in %s: %s", line_num, file_path, e)
    return records


def write_results_jsonl(results: List[Dict], output_path: str) -> None:
    """Write a list of result dictionaries to a JSONL file.

    Args:
        results: List of result dictionaries to serialize.
        output_path: Path to the output JSONL file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fout:
        for entry in results:
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info("Results saved to %s", output_path)


def discover_data_files(data_dir: str) -> Tuple[List[Path], List[Path]]:
    """Discover JSONL data files in benign/ and malicious/ subdirectories.

    Args:
        data_dir: Root data directory containing ``benign/`` and ``malicious/`` subfolders.

    Returns:
        Tuple of (benign_files, malicious_files), each a list of Path objects.
    """
    data_dir = Path(data_dir)
    benign_dir = data_dir / "benign"
    malicious_dir = data_dir / "malicious"

    benign_files = sorted(benign_dir.glob("*.jsonl")) if benign_dir.exists() else []
    malicious_files = sorted(malicious_dir.glob("*.jsonl")) if malicious_dir.exists() else []

    if not benign_files and not malicious_files:
        logger.warning("No JSONL files found in %s. Expected benign/ and malicious/ subfolders.", data_dir)

    logger.info("Found %d benign files and %d malicious files in %s", len(benign_files), len(malicious_files), data_dir)
    return benign_files, malicious_files
