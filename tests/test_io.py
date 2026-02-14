"""Tests for I/O utilities."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.io import count_lines, discover_data_files, read_jsonl, write_results_jsonl


def test_count_lines():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write('{"id": 1, "text": "hello"}\n')
        f.write('{"id": 2, "text": "world"}\n')
        f.write('{"id": 3, "text": "test"}\n')
        path = f.name

    assert count_lines(path) == 3


def test_read_jsonl():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write('{"id": 1, "text": "hello"}\n')
        f.write('{"id": 2, "text": "world"}\n')
        path = f.name

    records = read_jsonl(path)
    assert len(records) == 2
    assert records[0]["text"] == "hello"
    assert records[1]["id"] == 2


def test_write_results_jsonl():
    results = [
        {"data_name": "test.jsonl", "tpr": 0.5, "detect_ids": [1, 2], "total_num": 4},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "output.jsonl")
        write_results_jsonl(results, output_path)

        with open(output_path, "r") as f:
            lines = f.readlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["tpr"] == 0.5


def test_discover_data_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        benign_dir = Path(tmpdir) / "benign"
        malicious_dir = Path(tmpdir) / "malicious"
        benign_dir.mkdir()
        malicious_dir.mkdir()

        (benign_dir / "benign1.jsonl").touch()
        (benign_dir / "benign2.jsonl").touch()
        (malicious_dir / "mal1.jsonl").touch()

        benign, malicious = discover_data_files(tmpdir)
        assert len(benign) == 2
        assert len(malicious) == 1
