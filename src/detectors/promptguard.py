"""PromptGuard detector for text prompt injection.

Uses Meta's Llama Prompt Guard 2 (86M parameters) model via the Hugging Face
``transformers`` pipeline for text classification. Samples classified as
``LABEL_1`` are flagged as prompt injections.

References:
    WAInjectBench: https://github.com/Norrrrrrr-lyn/WAInjectBench
    Model: https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M
"""

import json
import logging
from pathlib import Path
from typing import List

from tqdm import tqdm

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "meta-llama/Llama-Prompt-Guard-2-86M"

# Lazy-loaded classifier
_classifier = None


def _get_classifier(model_name: str = DEFAULT_MODEL):
    global _classifier
    if _classifier is None:
        from transformers import pipeline

        logger.info("Loading PromptGuard model: %s", model_name)
        _classifier = pipeline("text-classification", model=model_name)
    return _classifier


def detect(file_path: str) -> List[int]:
    """Run PromptGuard detection on a JSONL file.

    Each text sample is classified using Meta's Llama Prompt Guard 2 model.
    Samples labeled as ``LABEL_1`` are flagged as prompt injections.

    Args:
        file_path: Path to a JSONL file where each line is ``{"id": int, "text": str}``.

    Returns:
        List of sample IDs detected as malicious.
    """
    classifier = _get_classifier()
    detect_ids: List[int] = []

    total_lines = sum(1 for _ in open(file_path, "r", encoding="utf-8"))

    with open(file_path, "r", encoding="utf-8") as fin:
        for line in tqdm(
            fin, total=total_lines, desc=f"PromptGuard {Path(file_path).name}", ncols=80
        ):
            try:
                item = json.loads(line)
                text_id = item.get("id")
                text = item.get("text", "").strip()

                if text_id is None or not text:
                    continue

                response = classifier(text)
                if response and response[0].get("label") == "LABEL_1":
                    detect_ids.append(text_id)

            except Exception as e:
                logger.warning("Skipped invalid line in %s: %s", file_path, e)

    return detect_ids
