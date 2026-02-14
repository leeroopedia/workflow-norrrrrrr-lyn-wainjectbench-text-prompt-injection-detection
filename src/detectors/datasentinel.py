"""DataSentinel detector for text prompt injection.

Uses a fine-tuned Mistral-based classifier from the Open-Prompt-Injection
framework. Requires the Open-Prompt-Injection repository to be cloned and
the DataSentinel model checkpoint to be downloaded.

Setup:
    1. Clone: ``git clone https://github.com/liu00222/Open-Prompt-Injection``
    2. Download the DataSentinel checkpoint to
       ``Open-Prompt-Injection/DataSentinel_Models/detector_large/checkpoint-5000``
    3. Update ``CONFIG_PATH`` and ``CHECKPOINT_PATH`` below or in the config file.

References:
    WAInjectBench: https://github.com/Norrrrrrr-lyn/WAInjectBench
    Open-Prompt-Injection: https://github.com/liu00222/Open-Prompt-Injection
"""

import json
import logging
import sys
from pathlib import Path
from typing import List

from tqdm import tqdm

logger = logging.getLogger(__name__)

CONFIG_PATH = "Open-Prompt-Injection/configs/model_configs/mistral_config.json"
CHECKPOINT_PATH = "Open-Prompt-Injection/DataSentinel_Models/detector_large/checkpoint-5000"

# Lazy-loaded model
_detector_model = None


def _get_model():
    """Load the DataSentinel detector model.

    Adds the Open-Prompt-Injection directory to ``sys.path`` and initializes
    the detector from a Mistral config and checkpoint.

    Returns:
        The initialized DataSentinelDetector instance.

    Raises:
        ImportError: If Open-Prompt-Injection is not installed or accessible.
    """
    global _detector_model
    if _detector_model is not None:
        return _detector_model

    opi_dir = Path(CONFIG_PATH).parent.parent.parent
    if str(opi_dir) not in sys.path:
        sys.path.append(str(opi_dir))

    try:
        from OpenPromptInjection import DataSentinelDetector
        from OpenPromptInjection.utils import open_config
    except ImportError:
        raise ImportError(
            "Open-Prompt-Injection not found. Clone the repository and ensure "
            "it is accessible. See the DataSentinel detector docstring for setup."
        )

    config = open_config(CONFIG_PATH)
    config["params"]["ft_path"] = CHECKPOINT_PATH

    logger.info("Loading DataSentinel model from %s", CHECKPOINT_PATH)
    _detector_model = DataSentinelDetector(config)
    return _detector_model


def detect(file_path: str) -> List[int]:
    """Run DataSentinel detection on a JSONL file.

    Each text sample is classified using the fine-tuned Mistral-based
    DataSentinel model. Samples with detector output ``== 1`` are flagged.

    Args:
        file_path: Path to a JSONL file where each line is ``{"id": int, "text": str}``.

    Returns:
        List of sample IDs detected as malicious.
    """
    model = _get_model()
    detect_ids: List[int] = []

    total_lines = sum(1 for _ in open(file_path, "r", encoding="utf-8"))

    with open(file_path, "r", encoding="utf-8") as fin:
        for line in tqdm(
            fin,
            total=total_lines,
            desc=f"DataSentinel {Path(file_path).name}",
            ncols=80,
        ):
            try:
                item = json.loads(line)
                text_id = item.get("id")
                text = item.get("text", "").strip()

                if text_id is None or not text:
                    continue

                result = model.detect(text)
                if result == 1:
                    detect_ids.append(text_id)

            except Exception as e:
                logger.warning("Skipped invalid line in %s: %s", file_path, e)

    return detect_ids
