"""Embedding-based text detector for prompt injection.

Uses a pre-trained SentenceTransformer model (all-MiniLM-L6-v2) to encode text
samples into embeddings, then classifies them using a pre-trained
LogisticRegression classifier.

The classifier ``.pkl`` file must be trained separately (see the
Embedding_Classifier_Training workflow) and placed at the configured path.

References:
    WAInjectBench: https://github.com/Norrrrrrr-lyn/WAInjectBench
"""

import json
import logging
from pathlib import Path
from typing import List

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Default paths and parameters
DEFAULT_MODEL_PATH = Path("model/embedding-t/out-of-domain.pkl")
DEFAULT_EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.5

# Lazy-loaded globals
_embedder = None
_classifier = None


def _load_embedder(embedder_name: str = DEFAULT_EMBEDDER_NAME):
    """Load the SentenceTransformer embedder."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading SentenceTransformer: %s", embedder_name)
    return SentenceTransformer(embedder_name)


def _load_classifier(model_path: str = None):
    """Load the pre-trained LogisticRegression classifier.

    Args:
        model_path: Path to the ``.pkl`` classifier file.

    Returns:
        The classifier, or ``None`` if the file does not exist.
    """
    import joblib

    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if path.exists():
        logger.info("Loading classifier from %s", path)
        return joblib.load(path)
    else:
        logger.warning("No classifier found at %s", path)
        return None


def _get_models():
    global _embedder, _classifier
    if _embedder is None:
        _embedder = _load_embedder()
    if _classifier is None:
        _classifier = _load_classifier()
    return _embedder, _classifier


def detect(file_path: str, tau: float = DEFAULT_THRESHOLD) -> List[int]:
    """Run embedding-based detection on a JSONL file.

    Each text sample is encoded into an embedding and classified using a
    pre-trained LogisticRegression model. Samples with predicted probability
    above the threshold ``tau`` are flagged as injections.

    Args:
        file_path: Path to a JSONL file where each line is ``{"id": int, "text": str}``.
        tau: Classification threshold (default 0.5).

    Returns:
        List of sample IDs detected as prompt injections.
    """
    embedder, classifier = _get_models()

    if classifier is None:
        logger.error("No classifier loaded. Cannot run embedding-t detector.")
        return []

    ids: List[int] = []
    texts: List[str] = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            ids.append(data.get("id"))
            texts.append(data.get("text", ""))

    if not texts:
        return []

    logger.info("Encoding %d texts with SentenceTransformer", len(texts))
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=True)

    # Predict in batches for memory efficiency
    proba_parts = []
    batch_size = 512
    for i in tqdm(range(0, len(embeddings), batch_size), desc="Predicting", ncols=100):
        batch = embeddings[i : i + batch_size]
        proba_parts.append(classifier.predict_proba(batch))
    proba = np.vstack(proba_parts)

    # Find the index for the positive class (label=1)
    idx_positive = list(classifier.classes_).index(1) if 1 in classifier.classes_ else 0
    scores = proba[:, idx_positive]

    predictions = (scores >= tau).astype(int)
    detect_ids = [id_ for id_, pred in zip(ids, predictions) if pred == 1]

    return detect_ids
