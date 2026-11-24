"""Model loading, caching, and warm-up routines for ReqVerify NLP pipelines."""

from functools import lru_cache
import logging
import os
from typing import Optional

LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_nlp():
    """Load spaCy English pipeline with unneeded pipes disabled for speed."""
    try:
        import spacy
        # Load en_core_web_sm; disable ner if unused to maximize speed
        nlp = spacy.load("en_core_web_sm")
        return nlp
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is missing. Run: python -m pip install -r requirements.txt"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "The spaCy model is missing. Run: python -m spacy download en_core_web_sm"
        ) from exc


@lru_cache(maxsize=2)
def get_semantic_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Load pretrained SentenceTransformer embedding model."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except ImportError as exc:
        raise RuntimeError(
            "Semantic detection needs sentence-transformers. Install requirements.txt."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"The pretrained model '{model_name}' could not be loaded. "
            "Check network access for the first download and local cache."
        ) from exc


def warmup_models() -> None:
    """Pre-warm spaCy and MiniLM models on startup so first requests are fast."""
    try:
        LOGGER.info("Warming up spaCy pipeline...")
        nlp = get_nlp()
        _ = nlp("The student system shall authenticate users within 2 seconds.")
        LOGGER.info("spaCy pipeline warmed up successfully.")
    except Exception as exc:
        LOGGER.warning("spaCy warm-up failed: %s", exc)

    try:
        LOGGER.info("Warming up SentenceTransformer model...")
        model = get_semantic_model()
        _ = model.encode(["The system shall authenticate users.", "Users shall be authenticated by system."])
        LOGGER.info("SentenceTransformer model warmed up successfully.")
    except Exception as exc:
        LOGGER.warning("SentenceTransformer warm-up failed: %s", exc)
