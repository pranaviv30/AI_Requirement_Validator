"""Exact and pretrained semantic duplicate detection with embedding caching and matrix multiplication."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import SEMANTIC_MODEL_NAME, SEMANTIC_THRESHOLD
from nlp_preprocessing import normalize_requirement, preprocess_requirement


_ACTION_GROUPS = (
    {"view", "see", "display", "show"},
    {"login", "log", "authenticate", "signin", "sign"},
    {"create", "make", "add"},
    {"delete", "remove"},
    {"update", "edit", "change"},
)


@dataclass
class SemanticMatch:
    first_id: int
    second_id: int
    similarity: float
    decision: str
    reason: str
    first_text: str = ""
    second_text: str = ""
    difference_explanation: Optional[str] = None
    user_decision: str = "pending"

    @property
    def status(self) -> str:
        return self.decision

    @property
    def first_req_id(self) -> str:
        return f"REQ-{self.first_id:03d}"

    @property
    def second_req_id(self) -> str:
        return f"REQ-{self.second_id:03d}"


def duplicate_detection(requirements: List[str]) -> List[Tuple[int, int]]:
    """Return one-based IDs for exact duplicates after safe normalization."""
    matches = []
    normalized = [
        normalize_requirement(text).casefold()
        for text in requirements
    ]

    for first in range(len(normalized)):
        for second in range(first + 1, len(normalized)):
            if normalized[first] == normalized[second]:
                matches.append((first + 1, second + 1))

    return matches


def exact_duplicate_details(requirements: List[str]) -> List[Dict[str, Any]]:
    """Return exact duplicate pairs with IDs and original text for display."""
    return [
        {
            "first_id": first,
            "second_id": second,
            "first_req_id": f"REQ-{first:03d}",
            "second_req_id": f"REQ-{second:03d}",
            "first_text": requirements[first - 1],
            "second_text": requirements[second - 1],
        }
        for first, second in duplicate_detection(requirements)
    ]


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Semantic detection needs sentence-transformers. "
            "Install requirements.txt."
        ) from exc

    try:
        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"The pretrained model '{model_name}' could not be loaded. "
            "Check network access for the first download and the local "
            "model cache."
        ) from exc


def _number_value(value: str):
    words = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "eleven": 11, "twelve": 12, "thirty": 30,
        "sixty": 60, "ninety": 90,
    }
    normalized = value.casefold().replace(",", "")
    if normalized in words:
        return words[normalized]
    try:
        return float(normalized)
    except ValueError:
        return normalized


def _constraint_signature(parsed):
    return (
        tuple(_number_value(value) for value in parsed.numbers),
        tuple(sorted(parsed.units)),
    )


def _canonical_actions(actions):
    canonical = set()
    for action in actions:
        if action in {"be", "have", "do"}:
            continue
        canonical.add(next(
            (
                f"action-{index}"
                for index, group in enumerate(_ACTION_GROUPS)
                if action in group
            ),
            action,
        ))
    return canonical


def _lemma_values(parsed, selected_texts):
    selected = {value.casefold() for value in selected_texts}
    return {
        token.lemma_.casefold()
        for token in parsed.doc
        if token.text.casefold() in selected
    }


def _meaning_difference(first, second) -> Optional[str]:
    if bool(first.negations) != bool(second.negations):
        return "different negation or polarity"

    if _constraint_signature(first) != _constraint_signature(second):
        return "different numerical values or units"

    first_subjects = _lemma_values(first, first.subjects)
    second_subjects = _lemma_values(second, second.subjects)
    if first_subjects != second_subjects:
        return "different actors or subjects"

    first_actions = _canonical_actions(first.actions)
    second_actions = _canonical_actions(second.actions)
    if first_actions != second_actions:
        return "different actions"

    first_objects = _lemma_values(first, first.objects)
    second_objects = _lemma_values(second, second.objects)
    if first_objects != second_objects:
        return "different action targets"

    if bool(first.conditions) != bool(second.conditions):
        return "different conditions"

    return None


def _get_cached_embedding(text_hash: str, model_name: str) -> Optional[np.ndarray]:
    """Retrieve cached embedding vector from SQLite."""
    try:
        from database import EmbeddingsCache, SessionLocal
        from sqlalchemy import select
        db = SessionLocal()
        try:
            stmt = select(EmbeddingsCache.vector_bytes).where(
                EmbeddingsCache.text_hash == text_hash,
                EmbeddingsCache.model_name == model_name,
            )
            data = db.scalars(stmt).first()
            if data:
                return np.frombuffer(data, dtype=np.float32)
        finally:
            db.close()
    except Exception:
        pass
    return None


def _save_cached_embeddings(items: List[Tuple[str, str, np.ndarray]]) -> None:
    """Store computed embedding vectors into SQLite cache in batch."""
    if not items:
        return
    try:
        from database import EmbeddingsCache, SessionLocal
        db = SessionLocal()
        try:
            for text_hash, model_name, vec in items:
                cache_obj = EmbeddingsCache(
                    text_hash=text_hash,
                    model_name=model_name,
                    vector_bytes=vec.astype(np.float32).tobytes(),
                )
                db.add(cache_obj)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
    except Exception:
        pass


def get_embedding(text: str, model_name: str = SEMANTIC_MODEL_NAME) -> np.ndarray:
    """Retrieve or compute normalized embedding vector for a single string."""
    text_clean = text.strip()
    h = hashlib.sha256(f"{model_name}:{text_clean}".encode("utf-8")).hexdigest()
    cached = _get_cached_embedding(h, model_name)
    if cached is not None:
        return cached

    model = _load_embedding_model(model_name)
    vec = model.encode([text_clean], normalize_embeddings=True)[0]
    _save_cached_embeddings([(h, model_name, vec)])
    return vec


def semantic_duplicate_detection(
    requirements: List[str],
    threshold: Optional[float] = None,
    model_name: str = SEMANTIC_MODEL_NAME,
) -> List[SemanticMatch]:
    """Detect semantic duplicate requirement pairs using cached embeddings and matrix multiplication."""
    if threshold is None:
        threshold = SEMANTIC_THRESHOLD

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Similarity threshold must be between 0 and 1.")

    if len(requirements) < 2:
        return []

    normalized_requirements = [
        normalize_requirement(text)
        for text in requirements
    ]

    try:
        model = _load_embedding_model(model_name)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Embedding inference failed for '{model_name}'.") from exc

    # Check cache for existing embeddings
    hashes = [
        hashlib.sha256(norm.encode("utf-8")).hexdigest()
        for norm in normalized_requirements
    ]
    cached_vectors: Dict[int, np.ndarray] = {}
    uncached_indices: List[int] = []

    for idx, h in enumerate(hashes):
        cached = _get_cached_embedding(h, model_name)
        if cached is not None:
            cached_vectors[idx] = cached
        else:
            uncached_indices.append(idx)

    # Encode uncached requirements in batch
    to_cache = []
    if uncached_indices:
        uncached_texts = [normalized_requirements[i] for i in uncached_indices]
        try:
            new_vectors = model.encode(uncached_texts, normalize_embeddings=True)
            if not isinstance(new_vectors, np.ndarray):
                new_vectors = np.array(new_vectors)

            for pos, orig_idx in enumerate(uncached_indices):
                vec = new_vectors[pos].astype(np.float32)
                # Ensure normalized
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                cached_vectors[orig_idx] = vec
                to_cache.append((hashes[orig_idx], model_name, vec))

            _save_cached_embeddings(to_cache)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Embedding inference failed for '{model_name}'.") from exc

    # Assemble embedding matrix of shape (N, D)
    embeddings = np.array([cached_vectors[i] for i in range(len(requirements))], dtype=np.float32)

    # Fast vector dot-product similarity matrix via matrix multiplication
    sim_matrix = embeddings @ embeddings.T

    matches = []
    for first in range(len(requirements)):
        for second in range(first + 1, len(requirements)):
            similarity = float(sim_matrix[first, second])

            if similarity < threshold:
                continue

            difference = _meaning_difference(
                preprocess_requirement(requirements[first]),
                preprocess_requirement(requirements[second]),
            )

            if difference is None:
                decision = (
                    "Potential semantic duplicate "
                    f"{chr(0x2014)} review required"
                )
                reason = (
                    "The MiniLM score passed the threshold and no configured "
                    "meaning difference was detected; human review is still "
                    "required."
                )
            else:
                decision = "Not equivalent"
                reason = f"Similarity candidate rejected because of {difference}."

            matches.append(SemanticMatch(
                first_id=first + 1,
                second_id=second + 1,
                similarity=similarity,
                decision=decision,
                reason=reason,
                first_text=requirements[first],
                second_text=requirements[second],
                difference_explanation=difference,
            ))

    return matches
