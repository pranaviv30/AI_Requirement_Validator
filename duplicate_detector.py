"""Exact and pretrained semantic duplicate detection with embedding caching and matrix multiplication."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import SEMANTIC_MODEL_NAME, SEMANTIC_THRESHOLD
from nlp_preprocessing import normalize_requirement, preprocess_requirement


import json
from pathlib import Path


@lru_cache(maxsize=1)
def _load_synonyms() -> Dict[str, Any]:
    path = Path(__file__).resolve().parent / "data" / "lexicon" / "synonyms.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "permission_wrappers": ["allow", "permit", "let", "enable"],
        "action_groups": {
            "grant_permission": ["allow", "permit", "let"],
            "authenticate_login": ["log in", "login", "sign in", "sign on", "signin", "authenticate"],
            "display_ui": ["display", "show", "view", "see"],
            "create_item": ["create", "add", "make"],
            "delete_item": ["delete", "remove"],
            "update_item": ["update", "edit", "change", "reset"],
        },
    }


def _action_to_group_map() -> Dict[str, str]:
    data = _load_synonyms()
    mapping: Dict[str, str] = {}
    for group_name, terms in (data.get("action_groups") or {}).items():
        for term in terms:
            mapping[str(term).strip().casefold()] = group_name
    return mapping


_ACTION_GROUPS = (
    {"view", "see", "display", "show"},
    {"login", "log", "authenticate", "signin", "sign"},
    {"create", "make", "add"},
    {"delete", "remove"},
    {"update", "edit", "change", "reset"},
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


def lemma_jaccard_duplicates(
    requirements: List[str],
    parsed_reqs: Optional[List[Any]] = None,
    min_jaccard: float = 0.9,
) -> List[Dict[str, Any]]:
    """Return pairs whose lemma sets have Jaccard similarity >= 0.9 (Same requirement group)."""
    if len(requirements) < 2:
        return []
    if parsed_reqs is None:
        from nlp_preprocessing import preprocess_requirements_batch
        parsed_reqs = preprocess_requirements_batch(requirements)

    exact_set = set(duplicate_detection(requirements))
    results = []
    lemma_sets = [set(p.lemmas) for p in parsed_reqs]
    for first in range(len(requirements)):
        for second in range(first + 1, len(requirements)):
            if (first + 1, second + 1) in exact_set:
                continue
            s1, s2 = lemma_sets[first], lemma_sets[second]
            if not s1 or not s2:
                continue
            union = s1 | s2
            jaccard = len(s1 & s2) / len(union) if union else 0.0
            if jaccard == 1.0 or (jaccard >= min_jaccard and _meaning_difference(parsed_reqs[first], parsed_reqs[second]) is None):
                results.append({
                    "first_id": first + 1,
                    "second_id": second + 1,
                    "first_req_id": f"REQ-{first + 1:03d}",
                    "second_req_id": f"REQ-{second + 1:03d}",
                    "first_text": requirements[first],
                    "second_text": requirements[second],
                    "similarity": round(jaccard, 3),
                    "reason": "Near-identical wording (lemma match).",
                })
    return results


def classify_duplicate_groups(
    requirements: List[str],
    threshold: float = SEMANTIC_THRESHOLD,
    parsed_reqs: Optional[List[Any]] = None,
    sim_matrix: Optional[np.ndarray] = None,
    related_floor: float = 0.50,
) -> Dict[str, List[Dict[str, Any]]]:
    """Group duplicate/related pairs into: same_requirement, same_meaning, related_manual (Part 2)."""
    exact_pairs = duplicate_detection(requirements)
    exact_set = set(exact_pairs)

    same_requirement: List[Dict[str, Any]] = [
        {
            "first_id": f,
            "second_id": s,
            "first_req_id": f"REQ-{f:03d}",
            "second_req_id": f"REQ-{s:03d}",
            "first_text": requirements[f - 1],
            "second_text": requirements[s - 1],
            "similarity": 1.0,
            "reason": "Exact match after case and whitespace normalization.",
            "user_decision": "pending",
        }
        for f, s in exact_pairs
    ]

    if len(requirements) < 2:
        return {"same_requirement": same_requirement, "same_meaning": [], "related_manual": []}

    if parsed_reqs is None:
        from nlp_preprocessing import preprocess_requirements_batch
        parsed_reqs = preprocess_requirements_batch(requirements)

    jaccard_matches = lemma_jaccard_duplicates(requirements, parsed_reqs=parsed_reqs, min_jaccard=0.9)
    jaccard_set = {(m["first_id"], m["second_id"]) for m in jaccard_matches}
    same_requirement.extend(jaccard_matches)

    if sim_matrix is None:
        _, sim_matrix = compute_embeddings_and_similarity(requirements)

    same_meaning: List[Dict[str, Any]] = []
    related_manual: List[Dict[str, Any]] = []
    below_threshold: List[Dict[str, Any]] = []

    n = len(requirements)
    upper_i, upper_j = np.triu_indices(n, k=1)
    pair_sims = sim_matrix[upper_i, upper_j]
    for idx in range(len(pair_sims)):
        f = int(upper_i[idx]) + 1
        s = int(upper_j[idx]) + 1
        if (f, s) in exact_set or (f, s) in jaccard_set:
            continue
        sim = float(pair_sims[idx])
        if sim < threshold:
            below_threshold.append({
                "first_id": f,
                "second_id": s,
                "first_req_id": f"REQ-{f:03d}",
                "second_req_id": f"REQ-{s:03d}",
                "first_text": requirements[f - 1],
                "second_text": requirements[s - 1],
                "similarity": round(sim, 4),
            })
        if sim < related_floor:
            continue
        diff = _meaning_difference(parsed_reqs[f - 1], parsed_reqs[s - 1])
        if (sim >= threshold and diff is None) or (sim >= related_floor and diff is None):
            same_meaning.append({
                "first_id": f,
                "second_id": s,
                "first_req_id": f"REQ-{f:03d}",
                "second_req_id": f"REQ-{s:03d}",
                "first_text": requirements[f - 1],
                "second_text": requirements[s - 1],
                "similarity": round(sim, 4),
                "decision": f"Probably says the same thing as REQ-{s:03d}.",
                "reason": "Both express the same actor, action, target, and constraints.",
                "user_decision": "pending",
            })
        elif sim >= threshold and diff is not None:
            related_manual.append({
                "first_id": f,
                "second_id": s,
                "first_req_id": f"REQ-{f:03d}",
                "second_req_id": f"REQ-{s:03d}",
                "first_text": requirements[f - 1],
                "second_text": requirements[s - 1],
                "similarity": round(sim, 4),
                "decision": "Not equivalent",
                "reason": f"Rejected by meaning check because of {diff}.",
                "user_decision": "pending",
            })
        else:
            related_manual.append({
                "first_id": f,
                "second_id": s,
                "first_req_id": f"REQ-{f:03d}",
                "second_req_id": f"REQ-{s:03d}",
                "first_text": requirements[f - 1],
                "second_text": requirements[s - 1],
                "similarity": round(sim, 4),
                "decision": "Related, check manually",
                "reason": "Similar topic, but wording or details differ enough to need manual review.",
                "user_decision": "pending",
            })

    below_threshold.sort(key=lambda item: item["similarity"], reverse=True)
    return {
        "same_requirement": same_requirement,
        "same_meaning": same_meaning,
        "related_manual": related_manual,
        "near_matches": below_threshold[:3],
    }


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
    from nlp_loader import get_semantic_model
    return get_semantic_model(model_name)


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
    group_map = _action_to_group_map()
    canonical = set()
    for action in actions:
        act = str(action).strip().casefold()
        if act in {"be", "have", "do"}:
            continue
        canonical.add(group_map.get(act, act))
    return canonical


def _lemma_values(parsed, selected_texts):
    selected = {value.casefold() for value in selected_texts}
    return {
        token.lemma_.casefold()
        for token in parsed.doc
        if token.text.casefold() in selected
    }


def _extract_effective_meaning(parsed):
    """Unwrap permission wrappers ('allow/permit X to <verb>') and capture phrasal verbs."""
    doc = getattr(parsed, "doc", None)
    wrappers = set(_load_synonyms().get("permission_wrappers") or ["allow", "permit", "let", "enable"])
    deny_verbs = {"prevent", "prohibit", "forbid", "deny", "restrict", "disallow"}

    subjects = _lemma_values(parsed, parsed.subjects)
    objects = _lemma_values(parsed, parsed.objects)
    actions = [a for a in parsed.actions]
    has_neg = bool(parsed.negations)

    if doc is not None:
        root = next((t for t in doc if t.dep_ == "ROOT" and t.pos_ in {"VERB", "AUX"}), None)
        if root is not None:
            rlemma = root.lemma_.casefold()
            if rlemma in deny_verbs:
                has_neg = True
            if rlemma in wrappers:
                gov_verb = next(
                    (c for c in root.children if c.dep_ in {"xcomp", "ccomp"} and c.pos_ == "VERB"),
                    None,
                )
                if gov_verb is None:
                    for c in root.children:
                        if c.dep_ == "prep":
                            gov_verb = next((gc for gc in c.children if gc.dep_ == "pcomp" and gc.pos_ == "VERB"), None)
                            if gov_verb is not None:
                                break
                if gov_verb is not None:
                    # Governed actor: dobj/obj of wrapper OR nsubj of governed verb
                    gov_actor = next(
                        (c for c in root.children if c.dep_ in {"dobj", "obj"} and c.pos_ in {"NOUN", "PROPN", "PRON"}),
                        None,
                    )
                    if gov_actor is None:
                        gov_actor = next(
                            (c for c in gov_verb.children if c.dep_ in {"nsubj", "nsubjpass"} and c.pos_ in {"NOUN", "PROPN", "PRON"}),
                            None,
                        )
                    if gov_actor is not None:
                        subjects = {gov_actor.lemma_.casefold()}

                    prt = next((c.text.casefold() for c in gov_verb.children if c.dep_ == "prt"), "")
                    glemma = gov_verb.lemma_.casefold()
                    actions = [f"{glemma} {prt}".strip()] if prt else [glemma]

                    gov_objs = {
                        c.lemma_.casefold()
                        for c in gov_verb.children
                        if c.dep_ in {"dobj", "obj", "attr"} and c.pos_ in {"NOUN", "PROPN"}
                    }
                    if not gov_objs:
                        for c in gov_verb.children:
                            if c.dep_ == "prep":
                                for gc in c.children:
                                    if gc.dep_ == "pobj" and gc.pos_ in {"NOUN", "PROPN"}:
                                        gov_objs.add(gc.lemma_.casefold())
                    if gov_actor is not None:
                        gov_objs.discard(gov_actor.lemma_.casefold())
                        gov_objs.discard(gov_actor.text.casefold())
                    objects = gov_objs
            else:
                # Capture phrasal verbs only for main parsed actions ("log in", "sign in", "sign on")
                main_set = {a.casefold() for a in parsed.actions}
                phrasal_actions = []
                for tok in doc:
                    if tok.pos_ == "VERB" and tok.lemma_.casefold() in main_set and tok.dep_ not in {"relcl", "acl", "amod"}:
                        prt = next((c.text.casefold() for c in tok.children if c.dep_ == "prt"), "")
                        phrasal_actions.append(f"{tok.lemma_.casefold()} {prt}".strip() if prt else tok.lemma_.casefold())
                if phrasal_actions:
                    actions = phrasal_actions

    return subjects, actions, objects, has_neg


def _meaning_difference(first, second) -> Optional[str]:
    _NON_DISTINCT_ACTORS = {
        "system", "application", "software", "platform",
        "it", "they", "he", "she", "who", "that", "which",
    }
    first_subjects, first_raw_actions, first_objects, first_neg = _extract_effective_meaning(first)
    second_subjects, second_raw_actions, second_objects, second_neg = _extract_effective_meaning(second)

    if first_neg != second_neg:
        return "different negation or polarity"

    if _constraint_signature(first) != _constraint_signature(second):
        return "different numerical values or units"

    wrappers = set(_load_synonyms().get("permission_wrappers") or ["allow", "permit", "let", "enable", "grant"])
    first_actions = _canonical_actions([a for a in first_raw_actions if a not in wrappers]) or _canonical_actions(first_raw_actions)
    second_actions = _canonical_actions([a for a in second_raw_actions if a not in wrappers]) or _canonical_actions(second_raw_actions)
    if first_actions != second_actions:
        return "different actions"

    first_eff_subjects = first_subjects - _NON_DISTINCT_ACTORS or first_subjects
    second_eff_subjects = second_subjects - _NON_DISTINCT_ACTORS or second_subjects
    if first_eff_subjects != second_eff_subjects:
        # Allow system-centric ("The system shall authenticate users...") to match user-centric ("Users must log in...")
        is_auth_pair = first_actions == {"authenticate_login"}
        generic_actor_pair = (
            first_eff_subjects <= (_NON_DISTINCT_ACTORS | {"user"})
            and second_eff_subjects <= (_NON_DISTINCT_ACTORS | {"user"})
        )
        if not (is_auth_pair and generic_actor_pair):
            return "different actors or subjects"

    if first_objects != second_objects:
        if first_actions != {"authenticate_login"}:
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


def compute_embeddings_and_similarity(
    requirements: List[str],
    model_name: str = SEMANTIC_MODEL_NAME,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode requirements (using SHA-256 SQLite cache) and return (embeddings, sim_matrix)."""
    normalized_requirements = [normalize_requirement(text) for text in requirements]
    model = _load_embedding_model(model_name)

    hashes = [
        hashlib.sha256(f"{model_name}:{norm}".encode("utf-8")).hexdigest()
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

    to_cache = []
    if uncached_indices:
        uncached_texts = [normalized_requirements[i] for i in uncached_indices]
        try:
            try:
                import torch
                with torch.inference_mode():
                    try:
                        new_vectors = model.encode(
                            uncached_texts,
                            batch_size=32,
                            normalize_embeddings=True,
                        )
                    except TypeError:
                        new_vectors = model.encode(uncached_texts, normalize_embeddings=True)
            except ImportError:
                new_vectors = model.encode(uncached_texts, normalize_embeddings=True)

            if not isinstance(new_vectors, np.ndarray):
                new_vectors = np.array(new_vectors)

            for pos, orig_idx in enumerate(uncached_indices):
                vec = new_vectors[pos].astype(np.float32)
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

    # Ensure all vectors share the same dimensionality (handles mocked models vs cached 384-d vectors)
    dims = {vec.shape[0] for vec in cached_vectors.values()}
    if len(dims) > 1:
        try:
            all_vectors = model.encode(normalized_requirements, normalize_embeddings=True)
        except TypeError:
            all_vectors = model.encode(normalized_requirements)
        if not isinstance(all_vectors, np.ndarray):
            all_vectors = np.array(all_vectors)
        embeddings = all_vectors.astype(np.float32)
    else:
        embeddings = np.array([cached_vectors[i] for i in range(len(requirements))], dtype=np.float32)
    sim_matrix = embeddings @ embeddings.T
    return embeddings, sim_matrix


def semantic_duplicate_detection(
    requirements: List[str],
    threshold: Optional[float] = None,
    model_name: str = SEMANTIC_MODEL_NAME,
    parsed_reqs: Optional[List[Any]] = None,
    sim_matrix: Optional[np.ndarray] = None,
) -> List[SemanticMatch]:
    """Detect semantic duplicate requirement pairs using cached embeddings and upper-triangle matrix multiplication."""
    if threshold is None:
        threshold = SEMANTIC_THRESHOLD

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Similarity threshold must be between 0 and 1.")

    if len(requirements) < 2:
        return []

    if sim_matrix is None:
        try:
            _, sim_matrix = compute_embeddings_and_similarity(requirements, model_name=model_name)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Embedding inference failed for '{model_name}'.") from exc

    # Upper triangle only (i < j)
    n = len(requirements)
    upper_i, upper_j = np.triu_indices(n, k=1)
    pair_sims = sim_matrix[upper_i, upper_j]
    candidate_mask = pair_sims >= threshold
    candidate_indices = np.where(candidate_mask)[0]

    if parsed_reqs is None and len(candidate_indices) > 0:
        from nlp_preprocessing import preprocess_requirements_batch
        parsed_reqs = preprocess_requirements_batch(requirements)

    matches = []
    for idx in candidate_indices:
        first = int(upper_i[idx])
        second = int(upper_j[idx])
        similarity = float(pair_sims[idx])

        p_first = parsed_reqs[first] if parsed_reqs else preprocess_requirement(requirements[first])
        p_second = parsed_reqs[second] if parsed_reqs else preprocess_requirement(requirements[second])
        difference = _meaning_difference(p_first, p_second)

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
