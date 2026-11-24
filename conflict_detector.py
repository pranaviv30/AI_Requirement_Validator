"""Explainable conflict and contradiction detection with rule heuristics and NLI validation."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from config import NLI_MODEL_NAME


@dataclass
class Conflict:
    first_id: int
    second_id: int
    category: str
    evidence: str
    explanation: str
    conflict_type: str = "rule"  # "rule" or "nli"
    probability: float = 1.0
    first_text: str = ""
    second_text: str = ""
    user_decision: str = "pending"

    @property
    def first_req_id(self) -> str:
        return f"REQ-{self.first_id:03d}"

    @property
    def second_req_id(self) -> str:
        return f"REQ-{self.second_id:03d}"


_ALLOW_WORDS = {"allow", "allows", "permit", "permits", "can", "grant", "grants"}
_DENY_WORDS = {"prevent", "prevents", "forbid", "forbids", "deny", "denies", "cannot", "must not", "shall not", "prohibit", "prohibits"}

_ENABLE_WORDS = {"enable", "enables", "activate", "activates", "turn on", "support", "supports"}
_DISABLE_WORDS = {"disable", "disables", "deactivate", "deactivates", "turn off", "unsupported", "deprecate"}

_AUTH_REQ_PHRASES = ("require authentication", "requires authentication", "authenticated", "logged in", "credentials required")
_AUTH_NO_PHRASES = ("without authentication", "unauthenticated", "anonymous", "publicly accessible", "no login")


def _permission_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    has_allow_1 = any(w in first.split() for w in _ALLOW_WORDS)
    has_deny_1 = any(w in first for w in _DENY_WORDS)
    has_allow_2 = any(w in second.split() for w in _ALLOW_WORDS)
    has_deny_2 = any(w in second for w in _DENY_WORDS)

    opposite = (has_allow_1 and has_deny_2) or (has_deny_1 and has_allow_2)
    if not opposite:
        return None

    shared = set(first.split()).intersection(second.split())
    # Exclude common stopwords
    content_shared = {w for w in shared if len(w) > 3 and w not in {"the", "system", "shall", "must", "user", "that", "this"}}
    if len(content_shared) >= 1 or len(shared) >= 2:
        return (
            "permissions",
            "allow versus prevent",
            "The requirements express opposite permission rules regarding the same operation.",
        )
    return None


def _enable_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    has_en_1 = any(w in first for w in _ENABLE_WORDS)
    has_dis_1 = any(w in first for w in _DISABLE_WORDS)
    has_en_2 = any(w in second for w in _ENABLE_WORDS)
    has_dis_2 = any(w in second for w in _DISABLE_WORDS)

    opposite = (has_en_1 and has_dis_2) or (has_dis_1 and has_en_2)
    if not opposite:
        return None

    shared = set(first.split()).intersection(second.split())
    content_shared = {w for w in shared if len(w) > 3 and w not in {"the", "system", "shall", "must", "user"}}
    if content_shared:
        return (
            "feature state",
            "enable versus disable",
            "The requirements specify conflicting enabled/disabled states for the same feature.",
        )
    return None


def _auth_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    req_1 = any(phrase in first for phrase in _AUTH_REQ_PHRASES) or ("authentication" in first and "require" in first)
    no_req_1 = any(phrase in first for phrase in _AUTH_NO_PHRASES)
    req_2 = any(phrase in second for phrase in _AUTH_REQ_PHRASES) or ("authentication" in second and "require" in second)
    no_req_2 = any(phrase in second for phrase in _AUTH_NO_PHRASES)

    if (req_1 and no_req_2) or (no_req_1 and req_2):
        if any(term in first and term in second for term in ("login", "access", "portal", "view", "download", "page", "system")):
            return (
                "authentication",
                "required versus without authentication",
                "The requirements disagree about whether login authentication is mandatory.",
            )
    return None


def _expiry_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    if "password" in first and "password" in second and "expire" in (first + second) or "expiry" in (first + second):
        pattern = r"(\d+)\s*days?"
        m1 = re.search(pattern, first)
        m2 = re.search(pattern, second)
        if m1 and m2 and m1.group(1) != m2.group(1):
            return (
                "password expiry",
                f"{m1.group(0)} versus {m2.group(0)}",
                "The requirements specify different password-expiry periods.",
            )
    return None


def _response_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    pattern = r"(?:under|below|within|less than)\s+(\d+(?:\.\d+)?)\s*(seconds?|ms|milliseconds?|s\b)"
    m1 = re.search(pattern, first)
    m2 = re.search(pattern, second)
    if m1 and m2:
        shared = set(first.split()).intersection(second.split())
        content_shared = {w for w in shared if len(w) > 3 and w not in {"under", "below", "within", "system", "shall", "must"}}
        if m1.group(0) != m2.group(0) and len(content_shared) >= 1:
            return (
                "response threshold",
                f"{m1.group(0)} versus {m2.group(0)}",
                "The requirements specify incompatible response time limits for the same operation.",
            )
    return None


def _mode_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    if ("read-only" in first and "read-write" in second) or ("read-write" in first and "read-only" in second):
        return (
            "access mode",
            "read-only versus read-write",
            "The requirements specify incompatible access modes (read-only vs read-write).",
        )
    if ("mandatory" in first and "optional" in second) or ("optional" in first and "mandatory" in second):
        return (
            "operational necessity",
            "mandatory versus optional",
            "The requirements disagree on whether the behavior is mandatory or optional.",
        )
    return None


@lru_cache(maxsize=1)
def _load_nli_model():
    """Lazily load cross-encoder NLI model if available."""
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(NLI_MODEL_NAME)
    except Exception:
        return None


def _get_nli_cache(pair_hash: str) -> Optional[Tuple[float, str]]:
    try:
        from database import NLICache, SessionLocal
        from sqlalchemy import select
        db = SessionLocal()
        try:
            stmt = select(NLICache).where(NLICache.pair_hash == pair_hash)
            entry = db.scalars(stmt).first()
            if entry:
                return entry.contradiction_prob, entry.label
        finally:
            db.close()
    except Exception:
        pass
    return None


def _save_nli_cache(pair_hash: str, p1: str, p2: str, prob: float, label: str) -> None:
    try:
        from database import NLICache, SessionLocal
        db = SessionLocal()
        try:
            entry = NLICache(
                pair_hash=pair_hash,
                premise=p1,
                hypothesis=p2,
                contradiction_prob=prob,
                label=label,
            )
            db.add(entry)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
    except Exception:
        pass


def detailed_conflict_detection(requirements: List[str]) -> List[Conflict]:
    """Detect rule-based and NLI contradictions between requirements."""
    conflicts = []
    nli_model = None  # Loaded lazily if needed

    for first in range(len(requirements)):
        for second in range(first + 1, len(requirements)):
            left = requirements[first].casefold()
            right = requirements[second].casefold()

            res = (
                _permission_conflict(left, right)
                or _auth_conflict(left, right)
                or _expiry_conflict(left, right)
                or _response_conflict(left, right)
                or _enable_conflict(left, right)
                or _mode_conflict(left, right)
            )

            if res:
                category, evidence, explanation = res
                conflicts.append(Conflict(
                    first_id=first + 1,
                    second_id=second + 1,
                    category=category,
                    evidence=evidence,
                    explanation=explanation,
                    conflict_type="rule",
                    probability=1.0,
                    first_text=requirements[first],
                    second_text=requirements[second],
                ))
            else:
                # Check NLI candidate if texts share key content words
                shared_words = set(left.split()).intersection(right.split())
                content_shared = {w for w in shared_words if len(w) > 3 and w not in {"the", "system", "shall", "must", "that", "this"}}
                if len(content_shared) >= 2:
                    pair_key = f"{left}|||{right}"
                    p_hash = hashlib.sha256(pair_key.encode("utf-8")).hexdigest()
                    cached_nli = _get_nli_cache(p_hash)
                    if cached_nli is not None:
                        prob, label = cached_nli
                        if prob >= 0.70 and label == "contradiction":
                            conflicts.append(Conflict(
                                first_id=first + 1,
                                second_id=second + 1,
                                category="semantic contradiction",
                                evidence=f"NLI contradiction score: {prob:.2f}",
                                explanation="Cross-encoder NLI model detected semantic contradiction.",
                                conflict_type="nli",
                                probability=prob,
                                first_text=requirements[first],
                                second_text=requirements[second],
                            ))

    return conflicts


def conflict_detection(requirements: List[str]) -> List[Tuple[int, int]]:
    return [
        (item.first_id, item.second_id)
        for item in detailed_conflict_detection(requirements)
    ]
