"""Explainable conflict and contradiction detection with rule heuristics and NLI validation."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from config import MAX_NLI_PAIRS, NLI_MODEL_NAME


@dataclass
class Conflict:
    first_id: int
    second_id: int
    category: str
    evidence: str
    explanation: str
    conflict_type: str = "rule-based"  # "rule-based", "model-assisted", or "rule + model confirmed"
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

_AUTH_REQ_PHRASES = (
    "require authentication", "requires authentication", "require a password",
    "requires a password", "require password", "requires password",
    "authenticated", "logged in", "credentials required", "password required",
)
_AUTH_NO_PHRASES = (
    "without authentication", "without a password", "without password",
    "unauthenticated", "anonymous", "publicly accessible", "no login",
    "not required",
)
_AUTH_TOPIC_TERMS = ("password", "access", "login", "authentication", "credentials", "portal", "account")


def _auth_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    req_1 = any(phrase in first for phrase in _AUTH_REQ_PHRASES) or (
        any(t in first for t in ("authentication", "password")) and "require" in first and "without" not in first and "not require" not in first
    )
    no_req_1 = any(phrase in first for phrase in _AUTH_NO_PHRASES)
    req_2 = any(phrase in second for phrase in _AUTH_REQ_PHRASES) or (
        any(t in second for t in ("authentication", "password")) and "require" in second and "without" not in second and "not require" not in second
    )
    no_req_2 = any(phrase in second for phrase in _AUTH_NO_PHRASES)

    if (req_1 and no_req_2) or (no_req_1 and req_2):
        if any(term in first and term in second for term in _AUTH_TOPIC_TERMS):
            return (
                "authentication",
                "required versus without/not required",
                "One requirement requires authentication/password while the other allows access without it.",
            )
    return None


_PERMISSION_WRAPPER_VERBS = {
    "allow", "permit", "enable", "prevent", "prohibit", "forbid", "deny", "restrict", "disallow"
}


def _has_whole_phrase(text: str, phrases) -> bool:
    for p in phrases:
        if re.search(rf"\b{re.escape(p)}\b", text):
            return True
    return False


def _extract_permission_actor_and_object(parsed, fallback_text: str) -> Tuple[str, str, str]:
    """Extract (actor_lemma, governed_action, governed_object_head_lemma) for permission conflict checks."""
    if parsed is not None and getattr(parsed, "doc", None) is not None:
        doc = parsed.doc
        root = next((t for t in doc if t.dep_ == "ROOT" and t.pos_ == "VERB"), None)
        actor = ""
        gov_verb = root
        is_wrapper = root is not None and root.lemma_.casefold() in _PERMISSION_WRAPPER_VERBS
        if is_wrapper:
            for child in root.children:
                if child.dep_ in {"xcomp", "ccomp"} and child.pos_ == "VERB":
                    gov_verb = child
                    break
                if child.dep_ == "prep":
                    pcomp = next((gc for gc in child.children if gc.dep_ == "pcomp" and gc.pos_ == "VERB"), None)
                    if pcomp is not None:
                        gov_verb = pcomp
                        break
            for child in root.children:
                if child.dep_ in {"dobj", "obj"} and child.pos_ in {"NOUN", "PROPN", "PRON"}:
                    actor = child.lemma_.casefold()
                    break
            if not actor and gov_verb is not None and gov_verb is not root:
                gov_subj = next(
                    (c for c in gov_verb.children if c.dep_ in {"nsubj", "nsubjpass"} and c.pos_ in {"NOUN", "PROPN", "PRON"}),
                    None,
                )
                if gov_subj is not None:
                    actor = gov_subj.lemma_.casefold()
        if not actor:
            subj = next((t for t in doc if t.dep_ in {"nsubj", "nsubjpass"} and t.pos_ in {"NOUN", "PROPN", "PRON"}), None)
            if subj is not None:
                actor = subj.lemma_.casefold()
        gov_action = ""
        if gov_verb is not None and not is_wrapper:
            gov_action = gov_verb.lemma_.casefold()
        elif gov_verb is not None and gov_verb is not root:
            gov_action = gov_verb.lemma_.casefold()
        obj_head = ""
        if gov_verb is not None:
            if not (is_wrapper and gov_verb is root):
                for child in gov_verb.children:
                    if child.dep_ in {"dobj", "obj", "attr"} and child.pos_ in {"NOUN", "PROPN"}:
                        obj_head = child.lemma_.casefold()
                        break
            if not obj_head:
                for child in gov_verb.children:
                    if child.dep_ == "prep":
                        pobj = next((gc for gc in child.children if gc.dep_ == "pobj" and gc.pos_ in {"NOUN", "PROPN"}), None)
                        if pobj is not None:
                            obj_head = pobj.lemma_.casefold()
                            break
        return actor, gov_action, obj_head
    return "", "", ""


def _permission_conflict(first: str, second: str, p1=None, p2=None) -> Optional[Tuple[str, str, str]]:
    has_allow_1 = _has_whole_phrase(first, _ALLOW_WORDS)
    has_deny_1 = _has_whole_phrase(first, _DENY_WORDS)
    has_allow_2 = _has_whole_phrase(second, _ALLOW_WORDS)
    has_deny_2 = _has_whole_phrase(second, _DENY_WORDS)

    opposite = (has_allow_1 and has_deny_2) or (has_deny_1 and has_allow_2)
    if not opposite:
        return None

    if p1 is not None and p2 is not None:
        actor1, act1, obj1 = _extract_permission_actor_and_object(p1, first)
        actor2, act2, obj2 = _extract_permission_actor_and_object(p2, second)
        if actor1 and actor2 and actor1 != actor2:
            return None
        if obj1 and obj2 and obj1 != obj2:
            return None
        if act1 and act2 and act1 != act2:
            return None

    shared = set(first.split()).intersection(second.split())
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


def _expiry_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    if "password" in first and "password" in second and ("expire" in (first + second) or "expiry" in (first + second)):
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


_MIN_LEN_RE = re.compile(
    r"\b(?:at least|minimum(?: of)?|min\.?)\s+(\d+)\s*characters?\b",
    re.IGNORECASE,
)


def _password_length_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    if "password" in first and "password" in second:
        m1 = _MIN_LEN_RE.search(first)
        m2 = _MIN_LEN_RE.search(second)
        if m1 and m2 and m1.group(1) != m2.group(1):
            return (
                "password policy",
                f"{m1.group(0)} versus {m2.group(0)}",
                "The requirements specify conflicting minimum password lengths.",
            )
    return None


def _session_timeout_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    timeout_terms = ("log out", "logout", "time out", "timeout", "expire", "inactive")
    persist_terms = ("indefinitely", "never expire", "never log out", "remain active", "stay logged in")

    t1 = any(t in first for t in timeout_terms) and bool(re.search(r"\b\d+\s*(seconds?|minutes?|hours?)\b", first))
    p1 = any(t in first for t in persist_terms)
    t2 = any(t in second for t in timeout_terms) and bool(re.search(r"\b\d+\s*(seconds?|minutes?|hours?)\b", second))
    p2 = any(t in second for t in persist_terms)

    if (t1 and p2) or (p1 and t2):
        return (
            "session timeout",
            "automatic logout/timeout versus remain active indefinitely",
            "One requirement logs out/expires inactive sessions after a set time while the other keeps sessions active indefinitely.",
        )
    return None


_UNIT_PATTERN = (
    r"(seconds?|ms|milliseconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"attempts?|users?|items?|sessions?|requests?|bookings?|patients?|retries|retry|checks?|failures?|errors?)"
)

_LIMIT_RE = re.compile(
    r"\b(within|under|below|in|less than|exactly|for)\s+(\d+(?:\.\d+)?)\s*"
    + _UNIT_PATTERN + r"\b",
    re.IGNORECASE,
)

_TRIGGER_RE = re.compile(
    r"\b(after|exceeds?|more than|at most|exactly)\s+"
    r"((\d+(?:\.\d+)?)\s+(?:[a-z]+\s+){0,3}" + _UNIT_PATTERN + r")\b",
    re.IGNORECASE,
)


def _normalize_unit(unit: str) -> str:
    u = unit.casefold()
    mapping = {
        "second": "seconds", "seconds": "seconds",
        "ms": "ms", "millisecond": "ms", "milliseconds": "ms",
        "minute": "minutes", "minutes": "minutes",
        "hour": "hours", "hours": "hours",
        "day": "days", "days": "days",
        "week": "weeks", "weeks": "weeks",
        "month": "months", "months": "months",
        "year": "years", "years": "years",
        "attempt": "attempts", "attempts": "attempts",
        "user": "users", "users": "users",
        "item": "items", "items": "items",
        "session": "sessions", "sessions": "sessions",
        "request": "requests", "requests": "requests",
        "booking": "bookings", "bookings": "bookings",
        "patient": "patients", "patients": "patients",
        "retry": "retries", "retries": "retries",
        "check": "checks", "checks": "checks",
        "failure": "failures", "failures": "failures",
        "error": "errors", "errors": "errors",
    }
    return mapping.get(u, u)


def _extract_limit(text: str):
    m = _LIMIT_RE.search(text)
    if not m:
        return None
    comp_word = m.group(1).casefold()
    comp_type = "exact" if comp_word == "exactly" else "upper"
    val = float(m.group(2))
    unit = _normalize_unit(m.group(3))
    return comp_type, val, unit, m.group(0), m.span()


def _extract_trigger(text: str):
    m = _TRIGGER_RE.search(text)
    if not m:
        return None
    trig_word = m.group(1).casefold()
    phrase = m.group(2).strip()
    val = float(m.group(3))
    unit = _normalize_unit(m.group(4))
    return trig_word, val, unit, phrase, m.span()


def _extract_object_np(p, text: str, limit_span: Tuple[int, int]) -> Tuple[str, ...]:
    """Extract normalized object noun-phrase lemmas outside the numeric limit phrase."""
    doc = getattr(p, "doc", None) if p is not None else None
    if doc is None:
        from nlp_loader import get_nlp
        nlp = get_nlp()
        if nlp is not None:
            doc = nlp(_LIMIT_RE.sub("", text))
            limit_span = (-1, -1)
    if doc is None:
        cleaned = _LIMIT_RE.sub("", text).lower()
        stop = {"the", "a", "an", "system", "shall", "must", "will", "should", "can"}
        return tuple(w.strip(".,;:!?") for w in cleaned.split() if w.strip(".,;:!?") not in stop)

    l_start, l_end = limit_span
    obj_tokens = []
    for tok in doc:
        if l_start <= tok.idx < l_end:
            continue
        if tok.dep_ in {"dobj", "obj", "attr", "oprd"}:
            for sub in tok.subtree:
                if l_start <= sub.idx < l_end:
                    continue
                if sub.is_punct or sub.is_space or sub.pos_ == "DET":
                    continue
                obj_tokens.append(sub.lemma_.lower() if sub.lemma_ else sub.text.lower())
    return tuple(obj_tokens)


def _same_subject_and_action(p1, p2, first: str, second: str) -> bool:
    if p1 is not None and p2 is not None:
        s1 = {s.casefold() for s in p1.subjects}
        s2 = {s.casefold() for s in p2.subjects}
        a1 = {a for a in p1.actions if a not in {"be", "have", "do"}}
        a2 = {a for a in p2.actions if a not in {"be", "have", "do"}}
        return bool(s1 & s2) and bool(a1 & a2)
    stop = {"the", "system", "shall", "must", "within", "under", "below", "in", "less", "than", "exactly", "seconds", "second", "ms", "minutes", "minute"}
    w1 = {w for w in first.split() if len(w) > 2 and w not in stop and not w.isdigit()}
    w2 = {w for w in second.split() if len(w) > 2 and w not in stop and not w.isdigit()}
    return len(w1 & w2) >= 1


def _numeric_limit_check(p1, p2, first: str, second: str):
    """Compare numeric limits and exact-trigger counts for matching actor, action, object, and unit."""
    t1 = _extract_trigger(first)
    t2 = _extract_trigger(second)
    if t1 and t2:
        tw1, tv1, tu1, tp1, tspan1 = t1
        tw2, tv2, tu2, tp2, tspan2 = t2
        if tw1 == tw2 and tu1 == tu2 and tv1 != tv2:
            obj1 = _extract_object_np(p1, first, tspan1)
            obj2 = _extract_object_np(p2, second, tspan2)
            if obj1 == obj2 and _same_subject_and_action(p1, p2, first, second):
                act = "lock"
                if p1 is not None and getattr(p1, "actions", None):
                    acts = [a for a in p1.actions if a not in {"be", "have", "do"}]
                    if acts:
                        act = acts[0]
                return (
                    "conflict",
                    (
                        "numeric trigger",
                        f"{tp1} and {tp2}",
                        f"Both requirements set the {act} trigger, and they give different values, so the system cannot satisfy both.",
                    ),
                )

    l1 = _extract_limit(first)
    l2 = _extract_limit(second)
    if not l1 or not l2:
        return None
    c1, v1, u1, raw1, span1 = l1
    c2, v2, u2, raw2, span2 = l2
    if u1 != u2 or v1 == v2:
        return None
    obj1 = _extract_object_np(p1, first, span1)
    obj2 = _extract_object_np(p2, second, span2)
    if obj1 != obj2:
        return None
    same_sa = _same_subject_and_action(p1, p2, first, second)
    if v1 == 0 or v2 == 0:
        if same_sa or bool(obj1):
            return (
                "conflict",
                (
                    "numeric limit",
                    f"{raw1} versus {raw2}",
                    f"A limit of 0 {u1} cannot be achieved, so these two requirements cannot both be met.",
                ),
            )
        return None
    if not same_sa:
        return None
    if c1 == "exact" and c2 == "exact":
        return (
            "conflict",
            (
                "numeric limit",
                f"{raw1} versus {raw2}",
                "Both requirements set different exact values.",
            ),
        )
    if c1 == "upper" and c2 == "upper":
        return (
            "related",
            (
                f"{raw1} vs {raw2}",
                "Same behavior with different limits. Confirm which value is intended.",
            ),
        )
    return None


def _check_different_response_limits(first: str, second: str) -> Optional[Tuple[str, str]]:
    res = _numeric_limit_check(None, None, first, second)
    if res and res[0] == "related":
        return res[1]
    return None


def _response_conflict(first: str, second: str) -> Optional[Tuple[str, str, str]]:
    res = _numeric_limit_check(None, None, first, second)
    if res and res[0] == "conflict":
        return res[1]
    return None


def _polarity_conflict(p1, p2, first: str, second: str) -> Optional[Tuple[str, str, str]]:
    """Detect 'shall' vs 'shall not' and 'must' vs 'must not' on the same actor, action, and object."""
    m1 = re.search(r"\b(shall not|must not|shall|must)\b", first, re.IGNORECASE)
    m2 = re.search(r"\b(shall not|must not|shall|must)\b", second, re.IGNORECASE)
    if not m1 or not m2:
        return None
    p_left = m1.group(1).casefold()
    p_right = m2.group(1).casefold()
    neg_left = p_left.endswith("not")
    neg_right = p_right.endswith("not")
    if neg_left == neg_right:
        return None

    if not _same_subject_and_action(p1, p2, first, second):
        return None
    obj1 = _extract_object_np(p1, first, (-1, -1))
    obj2 = _extract_object_np(p2, second, (-1, -1))
    if obj1 != obj2:
        return None

    return (
        "modal polarity",
        f"{p_left} and {p_right}",
        "One requirement mandates the behaviour while the other prohibits it for the same actor and object.",
    )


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
    """Lazily load cross-encoder NLI model via shared loader."""
    from nlp_loader import get_nli_model
    return get_nli_model(NLI_MODEL_NAME)


def _get_nli_cache(pair_hash: str) -> Optional[Tuple[float, str]]:
    try:
        from database import NLICache, SessionLocal
        from sqlalchemy import select
        db = SessionLocal()
        try:
            stmt = select(NLICache).where(
                NLICache.pair_hash == pair_hash,
                NLICache.model_name == NLI_MODEL_NAME,
            )
            entry = db.scalars(stmt).first()
            if entry:
                return entry.contradiction_prob, entry.label
        finally:
            db.close()
    except Exception:
        pass
    return None


def _save_nli_cache_batch(items: List[Tuple[str, float, float, float, str]]) -> None:
    if not items:
        return
    try:
        from database import NLICache, SessionLocal
        db = SessionLocal()
        try:
            for pair_hash, c_prob, e_prob, n_prob, label in items:
                entry = NLICache(
                    pair_hash=pair_hash,
                    model_name=NLI_MODEL_NAME,
                    label=label,
                    contradiction_prob=float(c_prob),
                    entailment_prob=float(e_prob),
                    neutral_prob=float(n_prob),
                )
                db.add(entry)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
    except Exception:
        pass


def detailed_conflict_detection_with_meta(
    requirements: List[str],
    parsed_reqs: Optional[List[Any]] = None,
    sim_matrix: Optional[Any] = None,
    max_nli_pairs: int = MAX_NLI_PAIRS,
    enable_nli: bool = True,
) -> Tuple[List[Conflict], Dict[str, Any]]:
    """Detect rule-based and pruned/capped NLI contradictions, returning (conflicts, metadata)."""
    conflicts: List[Conflict] = []
    related_different_limits: List[Dict[str, Any]] = []
    nli_candidates: List[Tuple[float, int, int, str]] = []
    rule_conflict_indices: Dict[Tuple[int, int], int] = {}

    _STOP = {"the", "system", "shall", "must", "that", "this", "with", "from", "will", "be"}

    for first in range(len(requirements)):
        for second in range(first + 1, len(requirements)):
            left = requirements[first].casefold()
            right = requirements[second].casefold()

            p1 = parsed_reqs[first] if parsed_reqs else None
            p2 = parsed_reqs[second] if parsed_reqs else None
            limit_res = _numeric_limit_check(p1, p2, left, right)
            if limit_res and limit_res[0] == "related":
                ev, msg = limit_res[1]
                related_different_limits.append({
                    "first_id": first + 1,
                    "second_id": second + 1,
                    "first_req_id": f"REQ-{first + 1:03d}",
                    "second_req_id": f"REQ-{second + 1:03d}",
                    "first_text": requirements[first],
                    "second_text": requirements[second],
                    "decision": "Related, check manually",
                    "reason": msg,
                    "evidence": ev,
                })
                continue

            res = (
                (limit_res[1] if limit_res and limit_res[0] == "conflict" else None)
                or _polarity_conflict(p1, p2, left, right)
                or _permission_conflict(left, right, p1=p1, p2=p2)
                or _auth_conflict(left, right)
                or _password_length_conflict(left, right)
                or _session_timeout_conflict(left, right)
                or _expiry_conflict(left, right)
                or _enable_conflict(left, right)
                or _mode_conflict(left, right)
            )

            if res:
                category, evidence, explanation = res
                rule_conflict_indices[(first, second)] = len(conflicts)
                conflicts.append(Conflict(
                    first_id=first + 1,
                    second_id=second + 1,
                    category=category,
                    evidence=evidence,
                    explanation=explanation,
                    conflict_type="rule-based",
                    probability=1.0,
                    first_text=requirements[first],
                    second_text=requirements[second],
                ))

            if enable_nli:
                cos_sim = float(sim_matrix[first, second]) if sim_matrix is not None else 0.0
                is_candidate = res is not None or cos_sim >= 0.35

                if not is_candidate:
                    if parsed_reqs is not None:
                        p1, p2 = parsed_reqs[first], parsed_reqs[second]
                        shared_subj = bool({s.casefold() for s in p1.subjects} & {s.casefold() for s in p2.subjects})
                        l1 = {l for l in p1.lemmas if len(l) > 3 and l not in _STOP}
                        l2 = {l for l in p2.lemmas if len(l) > 3 and l not in _STOP}
                        is_candidate = shared_subj and len(l1 & l2) >= 1
                    else:
                        shared_words = set(left.split()).intersection(right.split())
                        content_shared = {w for w in shared_words if len(w) > 3 and w not in _STOP}
                        is_candidate = len(content_shared) >= 2

                if is_candidate:
                    pair_key = f"{left}|||{right}"
                    p_hash = hashlib.sha256(pair_key.encode("utf-8")).hexdigest()
                    nli_candidates.append((cos_sim, first, second, p_hash))

    total_candidates = len(nli_candidates)
    nli_cap_reached = total_candidates > max_nli_pairs
    if nli_candidates:
        nli_candidates.sort(key=lambda item: item[0], reverse=True)
        nli_candidates = nli_candidates[:max_nli_pairs]

    uncached_candidates: List[Tuple[int, int, str]] = []
    for _, first, second, p_hash in nli_candidates:
        cached_nli = _get_nli_cache(p_hash)
        if cached_nli is not None:
            prob, label = cached_nli
            if prob >= 0.70 and label == "contradiction":
                if (first, second) in rule_conflict_indices:
                    c_obj = conflicts[rule_conflict_indices[(first, second)]]
                    c_obj.conflict_type = "rule + model confirmed"
                    c_obj.probability = prob
                else:
                    conflicts.append(Conflict(
                        first_id=first + 1,
                        second_id=second + 1,
                        category="semantic contradiction",
                        evidence=f"NLI contradiction score: {prob:.2f}",
                        explanation="Cross-encoder NLI model detected semantic contradiction.",
                        conflict_type="model-assisted",
                        probability=prob,
                        first_text=requirements[first],
                        second_text=requirements[second],
                    ))
        else:
            uncached_candidates.append((first, second, p_hash))

    nli_ran = 0
    if uncached_candidates and enable_nli:
        nli_model = _load_nli_model()
        if nli_model is not None:
            pairs_text = [(requirements[f], requirements[s]) for f, s, _ in uncached_candidates]
            try:
                try:
                    import torch
                    with torch.inference_mode():
                        scores = nli_model.predict(pairs_text, batch_size=32)
                except ImportError:
                    scores = nli_model.predict(pairs_text, batch_size=32)

                to_save = []
                for idx, (f, s, p_hash) in enumerate(uncached_candidates):
                    row = scores[idx]
                    if hasattr(row, "__len__") and len(row) >= 3:
                        import math
                        exps = [math.exp(float(x)) for x in row[:3]]
                        denom = sum(exps) or 1.0
                        c_prob, e_prob, n_prob = exps[0] / denom, exps[1] / denom, exps[2] / denom
                    else:
                        c_prob, e_prob, n_prob = float(row), 0.0, 1.0 - float(row)

                    if c_prob >= e_prob and c_prob >= n_prob:
                        label = "contradiction"
                    elif e_prob >= n_prob:
                        label = "entailment"
                    else:
                        label = "neutral"

                    to_save.append((p_hash, c_prob, e_prob, n_prob, label))
                    nli_ran += 1
                    if c_prob >= 0.70 and label == "contradiction":
                        if (f, s) in rule_conflict_indices:
                            c_obj = conflicts[rule_conflict_indices[(f, s)]]
                            c_obj.conflict_type = "rule + model confirmed"
                            c_obj.probability = round(c_prob, 3)
                        else:
                            conflicts.append(Conflict(
                                first_id=f + 1,
                                second_id=s + 1,
                                category="semantic contradiction",
                                evidence=f"NLI contradiction score: {c_prob:.2f}",
                                explanation="Cross-encoder NLI model detected semantic contradiction.",
                                conflict_type="model-assisted",
                                probability=round(c_prob, 3),
                                first_text=requirements[f],
                                second_text=requirements[s],
                            ))
                _save_nli_cache_batch(to_save)
            except Exception:
                pass

    meta = {
        "nli_candidates_total": total_candidates,
        "nli_pairs_evaluated": len(nli_candidates),
        "nli_pairs_uncached_run": nli_ran,
        "nli_cap": max_nli_pairs,
        "nli_cap_reached": nli_cap_reached,
        "related_different_limits": related_different_limits,
    }
    return conflicts, meta


def detailed_conflict_detection(
    requirements: List[str],
    parsed_reqs: Optional[List[Any]] = None,
    sim_matrix: Optional[Any] = None,
    max_nli_pairs: int = MAX_NLI_PAIRS,
    enable_nli: bool = True,
) -> List[Conflict]:
    """Detect rule-based and NLI contradictions between requirements."""
    conflicts, _ = detailed_conflict_detection_with_meta(
        requirements,
        parsed_reqs=parsed_reqs,
        sim_matrix=sim_matrix,
        max_nli_pairs=max_nli_pairs,
        enable_nli=enable_nli,
    )
    return conflicts


def conflict_detection(requirements: List[str]) -> List[Tuple[int, int]]:
    return [
        (item.first_id, item.second_id)
        for item in detailed_conflict_detection(requirements)
    ]
