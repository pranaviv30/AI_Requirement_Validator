"""Transparent per-requirement quality scoring using Table 3.2 penalties."""

from typing import Any, Dict, List, Optional
from config import PENALTY_WEIGHTS, RULE_DEFINITIONS, load_scoring_config
from conflict_detector import detailed_conflict_detection
from duplicate_detector import duplicate_detection
from requirement_validator import validate_requirement_detailed


def _calculate_grade(score: float) -> str:
    if score >= 90.0:
        return "A"
    elif score >= 80.0:
        return "B"
    elif score >= 70.0:
        return "C"
    elif score >= 60.0:
        return "D"
    return "F"


_CRITICAL_TYPES = {
    "Missing Actor",
    "Missing Action",
    "Missing Object",
    "Placeholder Term",
    "Zero Target",
    "Conflict",
}


def determine_requirement_status(
    issues: List[Dict[str, Any]],
    has_conflict: bool = False,
    is_duplicate: bool = False,
    score: float = 100.0,
) -> str:
    """Determine plain-language status label for a requirement (Part 3a)."""
    if has_conflict:
        return "Critical / Major Revisions"

    for iss in issues:
        if iss.get("issue_type") in _CRITICAL_TYPES:
            return "Critical / Major Revisions"
        if "cannot be measured or achieved" in str(iss.get("evidence", "")).lower():
            return "Critical / Major Revisions"

    if issues or is_duplicate or score < 100.0:
        return "Minor Improvements"

    return "Compliant / Clear"


def score_breakdown(
    requirements: List[str],
    weights: Optional[Dict[str, int]] = None,
    duplicate_pairs: Optional[List[Any]] = None,
    conflict_pairs: Optional[List[Any]] = None,
    precomputed_issues: Optional[List[List[Dict[str, Any]]]] = None,
    semantic_pairs: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Calculate per-requirement quality scores and mean batch score.

    Formula (Part 0.2):
    - Requirement score = max(0, 100 - sum of that requirement's penalties)
    - Batch score = average of the requirement scores
    - Exact duplicate pair: 4 points charged to the later requirement (higher ID)
    - Conflict pair: 6 points charged to both requirements in the pair
    """
    config = load_scoring_config()
    default_penalties = config.get("penalties", {})

    penalty_weights = dict(PENALTY_WEIGHTS)
    if weights:
        penalty_weights.update(weights)

    if duplicate_pairs is None and requirements:
        duplicate_pairs = duplicate_detection(requirements)
    else:
        duplicate_pairs = duplicate_pairs or []

    if conflict_pairs is None and requirements:
        conflict_pairs = detailed_conflict_detection(requirements)
    else:
        conflict_pairs = conflict_pairs or []

    # Exact duplicates: charge ONLY the later requirement (higher ID)
    dup_later_ids: Dict[int, int] = {}
    for pair in duplicate_pairs:
        f_id = s_id = None
        if isinstance(pair, tuple) and len(pair) == 2:
            f_id, s_id = int(pair[0]), int(pair[1])
        elif hasattr(pair, "first_id") and hasattr(pair, "second_id"):
            f_id, s_id = int(pair.first_id), int(pair.second_id)
        elif isinstance(pair, dict) and "first_id" in pair and "second_id" in pair:
            f_id, s_id = int(pair["first_id"]), int(pair["second_id"])
        if f_id and s_id:
            later = max(f_id, s_id)
            earlier = min(f_id, s_id)
            dup_later_ids.setdefault(later, earlier)

    # Conflicts: charge BOTH requirements in the pair (unless user rejected)
    cnf_req_ids: Dict[int, List[Dict[str, Any]]] = {}
    for cnf in conflict_pairs:
        user_dec = cnf.get("user_decision", "pending") if isinstance(cnf, dict) else getattr(cnf, "user_decision", "pending")
        if user_dec == "rejected":
            continue
        f_id = s_id = None
        c_type = "rule"
        c_ev = ""
        if hasattr(cnf, "first_req_id") and hasattr(cnf, "second_req_id"):
            c_type = getattr(cnf, "conflict_type", "rule")
            c_ev = getattr(cnf, "evidence", "")
            try:
                f_id = int(str(cnf.first_req_id).split("-")[-1])
                s_id = int(str(cnf.second_req_id).split("-")[-1])
            except Exception:
                pass
        elif isinstance(cnf, dict):
            c_type = cnf.get("conflict_type", "rule")
            c_ev = cnf.get("evidence", "")
            f_id = cnf.get("first_id")
            s_id = cnf.get("second_id")
        if f_id and s_id:
            cnf_req_ids.setdefault(int(f_id), []).append({"other_id": int(s_id), "type": c_type, "evidence": c_ev})
            cnf_req_ids.setdefault(int(s_id), []).append({"other_id": int(f_id), "type": c_type, "evidence": c_ev})

    penalties = []
    req_scores = []

    if not requirements:
        return {
            "initial_score": 100,
            "penalties": [],
            "duplicate_penalty": 0,
            "conflict_penalty": 0,
            "total_penalty": 0,
            "final_score": 100.0,
            "batch_score": 100.0,
            "grade": "A",
            "requirement_scores": [],
            "note": "Empty batch received; default score assigned.",
        }

    dup_pen_val = int(penalty_weights.get("DUP-EXACT", default_penalties.get("DUP-EXACT", 4)))
    cnf_pen_val = int(penalty_weights.get("CNF-RULE", default_penalties.get("CNF-RULE", 6)))

    for index, text in enumerate(requirements, start=1):
        issues = (
            precomputed_issues[index - 1]
            if precomputed_issues is not None and index - 1 < len(precomputed_issues)
            else validate_requirement_detailed(text)
        )

        req_penalties_detail = []
        req_penalty_sum = 0

        for issue in issues:
            issue_type = issue.get("issue_type", "")
            rule_id = issue.get("rule_id")
            severity = str(issue.get("severity", "medium")).casefold()

            if issue_type in penalty_weights:
                penalty_val = int(penalty_weights[issue_type])
            elif rule_id and rule_id in default_penalties:
                penalty_val = int(default_penalties[rule_id])
            else:
                penalty_val = 2

            req_penalty_sum += penalty_val
            penalties.append({
                "requirement_id": index,
                "issue": issue_type,
                "rule_id": rule_id,
                "penalty": penalty_val,
                "evidence": issue.get("evidence", ""),
            })
            req_penalties_detail.append({
                "rule_id": rule_id or "RULE",
                "rule_name": issue_type,
                "severity": severity,
                "reason": issue.get("explanation", ""),
                "evidence": issue.get("evidence", ""),
                "points_lost": penalty_val,
                "suggestion": issue.get("suggestion", ""),
            })

        # Exact duplicate penalty (charged only to later requirement with higher ID)
        if index in dup_later_ids:
            earlier_id = dup_later_ids[index]
            req_penalty_sum += dup_pen_val
            ev = f"Exact duplicate of REQ-{earlier_id:03d}"
            penalties.append({
                "requirement_id": index,
                "issue": "Exact Duplicate",
                "rule_id": "DUP-EXACT",
                "penalty": dup_pen_val,
                "evidence": ev,
            })
            req_penalties_detail.append({
                "rule_id": "DUP-EXACT",
                "rule_name": "Exact Duplicate",
                "severity": "high",
                "reason": RULE_DEFINITIONS["DUP-EXACT"]["description"],
                "evidence": ev,
                "points_lost": dup_pen_val,
                "suggestion": f"Consolidate with REQ-{earlier_id:03d}.",
            })

        # Conflict penalty (charged to both requirements in each conflict pair)
        has_conflict = index in cnf_req_ids
        if has_conflict:
            for c_info in cnf_req_ids[index]:
                rule_key = "CNF-NLI" if c_info["type"] == "nli" else "CNF-RULE"
                req_penalty_sum += cnf_pen_val
                ev = f"Conflicts with REQ-{c_info['other_id']:03d}: {c_info['evidence']}".strip(": ")
                penalties.append({
                    "requirement_id": index,
                    "issue": "Conflict",
                    "rule_id": rule_key,
                    "penalty": cnf_pen_val,
                    "evidence": ev,
                })
                req_penalties_detail.append({
                    "rule_id": rule_key,
                    "rule_name": "Conflict",
                    "severity": "high",
                    "reason": RULE_DEFINITIONS[rule_key]["description"],
                    "evidence": ev,
                    "points_lost": cnf_pen_val,
                    "suggestion": f"Resolve the conflict with REQ-{c_info['other_id']:03d}.",
                })

        req_total_score = round(max(0.0, 100.0 - req_penalty_sum), 1)
        status_label = determine_requirement_status(
            issues,
            has_conflict=has_conflict,
            is_duplicate=(index in dup_later_ids),
            score=req_total_score,
        )
        top_suggestions = [p["suggestion"] for p in req_penalties_detail if p["suggestion"]]
        improvement_tip = (
            top_suggestions[0]
            if top_suggestions
            else "No issues found."
        )

        req_scores.append({
            "requirement_id": index,
            "text": text,
            "score": req_total_score,
            "grade": _calculate_grade(req_total_score),
            "status": status_label,
            "penalties_detail": req_penalties_detail,
            "improvement_tip": improvement_tip,
            "status_note": status_label,
        })

    batch_score = round(sum(r["score"] for r in req_scores) / len(req_scores), 1)
    duplicate_penalty = len(dup_later_ids) * dup_pen_val
    conflict_penalty = sum(len(v) for v in cnf_req_ids.values()) * cnf_pen_val
    total_penalty = sum(item["penalty"] for item in penalties)

    return {
        "initial_score": 100,
        "penalties": penalties,
        "duplicate_penalty": duplicate_penalty,
        "conflict_penalty": conflict_penalty,
        "total_penalty": total_penalty,
        "final_score": batch_score,
        "batch_score": batch_score,
        "grade": _calculate_grade(batch_score),
        "requirement_scores": req_scores,
        "note": "Per-requirement score = max(0, 100 - sum of penalties); batch score = average of requirement scores.",
    }


def plain_issue_text(issue: Dict[str, Any]) -> str:
    """Map an internal issue dict to Part 4 plain-language wording."""
    itype = str(issue.get("issue_type", "")).strip()
    ev = str(issue.get("evidence", "")).strip()
    if itype == "Ambiguity":
        return f"'{ev}' cannot be tested as written."
    if itype == "Missing Actor":
        return "Who performs this is not stated."
    if itype == "Missing Action":
        return "No clear action is stated."
    if itype == "Missing Object":
        return "The affected item is not stated."
    if itype == "Multiple Actions":
        return "More than one action is written in one requirement."
    if itype == "Word Limit":
        return "This requirement is long. Consider splitting it."
    if itype == "Zero Target":
        return f"A target of {ev} cannot be achieved or verified."
    if itype == "Vague Non-Functional Requirement":
        return "No measurable target is given."
    if itype == "Incomplete Acceptance Criteria":
        return "No condition or limit is given."
    if itype == "Placeholder Term":
        return f"Unfinished text such as '{ev}' remains."
    if itype == "Unresolved Pronoun":
        return f"It is not clear what '{ev}' refers to."
    if itype == "Different Limits":
        return "Same behaviour with different limits: confirm the intended value."
    if itype == "Exact Duplicate":
        return "Same requirement appears more than once."
    if itype == "Conflict":
        import re as _re
        m = _re.search(r"(REQ-\d+)", ev)
        other = m.group(1) if m else "another requirement"
        return f"Contradicts {other}: both cannot be met as written."
    return str(issue.get("explanation") or itype or "Needs review.")


_IMPORTANT_TYPES = {
    "Missing Actor",
    "Missing Action",
    "Missing Object",
    "Placeholder Term",
    "Zero Target",
    "Conflict",
}


def plain_issue_meta(issue: Dict[str, Any]) -> Dict[str, str]:
    """Return plain-language title, importance ('Important'|'Minor'), words, and sentence."""
    itype = str(issue.get("issue_type", "")).strip()
    ev = str(issue.get("evidence", "")).strip()
    title_map = {
        "Ambiguity": "Ambiguity / subjective term",
        "Missing Actor": "Missing actor",
        "Missing Action": "Missing action",
        "Missing Object": "Missing object",
        "Multiple Actions": "Multiple actions",
        "Word Limit": "Word limit",
        "Zero Target": "Zero or impossible target",
        "Vague Non-Functional Requirement": "Vague non-functional requirement",
        "Incomplete Acceptance Criteria": "No condition or limit",
        "Placeholder Term": "Placeholder text",
        "Unresolved Pronoun": "Unresolved pronoun",
        "Different Limits": "Different limits",
        "Exact Duplicate": "Duplicate requirement",
        "Conflict": "Contradiction",
        "Weak Modal": "Weak obligation wording",
        "Missing Observable Outcome": "Missing observable outcome",
    }
    title = title_map.get(itype, itype or "Issue")
    importance = "Important" if itype in _IMPORTANT_TYPES else "Minor"
    sentence = plain_issue_text(issue)
    return {
        "title": title,
        "importance": importance,
        "words": ev,
        "sentence": sentence,
    }


def plain_classification(category: str) -> str:
    """Return a client-readable classification label."""
    cat = str(category or "").strip()
    low = cat.casefold()
    if not cat or low == "general":
        return "Software requirement"
    if low == "functional":
        return "Functional requirement"
    return f"{cat} requirement (non-functional)"


def match_requirement_search(req_id: str, text: str, query: str) -> bool:
    """Match a requirement by exact numeric/ID query or case-insensitive text search."""
    import re

    q_norm = (query or "").strip()
    if not q_norm:
        return True

    rid = str(req_id or "").strip()
    m_num = re.fullmatch(r"(?:req[-_]?)?0*(\d+)([a-z]?)", q_norm, re.IGNORECASE)
    if m_num:
        target_num = int(m_num.group(1))
        target_suffix = m_num.group(2).lower()
        m_id = re.fullmatch(r"(?:req[-_]?)?0*(\d+)([a-z]?)", rid, re.IGNORECASE)
        if m_id:
            return int(m_id.group(1)) == target_num and m_id.group(2).lower() == target_suffix
        return rid.lower() == q_norm.lower()

    return q_norm.lower() in str(text or "").lower()

def quality_score(requirements: List[str]) -> float:
    """Calculate mean batch score for requirements list."""
    return score_breakdown(requirements)["final_score"]
