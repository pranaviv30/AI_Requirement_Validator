"""Multi-dimensional explainable requirement quality scoring (ISO/IEC 25010 aligned)."""

from typing import Any, Dict, List, Optional
from config import PENALTY_WEIGHTS, load_scoring_config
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


def score_breakdown(
    requirements: List[str],
    weights: Optional[Dict[str, int]] = None,
    duplicate_pairs: Optional[List[Any]] = None,
    conflict_pairs: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Calculate multi-dimensional quality scores per requirement and mean batch score.

    Dimensions:
    - Clarity (0.20): AMB-01, AMB-02, AMB-03, TBD-01
    - Completeness (0.25): COM-01, COM-02, COM-03, COM-04
    - Testability (0.20): TST-01, TST-02
    - Atomicity (0.10): ATO-01, ATO-02
    - Uniqueness (0.10): DUP-EXACT, DUP-SEMANTIC
    - Consistency (0.15): CNF-RULE, CNF-NLI
    """
    config = load_scoring_config()
    dim_defs = config.get("dimensions", {})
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

    # Map duplicates and conflicts to affected requirement IDs (1-indexed)
    dup_req_ids = set()
    for pair in duplicate_pairs:
        if isinstance(pair, tuple) and len(pair) == 2:
            dup_req_ids.add(pair[0])
            dup_req_ids.add(pair[1])
        elif hasattr(pair, "first_id") and hasattr(pair, "second_id"):
            dup_req_ids.add(pair.first_id)
            dup_req_ids.add(pair.second_id)

    cnf_req_ids = set()
    for cnf in conflict_pairs:
        if hasattr(cnf, "first_req_id") and hasattr(cnf, "second_req_id"):
            try:
                # If first_req_id is like "REQ-001" or int
                f_id = int(str(cnf.first_req_id).split("-")[-1])
                s_id = int(str(cnf.second_req_id).split("-")[-1])
                cnf_req_ids.add(f_id)
                cnf_req_ids.add(s_id)
            except Exception:
                pass

    penalties = []
    req_scores = []
    dim_totals = {dim: 0.0 for dim in dim_defs}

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
            "dimension_scores": {dim: 100.0 for dim in dim_defs},
            "requirement_scores": [],
            "note": "Empty batch received; default perfect score assigned.",
        }

    for index, text in enumerate(requirements, start=1):
        issues = validate_requirement_detailed(text)

        # Track per-dimension penalty for this requirement
        req_dim_penalties = {dim: 0.0 for dim in dim_defs}

        for issue in issues:
            issue_type = issue.get("issue_type", "")
            penalty_val = penalty_weights.get(issue_type, default_penalties.get(issue.get("rule_id"), 10))
            penalties.append({
                "requirement_id": index,
                "issue": issue_type,
                "penalty": penalty_val,
            })

            dim = issue.get("dimension", "clarity").casefold()
            if dim in req_dim_penalties:
                req_dim_penalties[dim] += penalty_val
            else:
                req_dim_penalties["clarity"] += penalty_val

        # Apply uniqueness penalty if duplicate detected
        if index in dup_req_ids:
            req_dim_penalties["uniqueness"] = req_dim_penalties.get("uniqueness", 0.0) + 30.0

        # Apply consistency penalty if conflict detected
        if index in cnf_req_ids:
            req_dim_penalties["consistency"] = req_dim_penalties.get("consistency", 0.0) + 35.0

        # Compute dimension scores for this requirement: max(0, 100 - sum(penalties in dim))
        req_dim_scores = {}
        for dim, def_data in dim_defs.items():
            dim_score = max(0.0, 100.0 - req_dim_penalties.get(dim, 0.0))
            req_dim_scores[dim] = dim_score
            dim_totals[dim] += dim_score

        # Weighted aggregate score for this requirement
        req_total_score = sum(
            req_dim_scores[dim] * def_data.get("weight", 0.0)
            for dim, def_data in dim_defs.items()
        )
        req_total_score = round(max(0.0, min(100.0, req_total_score)), 1)
        req_scores.append({
            "requirement_id": index,
            "text": text,
            "score": req_total_score,
            "grade": _calculate_grade(req_total_score),
            "dimension_scores": req_dim_scores,
        })

    # Mean batch score across all requirements
    batch_score = round(sum(r["score"] for r in req_scores) / len(req_scores), 1)
    mean_dimension_scores = {
        dim: round(dim_totals[dim] / len(req_scores), 1)
        for dim in dim_defs
    }

    duplicate_penalty = len(duplicate_pairs) * 4
    conflict_penalty = len(conflict_pairs) * 6
    total_penalty = sum(item["penalty"] for item in penalties) + duplicate_penalty + conflict_penalty

    return {
        "initial_score": 100,
        "penalties": penalties,
        "duplicate_penalty": duplicate_penalty,
        "conflict_penalty": conflict_penalty,
        "total_penalty": total_penalty,
        "final_score": batch_score,
        "batch_score": batch_score,
        "grade": _calculate_grade(batch_score),
        "dimension_scores": mean_dimension_scores,
        "requirement_scores": req_scores,
        "note": "Multi-dimensional ISO/IEC 25010 aligned quality scoring.",
    }


def quality_score(requirements: List[str]) -> float:
    """Calculate mean batch score for requirements list."""
    return score_breakdown(requirements)["final_score"]
