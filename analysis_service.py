"""Shared analysis pipeline with per-stage millisecond timing and zero redundant parsing."""

from dataclasses import asdict
import logging
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional

from compound_splitter import split_requirements_batch
from config import DUPLICATE_SIMILARITY_DEFAULT
from conflict_detector import detailed_conflict_detection_with_meta
from database import SessionLocal, get_detector_cache, set_detector_cache
from detectors.contract import RequirementRecord
from detectors.registry import run_dependency_detectors
from duplicate_detector import (
    classify_duplicate_groups,
    compute_embeddings_and_similarity,
    duplicate_detection,
    exact_duplicate_details,
    semantic_duplicate_detection,
)
from nlp_preprocessing import normalize_requirement, preprocess_requirements_batch
from quality_scorer import score_breakdown
from requirement_classifier import classify_requirement_details
from requirement_validator import validate_requirement_detailed

LOGGER = logging.getLogger(__name__)


def analyze_requirements(
    requirements: List[Any],
    run_semantic: bool = False,
    semantic_threshold: Optional[float] = None,
    enable_nli: bool = False,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """Run the full analysis pipeline once with stage-level millisecond logging."""
    total_started = perf_counter()
    timings: Dict[str, float] = {}
    threshold = semantic_threshold if semantic_threshold is not None else DUPLICATE_SIMILARITY_DEFAULT

    # Stage 1: Input processing, normalization, and compound-to-simple splitting
    t0 = perf_counter()
    raw_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(requirements, start=1):
        if isinstance(item, dict):
            raw_items.append({
                "text": normalize_requirement(str(item.get("text", "")).strip()),
                "source_file": item.get("source_file"),
                "source_section": item.get("source_section"),
                "source_line": item.get("source_line", idx),
            })
        else:
            raw_items.append({
                "text": normalize_requirement(str(item)),
                "source_file": None,
                "source_section": None,
                "source_line": idx,
            })

    simple_items, split_parents = split_requirements_batch(raw_items)
    texts = [it["text"] for it in simple_items]
    req_ids = [it["req_id"] for it in simple_items]
    metas = [
        {
            "source_file": it.get("source_file"),
            "source_section": it.get("source_section"),
            "source_line": it.get("source_line"),
            "parent_id": it.get("parent_id"),
            "original_text": it.get("original_text"),
        }
        for it in simple_items
    ]
    timings["parsing_ms"] = round((perf_counter() - t0) * 1000, 2)

    if progress_cb:
        progress_cb("Reading requirements...", 20)

    # Stage 2: Batch spaCy preprocessing (once per requirement)
    t0 = perf_counter()
    parsed_reqs = preprocess_requirements_batch(texts, batch_size=64) if texts else []
    timings["spacy_ms"] = round((perf_counter() - t0) * 1000, 2)

    if progress_cb:
        progress_cb("Checking requirements...", 40)

    # Stage 3: Validation (reusing parsed_reqs)
    t0 = perf_counter()
    import config as _cfg
    use_known = bool(getattr(_cfg, "USE_KNOWN_RESULTS", False))
    rule_ver = str(getattr(_cfg, "RULE_VERSION", "1"))

    all_issues: List[List[Dict[str, Any]]] = []
    known_flags: List[bool] = []
    analysis_errors: List[Optional[str]] = []
    issue_counts: Dict[str, int] = {}
    severity_counts: Dict[str, int] = {}
    for text, parsed in zip(texts, parsed_reqs):
        from_known = False
        err_msg: Optional[str] = None
        norm = parsed.normalized_text if parsed is not None else normalize_requirement(text)
        issues: List[Dict[str, Any]] = []
        if use_known:
            try:
                from database import get_known_analysis
                cached_known = get_known_analysis(norm, rule_ver)
                if cached_known and isinstance(cached_known.get("issues"), list):
                    issues = cached_known["issues"]
                    from_known = True
            except Exception:
                pass
        if not from_known:
            try:
                issues = validate_requirement_detailed(text, parsed=parsed)
                if use_known:
                    try:
                        from database import save_known_analysis
                        save_known_analysis(norm, rule_ver, {"issues": issues})
                    except Exception:
                        pass
            except Exception as exc:
                err_msg = str(exc)
                issues = []
        all_issues.append(issues)
        known_flags.append(from_known)
        analysis_errors.append(err_msg)
        for issue in issues:
            issue_name = issue["issue_type"]
            issue_counts[issue_name] = issue_counts.get(issue_name, 0) + 1
            severity = issue["severity"]
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
    timings["validation_ms"] = round((perf_counter() - t0) * 1000, 2)

    # Stage 4: Classification (reusing parsed_reqs)
    t0 = perf_counter()
    records: List[Dict[str, Any]] = []
    for index, (req_id, text, parsed, issues, meta, from_known, err_msg) in enumerate(
        zip(req_ids, texts, parsed_reqs, all_issues, metas, known_flags, analysis_errors), start=1
    ):
        classification = classify_requirement_details(parsed)
        records.append({
            "id": req_id,
            "text": text,
            "classification": classification["label"],
            "category": classification["primary"],
            "secondary_categories": classification["secondary"],
            "classification_evidence": classification["evidence"],
            "issues": issues,
            "from_known_results": from_known,
            "analysis_error": err_msg,
            "source_file": meta["source_file"],
            "source_section": meta["source_section"],
            "source_line": meta["source_line"],
            "parent_id": meta.get("parent_id"),
            "original_text": meta.get("original_text"),
        })
    timings["classification_ms"] = round((perf_counter() - t0) * 1000, 2)

    if progress_cb:
        progress_cb("Checking requirements...", 55)

    # Stage 5: Exact duplicates
    t0 = perf_counter()
    exact_pairs = duplicate_detection(texts)
    exact_details = exact_duplicate_details(texts)
    timings["exact_duplicates_ms"] = round((perf_counter() - t0) * 1000, 2)

    # Stage 6 (optional): Embeddings & 3-group semantic duplicate detection
    sim_matrix = None
    semantic_matches = None
    duplicate_groups = {
        "same_requirement": exact_details,
        "same_meaning": [],
        "related_manual": [],
    }
    if run_semantic and len(texts) >= 2:
        if progress_cb:
            progress_cb("Checking requirements...", 70)
        t0 = perf_counter()
        _, sim_matrix = compute_embeddings_and_similarity(texts)
        timings["embedding_ms"] = round((perf_counter() - t0) * 1000, 2)

        t0 = perf_counter()
        matches = semantic_duplicate_detection(
            texts,
            threshold=threshold,
            parsed_reqs=parsed_reqs,
            sim_matrix=sim_matrix,
        )
        semantic_matches = [asdict(m) for m in matches]
        duplicate_groups = classify_duplicate_groups(
            texts,
            threshold=threshold,
            parsed_reqs=parsed_reqs,
            sim_matrix=sim_matrix,
        )
        timings["semantic_similarity_ms"] = round((perf_counter() - t0) * 1000, 2)
    else:
        timings["embedding_ms"] = 0.0
        timings["semantic_similarity_ms"] = 0.0

    if progress_cb:
        progress_cb("Preparing results...", 85)

    # Stage 7: Conflict detection (+ pruned/capped NLI)
    t0 = perf_counter()
    conflicts, conflict_meta = detailed_conflict_detection_with_meta(
        texts,
        parsed_reqs=parsed_reqs,
        sim_matrix=sim_matrix,
        enable_nli=enable_nli,
    )
    # Add compatible different-limit pairs into different_limits
    duplicate_groups.setdefault("different_limits", [])
    for rel_item in conflict_meta.get("related_different_limits", []):
        duplicate_groups["different_limits"].append(rel_item)
    timings["conflict_detection_ms"] = round((perf_counter() - t0) * 1000, 2)

    # Stage 7b: Pluggable dependency detection (reusing parsed_reqs & shared detector contract)
    t0 = perf_counter()
    if texts:
        req_records = [
            RequirementRecord(
                id=req_ids[i],
                text=texts[i],
                normalized_text=parsed_reqs[i].normalized_text if i < len(parsed_reqs) else normalize_requirement(texts[i]),
                parse=parsed_reqs[i] if i < len(parsed_reqs) else None,
            )
            for i in range(len(texts))
        ]

        def _dep_progress(det_name: str, done_pairs: int, total_pairs: int) -> None:
            if progress_cb:
                progress_cb(f"Checking dependencies: {det_name}, {done_pairs} of {total_pairs} pairs", 88)

        def _cache_get(key: str) -> Optional[Dict[str, Any]]:
            cdb = SessionLocal()
            try:
                return get_detector_cache(cdb, key)
            except Exception:
                return None
            finally:
                cdb.close()

        def _cache_set(key: str, val: Dict[str, Any]) -> None:
            cdb = SessionLocal()
            try:
                set_detector_cache(cdb, key, val)
                cdb.commit()
            except Exception:
                cdb.rollback()
            finally:
                cdb.close()

        det_results, merged_deps = run_dependency_detectors(
            req_records,
            progress_cb=_dep_progress,
            cache_get=_cache_get,
            cache_set=_cache_set,
        )
        dependencies_data = {
            "evaluated": merged_deps["evaluated"],
            "direct": merged_deps["direct_dependencies"],
            "transitive": merged_deps["transitive_dependencies"],
            "cycles": merged_deps["cycles"],
            "detector_runs": merged_deps["detector_runs"],
        }
        detector_results_dicts = [r.to_dict() for r in det_results]
    else:
        dependencies_data = {
            "evaluated": False,
            "direct": [],
            "transitive": [],
            "cycles": [],
            "detector_runs": [],
        }
        detector_results_dicts = []
    timings["dependencies_ms"] = round((perf_counter() - t0) * 1000, 2)

    # Stage 8: Per-requirement quality scoring (Table 3.2 penalties)
    t0 = perf_counter()
    score_data = score_breakdown(
        texts,
        duplicate_pairs=exact_pairs,
        conflict_pairs=conflicts,
        precomputed_issues=all_issues,
        semantic_pairs=semantic_matches,
    )
    # Remap 1-based REQ-00N IDs to actual split-aware req_ids (e.g. REQ-001a, REQ-001b)
    def _remap_list(pair_list):
        for item in pair_list or []:
            f_idx = int(item.get("first_id", 0))
            s_idx = int(item.get("second_id", 0))
            if 1 <= f_idx <= len(req_ids):
                item["first_req_id"] = req_ids[f_idx - 1]
            if 1 <= s_idx <= len(req_ids):
                item["second_req_id"] = req_ids[s_idx - 1]
                if "Probably says the same thing as" in str(item.get("decision", "")):
                    item["decision"] = f"Probably says the same thing as {req_ids[s_idx - 1]}."

    _remap_list(exact_details)
    _remap_list(semantic_matches)
    for grp_key in ("same_requirement", "same_meaning", "related_manual", "different_limits"):
        _remap_list(duplicate_groups.get(grp_key))

    conflict_dicts = []
    for cnf in conflicts:
        cd = asdict(cnf)
        f_idx, s_idx = int(cd.get("first_id", 0)), int(cd.get("second_id", 0))
        if 1 <= f_idx <= len(req_ids):
            cd["first_req_id"] = req_ids[f_idx - 1]
        if 1 <= s_idx <= len(req_ids):
            cd["second_req_id"] = req_ids[s_idx - 1]
        conflict_dicts.append(cd)

    req_scores_list = score_data.get("requirement_scores", [])
    for idx, record in enumerate(records):
        if idx < len(req_scores_list):
            r_score = req_scores_list[idx]
            record["score"] = r_score["score"]
            record["grade"] = r_score["grade"]
            record["status"] = r_score["status"]
            record["penalties_detail"] = r_score["penalties_detail"]
            record["improvement_tip"] = r_score["improvement_tip"]
            record["status_note"] = r_score["status_note"]
            # Part B: Ensure every deduction (duplicate / conflict) is also a visible issue on the requirement
            existing_types = {(i.get("issue_type"), i.get("evidence", "")) for i in record["issues"]}
            for p_item in r_score.get("penalties_detail", []):
                r_name = p_item.get("rule_name", "")
                p_ev = p_item.get("evidence", "")
                import re as _re
                p_ev = _re.sub(
                    r"REQ-(\d+)",
                    lambda m: req_ids[int(m.group(1)) - 1] if 1 <= int(m.group(1)) <= len(req_ids) else m.group(0),
                    p_ev,
                )
                if r_name in {"Exact Duplicate", "Conflict"} and (r_name, p_ev) not in existing_types:
                    record["issues"].append({
                        "rule_id": p_item.get("rule_id", ""),
                        "issue_type": r_name,
                        "severity": p_item.get("severity", "high"),
                        "evidence": p_ev,
                        "explanation": p_item.get("reason", ""),
                        "suggestion": p_item.get("suggestion", ""),
                    })
                    existing_types.add((r_name, p_ev))
    timings["scoring_ms"] = round((perf_counter() - t0) * 1000, 2)
    timings["total_ms"] = round((perf_counter() - total_started) * 1000, 2)

    LOGGER.info(
        "Analysis pipeline timings (n=%d): %s",
        len(texts),
        ", ".join(f"{k}={v}ms" for k, v in timings.items()),
    )

    return {
        "requirements": records,
        "split_parents": split_parents,
        "issue_counts": issue_counts,
        "severity_counts": severity_counts,
        "category_counts": _count(record["category"] for record in records),
        "exact_duplicates": exact_details,
        "semantic_duplicates": semantic_matches,
        "duplicate_groups": duplicate_groups,
        "semantic_threshold": threshold if run_semantic else None,
        "conflicts": conflict_dicts,
        "conflict_meta": conflict_meta,
        "dependencies": dependencies_data,
        "detector_results": detector_results_dicts,
        "score": score_data,
        "timings": timings,
    }


def add_semantic_duplicates(analysis, requirements, threshold):
    t_emb_start = perf_counter()
    _, sim_matrix = compute_embeddings_and_similarity(requirements)
    emb_ms = round((perf_counter() - t_emb_start) * 1000, 2)

    t_sim_start = perf_counter()
    parsed_reqs = preprocess_requirements_batch(requirements, batch_size=64) if requirements else []
    matches = semantic_duplicate_detection(
        requirements,
        threshold,
        parsed_reqs=parsed_reqs,
        sim_matrix=sim_matrix,
    )
    groups = classify_duplicate_groups(
        requirements,
        threshold=threshold,
        parsed_reqs=parsed_reqs,
        sim_matrix=sim_matrix,
    )
    sim_ms = round((perf_counter() - t_sim_start) * 1000, 2)

    req_ids = [r.get("id") for r in (analysis.get("requirements") or [])]
    sem_dicts = [asdict(match) for match in matches]
    for lst in [sem_dicts, groups.get("same_requirement"), groups.get("same_meaning"), groups.get("related_manual")]:
        for item in lst or []:
            f_idx = int(item.get("first_id", 0))
            s_idx = int(item.get("second_id", 0))
            if 1 <= f_idx <= len(req_ids) and req_ids[f_idx - 1]:
                item["first_req_id"] = req_ids[f_idx - 1]
            if 1 <= s_idx <= len(req_ids) and req_ids[s_idx - 1]:
                item["second_req_id"] = req_ids[s_idx - 1]
                if "Probably says the same thing as" in str(item.get("decision", "")):
                    item["decision"] = f"Probably says the same thing as {req_ids[s_idx - 1]}."

    analysis["semantic_duplicates"] = sem_dicts
    analysis["duplicate_groups"] = groups
    analysis["semantic_threshold"] = threshold
    timings = analysis.setdefault("timings", {})
    timings["embedding_ms"] = emb_ms
    timings["semantic_similarity_ms"] = sim_ms
    LOGGER.info(
        "Semantic duplicate stage (n=%d): embedding_ms=%.2f semantic_similarity_ms=%.2f matches=%d",
        len(requirements),
        emb_ms,
        sim_ms,
        len(matches),
    )
    return analysis


def _count(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts
