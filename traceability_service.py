"""Automatic, validated requirements relationships service (Part 6)."""

import html
import json
import math
from typing import Any, Dict, List, Optional, Set, Tuple
from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError

from database import Analysis, Requirement, SessionLocal, TraceLink
from dependency_detector import (
    compute_impact_query,
    compute_transitive_closure,
    detect_circular_dependencies,
)
from detectors.contract import RequirementRecord
from detectors.registry import run_dependency_detectors


VALID_LINK_TYPES = {
    "duplicate_of",
    "conflicts_with",
    "related_limits",
    "derived_from",
}

LINK_TYPE_FILTER_MAP = {
    "": "all",
    "all": "all",
    "duplicates": "duplicate_of",
    "duplicate_of": "duplicate_of",
    "same_meaning": "same_meaning",
    "exact": "exact_duplicate",
    "exact_duplicate": "exact_duplicate",
    "contradictions": "conflicts_with",
    "conflicts_with": "conflicts_with",
    "limits": "related_limits",
    "related_limits": "related_limits",
}


def translate_link_type_filter(raw_filter: Optional[str]) -> str:
    """Translate dropdown filter values into internal link filter keys in one place."""
    key = (raw_filter or "all").strip().lower()
    return LINK_TYPE_FILTER_MAP.get(key, key)


def _get_project_requirement_map(db_session, project_id: int, include_inactive: bool = True) -> Dict[str, Requirement]:
    """Return a map of req_id -> Requirement for the latest analysis in a project."""
    stmt = (
        select(Analysis)
        .where(Analysis.project_id == project_id)
        .order_by(Analysis.id.desc())
    )
    latest_analysis = db_session.scalars(stmt).first()
    if not latest_analysis:
        return {}
    req_stmt = select(Requirement).where(Requirement.analysis_id == latest_analysis.id)
    if not include_inactive:
        req_stmt = req_stmt.where(Requirement.is_active == True)  # noqa: E712
    req_stmt = req_stmt.order_by(Requirement.id.asc())
    return {req.req_id: req for req in db_session.scalars(req_stmt).all()}


def _create_trace_link_with_map(
    db_session,
    project_id: int,
    req_map: Dict[str, Requirement],
    source_req_id: str,
    target_req_id: str,
    link_type: str,
    description: str = "",
    status: str = "proposed",
    existing_keys: Optional[Set[Tuple[str, str, str]]] = None,
    defer_flush: bool = False,
) -> Dict[str, Any]:
    """Validate and create a trace link using a preloaded requirement map."""
    source_req_id = (source_req_id or "").strip()
    target_req_id = (target_req_id or "").strip()
    link_type = (link_type or "").strip().lower()

    if link_type not in VALID_LINK_TYPES:
        return {
            "success": False,
            "error": f"Invalid link type '{link_type}'. Allowed: {', '.join(sorted(VALID_LINK_TYPES))}",
        }

    if not source_req_id or not target_req_id:
        return {"success": False, "error": "Both source and target requirement IDs are required."}

    if source_req_id == target_req_id:
        return {"success": False, "error": "A requirement cannot link to itself."}

    if source_req_id not in req_map or target_req_id not in req_map:
        return {
            "success": False,
            "error": "Both source and target requirement IDs must exist in the same project.",
        }

    key = (source_req_id, target_req_id, link_type)
    if existing_keys is not None:
        if key in existing_keys:
            return {"success": False, "error": "Duplicate trace link already exists."}
    else:
        stmt = select(TraceLink).where(
            TraceLink.project_id == project_id,
            TraceLink.source_req_id == source_req_id,
            TraceLink.target_req_id == target_req_id,
            TraceLink.link_type == link_type,
        )
        existing = db_session.scalars(stmt).first()
        if existing:
            return {"success": False, "link_id": existing.id, "error": "Duplicate trace link already exists."}

    link = TraceLink(
        project_id=project_id,
        source_req_id=source_req_id,
        target_req_id=target_req_id,
        link_type=link_type,
        description=description,
        status=status,
    )
    db_session.add(link)
    if existing_keys is not None:
        existing_keys.add(key)
    if not defer_flush:
        db_session.flush()
    return {"success": True, "link_id": link.id, "message": "Link created successfully."}


def create_trace_link(
    project_id: int,
    source_req_id: str,
    target_req_id: str,
    link_type: str,
    description: str = "",
    status: str = "proposed",
    db_session=None,
) -> Dict[str, Any]:
    """Create a validated directional relationship between two requirements in the same project."""
    owns_session = db_session is None
    db = db_session or SessionLocal()
    try:
        req_map = _get_project_requirement_map(db, project_id, include_inactive=True)
        res = _create_trace_link_with_map(
            db,
            project_id,
            req_map,
            source_req_id,
            target_req_id,
            link_type,
            description=description,
            status=status,
            defer_flush=owns_session,
        )
        if not res.get("success"):
            return res
        if owns_session:
            db.commit()
        return res
    except IntegrityError:
        if owns_session:
            db.rollback()
        return {"success": False, "error": "Duplicate trace link already exists."}
    finally:
        if owns_session:
            db.close()


def update_trace_link_status(
    link_id: int,
    new_status: str,
    rejection_reason: Optional[str] = None,
) -> bool:
    """Update a trace link status to confirmed or rejected."""
    if new_status not in {"proposed", "confirmed", "rejected"}:
        return False
    db = SessionLocal()
    try:
        link = db.get(TraceLink, link_id)
        if not link:
            return False
        link.status = new_status
        if new_status == "rejected" and rejection_reason:
            link.rejection_reason = rejection_reason.strip()
        db.commit()
        return True
    finally:
        db.close()


def delete_trace_link(link_id: int) -> bool:
    """Delete a trace link by ID."""
    db = SessionLocal()
    try:
        link = db.get(TraceLink, link_id)
        if link:
            db.delete(link)
            db.commit()
            return True
        return False
    finally:
        db.close()


def cleanup_deleted_requirement_links(db_session, project_id: int, deleted_req_id: str) -> int:
    """Remove all trace links pointing to or from a deleted requirement."""
    stmt = delete(TraceLink).where(
        TraceLink.project_id == project_id,
        or_(
            TraceLink.source_req_id == deleted_req_id,
            TraceLink.target_req_id == deleted_req_id,
        ),
    )
    res = db_session.execute(stmt)
    return res.rowcount or 0


def sync_automatic_trace_links(
    db_session,
    project_id: int,
    analysis_data: Dict[str, Any],
) -> Dict[str, int]:
    """Automatically synchronize proposed duplicate_of and conflicts_with links."""
    req_map = _get_project_requirement_map(db_session, project_id, include_inactive=True)
    valid_ids = set(req_map.keys())

    # Remove dangling links or unconfirmed auto-links before recreating
    all_links = db_session.scalars(
        select(TraceLink).where(TraceLink.project_id == project_id)
    ).all()
    removed = 0
    existing_keys: Set[Tuple[str, str, str]] = set()
    for link in all_links:
        if link.source_req_id not in valid_ids or link.target_req_id not in valid_ids:
            db_session.delete(link)
            removed += 1
        elif link.link_type in {"duplicate_of", "conflicts_with"} and link.status == "proposed":
            db_session.delete(link)
            removed += 1
        else:
            existing_keys.add((link.source_req_id, link.target_req_id, link.link_type))
    db_session.flush()

    created = 0
    # 1. Exact duplicates -> proposed duplicate_of
    for dup in analysis_data.get("exact_duplicates", []) or []:
        src = dup.get("first_req_id") or f"REQ-{int(dup.get('first_id', 0)):03d}"
        tgt = dup.get("second_req_id") or f"REQ-{int(dup.get('second_id', 0)):03d}"
        res = _create_trace_link_with_map(
            db_session, project_id, req_map, src, tgt, "duplicate_of",
            description="Exact duplicate after case and whitespace normalization.",
            status="proposed",
            existing_keys=existing_keys,
            defer_flush=True,
        )
        if res.get("success"):
            created += 1

    # 2. Semantic duplicates (same_meaning) -> proposed duplicate_of
    for sdup in analysis_data.get("semantic_duplicates") or []:
        decision = str(sdup.get("decision", ""))
        user_dec = str(sdup.get("user_decision", "pending"))
        if user_dec == "rejected" or decision == "Not equivalent":
            continue
        src = sdup.get("first_req_id") or f"REQ-{int(sdup.get('first_id', 0)):03d}"
        tgt = sdup.get("second_req_id") or f"REQ-{int(sdup.get('second_id', 0)):03d}"
        res = _create_trace_link_with_map(
            db_session, project_id, req_map, src, tgt, "duplicate_of",
            description="Both requirements express the same meaning.",
            status="proposed",
            existing_keys=existing_keys,
            defer_flush=True,
        )
        if res.get("success"):
            created += 1

    # 3. Conflicts -> proposed conflicts_with
    for cnf in analysis_data.get("conflicts", []) or []:
        src = cnf.get("first_req_id") or f"REQ-{int(cnf.get('first_id', 0)):03d}"
        tgt = cnf.get("second_req_id") or f"REQ-{int(cnf.get('second_id', 0)):03d}"
        cat = cnf.get("category", "conflict")
        ctype = cnf.get("conflict_type", "rule-based")
        res = _create_trace_link_with_map(
            db_session, project_id, req_map, src, tgt, "conflicts_with",
            description=f"{cat} ({ctype}): {cnf.get('evidence', '')}".strip(),
            status="proposed",
            existing_keys=existing_keys,
            defer_flush=True,
        )
        if res.get("success"):
            created += 1

    # 4. Same behavior, different limits -> proposed related_limits
    for rel in analysis_data.get("related_different_limits", []) or []:
        src = rel.get("first_req_id") or f"REQ-{int(rel.get('first_id', 0)):03d}"
        tgt = rel.get("second_req_id") or f"REQ-{int(rel.get('second_id', 0)):03d}"
        res = _create_trace_link_with_map(
            db_session, project_id, req_map, src, tgt, "related_limits",
            description=rel.get("reason", "Same behavior with different limits."),
            status="proposed",
            existing_keys=existing_keys,
            defer_flush=True,
        )
        if res.get("success"):
            created += 1

    db_session.flush()
    return {"created": created, "removed": removed}


def get_project_trace_links(project_id: int) -> List[Dict[str, Any]]:
    """Retrieve all trace links for a project."""
    db = SessionLocal()
    try:
        stmt = (
            select(TraceLink)
            .where(TraceLink.project_id == project_id)
            .order_by(TraceLink.source_req_id, TraceLink.id)
        )
        links = db.scalars(stmt).all()
        return [
            {
                "id": link.id,
                "source_req_id": link.source_req_id,
                "target_req_id": link.target_req_id,
                "link_type": link.link_type,
                "description": link.description or "",
                "status": link.status,
                "created_at": link.created_at.strftime("%Y-%m-%d %H:%M") if link.created_at else "",
            }
            for link in links
        ]
    finally:
        db.close()


def _shorten(text: str, limit: int = 100) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _format_source(req: Requirement) -> str:
    if getattr(req, "source_file", None):
        parts = [str(req.source_file)]
        if getattr(req, "source_section", None):
            parts.append(str(req.source_section))
        if getattr(req, "source_line", None) is not None:
            parts.append(f"line {req.source_line}")
        return ", ".join(parts)
    if getattr(req, "source_line", None) is not None:
        return f"Line {req.source_line}"
    return "Line 1"


def _plain_headline(link: TraceLink) -> str:
    if link.link_type == "duplicate_of":
        return f"{link.source_req_id} probably duplicates {link.target_req_id}"
    if link.link_type == "conflicts_with":
        return f"{link.source_req_id} conflicts with {link.target_req_id}"
    if link.link_type == "related_limits":
        return f"{link.source_req_id} and {link.target_req_id} have different numeric limits"
    return f"{link.source_req_id} relates to {link.target_req_id}"


def _plain_relationship_sentence(link: TraceLink) -> str:
    """Return a plain-English sentence describing a link with no internal names or scores."""
    src = link.source_req_id
    tgt = link.target_req_id
    if link.link_type == "conflicts_with":
        return f"{src} and {tgt} contradict each other: both cannot be met as written."
    if link.link_type == "duplicate_of":
        desc = str(link.description or "")
        if desc.startswith("Exact duplicate"):
            return f"{src} is the same requirement as {tgt}."
        return f"{src} has the same meaning as {tgt}."
    if link.link_type == "related_limits":
        return f"{src} and {tgt} set different limits for the same behaviour. Confirm the intended value."
    return f"{src} relates to {tgt}."


def _paginate(items: List[Any], page: int, per_page: int) -> Dict[str, Any]:
    """Slice items for pagination and return page metadata."""
    total = len(items)
    total_pages = max(1, math.ceil(total / per_page)) if per_page > 0 else 1
    current_page = max(1, min(page, total_pages))
    start = (current_page - 1) * per_page
    end = start + per_page
    return {
        "items": items[start:end],
        "page": current_page,
        "per_page": per_page,
        "total": total,
        "total_pages": total_pages,
        "has_prev": current_page > 1,
        "has_next": current_page < total_pages,
        "prev_page": current_page - 1,
        "next_page": current_page + 1,
    }


def _short_dep_type(dtype: str) -> str:
    mapping = {
        "mandatory": "must come first",
        "data": "uses data",
        "functional": "uses result",
        "technical": "uses component",
        "optional": "optional",
    }
    return mapping.get((dtype or "").lower(), "must come first")


def _plain_link_type_label(dtype: str) -> str:
    mapping = {
        "mandatory": "Must come first",
        "data": "Uses data from",
        "functional": "Uses the result of",
        "technical": "Relies on a component of",
        "optional": "Optional",
    }
    return mapping.get((dtype or "").lower(), "Must come first")


def _plain_dependency_sentence(dep: Dict[str, Any], is_direct: bool = True) -> str:
    """Format a dependency into a grammatical, direction-accurate plain sentence (Part 6b)."""
    src = dep.get("source_id", "")
    tgt = dep.get("target_id", "")
    dtype = (dep.get("type") or "mandatory").lower()
    ev_s = (dep.get("evidence_source") or "").strip().strip("'\"")
    ev_t = (dep.get("evidence_target") or "").strip().strip("'\"")
    raw_ev = (dep.get("evidence") or "").strip()

    if dtype == "data":
        data_phrase = ev_s or raw_ev or "shared data"
        if "consumes " in data_phrase:
            import re as _re
            m = _re.search(r"consumes '([^']+)'", data_phrase)
            if m:
                data_phrase = m.group(1)
        return f"{src} depends on {tgt} (uses data from it): {src} needs {data_phrase} that {tgt} produces."
    if dtype == "functional":
        return f"{src} depends on {tgt} (uses the result of it): {src} uses the result that {tgt} provides."
    if dtype == "technical":
        comp = ev_s or raw_ev or "a shared component"
        return f"{src} depends on {tgt} (relies on a component of it): {src} relies on {comp} that {tgt} provides."
    if dtype == "optional":
        return f"{src} depends on {tgt} (optional): {src} can use {tgt} if it is available."

    # mandatory ("must come first"): tgt must be completed before src
    reason = ev_s or raw_ev or f"{tgt} is required"
    if "->" in reason:
        reason = reason.split("->", 1)[0].strip().strip("'\"")
    return f"{src} depends on {tgt} (must come first): {tgt} must be completed before {src} can happen ({reason})."


def _format_cell_methods(dep: Dict[str, Any]) -> str:
    """Plain-language sentence for matrix tooltip and click panel (no internal detector names)."""
    return _plain_dependency_sentence(dep, is_direct=True)


def build_nxn_matrix(
    active_req_ids: List[str],
    direct_deps: List[Dict[str, Any]],
    transitive_deps: List[Dict[str, Any]],
    evaluated: bool = True,
) -> Dict[str, Any]:
    """Build a directed n-by-n dependency matrix for all active requirements in order.

    Rows = requirement being implemented (source_id).
    Columns = requirement it depends on (target_id).
    Cells: '1' (direct dependency), '0' (evaluated, none), 'Not evaluated' (no ok detector), '-' (diagonal).
    """
    n = len(active_req_ids)
    idx_map = {req_id: i for i, req_id in enumerate(active_req_ids)}
    pair_map: Dict[Tuple[int, int], Tuple[str, str, str, str]] = {}

    for dep in direct_deps:
        src, tgt = dep.get("source_id", ""), dep.get("target_id", "")
        if src in idx_map and tgt in idx_map and src != tgt:
            i, j = idx_map[src], idx_map[tgt]
            dtype = dep.get("type", "mandatory")
            ev = dep.get("evidence", "")
            sentence = _format_cell_methods(dep)
            pair_map[(i, j)] = ("1", dtype, sentence, ev)

    use_canvas = n > 60
    rows: List[Dict[str, Any]] = []
    canvas_direct: List[List[int]] = []
    canvas_indirect: List[List[int]] = []
    canvas_types: List[str] = []
    canvas_evidences: List[str] = []
    type_idx: Dict[str, int] = {}
    ev_idx: Dict[str, int] = {}

    if not evaluated:
        if not use_canvas:
            for req_id in active_req_ids:
                i = idx_map[req_id]
                cells: List[Optional[Tuple[str, str, str]]] = []
                for j in range(n):
                    if i == j:
                        cells.append(("DIAG", "", ""))
                    else:
                        cells.append(("NE", "not_evaluated", "Not evaluated: no dependency detector succeeded."))
                rows.append({"req_id": req_id, "cells": cells})
    elif use_canvas:
        for (i, j), (code, dtype, sentence, ev) in pair_map.items():
            ti = type_idx.setdefault(dtype, len(canvas_types))
            if ti == len(canvas_types):
                canvas_types.append(dtype)
            ei = ev_idx.setdefault(sentence, len(canvas_evidences))
            if ei == len(canvas_evidences):
                canvas_evidences.append(sentence)
            canvas_direct.append([i, j, ti, ei])
    else:
        for i, req_id in enumerate(active_req_ids):
            cells = []
            for j in range(n):
                if i == j:
                    cells.append(("DIAG", "", ""))
                else:
                    entry = pair_map.get((i, j))
                    if entry:
                        cells.append((entry[0], entry[1], entry[2]))
                    else:
                        cells.append(("0", "none", f"{req_id} has no direct dependency on {active_req_ids[j]}."))
            rows.append({"req_id": req_id, "cells": cells})

    return {
        "n": n,
        "ids": active_req_ids,
        "rows": rows,
        "canvas_direct": canvas_direct,
        "canvas_indirect": canvas_indirect,
        "canvas_types": canvas_types,
        "canvas_evidences": canvas_evidences,
        "use_canvas": use_canvas,
        "compact": n > 40,
        "evaluated": evaluated,
    }


def compute_traceability_metrics(
    project_id: int,
    link_type_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    selected_map_req: Optional[str] = None,
    links_page: int = 1,
    matrix_page: int = 1,
    links_per_page: int = 20,
    matrix_per_page: int = 25,
    impact_req: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute dependency-based traceability matrix, closure, cycles, impact query, and summary cards."""
    search_term = (search_query or "").strip().lower()
    dep_type_filter = (link_type_filter or "all").strip().lower()

    db = SessionLocal()
    try:
        active_req_map = _get_project_requirement_map(db, project_id, include_inactive=False)
        active_req_ids = list(active_req_map.keys())
        active_id_set = set(active_req_ids)

        split_parent_records: Dict[str, Dict[str, Any]] = {}
        stored_deps: Dict[str, Any] = {}
        total_reqs_in_analysis = len(active_req_ids)

        latest_analysis = db.scalars(
            select(Analysis)
            .where(Analysis.project_id == project_id)
            .order_by(Analysis.id.desc())
        ).first()
        if latest_analysis and getattr(latest_analysis, "summary_stats_json", None):
            try:
                stats = json.loads(latest_analysis.summary_stats_json)
                stored_deps = stats.get("dependencies") or {}
                for sp in stats.get("split_parents", []) or []:
                    p_id = sp.get("id") or sp.get("parent_req_id")
                    if p_id:
                        p_id_str = str(p_id)
                        children = [str(c) for c in (sp.get("parts", sp.get("child_ids", [])) or [])]
                        split_parent_records[p_id_str] = {
                            "text": str(sp.get("original_text", "") or ""),
                            "children": children,
                        }
            except Exception:
                pass
        if latest_analysis:
            total_reqs_in_analysis = len(latest_analysis.requirements)

        detector_runs: List[Dict[str, Any]] = []
        if stored_deps and isinstance(stored_deps, dict) and "direct" in stored_deps:
            evaluated = bool(stored_deps.get("evaluated", True))
            detector_runs = list(stored_deps.get("detector_runs") or [])
            raw_direct = stored_deps.get("direct") or []
            direct_deps = [
                d for d in raw_direct
                if d.get("source_id") in active_id_set and d.get("target_id") in active_id_set
            ]
            if not evaluated:
                transitive_deps = []
                cycles = []
            elif len(active_req_ids) == total_reqs_in_analysis and "transitive" in stored_deps and "cycles" in stored_deps:
                transitive_deps = stored_deps.get("transitive") or []
                cycles = stored_deps.get("cycles") or []
            else:
                transitive_deps = compute_transitive_closure(active_req_ids, direct_deps)
                cycles = detect_circular_dependencies(active_req_ids, direct_deps)
        elif active_req_ids:
            req_records = [
                RequirementRecord(
                    id=rid,
                    text=active_req_map[rid].text,
                    normalized_text=active_req_map[rid].normalized_text,
                    parse=None,
                )
                for rid in active_req_ids
            ]
            _, dep_res = run_dependency_detectors(req_records)
            evaluated = bool(dep_res["evaluated"])
            direct_deps = dep_res["direct_dependencies"]
            transitive_deps = dep_res["transitive_dependencies"]
            cycles = dep_res["cycles"]
            detector_runs = dep_res["detector_runs"]
        else:
            evaluated = False
            direct_deps = []
            transitive_deps = []
            cycles = []
            detector_runs = []

        dependency_notice = (
            ""
            if (evaluated or not active_req_ids)
            else "Dependencies were not evaluated because no enabled dependency detector succeeded."
        )

        cycle_req_ids: Set[str] = set()
        for cyc in cycles:
            cycle_req_ids.update(cyc.get("nodes", []))

        direct_by_src: Dict[str, List[Dict[str, Any]]] = {}
        direct_by_tgt: Dict[str, List[Dict[str, Any]]] = {}
        for d in direct_deps:
            direct_by_src.setdefault(d["source_id"], []).append(d)
            direct_by_tgt.setdefault(d["target_id"], []).append(d)

        indirect_by_src: Dict[str, List[Dict[str, Any]]] = {}
        indirect_by_tgt: Dict[str, List[Dict[str, Any]]] = {}
        for t in transitive_deps:
            indirect_by_src.setdefault(t["source_id"], []).append(t)
            indirect_by_tgt.setdefault(t["target_id"], []).append(t)

        with_direct_dep_ids = {d["source_id"] for d in direct_deps if d.get("source_id") in active_id_set}
        with_any_dep_ids = with_direct_dep_ids | {t["source_id"] for t in transitive_deps if t.get("source_id") in active_id_set}
        needed_by_any_ids = {d["target_id"] for d in direct_deps if d.get("target_id") in active_id_set}
        independent_ids = sorted(active_id_set - with_any_dep_ids - needed_by_any_ids)
        no_dep_ids = sorted(active_id_set - with_any_dep_ids)
        starting_requirements_count = len(active_id_set - with_direct_dep_ids)

        downstream_counts: Dict[str, int] = {}
        for rid in active_req_ids:
            ds_set = {d["source_id"] for d in direct_by_tgt.get(rid, [])} | {t["source_id"] for t in indirect_by_tgt.get(rid, [])}
            downstream_counts[rid] = len(ds_set)
        max_downstream = max(downstream_counts.values(), default=0)
        biggest_bottlenecks = [
            f"{rid} ({cnt})"
            for rid, cnt in sorted(downstream_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if cnt > 0
        ][:3]

        plain_links: List[Dict[str, Any]] = []
        for idx, d in enumerate(direct_deps, start=1):
            src, tgt = d["source_id"], d["target_id"]
            dtype = d.get("type", "mandatory")
            ev = d.get("evidence", "")
            sentence = f"{src} depends on {tgt} ({dtype}: {ev})." if ev else f"{src} depends on {tgt} ({dtype})."
            plain_links.append({
                "id": idx,
                "sentence": sentence,
                "source_req_id": src,
                "target_req_id": tgt,
                "type": dtype,
                "rule_id": d.get("rule_id", ""),
                "evidence": ev,
                "direct": True,
            })

        links_pagination = _paginate(plain_links, links_page, links_per_page)

        from quality_scorer import match_requirement_search

        matrix_rows: List[Dict[str, Any]] = []
        for req_id, req in active_req_map.items():
            d_list = direct_by_src.get(req_id, [])
            t_list = indirect_by_src.get(req_id, [])
            needed_by_ids = [d["source_id"] for d in direct_by_tgt.get(req_id, [])]

            if dep_type_filter not in ("", "all"):
                if dep_type_filter == "direct":
                    if not d_list:
                        continue
                elif dep_type_filter == "indirect":
                    if not t_list:
                        continue
                elif dep_type_filter == "independent":
                    if d_list or needed_by_ids:
                        continue
                elif dep_type_filter == "unlinked":
                    if d_list or t_list:
                        continue
                elif dep_type_filter == "circular":
                    if req_id not in cycle_req_ids:
                        continue
                else:
                    if not any(d.get("type") == dep_type_filter for d in d_list):
                        continue

            if search_query and not match_requirement_search(req_id, req.text, search_query):
                continue

            ds_count = downstream_counts.get(req_id, 0)
            if ds_count >= 3:
                impact_level = "High"
            elif ds_count >= 1:
                impact_level = "Medium"
            else:
                impact_level = "Low"
            from requirement_classifier import classify_requirement
            raw_cat = classify_requirement(req.text)
            req_type_label = "Functional" if raw_cat == "Functional" else "Non-functional"
            if d_list:
                link_reason = _plain_dependency_sentence(d_list[0], is_direct=True)
            elif needed_by_ids:
                link_reason = f"Needed by {', '.join(needed_by_ids[:3])}" + ("..." if len(needed_by_ids) > 3 else "")
            else:
                link_reason = "Independent requirement"

            has_prereqs = bool(d_list)
            is_needed = bool(needed_by_ids)
            if req_id in cycle_req_ids:
                row_status = "Circular"
            elif has_prereqs and is_needed:
                row_status = "Has prerequisites and needed by others"
            elif has_prereqs:
                row_status = "Has prerequisites"
            elif is_needed:
                row_status = "Needed by others"
            else:
                row_status = "Independent"

            matrix_rows.append({
                "req_id": req_id,
                "short_text": _shorten(req.text, 100),
                "full_text": req.text,
                "req_type": req_type_label,
                "source": _format_source(req),
                "blocked_by": ", ".join(d["target_id"] for d in d_list) if d_list else "No prerequisites",
                "impacts": ", ".join(needed_by_ids) if needed_by_ids else "No downstream requirements",
                "impact_level": impact_level,
                "link_reason": link_reason,
                "direct_targets": [
                    f"{d['target_id']} ({_short_dep_type(d.get('type', 'mandatory'))})" for d in d_list
                ],
                "needed_by_ids": needed_by_ids,
                "needed_by_text": (
                    f"{len(needed_by_ids)}: {', '.join(needed_by_ids)}"
                    if needed_by_ids
                    else "Not needed by others"
                ),
                "indirect_targets": [
                    f"{t['target_id']}" for t in t_list
                ],
                "in_cycle": req_id in cycle_req_ids,
                "status": row_status,
            })

        matrix_pagination = _paginate(matrix_rows, matrix_page, matrix_per_page)
        nxn_matrix = build_nxn_matrix(
            active_req_ids, direct_deps, transitive_deps, evaluated=evaluated
        )

        selected_impact = (impact_req or "").strip()
        if selected_impact and selected_impact not in active_id_set:
            selected_impact = ""
        if not selected_impact and active_req_ids:
            selected_impact = active_req_ids[0]
        impact_result = (
            compute_impact_query(selected_impact, direct_deps, transitive_deps)
            if selected_impact
            else {"direct": [], "indirect": []}
        )
        for item in impact_result.get("indirect", []):
            raw_path = str(item.get("path") or "")
            parts = [p.strip() for p in raw_path.replace("->", "→").split("→") if p.strip()]
            item["via"] = parts[1] if len(parts) >= 3 else (parts[-1] if parts else selected_impact)

        with_source_count = sum(
            1 for r in active_req_map.values() if r.source_file or r.source_line is not None
        )

        # 6b: Click-card lookup for 1 cells
        cell_details: Dict[str, Dict[str, str]] = {}
        for d in direct_deps:
            src, tgt = d.get("source_id", ""), d.get("target_id", "")
            if src in active_req_map and tgt in active_req_map:
                cell_details[f"{src}->{tgt}"] = {
                    "source_id": src,
                    "target_id": tgt,
                    "link_type": _plain_link_type_label(d.get("type", "mandatory")),
                    "reason": _plain_dependency_sentence(d, is_direct=True),
                    "source_quote": active_req_map[src].text,
                    "target_quote": active_req_map[tgt].text,
                }

        # 6d: Build order waves (topological layers)
        prereqs_map: Dict[str, Set[str]] = {rid: set() for rid in active_req_ids}
        for d in direct_deps:
            s_id, t_id = d.get("source_id", ""), d.get("target_id", "")
            if s_id in prereqs_map and t_id in prereqs_map and s_id != t_id:
                prereqs_map[s_id].add(t_id)
        placed: Set[str] = set()
        build_waves: List[Dict[str, Any]] = []
        remaining = list(active_req_ids)
        wave_num = 1
        while remaining:
            ready = [rid for rid in remaining if prereqs_map[rid].issubset(placed)]
            if not ready:
                build_waves.append({
                    "wave": wave_num,
                    "label": "Needs circular review",
                    "items": [{"id": rid, "text": _shorten(active_req_map[rid].text, 85)} for rid in remaining],
                })
                break
            label = f"Wave {wave_num}" + (" (no prerequisites)" if wave_num == 1 else "")
            build_waves.append({
                "wave": wave_num,
                "label": label,
                "items": [{"id": rid, "text": _shorten(active_req_map[rid].text, 85)} for rid in ready],
            })
            placed.update(ready)
            remaining = [rid for rid in remaining if rid not in placed]
            wave_num += 1

        return {
            "total_requirements": len(active_req_map),
            "starting_requirements_count": starting_requirements_count,
            "independent_requirements_count": len(independent_ids),
            "biggest_bottlenecks": biggest_bottlenecks,
            "max_downstream": max_downstream,
            "with_direct_dependency_count": len(with_direct_dep_ids),
            "no_dependency_count": len(no_dep_ids),
            "circular_dependencies_count": len(cycles),
            "direct_dependencies_count": len(direct_deps),
            "indirect_dependencies_count": len(transitive_deps),
            "with_source_count": with_source_count,
            "cycles": cycles,
            "cycle_req_ids": sorted(cycle_req_ids),
            "direct_dependencies": direct_deps,
            "transitive_dependencies": transitive_deps,
            "selected_impact_req": selected_impact,
            "impact_result": impact_result,
            "active_req_ids": active_req_ids,
            "plain_links": plain_links,
            "paged_plain_links": links_pagination["items"],
            "links_pagination": links_pagination,
            "matrix_rows": matrix_rows,
            "paged_matrix_rows": matrix_pagination["items"],
            "matrix_pagination": matrix_pagination,
            "nxn_matrix": nxn_matrix,
            "cell_details": cell_details,
            "build_waves": build_waves,
            "dependency_evaluated": evaluated,
            "dependency_notice": dependency_notice,
            "detector_runs": detector_runs,
        }
    finally:
        db.close()
