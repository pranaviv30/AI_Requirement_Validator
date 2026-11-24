"""Traceability matrix service for ReqVerify."""

import csv
import io
from typing import Any, Dict, List, Optional
from sqlalchemy import select

from database import Project, Requirement, SessionLocal, TraceLink


VALID_LINK_TYPES = {
    "duplicate_of",
    "conflicts_with",
    "derived_from",
    "tested_by",
    "rewritten_from",
}


def create_trace_link(
    project_id: int,
    source_req_id: str,
    target_req_id: str,
    link_type: str,
    description: str = "",
) -> Dict[str, Any]:
    """Create a directional trace link between two artifacts or requirements."""
    source_req_id = source_req_id.strip()
    target_req_id = target_req_id.strip()
    link_type = link_type.strip().lower()

    if link_type not in VALID_LINK_TYPES:
        return {"success": False, "error": f"Invalid link type '{link_type}'. Allowed: {', '.join(VALID_LINK_TYPES)}"}

    if not source_req_id or not target_req_id:
        return {"success": False, "error": "Both source and target requirement IDs are required."}

    db = SessionLocal()
    try:
        # Check for existing duplicate link
        stmt = select(TraceLink).where(
            TraceLink.project_id == project_id,
            TraceLink.source_req_id == source_req_id,
            TraceLink.target_req_id == target_req_id,
            TraceLink.link_type == link_type,
        )
        existing = db.scalars(stmt).first()
        if existing:
            return {"success": True, "link_id": existing.id, "message": "Link already exists."}

        link = TraceLink(
            project_id=project_id,
            source_req_id=source_req_id,
            target_req_id=target_req_id,
            link_type=link_type,
            description=description,
            status="active",
        )
        db.add(link)
        db.commit()
        db.refresh(link)
        return {"success": True, "link_id": link.id, "message": "Link created successfully."}
    finally:
        db.close()


def delete_trace_link(link_id: int) -> bool:
    """Delete a trace link by ID."""
    db = SessionLocal()
    try:
        stmt = select(TraceLink).where(TraceLink.id == link_id)
        link = db.scalars(stmt).first()
        if link:
            db.delete(link)
            db.commit()
            return True
        return False
    finally:
        db.close()


def get_project_trace_links(project_id: int) -> List[Dict[str, Any]]:
    """Retrieve all trace links for a project."""
    db = SessionLocal()
    try:
        stmt = select(TraceLink).where(TraceLink.project_id == project_id).order_by(TraceLink.source_req_id)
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


def compute_traceability_metrics(
    project_id: int,
    known_requirement_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute verification coverage, untested requirements, and dangling link warnings."""
    links = get_project_trace_links(project_id)

    if known_requirement_ids is None:
        db = SessionLocal()
        try:
            # Gather all requirement IDs known in this project's latest analysis
            proj = db.get(Project, project_id)
            if proj and proj.analyses:
                latest_analysis = proj.analyses[0]
                known_requirement_ids = [r.req_id for r in latest_analysis.requirements]
            else:
                known_requirement_ids = []
        finally:
            db.close()

    known_set = set(known_requirement_ids or [])
    total_reqs = len(known_set)

    tested_req_ids = set()
    orphan_links = []
    links_by_type: Dict[str, int] = {lt: 0 for lt in VALID_LINK_TYPES}

    for link in links:
        l_type = link["link_type"]
        if l_type in links_by_type:
            links_by_type[l_type] += 1

        src = link["source_req_id"]
        tgt = link["target_req_id"]

        if l_type == "tested_by":
            tested_req_ids.add(src)

        # Check if source or target is an orphan (if known_set is populated)
        if known_set and (src not in known_set and not src.startswith("TC-")):
            orphan_links.append(link)

    untested_req_ids = sorted(list(known_set - tested_req_ids))
    coverage_pct = round((len(tested_req_ids) / total_reqs * 100), 1) if total_reqs > 0 else 0.0

    return {
        "total_requirements": total_reqs,
        "total_links": len(links),
        "tested_requirements_count": len(tested_req_ids),
        "untested_requirements_count": len(untested_req_ids),
        "untested_requirements": untested_req_ids,
        "coverage_pct": coverage_pct,
        "orphan_links": orphan_links,
        "links_by_type": links_by_type,
        "links": links,
    }


def export_traceability_csv(project_id: int) -> str:
    """Generate CSV string of all trace links for download."""
    links = get_project_trace_links(project_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Source ID", "Link Type", "Target ID", "Description", "Status", "Created At"])
    for link in links:
        writer.writerow([
            link["source_req_id"],
            link["link_type"],
            link["target_req_id"],
            link["description"],
            link["status"],
            link["created_at"],
        ])
    return output.getvalue()
