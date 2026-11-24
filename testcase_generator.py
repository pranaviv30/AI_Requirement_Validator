"""Automated BDD test case and boundary value generation for requirements."""

import csv
import io
import json
import re
from typing import Any, Dict, List, Optional
from sqlalchemy import select

from database import Project, Requirement, SessionLocal, TestCase, TraceLink
from nlp_preprocessing import preprocess_requirement


def _extract_boundary_values(text: str) -> List[Dict[str, Any]]:
    """Extract numeric constraints and compute boundary equivalence partitions (X-1, X, X+1)."""
    boundaries = []
    # Pattern for numbers with optional units
    pattern = re.compile(
        r"\b(?P<val>\d+(?:\.\d+)?)\s*(?:[a-z_\-]+\s+){0,3}(?P<unit>seconds?|ms|milliseconds?|days?|hours?|users?|%|percent|mb|gb|items?|attempts?)\b",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        val_str = match.group("val")
        unit = match.group("unit")
        try:
            if "." in val_str:
                val = float(val_str)
                delta = 0.1
                boundaries.append({
                    "parameter": unit,
                    "target_value": val_str,
                    "unit": unit,
                    "partitions": {
                        "below_boundary": f"{round(val - delta, 2)} {unit}",
                        "at_boundary": f"{val_str} {unit}",
                        "above_boundary": f"{round(val + delta, 2)} {unit}",
                    },
                })
            else:
                val = int(val_str)
                boundaries.append({
                    "parameter": unit,
                    "target_value": val_str,
                    "unit": unit,
                    "partitions": {
                        "below_boundary": f"{val - 1} {unit}",
                        "at_boundary": f"{val} {unit}",
                        "above_boundary": f"{val + 1} {unit}",
                    },
                })
        except Exception:
            continue
    return boundaries


def generate_test_case_for_requirement(
    req_id_str: str,
    text: str,
    category: str = "Functional",
) -> Dict[str, Any]:
    """Generate a BDD Given/When/Then draft test case with boundary values."""
    parsed = preprocess_requirement(text)
    actor = parsed.subjects[0] if parsed.subjects else "the user"
    action = parsed.actions[0] if parsed.actions else "interact with the system"
    target = parsed.objects[0] if parsed.objects else "the target feature"

    boundaries = _extract_boundary_values(text)

    # Derive Given / When / Then
    if category.casefold() in {"security", "authentication"}:
        given = f"Given an active session and valid credentials for {actor}"
        when = f"When {actor} attempts to {action} {target}"
        then = f"Then the system must enforce authorization policy and securely log the outcome"
    elif category.casefold() in {"performance", "scalability"}:
        given = f"Given the system operating under nominal load conditions"
        when = f"When {actor} executes {action} on {target}"
        then = f"Then the response time and throughput shall remain within the specified operational threshold"
    else:
        given = f"Given the system is in an initialized state and {actor} is logged in"
        when = f"When {actor} initiates the action to {action} {target}"
        then = f"Then the system shall successfully process the input and display the expected confirmation"

    title = f"Verify that {actor} can {action} {target}"

    return {
        "req_id": req_id_str,
        "title": title[:200],
        "given_clause": given,
        "when_clause": when,
        "then_clause": then,
        "boundary_values": boundaries,
        "status": "DRAFT",
    }


def generate_and_save_test_cases(analysis_id: int, project_id: int) -> List[Dict[str, Any]]:
    """Generate draft test cases for all requirements in an analysis and persist them."""
    db = SessionLocal()
    try:
        stmt = select(Requirement).where(Requirement.analysis_id == analysis_id).order_by(Requirement.id)
        requirements = db.scalars(stmt).all()

        created_cases = []
        for req in requirements:
            # Check if test cases already exist for this requirement
            existing_stmt = select(TestCase).where(TestCase.requirement_id == req.id)
            if db.scalars(existing_stmt).first():
                continue

            tc_data = generate_test_case_for_requirement(
                req.req_id,
                req.text,
                req.category or "Functional",
            )

            tc = TestCase(
                requirement_id=req.id,
                title=tc_data["title"],
                given_clause=tc_data["given_clause"],
                when_clause=tc_data["when_clause"],
                then_clause=tc_data["then_clause"],
                boundary_values_json=json.dumps(tc_data["boundary_values"]),
                status="DRAFT",
            )
            db.add(tc)
            db.flush()

            # Automatically establish trace link: Requirement tested_by Test Case
            tc_code = f"TC-{req.req_id.split('-')[-1]}"
            trace_stmt = select(TraceLink).where(
                TraceLink.project_id == project_id,
                TraceLink.source_req_id == req.req_id,
                TraceLink.target_req_id == tc_code,
                TraceLink.link_type == "tested_by",
            )
            if not db.scalars(trace_stmt).first():
                trace = TraceLink(
                    project_id=project_id,
                    source_req_id=req.req_id,
                    target_req_id=tc_code,
                    link_type="tested_by",
                    description=f"Generated draft test case: {tc.title}",
                    status="active",
                )
                db.add(trace)

            created_cases.append({
                "id": tc.id,
                "req_id": req.req_id,
                "title": tc.title,
                "given": tc.given_clause,
                "when": tc.when_clause,
                "then": tc.then_clause,
                "status": tc.status,
                "boundaries": tc_data["boundary_values"],
            })

        db.commit()
        return created_cases
    finally:
        db.close()


def get_project_test_cases(project_id: int) -> List[Dict[str, Any]]:
    """Retrieve all test cases for a project."""
    db = SessionLocal()
    try:
        stmt = (
            select(TestCase, Requirement)
            .join(Requirement, TestCase.requirement_id == Requirement.id)
            .join(Project, Requirement.analysis_id == Project.id)  # or via analysis
        )
        # More direct: join Requirement -> Analysis -> Project
        from database import Analysis
        stmt = (
            select(TestCase, Requirement)
            .join(Requirement, TestCase.requirement_id == Requirement.id)
            .join(Analysis, Requirement.analysis_id == Analysis.id)
            .where(Analysis.project_id == project_id)
            .order_by(Requirement.id, TestCase.id)
        )
        results = db.execute(stmt).all()
        cases = []
        for tc, req in results:
            boundaries = []
            if tc.boundary_values_json:
                try:
                    boundaries = json.loads(tc.boundary_values_json)
                except Exception:
                    pass
            cases.append({
                "id": tc.id,
                "req_id": req.req_id,
                "req_text": req.text,
                "category": req.category,
                "title": tc.title,
                "given_clause": tc.given_clause,
                "when_clause": tc.when_clause,
                "then_clause": tc.then_clause,
                "boundary_values": boundaries,
                "status": tc.status,
                "created_at": tc.created_at.strftime("%Y-%m-%d %H:%M") if tc.created_at else "",
            })
        return cases
    finally:
        db.close()


def export_test_cases_csv(project_id: int) -> str:
    """Generate CSV string of all test cases for download."""
    cases = get_project_test_cases(project_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Test Case ID", "Requirement ID", "Requirement Text", "Title", "Given", "When", "Then", "Status", "Boundaries"])
    for tc in cases:
        b_str = "; ".join(
            f"{b.get('parameter')}: {b.get('partitions', {})}"
            for b in tc.get("boundary_values", [])
        )
        writer.writerow([
            f"TC-{tc['id']:04d}",
            tc["req_id"],
            tc["req_text"],
            tc["title"],
            tc["given_clause"],
            tc["when_clause"],
            tc["then_clause"],
            tc["status"],
            b_str,
        ])
    return output.getvalue()
