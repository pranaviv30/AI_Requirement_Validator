"""Build client-readable Word (.docx) and HTML preview requirements reports."""

from collections import Counter
from dataclasses import asdict
from datetime import datetime
import io
import logging
from typing import Any, Dict, List, Optional

from conflict_detector import detailed_conflict_detection
from duplicate_detector import duplicate_detection
from improvement_generator import generate_suggestions
from quality_scorer import plain_classification, plain_issue_meta, plain_issue_text, score_breakdown
from requirement_classifier import classify_requirement
from requirement_validator import validate_requirement_detailed

LOGGER = logging.getLogger(__name__)


def build_report(requirements, semantic_matches=None):
    records = []
    for index, text in enumerate(requirements, start=1):
        records.append({
            "id": f"REQ-{index:03}",
            "text": text,
            "category": classify_requirement(text),
            "issues": validate_requirement_detailed(text),
        })
    return {
        "requirements": records,
        "exact_duplicates": [
            {"first_id": first, "second_id": second}
            for first, second in duplicate_detection(requirements)
        ],
        "semantic_duplicates": [
            asdict(match)
            if hasattr(match, "__dataclass_fields__")
            else match
            for match in (semantic_matches or [])
        ],
        "conflicts": [
            asdict(conflict)
            for conflict in detailed_conflict_detection(requirements)
        ],
        "score": score_breakdown(requirements),
    }


def _plain_status(req: Dict[str, Any]) -> str:
    issues = req.get("issues") or []
    raw_status = str(req.get("status") or "")
    if not issues:
        return "Compliant / Clear"
    if raw_status in {
        "Critical / Major Revisions",
        "Needs rewrite",
        "Needs decision",
        "Needs rewriting",
    }:
        return "Critical / Major Revisions"
    return "Minor Improvements"


def _dependency_report_sentence(dep: Dict[str, Any]) -> str:
    src = dep.get("source_id", "")
    tgt = dep.get("target_id", "")
    dtype = (dep.get("type") or "mandatory").lower()
    if dtype == "data":
        return f"{src} uses data created by {tgt}."
    if dtype == "functional":
        return f"{src} uses the result of {tgt}."
    if dtype == "technical":
        return f"{src} relies on a component provided by {tgt}."
    if dtype == "optional":
        return f"{src} can use {tgt} if it is available."
    return f"{src} must be completed after {tgt}."


def build_report_context(
    analysis_data: Optional[Dict[str, Any]],
    project_name: str = "ReqVerify Project",
    traceability_metrics: Optional[Dict[str, Any]] = None,
    rewrite_suggestions: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build identical plain-language 9-section data for both DOCX and print preview."""
    data = analysis_data or {}
    reqs = list(data.get("requirements") or [])
    score_info = data.get("score") or {}
    overall_score = score_info.get("batch_score", score_info.get("final_score", 0))
    date_str = datetime.now().strftime("%Y-%m-%d")

    clear_count = 0
    minor_count = 0
    rewrite_count = 0
    issue_req_counts: Counter = Counter()
    review_rows: List[Dict[str, str]] = []
    detailed_blocks: List[Dict[str, Any]] = []

    for r in reqs:
        rid = r.get("id", "")
        rtext = r.get("text", "")
        issues = r.get("issues") or []
        status = _plain_status(r)
        if status == "Compliant / Clear":
            clear_count += 1
        elif status == "Critical / Major Revisions":
            rewrite_count += 1
        else:
            minor_count += 1

        plain_issues = [plain_issue_text(i) for i in issues]
        for pi in set(plain_issues):
            issue_req_counts[pi] += 1

        issue_lines: List[str] = []
        evidence_items: List[str] = []
        for i in issues:
            meta = plain_issue_meta(i)
            words_part = f" Evidence: {meta['words']}." if meta["words"] else ""
            issue_lines.append(f"{meta['title']} ({meta['importance']}).{words_part} {meta['sentence']}")
            if meta["words"]:
                evidence_items.append(f"{meta['title']} (Evidence: {meta['words']})")
            else:
                evidence_items.append(meta["title"])

        suggested_list: List[str] = []
        if issues:
            alts = (rewrite_suggestions or {}).get(rid) or generate_suggestions(rtext, issues)
            for alt in (alts or []):
                txt = alt.get("text", "") if isinstance(alt, dict) else str(alt)
                if txt:
                    suggested_list.append(txt)
        suggested = suggested_list[0] if suggested_list else ""

        review_rows.append({
            "id": rid,
            "text": rtext,
            "status": status,
            "missing": "; ".join(evidence_items) if evidence_items else "Clear. No changes suggested.",
            "rewrite": suggested,
        })
        detailed_blocks.append({
            "id": rid,
            "text": rtext,
            "classification": plain_classification(r.get("category", "")),
            "issue_lines": issue_lines,
            "suggested_list": suggested_list,
        })

    top_issues = [
        f"{msg} (affects {cnt} {'requirement' if cnt == 1 else 'requirements'})."
        for msg, cnt in issue_req_counts.most_common(5)
    ]

    groups = data.get("duplicate_groups") or {}
    same_req = list(groups.get("same_requirement") or data.get("exact_duplicates") or [])
    same_meaning = list(groups.get("same_meaning") or [])
    duplicates_list = []
    for d in same_req + same_meaning:
        f_id = d.get("first_req_id") or f"REQ-{int(d.get('first_id', 0)):03d}"
        s_id = d.get("second_req_id") or f"REQ-{int(d.get('second_id', 0)):03d}"
        duplicates_list.append({
            "first_id": f_id,
            "second_id": s_id,
            "first_text": d.get("first_text", ""),
            "second_text": d.get("second_text", ""),
            "sentence": f"{f_id} and {s_id} say the same thing.",
        })

    raw_conflicts = list(data.get("conflicts") or [])
    conflicts_list = []
    for c in raw_conflicts:
        f_id = c.get("first_req_id") or f"REQ-{int(c.get('first_id', 0)):03d}"
        s_id = c.get("second_req_id") or f"REQ-{int(c.get('second_id', 0)):03d}"
        conflicts_list.append({
            "first_id": f_id,
            "second_id": s_id,
            "first_text": c.get("first_text", ""),
            "second_text": c.get("second_text", ""),
            "sentence": f"{f_id} and {s_id}: {c.get('explanation', 'both cannot be met as written.')}",
        })

    raw_diff_limits = list(
        groups.get("different_limits")
        or (data.get("conflict_meta") or {}).get("related_different_limits")
        or []
    )
    diff_limits_list = []
    for dl in raw_diff_limits:
        f_id = dl.get("first_req_id") or f"REQ-{int(dl.get('first_id', 0)):03d}"
        s_id = dl.get("second_req_id") or f"REQ-{int(dl.get('second_id', 0)):03d}"
        diff_limits_list.append(
            f"{f_id} and {s_id}: {dl.get('evidence', '')}".strip(": ")
        )

    from traceability_service import _plain_dependency_sentence, _plain_link_type_label
    deps_info = data.get("dependencies") or {}
    direct_deps = list((traceability_metrics or {}).get("direct_dependencies") or deps_info.get("direct") or [])
    transitive_deps = list((traceability_metrics or {}).get("transitive_dependencies") or deps_info.get("transitive") or [])
    dep_rows = [
        {
            "source_id": d.get("source_id", ""),
            "target_id": d.get("target_id", ""),
            "type_label": _plain_link_type_label(d.get("type", "mandatory")),
            "reason": _plain_dependency_sentence(d, is_direct=True),
        }
        for d in direct_deps
    ]
    dep_sentences = [r["reason"] for r in dep_rows]

    impact_counts: Counter = Counter()
    seen_affected: Dict[str, set] = {}
    for d in direct_deps:
        seen_affected.setdefault(d.get("target_id", ""), set()).add(d.get("source_id", ""))
    for t in transitive_deps:
        seen_affected.setdefault(t.get("target_id", ""), set()).add(t.get("source_id", ""))
    for tgt, srcs in seen_affected.items():
        if tgt:
            impact_counts[tgt] = len(srcs)

    top_impact = [
        f"{rid} affects {cnt} other {'requirement' if cnt == 1 else 'requirements'}."
        for rid, cnt in impact_counts.most_common(3)
    ]
    hub_count = sum(1 for _, cnt in impact_counts.items() if cnt >= 2)

    linked_ids = set()
    for d in direct_deps:
        if d.get("source_id"):
            linked_ids.add(d.get("source_id"))
        if d.get("target_id"):
            linked_ids.add(d.get("target_id"))
    independent_reqs = [r.get("id", "") for r in reqs if r.get("id", "") and r.get("id", "") not in linked_ids]

    pairs_checked = len(reqs) * (len(reqs) - 1) // 2
    from config import DUPLICATE_SIMILARITY_DEFAULT
    meaning_threshold = float(DUPLICATE_SIMILARITY_DEFAULT or 0.85)

    dup_phrase = (
        "no duplicates"
        if not duplicates_list
        else f"{len(duplicates_list)} {'duplicate' if len(duplicates_list) == 1 else 'duplicates'}"
    )
    cnf_phrase = (
        "No contradictions"
        if not conflicts_list
        else f"{len(conflicts_list)} {'contradiction' if len(conflicts_list) == 1 else 'contradictions'}"
    )
    summary_paragraph = (
        f"Overall score: {overall_score} out of 100 across {len(reqs)} "
        f"{'requirement' if len(reqs) == 1 else 'requirements'}. "
        f"Compliant / Clear: {clear_count}; Minor Improvements: {minor_count}; "
        f"Critical / Major Revisions: {rewrite_count}. "
        f"{cnf_phrase} and {dup_phrase} were found. "
        f"{len(direct_deps)} {'dependency was' if len(direct_deps) == 1 else 'dependencies were'} identified; "
        f"{hub_count} {'requirement is' if hub_count == 1 else 'requirements are'} needed by many others."
    )

    return {
        "title": "Requirements Quality Report",
        "project_name": project_name,
        "date": date_str,
        "requirement_count": len(reqs),
        "overall_score": overall_score,
        "summary_paragraph": summary_paragraph,
        "top_issues": top_issues,
        "detailed_blocks": detailed_blocks,
        "review_rows": review_rows,
        "duplicates": duplicates_list,
        "conflicts": conflicts_list,
        "duplicates_empty_text": (
            f"No duplicates found. Checked {pairs_checked} pairs. "
            f"Meaning threshold {meaning_threshold:.2f}."
        ),
        "conflicts_empty_text": f"No contradictions found. Checked {pairs_checked} pairs.",
        "dep_rows": dep_rows,
        "dependency_sentences": dep_sentences,
        "top_impact": top_impact,
        "independent_reqs": independent_reqs,
        "footer_note": "This report was produced automatically. A person should review each suggestion before changes are made.",
    }


def _bold_header(cells, labels):
    for idx, label in enumerate(labels):
        cells[idx].text = label
        for p in cells[idx].paragraphs:
            for r in p.runs:
                r.bold = True


def report_docx(
    requirements,
    semantic_matches=None,
    rewrite_results=None,
    analysis_data=None,
    trace_links=None,
    project_name="ReqVerify Project",
    matrix_rows=None,
    traceability_metrics=None,
):
    """Create the 9-section plain-language Word (.docx) Requirements Quality Report."""
    try:
        from docx import Document
        from docx.shared import Inches, Pt
    except ImportError as exc:
        raise RuntimeError(
            "DOCX export needs python-docx. Install it in the project environment."
        ) from exc

    if not analysis_data and requirements:
        analysis_data = build_report(requirements, semantic_matches=semantic_matches)

    ctx = build_report_context(
        analysis_data,
        project_name=project_name,
        traceability_metrics=traceability_metrics,
        rewrite_suggestions=rewrite_results,
    )

    document = Document()
    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10)
    document.sections[0].top_margin = Inches(0.65)
    document.sections[0].bottom_margin = Inches(0.65)

    # 1. Title, date, project name, number of requirements analysed
    document.add_heading(ctx["title"], level=0)
    meta_p = document.add_paragraph(
        f"Project: {ctx['project_name']}   |   Date: {ctx['date']}   |   "
        f"Requirements analysed: {ctx['requirement_count']}   |   "
        f"Overall score: {ctx['overall_score']} out of 100"
    )
    meta_p.paragraph_format.space_after = Pt(6)

    # I. Executive summary & top issues to fix first
    document.add_heading("I. Executive summary", level=1)
    document.add_paragraph(ctx["summary_paragraph"])
    document.add_heading("Top issues to fix first", level=2)
    if ctx["top_issues"]:
        for item in ctx["top_issues"]:
            document.add_paragraph(item, style="List Bullet")
    else:
        document.add_paragraph("No issues were found.")

    # II. Requirement review table
    document.add_heading("II. Requirement review table", level=1)
    if ctx["review_rows"]:
        table = document.add_table(rows=1, cols=5)
        table.style = "Table Grid"
        _bold_header(table.rows[0].cells, ["ID", "Requirement", "Status", "Issues with evidence", "Suggested improvement"])
        for row in ctx["review_rows"]:
            cells = table.add_row().cells
            cells[0].text = row["id"]
            cells[1].text = row["text"]
            cells[2].text = row["status"]
            cells[3].text = row["missing"]
            cells[4].text = row["rewrite"] or "No change needed"
    else:
        document.add_paragraph("No requirements analysed.")

    # III. Duplicates and contradictions
    document.add_heading("III. Duplicates and contradictions", level=1)
    document.add_heading("Duplicates", level=2)
    if ctx["duplicates"]:
        for d in ctx["duplicates"]:
            document.add_paragraph(d["sentence"], style="List Bullet")
    else:
        document.add_paragraph(ctx["duplicates_empty_text"])
    document.add_heading("Contradictions", level=2)
    if ctx["conflicts"]:
        for c in ctx["conflicts"]:
            document.add_paragraph(c["sentence"], style="List Bullet")
    else:
        document.add_paragraph(ctx["conflicts_empty_text"])

    # IV. Dependencies and traceability
    document.add_heading("IV. Dependencies and traceability", level=1)
    if ctx["dep_rows"]:
        dtable = document.add_table(rows=1, cols=4)
        dtable.style = "Table Grid"
        _bold_header(dtable.rows[0].cells, ["Requirement", "Depends on", "Type", "Reason"])
        for drow in ctx["dep_rows"]:
            cells = dtable.add_row().cells
            cells[0].text = drow["source_id"]
            cells[1].text = drow["target_id"]
            cells[2].text = drow["type_label"]
            cells[3].text = drow["reason"]
    else:
        document.add_paragraph("None found.")
    if ctx["top_impact"]:
        document.add_heading("Bottlenecks", level=2)
        for ti in ctx["top_impact"]:
            document.add_paragraph(ti, style="List Bullet")
    document.add_heading("Independent requirements", level=2)
    if ctx["independent_reqs"]:
        document.add_paragraph(", ".join(ctx["independent_reqs"]))
    else:
        document.add_paragraph("No independent requirements found.")

    # 9. Short note at the end
    note_p = document.add_paragraph(ctx["footer_note"])
    note_p.paragraph_format.space_before = Pt(12)

    buf = io.BytesIO()
    document.save(buf)
    buf.seek(0)
    return buf.getvalue()
