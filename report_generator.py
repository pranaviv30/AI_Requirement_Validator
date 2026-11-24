"""Build client-readable Word, Excel, CSV, and JSON requirements reports."""

import csv
import io
import json
import logging
from time import perf_counter
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from conflict_detector import detailed_conflict_detection
from duplicate_detector import duplicate_detection
from quality_scorer import score_breakdown
from requirement_classifier import classify_requirement
from requirement_validator import validate_requirement_detailed
from improvement_generator import generate_suggestions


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


def report_docx(
    requirements,
    semantic_matches=None,
    rewrite_results=None,
    analysis_data=None,
    trace_links=None,
    test_cases=None,
):
    """Create the latest analysis and rule-based suggestions as a DOCX."""
    try:
        from docx import Document
        from docx.enum.text import WD_BREAK
        from docx.shared import Inches, Pt, RGBColor
    except ImportError as exc:
        raise RuntimeError(
            "DOCX export needs python-docx. Install it in the project environment."
        ) from exc

    document = Document()
    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10)
    document.sections[0].top_margin = Inches(0.65)
    document.sections[0].bottom_margin = Inches(0.65)

    document.add_heading(
        "AI-Based Software Requirements Analysis and Validation System",
        level=0,
    )
    document.add_heading("Requirements Analysis & Quality Audit Report", level=1)

    # Executive Summary Section if analysis_data or requirements exist
    score_info = None
    if analysis_data and isinstance(analysis_data, dict):
        score_info = analysis_data.get("score")
    if not score_info and requirements:
        try:
            score_info = score_breakdown(requirements)
        except Exception:
            score_info = None

    if score_info and isinstance(score_info, dict):
        exec_p = document.add_paragraph()
        exec_p.add_run("Executive Quality Summary").bold = True
        exec_p.paragraph_format.space_after = Pt(2)

        summary_table = document.add_table(rows=1, cols=4)
        summary_table.style = "Table Grid"
        hdr_cells = summary_table.rows[0].cells
        hdr_cells[0].text = "Batch Score"
        hdr_cells[1].text = "Letter Grade"
        hdr_cells[2].text = "Total Requirements"
        hdr_cells[3].text = "Total Penalties"
        for cell in hdr_cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.bold = True

        row_cells = summary_table.add_row().cells
        row_cells[0].text = f"{score_info.get('batch_score', score_info.get('final_score', 'N/A'))}/100"
        row_cells[1].text = str(score_info.get("grade", "N/A"))
        row_cells[2].text = str(len(requirements))
        row_cells[3].text = str(score_info.get("total_penalty", 0))

        # Dimension scores
        dim_scores = score_info.get("dimension_scores", {})
        if dim_scores:
            dim_p = document.add_paragraph()
            dim_p.paragraph_format.space_before = Pt(6)
            dim_p.add_run("ISO/IEC 25010 Quality Dimension Scores:").bold = True
            dim_table = document.add_table(rows=1, cols=len(dim_scores))
            dim_table.style = "Table Grid"
            d_hdr = dim_table.rows[0].cells
            for idx, (dim_name, val) in enumerate(dim_scores.items()):
                d_hdr[idx].text = dim_name.capitalize()
                for p in d_hdr[idx].paragraphs:
                    for r in p.runs:
                        r.bold = True
            d_row = dim_table.add_row().cells
            for idx, (dim_name, val) in enumerate(dim_scores.items()):
                d_row[idx].text = f"{val:.1f}%"

        document.add_paragraph().paragraph_format.space_after = Pt(8)

    # Detailed Requirements Section
    for index, text in enumerate(requirements, start=1):
        issues = validate_requirement_detailed(text)
        classification = classify_requirement(text)
        document.add_heading(f"REQ-{index:03}", level=2)

        paragraph = document.add_paragraph()
        label = paragraph.add_run("Original Requirement: ")
        label.bold = True
        paragraph.add_run(text)
        paragraph.paragraph_format.space_after = Pt(4)

        paragraph = document.add_paragraph()
        label = paragraph.add_run("Issue Specification: ")
        label.bold = True
        if issues:
            for issue_index, issue in enumerate(issues):
                if issue_index:
                    paragraph.add_run("; ")
                issue_run = paragraph.add_run(
                    f"{issue['issue_type']} ({issue['severity']})"
                )
                issue_run.bold = True
                details = []
                if issue.get("explanation"):
                    details.append(issue["explanation"])
                if issue.get("evidence"):
                    details.append(f"Evidence: {issue['evidence']}")
                if details:
                    paragraph.add_run(" - " + ". ".join(details))
        else:
            paragraph.add_run("No issues detected.")
        paragraph.paragraph_format.space_after = Pt(4)

        paragraph = document.add_paragraph()
        label = paragraph.add_run("Requirement Classification: ")
        label.bold = True
        paragraph.add_run(str(classification))
        paragraph.paragraph_format.space_after = Pt(4)

        paragraph = document.add_paragraph()
        label = paragraph.add_run("Suggested Improvement:")
        label.bold = True
        paragraph.paragraph_format.space_after = Pt(2)

        generation_error = None
        suggestions = (rewrite_results or {}).get(f"REQ-{index:03}", [])
        if issues and not suggestions:
            generation_started = perf_counter()
            try:
                suggestions = generate_suggestions(text, issues)
                if suggestions and isinstance(rewrite_results, dict):
                    rewrite_results[f"REQ-{index:03}"] = suggestions
            except RuntimeError as exc:
                LOGGER.exception(
                    "Rule-based rewrite suggestion failed while building DOCX for %r",
                    text,
                )
                generation_error = str(exc)
            LOGGER.info(
                "DOCX rewrite generation: requirement=%03d elapsed=%.3fs suggestions=%d",
                index,
                perf_counter() - generation_started,
                len(suggestions),
            )

        if suggestions:
            for suggestion in suggestions:
                item = document.add_paragraph(style="List Number")
                item.add_run(suggestion["text"])
                item.paragraph_format.space_after = Pt(2)
        elif generation_error:
            status = document.add_paragraph()
            status.add_run("Rewrite generation status: ").bold = True
            status.add_run(generation_error)
            status.paragraph_format.space_after = Pt(2)
            unavailable = document.add_paragraph(
                "No suggestion could be prepared for the detected issues."
            )
            unavailable.paragraph_format.space_after = Pt(8)
        elif issues:
            unavailable = document.add_paragraph(
                "No suggestion could be prepared for the detected issues."
            )
            unavailable.paragraph_format.space_after = Pt(8)
        else:
            document.add_paragraph(
                "No issue-specific generated rewrite is required."
            )

        if index < len(requirements):
            divider = document.add_paragraph()
            divider.paragraph_format.space_after = Pt(6)
            divider.add_run("-" * 70)
            divider.add_run().add_break(WD_BREAK.LINE)

    # Optional Test Cases Appendix
    if test_cases:
        document.add_heading("Appendix: Generated Test Cases (BDD)", level=1)
        for tc in test_cases:
            p = document.add_paragraph()
            p.add_run(f"[{tc.get('req_id', '')}] {tc.get('title', 'Test Case')}").bold = True
            p.paragraph_format.space_after = Pt(2)
            document.add_paragraph(f"Given {tc.get('given_clause', tc.get('given', ''))}")
            document.add_paragraph(f"When {tc.get('when_clause', tc.get('when', ''))}")
            document.add_paragraph(f"Then {tc.get('then_clause', tc.get('then', ''))}")

    # Optional Traceability Appendix
    if trace_links:
        document.add_heading("Appendix: Traceability Matrix", level=1)
        tl_table = document.add_table(rows=1, cols=4)
        tl_table.style = "Table Grid"
        tl_hdr = tl_table.rows[0].cells
        tl_hdr[0].text = "Source ID"
        tl_hdr[1].text = "Target ID"
        tl_hdr[2].text = "Link Type"
        tl_hdr[3].text = "Description"
        for cell in tl_hdr:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.bold = True
        for link in trace_links:
            row = tl_table.add_row().cells
            row[0].text = str(link.get("source_req_id", link.get("source_id", "")))
            row[1].text = str(link.get("target_req_id", link.get("target_id", "")))
            row[2].text = str(link.get("link_type", ""))
            row[3].text = str(link.get("description", ""))

    return _document_bytes(document)


def report_xlsx(
    analysis_data: Dict[str, Any],
    trace_links: Optional[List[Dict[str, Any]]] = None,
    test_cases: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """Generate an Excel workbook report with formatted tabs."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    except ImportError as exc:
        raise RuntimeError("openpyxl is required for Excel exports.") from exc

    wb = Workbook()
    # Default sheet
    ws_summary = wb.active
    ws_summary.title = "Summary"

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    subhdr_fill = PatternFill(start_color="334155", end_color="334155", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    score_info = analysis_data.get("score", {})
    reqs = analysis_data.get("requirements", [])
    exact_dups = analysis_data.get("exact_duplicates", [])
    semantic_dups = analysis_data.get("semantic_duplicates", []) or []
    conflicts = analysis_data.get("conflicts", [])

    # 1. Summary Sheet
    ws_summary["A1"] = "ReqVerify Quality Audit Summary"
    ws_summary["A1"].font = Font(name="Calibri", size=16, bold=True, color="0F172A")
    ws_summary.append([])

    ws_summary.append(["Metric", "Value"])
    summary_rows = [
        ("Total Requirements", len(reqs)),
        ("Batch Quality Score", f"{score_info.get('batch_score', score_info.get('final_score', 0.0))}/100"),
        ("Letter Grade", score_info.get("grade", "N/A")),
        ("Total Quality Penalties", score_info.get("total_penalty", 0)),
        ("Exact Duplicate Pairs", len(exact_dups)),
        ("Semantic Duplicate Pairs", len(semantic_dups)),
        ("Conflict Pairs Detected", len(conflicts)),
        ("Test Cases Generated", len(test_cases or [])),
        ("Traceability Links", len(trace_links or [])),
    ]
    for row in summary_rows:
        ws_summary.append(list(row))

    # Dimension Breakdown in Summary
    ws_summary.append([])
    ws_summary.append(["ISO/IEC 25010 Quality Dimension", "Mean Score (%)"])
    dim_scores = score_info.get("dimension_scores", {})
    for dim_name, val in dim_scores.items():
        ws_summary.append([dim_name.capitalize(), val])

    # Style Summary Sheet
    for row in ws_summary.iter_rows(min_row=3, max_col=2):
        for cell in row:
            cell.border = thin_border
            if cell.row in [3, len(summary_rows) + 5]:
                cell.font = header_font
                cell.fill = header_fill

    # 2. Requirements Sheet
    ws_reqs = wb.create_sheet(title="Requirements")
    req_headers = [
        "Requirement ID", "Category", "Requirement Text", "Quality Score",
        "Grade", "Clarity", "Completeness", "Testability", "Atomicity",
        "Uniqueness", "Consistency"
    ]
    ws_reqs.append(req_headers)
    req_scores_map = {r["requirement_id"]: r for r in score_info.get("requirement_scores", [])}

    for idx, r in enumerate(reqs, start=1):
        r_score = req_scores_map.get(idx, {})
        d_scores = r_score.get("dimension_scores", {})
        score_val = r_score.get("score")
        if score_val is None:
            raw_s = r.get("score", 100.0)
            score_val = raw_s.get("overall_score", 100.0) if isinstance(raw_s, dict) else raw_s

        grade_val = r_score.get("grade")
        if grade_val is None:
            raw_s = r.get("score")
            grade_val = raw_s.get("grade") if isinstance(raw_s, dict) else r.get("grade", "A")

        ws_reqs.append([
            r.get("id", f"REQ-{idx:03}"),
            r.get("category", "General"),
            r.get("text", ""),
            score_val,
            grade_val,
            d_scores.get("clarity", 100.0),
            d_scores.get("completeness", 100.0),
            d_scores.get("testability", 100.0),
            d_scores.get("atomicity", 100.0),
            d_scores.get("uniqueness", 100.0),
            d_scores.get("consistency", 100.0),
        ])

    for cell in ws_reqs[1]:
        cell.font = header_font
        cell.fill = header_fill

    # 3. Issues Sheet
    ws_issues = wb.create_sheet(title="Issues")
    issue_headers = ["Requirement ID", "Rule ID", "Issue Type", "Severity", "Evidence", "Explanation", "Suggestion", "Penalty"]
    ws_issues.append(issue_headers)
    for r in reqs:
        req_id = r.get("id", "")
        for iss in r.get("issues", []):
            ws_issues.append([
                req_id,
                iss.get("rule_id", "AMB-01"),
                iss.get("issue_type", "Ambiguity"),
                iss.get("severity", "medium"),
                iss.get("evidence", ""),
                iss.get("explanation", ""),
                iss.get("suggestion", ""),
                iss.get("penalty", 0.0),
            ])
    for cell in ws_issues[1]:
        cell.font = header_font
        cell.fill = header_fill

    # 4. Duplicates Sheet
    ws_dups = wb.create_sheet(title="Duplicates")
    dup_headers = ["Req 1 ID", "Req 2 ID", "Type", "Similarity", "Decision", "Reason"]
    ws_dups.append(dup_headers)
    for dup in exact_dups:
        ws_dups.append([
            dup.get("first_req_id", dup.get("first_id", "")),
            dup.get("second_req_id", dup.get("second_id", "")),
            "Exact",
            1.0,
            dup.get("decision", "Exact Duplicate"),
            dup.get("reason", "Identical normalized text"),
        ])
    for sdup in semantic_dups:
        ws_dups.append([
            sdup.get("first_req_id", sdup.get("first_id", "")),
            sdup.get("second_req_id", sdup.get("second_id", "")),
            "Semantic",
            sdup.get("similarity_score", sdup.get("similarity", 0.0)),
            sdup.get("decision", "Potential Duplicate"),
            sdup.get("reason", ""),
        ])
    for cell in ws_dups[1]:
        cell.font = header_font
        cell.fill = header_fill

    # 5. Conflicts Sheet
    ws_cnfs = wb.create_sheet(title="Conflicts")
    cnf_headers = ["Req 1 ID", "Req 2 ID", "Category", "Conflict Type", "Evidence", "Explanation"]
    ws_cnfs.append(cnf_headers)
    for cnf in conflicts:
        ws_cnfs.append([
            cnf.get("first_req_id", cnf.get("first_id", "")),
            cnf.get("second_req_id", cnf.get("second_id", "")),
            cnf.get("category", "General"),
            cnf.get("conflict_type", "rule"),
            cnf.get("evidence", ""),
            cnf.get("explanation", ""),
        ])
    for cell in ws_cnfs[1]:
        cell.font = header_font
        cell.fill = header_fill

    # 6. Test Cases Sheet
    if test_cases:
        ws_tc = wb.create_sheet(title="Test Cases")
        tc_headers = ["Test ID", "Requirement ID", "Title", "Given", "When", "Then", "Status", "Boundaries"]
        ws_tc.append(tc_headers)
        for tc in test_cases:
            b_str = ""
            if tc.get("boundary_values"):
                b_str = str(tc.get("boundary_values"))
            ws_tc.append([
                tc.get("id", ""),
                tc.get("req_id", ""),
                tc.get("title", ""),
                tc.get("given_clause", tc.get("given", "")),
                tc.get("when_clause", tc.get("when", "")),
                tc.get("then_clause", tc.get("then", "")),
                tc.get("status", "DRAFT"),
                b_str,
            ])
        for cell in ws_tc[1]:
            cell.font = header_font
            cell.fill = header_fill

    # 7. Traceability Sheet
    if trace_links:
        ws_tl = wb.create_sheet(title="Traceability")
        tl_headers = ["Link ID", "Source ID", "Target ID", "Link Type", "Description", "Status"]
        ws_tl.append(tl_headers)
        for link in trace_links:
            ws_tl.append([
                link.get("id", ""),
                link.get("source_req_id", link.get("source_id", "")),
                link.get("target_req_id", link.get("target_id", "")),
                link.get("link_type", ""),
                link.get("description", ""),
                link.get("status", "active"),
            ])
        for cell in ws_tl[1]:
            cell.font = header_font
            cell.fill = header_fill

    # Auto-adjust column widths across all sheets
    for sheet in wb.worksheets:
        for col in sheet.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            col_letter = col[0].column_letter
            sheet.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 60)

    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()


def report_csv(analysis_data: Dict[str, Any]) -> str:
    """Generate CSV string containing requirements, categories, quality scores, and issues."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Requirement ID", "Category", "Requirement Text", "Quality Score",
        "Grade", "Issues Count", "Issues Summary"
    ])
    score_info = analysis_data.get("score", {})
    req_scores_map = {r["requirement_id"]: r for r in score_info.get("requirement_scores", [])}

    for idx, req in enumerate(analysis_data.get("requirements", []), start=1):
        r_score = req_scores_map.get(idx, {})
        score_val = r_score.get("score")
        if score_val is None:
            raw_s = req.get("score", 100.0)
            score_val = raw_s.get("overall_score", 100.0) if isinstance(raw_s, dict) else raw_s

        grade_val = r_score.get("grade")
        if grade_val is None:
            raw_s = req.get("score")
            grade_val = raw_s.get("grade") if isinstance(raw_s, dict) else req.get("grade", "A")

        issues = req.get("issues", [])
        issues_summary = "; ".join(
            f"{i.get('rule_id', '')} {i.get('issue_type', '')} ({i.get('severity', '')})"
            for i in issues
        )
        writer.writerow([
            req.get("id", f"REQ-{idx:03}"),
            req.get("category", "General"),
            req.get("text", ""),
            score_val,
            grade_val,
            len(issues),
            issues_summary,
        ])
    return output.getvalue()


def report_json(analysis_data: Dict[str, Any]) -> str:
    """Generate full JSON serialized export string."""
    return json.dumps(analysis_data, indent=2, default=str)


def _document_bytes(document):
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()
