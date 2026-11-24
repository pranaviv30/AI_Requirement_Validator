"""Shared analysis pipeline used by Flask routes and tests."""

from dataclasses import asdict

from conflict_detector import detailed_conflict_detection
from duplicate_detector import duplicate_detection, exact_duplicate_details
from quality_scorer import score_breakdown
from requirement_classifier import classify_requirement_details
from requirement_validator import validate_requirement_detailed


def analyze_requirements(requirements):
    records = []
    issue_counts = {}
    severity_counts = {}

    for index, text in enumerate(requirements, start=1):
        issues = validate_requirement_detailed(text)

        for issue in issues:
            issue_name = issue["issue_type"]
            issue_counts[issue_name] = issue_counts.get(issue_name, 0) + 1

            severity = issue["severity"]
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        classification = classify_requirement_details(text)

        records.append({
            "id": f"REQ-{index:03}",
            "text": text,
            "classification": classification["label"],
            "category": classification["primary"],
            "secondary_categories": classification["secondary"],
            "classification_evidence": classification["evidence"],
            "issues": issues,
        })

    conflicts = detailed_conflict_detection(requirements)
    exact_duplicates = duplicate_detection(requirements)

    return {
        "requirements": records,
        "issue_counts": issue_counts,
        "severity_counts": severity_counts,
        "category_counts": _count(
            record["category"] for record in records
        ),
        "exact_duplicates": [
            item for item in exact_duplicate_details(requirements)
        ],
        "semantic_duplicates": None,
        "semantic_threshold": None,
        "conflicts": [
            asdict(conflict)
            for conflict in conflicts
        ],
        "score": score_breakdown(requirements),
    }


def add_semantic_duplicates(analysis, requirements, threshold):
    from duplicate_detector import semantic_duplicate_detection

    matches = semantic_duplicate_detection(requirements, threshold)

    analysis["semantic_duplicates"] = [
        asdict(match)
        for match in matches
    ]
    analysis["semantic_threshold"] = threshold

    return analysis


def _count(values):
    counts = {}

    for value in values:
        counts[value] = counts.get(value, 0) + 1

    return counts