"""Deterministic, issue-specific requirement suggestions."""

import re

from requirement_classifier import classify_category


_PERFORMANCE_TERMS = {"fast", "quickly", "slow", "slowly", "responsive"}
_SECURITY_TERMS = {"secure", "securely", "security", "safe", "safely", "protected"}


def _issue_map(issues):
    return {
        item["issue_type"]: item
        for item in (issues or [])
        if isinstance(item, dict) and item.get("issue_type")
    }


def _replace_term(text, term, replacement):
    """Replace one detected term while retaining all other source wording."""
    term = str(term or "").strip(" '\"")
    if not term or term.casefold() in {"no evidence", "unknown", "none"}:
        return None
    updated, count = re.subn(
        rf"\b{re.escape(term)}\b", replacement, text, count=1,
        flags=re.IGNORECASE,
    )
    return updated if count else None


def _suggestion_text(text, issue_map):
    original = " ".join((text or "").split())
    issue_types = set(issue_map)
    category = classify_category(original) if original else "General"

    if "Word Limit" in issue_types:
        return "Shorten this requirement to 30 words or fewer while preserving its intended meaning."

    if "Ambiguity" in issue_types:
        evidence = issue_map["Ambiguity"].get("evidence", "")
        term = str(evidence).strip(" '\"").casefold()
        if category == "Performance" or term in _PERFORMANCE_TERMS:
            return _replace_term(original, evidence, "[specified response time]") or "Specify [response time] for the stated requirement."
        if category == "Security" or term in _SECURITY_TERMS:
            return _replace_term(original, evidence, "[specified security control]") or "Specify [security control] for the stated requirement."
        return _replace_term(original, evidence, "[observable criterion]") or "Specify [observable criterion] for the stated requirement."

    if "Vague Non-Functional Requirement" in issue_types:
        if category == "Performance":
            return "Specify [specified response time] for the stated requirement."
        if category == "Security":
            return "Specify [specified security control] for the stated requirement."
        return f"Specify [measurable {category.casefold()} criterion] for the stated requirement."

    if "Missing Actor" in issue_types:
        return f"[Responsible actor] {original[0].lower() + original[1:]}"

    if "Missing Action" in issue_types:
        return f"Specify [required action] for “{original}”."

    if "Missing Object" in issue_types:
        evidence = issue_map["Missing Object"].get("evidence", "")
        action = str(evidence).strip(" '\"")
        updated = _replace_term(original, action, f"{action} [specified target or outcome]")
        return updated or "Add [specified target or outcome] to the stated action."

    if "Incomplete Acceptance Criteria" in issue_types:
        return "Add [acceptance condition]."

    if "Multiple Actions" in issue_types:
        return "Split the stated actions into separate requirements."

    return "Specify [observable outcome] for the stated requirement."


def generate_suggestions(text, issues=None):
    """Return exactly one deterministic suggestion for a detected issue set."""
    original = (text or "").strip()
    issue_map = _issue_map(issues)
    if not original or not issue_map:
        return []
    return [{
        "text": _suggestion_text(original, issue_map),
        "reason": "Selected from the detected issue.",
        "kind": "Suggestion",
    }]


generate_alternatives = generate_suggestions
