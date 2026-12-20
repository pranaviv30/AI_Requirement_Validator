"""Deterministic placeholder-first requirement rewrite generator."""

import re
from typing import Any, Dict, List, Optional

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


def build_placeholder_fix(text: str, issues: Optional[List[Dict[str, Any]]] = None) -> str:
    """Apply deterministic defect fixes using explicit placeholders (never inventing facts)."""
    original = " ".join((text or "").split())
    issue_map = _issue_map(issues)
    issue_types = set(issue_map)
    category = classify_category(original) if original else "General"

    if "Word Limit" in issue_types:
        # Preserve original actor/action while marking the extra clause to split
        return original

    fixed = original
    changed = False

    if "Zero Target" in issue_types:
        ev = str(issue_map["Zero Target"].get("evidence", "")).strip()
        unit = ev.split()[-1] if ev and len(ev.split()) >= 2 else "seconds"
        rep = _replace_term(fixed, ev, f"[a positive limit greater than 0, in {unit}]")
        if rep:
            fixed = rep
            changed = True

    if "Ambiguity" in issue_types:
        evidence = issue_map["Ambiguity"].get("evidence", "")
        term = str(evidence).strip(" '\"").casefold()
        if term == "quickly" and re.search(r"\b(?:within|under|below|in)\s+\d+", fixed, re.IGNORECASE):
            rep = _replace_term(fixed, evidence, "")
        elif term == "quickly":
            rep = _replace_term(fixed, evidence, "within [the maximum time allowed, in seconds]")
        elif category == "Performance" or term in _PERFORMANCE_TERMS:
            rep = _replace_term(fixed, evidence, "[the maximum time allowed, in seconds]")
        elif category == "Security" or term in _SECURITY_TERMS:
            rep = _replace_term(fixed, evidence, "[the required security standard or method]")
        else:
            rep = _replace_term(fixed, evidence, "[the specific measurable criterion]")
        if rep:
            fixed = re.sub(r"\s{2,}", " ", rep).replace(" .", ".")
            changed = True

    if "Weak Modal" in issue_types:
        evidence = issue_map["Weak Modal"].get("evidence", "")
        rep = _replace_term(fixed, evidence, "shall")
        if rep:
            fixed = rep
            changed = True

    if "Unresolved Pronoun" in issue_types:
        evidence = issue_map["Unresolved Pronoun"].get("evidence", "")
        rep = _replace_term(fixed, evidence, "[the specific item or role]")
        if rep:
            fixed = rep
            changed = True

    if "Placeholder Term" in issue_types:
        evidence = issue_map["Placeholder Term"].get("evidence", "")
        rep = _replace_term(fixed, evidence, "[the exact value or rule]")
        if rep:
            fixed = rep
            changed = True

    if "Missing Actor" in issue_types and "[the responsible user or component]" not in fixed.lower():
        fixed = f"[the responsible user or component] {fixed[0].lower() + fixed[1:]}" if fixed else "[the responsible user or component]"
        changed = True

    if "Missing Action" in issue_types and not changed:
        base = fixed.rstrip(".!?")
        return f"{base} [the required action]."

    if "Missing Object" in issue_types:
        evidence = issue_map["Missing Object"].get("evidence", "")
        action = str(evidence).strip(" '\"")
        rep = _replace_term(fixed, action, f"{action} [the affected item or outcome]")
        if rep:
            fixed = rep
            changed = True

    if "Vague Non-Functional Requirement" in issue_types and not changed:
        base = fixed.rstrip(".!?")
        if category == "Performance":
            fixed = f"{base} within [the maximum time allowed, in seconds]."
        elif category == "Security":
            fixed = f"{base} using [the required security standard or method]."
        else:
            fixed = f"{base} meeting [the measurable target]."
        changed = True

    if "Missing Observable Outcome" in issue_types and not changed:
        base = fixed.rstrip(".!?")
        fixed = f"{base} and [the expected result or action when valid or invalid]."
        changed = True

    if "Incomplete Acceptance Criteria" in issue_types and not changed:
        base = fixed.rstrip(".!?")
        fixed = f"{base} when [the triggering condition or limit]."
        changed = True

    if not changed:
        return original

    if not fixed.endswith((".", "!", "?")):
        fixed += "."
    return fixed


def generate_suggestions(text, issues=None):
    """Return deterministic placeholder-based fix suggestions for detected issues."""
    original = (text or "").strip()
    issue_map = _issue_map(issues)
    if not original or not issue_map:
        return []

    fixed_text = build_placeholder_fix(original, issues)
    return [{
        "text": fixed_text,
        "reason": "Placeholder-based defect fix (preserves original structure without inventing values).",
        "kind": "Suggestion",
    }]


generate_alternatives = generate_suggestions
