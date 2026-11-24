"""Explainable rule-based requirement classification."""

from config import FUNCTIONAL_KEYWORDS, NON_FUNCTIONAL_KEYWORDS
from nlp_preprocessing import ParsedRequirement, preprocess_requirement


_CATEGORY_ORDER = ("Security", "Performance", "Reliability", "Scalability", "Usability")
_FUNCTIONAL_ACTIONS = FUNCTIONAL_KEYWORDS | {
    "allow", "permit", "prevent", "authenticate", "authorize", "encrypt",
    "respond", "process", "support", "handle",
}
_CAPACITY_TERMS = {
    "concurrent", "throughput", "scalable", "scale", "capacity", "requests",
    "transactions", "sessions", "load",
}
_PERFORMANCE_TERMS = {
    "response", "latency", "performance", "speed", "fast", "quickly",
    "within", "under", "milliseconds", "seconds",
}
_SECURITY_TERMS = {
    "encrypt", "encryption", "password", "authentication", "authorization",
    "authorize", "secure", "security", "otp", "permission", "permissions",
}
_USABILITY_TERMS = {
    "interface", "ui", "accessible", "accessibility", "usability",
    "beautiful", "user-friendly", "simple", "easy",
}
_RELIABILITY_TERMS = {
    "uptime", "availability", "recovery", "failure", "reliable", "backup",
}


def _evidence(parsed: ParsedRequirement, terms: set[str]) -> list[str]:
    return sorted(
        {
            token.casefold()
            for token in (*parsed.tokens, *parsed.lemmas)
            if token.casefold() in terms
        }
    )


def classify_category_details(text: str | ParsedRequirement) -> dict:
    """Return primary/secondary categories and the evidence for each."""
    parsed = text if isinstance(text, ParsedRequirement) else preprocess_requirement(text)
    words = parsed.words
    lemmas = set(parsed.lemmas)
    evidence = {}

    for category, terms in (
        ("Security", _SECURITY_TERMS),
        ("Performance", _PERFORMANCE_TERMS),
        ("Reliability", _RELIABILITY_TERMS),
        ("Scalability", _CAPACITY_TERMS),
        ("Usability", _USABILITY_TERMS),
    ):
        matches = _evidence(parsed, terms)
        if matches:
            evidence[category] = matches

    functional_evidence = sorted((words | lemmas) & _FUNCTIONAL_ACTIONS)
    state_verbs = {"be", "have", "do", "seem", "appear"}
    is_functional = bool(
        functional_evidence
        or (set(parsed.actions) - state_verbs)
    )

    # A concrete operation remains functional unless the statement specifically
    # constrains a quality attribute rather than describing the operation.
    if is_functional and "Security" in evidence:
        security_only = bool({"encrypt", "encryption"} & (words | lemmas))
        if not security_only and any(term in (words | lemmas) for term in {"allow", "permit", "login", "reset"}):
            del evidence["Security"]
    if is_functional and "Scalability" in evidence:
        if not (set(evidence["Scalability"]) & _CAPACITY_TERMS - {"users", "requests", "load"}):
            del evidence["Scalability"]

    primary = next((category for category in _CATEGORY_ORDER if category in evidence), None)
    if primary is None:
        primary = "Functional" if is_functional else "General"
    secondary = [
        category for category in _CATEGORY_ORDER
        if category in evidence and category != primary
    ]
    if primary == "Functional":
        secondary = [category for category in secondary if category != "Performance"]
    return {
        "primary": primary,
        "secondary": secondary,
        "evidence": evidence,
        "functional_evidence": functional_evidence,
        "normalized_text": parsed.normalized_text,
    }


def classify_category(text):
    return classify_category_details(text)["primary"]


def classify_requirement(text):
    category = classify_category(text)
    if category in NON_FUNCTIONAL_KEYWORDS:
        return f"{category} Requirement (Non-Functional)"
    if category == "Functional":
        return "Functional Requirement"
    return "General Requirement"


def classify_requirement_details(text):
    """Return the display label and explainable classification evidence."""
    details = classify_category_details(text)
    primary = details["primary"]
    if primary in NON_FUNCTIONAL_KEYWORDS:
        label = f"{primary} Requirement (Non-Functional)"
    elif primary == "Functional":
        label = "Functional Requirement"
    else:
        label = "General Requirement"
    return {**details, "label": label}
