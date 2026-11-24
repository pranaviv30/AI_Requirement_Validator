"""Validation rules for one requirement."""

from config import (
    ACTORS,
    AMBIGUOUS_WORDS,
    FUNCTIONAL_KEYWORDS,
    MAX_WORDS,
    OPTIONAL_OBJECT_VERBS,
    PLACEHOLDER_TERMS,
    SEVERITIES,
    UNRESOLVED_PRONOUNS,
    WEAK_MODALS,
)
from nlp_preprocessing import preprocess_requirement, split_clauses
from requirement_classifier import classify_category


def _issue(issue_type, evidence, explanation, suggestion, rule_id=None, dimension=None, severity=None):
    rule_map = {
        "Ambiguity": ("AMB-01", "clarity", "medium"),
        "Weak Modal": ("AMB-02", "clarity", "low"),
        "Unresolved Pronoun": ("AMB-03", "clarity", "medium"),
        "Placeholder Term": ("TBD-01", "clarity", "high"),
        "Missing Actor": ("COM-01", "completeness", "medium"),
        "Missing Action": ("COM-02", "completeness", "high"),
        "Missing Object": ("COM-03", "completeness", "medium"),
        "Incomplete Acceptance Criteria": ("COM-04", "completeness", "low"),
        "Multiple Actions": ("ATO-01", "atomicity", "medium"),
        "Word Limit": ("ATO-02", "atomicity", "low"),
        "Vague Non-Functional Requirement": ("TST-01", "testability", "high"),
        "Missing Observable Outcome": ("TST-02", "testability", "medium"),
    }
    default_id, default_dim, default_sev = rule_map.get(issue_type, ("GEN-01", "clarity", "medium"))
    r_id = rule_id or default_id
    dim = dimension or default_dim
    sev = severity or SEVERITIES.get(issue_type, default_sev)

    return {
        "issue_type": issue_type,
        "rule_id": r_id,
        "dimension": dim,
        "severity": sev,
        "evidence": evidence,
        "explanation": explanation,
        "suggestion": suggestion,
    }


def validate_requirement_detailed(text):
    if not text.strip():
        return [_issue(
            "Missing Action", "empty text",
            "An empty line cannot describe required behavior.",
            "Enter one actor, action, and expected result.",
            rule_id="COM-02", dimension="completeness", severity="high",
        )]

    issues = []
    tokens_split = text.split()
    if len(tokens_split) > MAX_WORDS:
        issues.append(_issue(
            "Word Limit", f"{len(tokens_split)} words",
            f"The requirement exceeds the {MAX_WORDS}-word limit.",
            f"Reduce it to {MAX_WORDS} words or fewer.",
            rule_id="ATO-02", dimension="atomicity", severity="low",
        ))

    lower_text = text.casefold()

    # TBD-01: Check for placeholder terms
    for placeholder in PLACEHOLDER_TERMS:
        if placeholder in lower_text:
            issues.append(_issue(
                "Placeholder Term", placeholder,
                "The requirement contains placeholder or undetermined text.",
                "Replace the placeholder with a concrete, testable specification.",
                rule_id="TBD-01", dimension="clarity", severity="high",
            ))
            break

    parsed = preprocess_requirement(text)
    doc = parsed.doc
    verbs = [
        token for token in doc
        if token.pos_ in {"VERB", "AUX"} and token.dep_ in {"ROOT", "conj", "xcomp", "ccomp"}
    ]
    words = set(parsed.words)

    # AMB-01: Ambiguous words
    ambiguous_found = set()
    for token in doc:
        w = token.text.casefold()
        if w in AMBIGUOUS_WORDS and w not in ambiguous_found:
            ambiguous_found.add(w)
            issues.append(_issue(
                "Ambiguity", token.text,
                "This term does not define an observable or measurable outcome.",
                AMBIGUOUS_WORDS[w],
                rule_id="AMB-01", dimension="clarity", severity="medium",
            ))

    # AMB-02: Weak Modals
    weak_modals_found = set()
    for token in doc:
        w = token.text.casefold()
        if w in WEAK_MODALS and w not in weak_modals_found and token.pos_ in {"AUX", "VERB"}:
            weak_modals_found.add(w)
            issues.append(_issue(
                "Weak Modal", token.text,
                f"The modal auxiliary '{token.text}' expresses optionality or uncertainty.",
                "Replace with 'shall' or 'must' to state a mandatory requirement.",
                rule_id="AMB-02", dimension="clarity", severity="low",
            ))

    # AMB-03: Unresolved Pronouns
    pronouns_found = set()
    for token in doc:
        w = token.text.casefold()
        if w in UNRESOLVED_PRONOUNS and w not in pronouns_found:
            if token.pos_ == "PRON" and token.dep_ in {"nsubj", "nsubjpass", "dobj", "pobj", "attr"}:
                pronouns_found.add(w)
                issues.append(_issue(
                    "Unresolved Pronoun", token.text,
                    f"The pronoun '{token.text}' has an ambiguous or missing antecedent.",
                    f"Replace '{token.text}' with the specific noun or component name.",
                    rule_id="AMB-03", dimension="clarity", severity="medium",
                ))

    # COM-01: Missing Actor
    if not words.intersection(ACTORS) and not parsed.subjects and not (doc and doc[0].pos_ == "VERB"):
        issues.append(_issue(
            "Missing Actor", "no recognised actor",
            "The requirement does not clearly identify who performs the action.",
            "Add the responsible user, role, system, or component.",
            rule_id="COM-01", dimension="completeness", severity="medium",
        ))

    # COM-02: Missing Action
    if not verbs and not words.intersection(FUNCTIONAL_KEYWORDS):
        issues.append(_issue(
            "Missing Action", "no verb detected",
            "The requirement does not contain a clear action.",
            "Add one specific action using a verb.",
            rule_id="COM-02", dimension="completeness", severity="high",
        ))

    # COM-03: Missing Object
    root = next((token for token in doc if token.dep_ == "ROOT" and token.pos_ in {"VERB", "AUX"}), None)
    if root and root.lemma_.casefold() not in OPTIONAL_OBJECT_VERBS:
        has_object = any(
            token.head == root and token.dep_ in {"obj", "dobj", "attr", "obl", "prep"}
            for token in doc
        )
        if not has_object:
            issues.append(_issue(
                "Missing Object", root.text,
                "The main action has no clear target or outcome.",
                "State what the action operates on or produces.",
                rule_id="COM-03", dimension="completeness", severity="medium",
            ))

    # ATO-01: Multiple Actions
    if len(verbs) > 1:
        split_parts = split_clauses(text)
        if len(split_parts) > 1:
            suggestion_msg = f"Split into distinct requirements: '{split_parts[0]}' and '{split_parts[1]}'."
        else:
            suggestion_msg = "Split the independent actions into separate requirements."
        issues.append(_issue(
            "Multiple Actions",
            ", ".join(token.lemma_ for token in verbs),
            "More than one independent action was detected.",
            suggestion_msg,
            rule_id="ATO-01", dimension="atomicity", severity="medium",
        ))

    # TST-01: Unmeasurable Non-Functional Requirement
    category = classify_category(text)
    if category in {"Performance", "Security", "Usability", "Reliability", "Scalability"}:
        measurable_terms = {
            "second", "seconds", "ms", "milliseconds", "%", "percent",
            "uptime", "concurrent", "requests", "days", "hours", "within",
            "under", "below", "threshold",
        }
        if not any(term in lower_text for term in measurable_terms) and not parsed.numbers:
            issues.append(_issue(
                "Vague Non-Functional Requirement", category,
                "The non-functional statement does not contain a measurable constraint.",
                "Add a measurable threshold or observable acceptance condition.",
                rule_id="TST-01", dimension="testability", severity="high",
            ))

    # COM-04: Incomplete Acceptance Criteria
    normative_words = {"must", "shall", "should"}
    if any(word in lower_text.split() for word in normative_words):
        criteria_terms = {"when", "if", "within", "under", "below", "after", "at least", "no more than"}
        if not any(term in lower_text for term in criteria_terms) and not parsed.numbers:
            issues.append(_issue(
                "Incomplete Acceptance Criteria", "no condition or threshold",
                "A normative requirement has no detectable acceptance condition.",
                "Add a condition, threshold, timing, or observable result.",
                rule_id="COM-04", dimension="completeness", severity="low",
            ))

    return issues


def validate_requirement(text):
    """Keep the original tuple API for the console program and older tests."""
    return [
        (item["issue_type"], item["evidence"])
        for item in validate_requirement_detailed(text)
    ]
