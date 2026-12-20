"""Validation rules for one requirement."""

from functools import lru_cache
from pathlib import Path
import re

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

_LEXICON_PATH = Path(__file__).resolve().parent / "data" / "lexicon" / "subjective_terms.txt"
_OUTCOME_REQUIRED_VERBS = {"validate", "process", "check", "review", "encrypt"}
_PLAIN_STATEMENT_VERBS = {"create", "allow", "display", "delete", "lock", "view", "provide", "store", "change", "reset"}
_CONDITION_REQUIRED_WORDS = {
    "respond", "response", "latency", "throughput", "notify", "notification",
    "alert", "reminder", "remind", "encrypt", "protect", "backup", "recover",
    "uptime", "availability", "timeout", "schedule",
}
_PLACEHOLDER_RE = re.compile(r"\b(tbd|todo|tba|xxx|to be determined)\b|\?\?\?", re.IGNORECASE)


@lru_cache(maxsize=1)
def load_subjective_terms():
    if _LEXICON_PATH.exists():
        terms = [
            ln.strip()
            for ln in _LEXICON_PATH.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    else:
        terms = list(AMBIGUOUS_WORDS.keys())
    return tuple(sorted(set(terms), key=lambda t: (-len(t), t)))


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
        "Zero Target": ("TST-01", "testability", "high"),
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


def validate_requirement_detailed(text, parsed=None):
    if not text.strip():
        return [_issue(
            "Missing Action", text,
            "An empty line cannot describe required behavior.",
            "Enter one actor, action, and expected result.",
            rule_id="COM-02", dimension="completeness", severity="high",
        )]

    issues = []
    tokens_split = text.split()
    if len(tokens_split) > MAX_WORDS:
        issues.append(_issue(
            "Word Limit", " ".join(tokens_split[-5:]),
            f"The requirement exceeds the {MAX_WORDS}-word limit.",
            f"Reduce it to {MAX_WORDS} words or fewer.",
            rule_id="ATO-02", dimension="atomicity", severity="low",
        ))

    lower_text = text.casefold()

    # TBD-01: Check for placeholder terms
    has_placeholder = False
    m_ph = _PLACEHOLDER_RE.search(text)
    if m_ph:
        has_placeholder = True
        issues.append(_issue(
            "Placeholder Term", m_ph.group(0),
            "The requirement contains placeholder or undetermined text.",
            "Replace the placeholder with a concrete, testable specification.",
            rule_id="TBD-01", dimension="clarity", severity="high",
        ))

    if parsed is None:
        parsed = preprocess_requirement(text)
    doc = parsed.doc
    _WRAPPER_VERBS = {"allow", "enable", "permit", "let"}

    def _unwrap_infinitive(verb_tok):
        if verb_tok.lemma_.casefold() not in _WRAPPER_VERBS:
            return None
        for child in verb_tok.children:
            if child.pos_ == "VERB" and child.dep_ in {"xcomp", "ccomp"}:
                return child
        for child in verb_tok.children:
            if child.dep_ in {"dobj", "obj"}:
                for gc in child.children:
                    if gc.pos_ == "VERB" and gc.dep_ in {"xcomp", "acl", "relcl"}:
                        return gc
        return None

    raw_verbs = [
        token for token in doc
        if token.pos_ in {"VERB", "AUX"} and token.dep_ in {"ROOT", "conj", "xcomp", "ccomp"}
    ]
    # Exclude auxiliary/passive-modal chains and relative-clause helpers unless independent action
    unwrapped_wrappers = {
        tok for tok in raw_verbs if _unwrap_infinitive(tok) is not None
    }
    verbs = [tok for tok in raw_verbs if tok not in unwrapped_wrappers]
    for wrapper in unwrapped_wrappers:
        inf = _unwrap_infinitive(wrapper)
        if inf is not None and inf not in verbs:
            verbs.append(inf)

    # Filter out "able" -> copula "be" when "shall be able to <verb>"
    verbs = [
        tok for tok in verbs
        if not (tok.lemma_.casefold() == "be" and any(c.text.casefold() == "able" for c in tok.children))
    ]
    words = set(parsed.words)

    # AMB-01: Subjective terms from data/lexicon/subjective_terms.txt (multi-word first)
    matched_spans = []
    for term in load_subjective_terms():
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        for m in pattern.finditer(text):
            s, e = m.span()
            if any(not (e <= ms or s >= me) for ms, me in matched_spans):
                continue
            matched_spans.append((s, e))
            matched_phrase = m.group(0)
            issues.append(_issue(
                "Ambiguity", matched_phrase,
                f"'{matched_phrase}' cannot be tested as written.",
                "Replace it with a measurable criterion, such as [measurable criterion, for example response time in seconds or clicks to complete].",
                rule_id="AMB-01", dimension="clarity", severity="medium",
            ))
            break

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

    # AMB-03: Unresolved Pronouns (only when no antecedent in the same requirement)
    pronouns_found = set()
    for token in doc:
        w = token.text.casefold()
        if w in UNRESOLVED_PRONOUNS and w not in pronouns_found:
            if token.pos_ == "PRON" and token.dep_ in {"nsubj", "nsubjpass", "dobj", "pobj", "attr"}:
                # Relative pronoun modifying a noun ("an appointment that has been booked") has an antecedent
                if w == "that" and token.head.dep_ == "relcl":
                    continue
                # Pronoun following an earlier concrete noun/proper noun in the same requirement has an antecedent
                prior_nouns = [
                    prev for prev in doc[:token.i]
                    if prev.pos_ in {"NOUN", "PROPN"} and prev.lemma_.casefold() not in {"system", "application", "software", "platform"}
                ]
                if prior_nouns:
                    continue
                pronouns_found.add(w)
                issues.append(_issue(
                    "Unresolved Pronoun", token.text,
                    f"The pronoun '{token.text}' has an ambiguous or missing antecedent.",
                    f"Replace '{token.text}' with the specific noun or component name.",
                    rule_id="AMB-03", dimension="clarity", severity="medium",
                ))

    # COM-01: Missing Actor (passive without explicit agent or no active subject)
    active_subjs = [
        tok for tok in doc
        if tok.dep_ == "nsubj"
        or (tok.dep_ == "pobj" and tok.head.dep_ == "agent" and tok.head.text.casefold() == "by")
    ]
    has_passive_only = any(tok.dep_ == "nsubjpass" for tok in doc) and not active_subjs
    if has_passive_only or (not words.intersection(ACTORS) and not active_subjs and not (doc and doc[0].pos_ == "VERB")):
        passive_tok = next((tok for tok in doc if tok.dep_ == "nsubjpass"), None)
        modal_tok = next((tok for tok in doc if tok.pos_ == "AUX" and tok.text.casefold() in {"shall", "must", "should", "will"}), None)
        ev = passive_tok.text if passive_tok is not None else (modal_tok.text if modal_tok is not None else tokens_split[0])
        issues.append(_issue(
            "Missing Actor", ev,
            "The requirement does not clearly identify who performs the action.",
            "Add the responsible user, role, system, or component.",
            rule_id="COM-01", dimension="completeness", severity="medium",
        ))

    # COM-02: Missing Action (no action verb, or copula "be + adjective" with no operational verb)
    root = next((token for token in doc if token.dep_ == "ROOT" and token.pos_ in {"VERB", "AUX"}), None)
    copula_adj_only = (
        root is not None
        and root.lemma_.casefold() == "be"
        and any(c.dep_ in {"acomp", "attr"} for c in root.children)
        and not any(c.pos_ == "VERB" and c.dep_ in {"xcomp", "ccomp", "conj"} for c in root.children)
        and not any(c.text.casefold() == "able" for c in root.children)
    )
    if copula_adj_only or (not verbs and not words.intersection(FUNCTIONAL_KEYWORDS)):
        ev_act = root.text if root is not None else tokens_split[0]
        issues.append(_issue(
            "Missing Action", ev_act,
            "The requirement does not contain a clear action.",
            "Add one specific action using a verb.",
            rule_id="COM-02", dimension="completeness", severity="high",
        ))

    # COM-03: Missing Object
    effective_root = _unwrap_infinitive(root) if root is not None else None
    check_root = effective_root if effective_root is not None else root
    phrasal_parts = (
        [
            f"{check_root.lemma_.casefold()} {c.text.casefold()}"
            for c in check_root.children
            if c.dep_ in {"prt", "prep", "advmod"} and c.text.casefold() in {"in", "out", "on"}
        ]
        if check_root is not None
        else []
    )
    is_optional_obj = (
        check_root is not None
        and (
            check_root.lemma_.casefold() in OPTIONAL_OBJECT_VERBS
            or any(p in OPTIONAL_OBJECT_VERBS for p in phrasal_parts)
        )
    )
    if (
        not copula_adj_only
        and check_root
        and not is_optional_obj
        and check_root.lemma_.casefold() != "be"
    ):
        has_object = any(
            token.head == check_root and token.dep_ in {"obj", "dobj", "attr", "ccomp", "xcomp", "nsubjpass"}
            for token in doc
        )
        if not has_object and check_root.lemma_.casefold() in {"respond", "reply"}:
            has_object = True
        if not has_object:
            issues.append(_issue(
                "Missing Object", check_root.text,
                "The main action has no clear target or outcome.",
                "State what the action operates on or produces.",
                rule_id="COM-03", dimension="completeness", severity="medium",
            ))

    # TST-02: Missing Observable Outcome (validate, process, check, review, encrypt with no outcome stated)
    if check_root and check_root.lemma_.casefold() in _OUTCOME_REQUIRED_VERBS and not matched_spans and not has_placeholder:
        outcome_markers = {
            "return", "returns", "reject", "rejects", "accept", "accepts",
            "display", "displays", "show", "shows", "log", "logs", "store",
            "stored", "save", "saved", "notify", "notifies", "send", "sends",
            "error", "message", "warning", "using", "with", "into", "as",
        }
        has_outcome = (
            any(t.dep_ == "conj" and t.pos_ == "VERB" for t in doc)
            or any(w in outcome_markers for w in lower_text.replace(".", " ").split())
            or "when " in lower_text
            or "if " in lower_text
        )
        if not has_outcome:
            issues.append(_issue(
                "Missing Observable Outcome", check_root.text,
                f"'{check_root.text}' does not state the expected result or action taken.",
                "State the observable outcome or next action when the check succeeds or fails.",
                rule_id="TST-02", dimension="testability", severity="medium",
            ))

    # ATO-01: Multiple Actions
    action_verbs = [v for v in verbs if v.lemma_.casefold() != "be"]
    if len(action_verbs) > 1:
        split_parts = split_clauses(text)
        if len(split_parts) > 1:
            suggestion_msg = f"Split into distinct requirements: '{split_parts[0]}' and '{split_parts[1]}'."
        else:
            suggestion_msg = "Split the independent actions into separate requirements."
        issues.append(_issue(
            "Multiple Actions",
            action_verbs[0].text,
            "More than one independent action was detected.",
            suggestion_msg,
            rule_id="ATO-01", dimension="atomicity", severity="medium",
        ))

    # TST-01: Unmeasurable Non-Functional Requirement (including impossible 0-unit targets)
    category = classify_category(parsed)
    zero_limit = re.search(
        r"\b(?:within|under|below|in|less than|exactly|for|after)?\s*0(?:\.0+)?\s*"
        r"(seconds?|ms|milliseconds?|minutes?|hours?|days?|weeks?|months?|years?)\b",
        lower_text,
    )
    if zero_limit:
        raw_zero = text[zero_limit.start():zero_limit.end()].strip()
        unit_label = zero_limit.group(1)
        if unit_label in {"second", "seconds"}:
            unit_label = "seconds"
        elif unit_label in {"millisecond", "milliseconds", "ms"}:
            unit_label = "ms"
        elif unit_label in {"minute", "minutes"}:
            unit_label = "minutes"
        elif unit_label in {"hour", "hours"}:
            unit_label = "hours"
        elif unit_label in {"day", "days"}:
            unit_label = "days"
        elif unit_label in {"week", "weeks"}:
            unit_label = "weeks"
        elif unit_label in {"month", "months"}:
            unit_label = "months"
        elif unit_label in {"year", "years"}:
            unit_label = "years"
        issues.append(_issue(
            "Zero Target",
            raw_zero,
            f"A target of 0 {unit_label} cannot be achieved or verified.",
            f"Replace {raw_zero} with a positive measurable limit.",
            rule_id="TST-01", dimension="testability", severity="high",
        ))
    elif not has_placeholder and not matched_spans and (
        (category in {"Performance", "Security", "Reliability"} and "be able to" not in lower_text)
        or any(w in lower_text for w in ("protect", "unauthorised", "unauthorized", "availability", "uptime"))
    ):
        measurable_terms = {
            "second", "seconds", "ms", "milliseconds", "%", "percent",
            "uptime", "concurrent", "requests", "days", "hours", "minutes",
            "aes", "rsa", "tls", "ssl", "sha",
        }
        has_num = bool(parsed.numbers) or bool(re.search(r"\b\d+\b", lower_text))
        if not any(re.search(rf"\b{re.escape(term)}\b", lower_text) for term in measurable_terms) and not has_num:
            nfr_kw = next(
                (kw for kw in ("protect", "unauthorised", "unauthorized", "encrypt", "secure", "fast", "performance", "availability", "uptime", "reliability") if kw in lower_text),
                tokens_split[0],
            )
            ev_m = re.search(rf"\b{re.escape(nfr_kw)}\b", text, re.IGNORECASE)
            ev_nfr = ev_m.group(0) if ev_m else tokens_split[0]
            issues.append(_issue(
                "Vague Non-Functional Requirement", ev_nfr,
                "The non-functional statement does not contain a measurable constraint.",
                "Add a measurable limit or observable acceptance condition.",
                rule_id="TST-01", dimension="testability", severity="high",
            ))

    # COM-04: Incomplete Acceptance Criteria (only performance/security/availability/reliability/notification/timing)
    normative_words = {"must", "shall", "should"}
    root_lemma = check_root.lemma_.casefold() if check_root is not None else ""
    is_condition_domain = bool(words.intersection(_CONDITION_REQUIRED_WORDS)) or (
        category in {"Performance", "Security", "Reliability"}
        and "be able to" not in lower_text
    )
    is_plain_statement = root_lemma in _PLAIN_STATEMENT_VERBS and not bool(words.intersection(_CONDITION_REQUIRED_WORDS))
    if (
        not has_placeholder
        and not matched_spans
        and not any(i["issue_type"] in {"Missing Actor", "Missing Action", "Missing Object", "Missing Observable Outcome", "Vague Non-Functional Requirement", "Zero Target", "Multiple Actions"} for i in issues)
        and is_condition_domain
        and not is_plain_statement
        and any(word in lower_text.split() for word in normative_words)
    ):
        criteria_terms = {"when", "if", "within", "under", "below", "after", "before", "at least", "no more than"}
        has_num = bool(parsed.numbers) or bool(re.search(r"\b\d+\b", lower_text))
        if not any(term in lower_text for term in criteria_terms) and not has_num:
            ev_tok = check_root.text if check_root is not None else tokens_split[0]
            issues.append(_issue(
                "Incomplete Acceptance Criteria", ev_tok,
                "A normative requirement has no detectable acceptance condition.",
                "Add a condition, limit, timing, or observable result.",
                rule_id="COM-04", dimension="completeness", severity="low",
            ))

    return issues


def validate_requirement(text):
    """Keep the original tuple API for the console program and older tests."""
    return [
        (item["issue_type"], item["evidence"])
        for item in validate_requirement_detailed(text)
    ]
