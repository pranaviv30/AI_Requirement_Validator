"""Compound-to-simple requirement splitter using spaCy dependency parsing."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from nlp_loader import get_nlp
from nlp_preprocessing import normalize_requirement


@dataclass(frozen=True)
class SplitResult:
    """Result of attempting to split one requirement into simple requirements."""

    original_text: str
    parts: Tuple[str, ...]
    was_split: bool


_OBJECT_OR_COMP_DEPS = {
    "obj", "dobj", "iobj", "dative", "attr", "acomp",
    "oprd", "xcomp", "ccomp", "prep", "obl",
}


def _has_object_or_complement(verb_token) -> bool:
    """Return True if the verb has its own object or complement child."""
    for child in verb_token.children:
        if child.dep_ in _OBJECT_OR_COMP_DEPS:
            if child.dep_ == "prep":
                # Prepositional complement must have a pobj/pcomp
                if any(gc.dep_ in {"pobj", "pcomp"} for gc in child.children):
                    return True
            else:
                return True
    return False


def _subtree_span_bounds(verb_token, exclude_tokens) -> Tuple[int, int]:
    """Return (start_i, end_i) token indices for verb_token's clause excluding conjuncts."""
    indices = []

    def _walk(tok):
        if tok in exclude_tokens:
            return
        indices.append(tok.i)
        for ch in tok.children:
            _walk(ch)

    _walk(verb_token)
    return min(indices), max(indices)


def _format_sentence(text: str, add_period: bool) -> str:
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return cleaned
    cleaned = cleaned[0].upper() + cleaned[1:]
    if add_period and not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return cleaned


def split_compound_requirement(text: str) -> SplitResult:
    """Split a requirement into simple clauses if 'and'/'or' joins two verb+object clauses."""
    normalized = normalize_requirement(text)
    if not normalized:
        return SplitResult(original_text=text, parts=(normalized,), was_split=False)

    doc = get_nlp()(normalized)
    root = next((t for t in doc if t.dep_ == "ROOT" and t.pos_ in {"VERB", "AUX"}), None)
    if root is None:
        return SplitResult(original_text=text, parts=(normalized,), was_split=False)

    # Find coordinating conjunction ("and" / "or") and conjunct verb
    cc_tok = next(
        (ch for ch in root.children if ch.dep_ == "cc" and ch.text.casefold() in {"and", "or"}),
        None,
    )
    conj_verb = next(
        (ch for ch in root.children if ch.dep_ == "conj" and ch.pos_ in {"VERB", "AUX"}),
        None,
    )
    if cc_tok is None or conj_verb is None:
        return SplitResult(original_text=text, parts=(normalized,), was_split=False)

    # Both clauses must have their own object or complement
    if not _has_object_or_complement(root) or not _has_object_or_complement(conj_verb):
        return SplitResult(original_text=text, parts=(normalized,), was_split=False)

    # Check whether second clause already has an explicit subject
    conj_has_subj = any(ch.dep_ in {"nsubj", "nsubjpass", "csubj"} for ch in conj_verb.children)

    # Extract subject + modal prefix from first clause if needed for second clause
    prefix_tokens = []
    if not conj_has_subj:
        subj = next((ch for ch in root.children if ch.dep_ in {"nsubj", "nsubjpass", "csubj"}), None)
        if subj is not None:
            subj_span = sorted(t.i for t in subj.subtree)
            prefix_tokens.extend(doc[i].text for i in subj_span)
        modals = sorted(
            (ch for ch in root.children if ch.dep_ == "aux" and ch.text.casefold() in {"shall", "must", "will", "should", "may", "can"}),
            key=lambda t: t.i,
        )
        prefix_tokens.extend(m.text for m in modals)

    # Build clause 1 (exclude cc_tok, conj_verb subtree, and trailing punctuation)
    exclude_1 = {cc_tok, conj_verb} | set(conj_verb.subtree)
    s1_start, s1_end = _subtree_span_bounds(root, exclude_1)
    clause1_tokens = [
        doc[i].text for i in range(s1_start, s1_end + 1)
        if doc[i] not in exclude_1 and not doc[i].is_punct
    ]

    # Build clause 2
    s2_start, s2_end = _subtree_span_bounds(conj_verb, set())
    clause2_body = [
        doc[i].text for i in range(s2_start, s2_end + 1)
        if not doc[i].is_punct
    ]
    clause2_tokens = (prefix_tokens + clause2_body) if not conj_has_subj else clause2_body

    has_period = normalized.endswith(".")
    part1 = _format_sentence(" ".join(clause1_tokens), has_period)
    part2 = _format_sentence(" ".join(clause2_tokens), has_period)

    if not part1 or not part2 or part1 == part2:
        return SplitResult(original_text=text, parts=(normalized,), was_split=False)

    return SplitResult(original_text=text, parts=(part1, part2), was_split=True)


def split_requirements_batch(items: List[dict]) -> Tuple[List[dict], List[dict]]:
    """Run compound-to-simple splitting on normalized input items.

    Returns (simple_items, split_parents).
    """
    simple_items: List[dict] = []
    split_parents: List[dict] = []

    for idx, item in enumerate(items, start=1):
        orig_id = f"REQ-{idx:03d}"
        text = item["text"]
        res = split_compound_requirement(text)
        if res.was_split and len(res.parts) >= 2:
            part_ids = []
            for p_idx, part_text in enumerate(res.parts):
                suffix = chr(ord("a") + p_idx)
                part_id = f"{orig_id}{suffix}"
                part_ids.append(part_id)
                simple_items.append({
                    **item,
                    "req_id": part_id,
                    "text": part_text,
                    "parent_id": orig_id,
                    "original_text": text,
                })
            split_parents.append({
                "id": orig_id,
                "original_text": text,
                "parts": part_ids,
                "note": f"Split into {len(part_ids)} simple requirements: {', '.join(part_ids)}",
            })
        else:
            simple_items.append({
                **item,
                "req_id": orig_id,
                "text": res.parts[0],
                "parent_id": None,
                "original_text": text,
            })

    return simple_items, split_parents
