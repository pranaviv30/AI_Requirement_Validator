"""Shared spaCy preprocessing for requirement analysis."""

from dataclasses import dataclass
import re
import unicodedata

from nlp_loader import get_nlp


_WHITESPACE = re.compile(r"\s+")
_UNIT_PATTERN = re.compile(
    r"(?P<number>\d+(?:[.,]\d+)?)\s*(?P<unit>"
    r"ms|milliseconds?|seconds?|minutes?|hours?|days?|%|percent|requests?"
    r"|users?|concurrent|mb|gb|kb)\b",
    re.IGNORECASE,
)
_UNIT_WORD_PATTERN = re.compile(
    r"\b(ms|milliseconds?|seconds?|minutes?|hours?|days?|%|percent|"
    r"requests?|users?|concurrent|mb|gb|kb)\b",
    re.IGNORECASE,
)
_CONDITION_WORDS = {"if", "when", "unless", "after", "before", "until", "once"}


def normalize_requirement(text: str) -> str:
    """Normalize presentation noise without removing semantic words."""
    if not isinstance(text, str):
        raise TypeError("Requirement text must be a string.")
    normalized = unicodedata.normalize("NFKC", text)
    return _WHITESPACE.sub(" ", normalized).strip()


@dataclass(frozen=True)
class ParsedRequirement:
    """Original text plus the linguistic evidence used by analyzers."""

    original_text: str
    normalized_text: str
    doc: object
    tokens: tuple[str, ...]
    lemmas: tuple[str, ...]
    subjects: tuple[str, ...]
    actions: tuple[str, ...]
    objects: tuple[str, ...]
    negations: tuple[str, ...]
    conditions: tuple[str, ...]
    numbers: tuple[str, ...]
    units: tuple[str, ...]

    @property
    def words(self) -> frozenset[str]:
        return frozenset(token.casefold() for token in self.tokens if token.isalnum())


def _doc_to_parsed(original_text: str, normalized: str, doc) -> ParsedRequirement:
    content_tokens = tuple(token.text for token in doc if not token.is_space)
    lemmas = tuple(
        token.lemma_.casefold()
        for token in doc
        if not token.is_space and not token.is_punct
    )
    subjects = tuple(
        token.text
        for token in doc
        if token.dep_ in {"nsubj", "nsubjpass", "csubj", "agent"}
    )
    actions = tuple(
        token.lemma_.casefold()
        for token in doc
        if token.pos_ in {"VERB", "AUX"} and token.dep_ in {"ROOT", "conj", "xcomp", "ccomp"}
    )
    objects = tuple(
        token.text
        for token in doc
        if token.dep_ in {"obj", "dobj", "attr", "dative", "obl", "pobj"}
    )
    negations = tuple(
        token.text
        for token in doc
        if token.dep_ == "neg" or token.text.casefold() in {"not", "never", "without", "neither"}
    )
    conditions = tuple(
        token.text
        for token in doc
        if token.text.casefold() in _CONDITION_WORDS
        or token.dep_ in {"advcl", "mark"}
    )
    numbers = tuple(token.text for token in doc if token.like_num)
    unit_values = [
        match.group("unit").casefold()
        for match in _UNIT_PATTERN.finditer(normalized)
    ]
    unit_values.extend(
        match.group(1).casefold()
        for match in _UNIT_WORD_PATTERN.finditer(normalized)
    )
    units = tuple(dict.fromkeys(unit_values))
    return ParsedRequirement(
        original_text=original_text,
        normalized_text=normalized,
        doc=doc,
        tokens=content_tokens,
        lemmas=lemmas,
        subjects=subjects,
        actions=actions,
        objects=objects,
        negations=negations,
        conditions=conditions,
        numbers=numbers,
        units=units,
    )


def split_clauses(text: str) -> list[str]:
    """Split compound requirements into candidate individual sub-clauses."""
    normalized = normalize_requirement(text)
    # Split on semicolons or strong conjunctions
    split_pattern = re.compile(
        r";\s*|\b(?:and then|as well as|furthermore|in addition to this)\b",
        re.IGNORECASE,
    )
    raw_parts = [p.strip() for p in split_pattern.split(normalized) if p.strip()]
    if len(raw_parts) > 1:
        return raw_parts

    # Split on coordinate conjunction between clauses e.g. ", and "
    coord_pattern = re.compile(r",\s*(?:and|but)\s+", re.IGNORECASE)
    parts = [p.strip() for p in coord_pattern.split(normalized) if p.strip()]
    if len(parts) > 1 and all(len(p.split()) >= 3 for p in parts):
        return parts

    return [normalized]


def preprocess_requirement(text: str) -> ParsedRequirement:
    """Parse one requirement once so all analyzers share the same evidence."""
    normalized = normalize_requirement(text)
    doc = get_nlp()(normalized)
    return _doc_to_parsed(text, normalized, doc)


def preprocess_requirements_batch(texts: list[str], batch_size: int = 64) -> list[ParsedRequirement]:
    """Parse a batch of requirements efficiently using spaCy pipe."""
    normalized_list = [normalize_requirement(t) for t in texts]
    nlp = get_nlp()
    pipe_kwargs = {"batch_size": batch_size}
    if "ner" in nlp.pipe_names:
        pipe_kwargs["disable"] = ["ner"]
    docs = list(nlp.pipe(normalized_list, **pipe_kwargs))
    return [
        _doc_to_parsed(orig, norm, doc)
        for orig, norm, doc in zip(texts, normalized_list, docs)
    ]
