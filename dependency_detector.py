"""Domain-general requirement dependency feature extraction, rule engine, closure, cycles, and impact."""

from collections import deque
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from nlp_loader import get_nlp
from nlp_preprocessing import ParsedRequirement, preprocess_requirements_batch

_PATTERNS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dependency_patterns.json")


def load_dependency_patterns() -> Dict[str, Any]:
    """Load grammar and verb-group patterns from dependency_patterns.json."""
    with open(_PATTERNS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class DependencyFeatures:
    """Linguistic features extracted from a single requirement using spaCy."""

    req_id: str
    text: str
    actor: str = ""
    actor_lemmas: List[str] = field(default_factory=list)
    main_action: str = ""
    action_lemmas: List[str] = field(default_factory=list)
    obj: str = ""
    object_lemmas: List[str] = field(default_factory=list)
    precondition_clauses: List[Dict[str, Any]] = field(default_factory=list)
    state_words: List[Dict[str, str]] = field(default_factory=list)
    produced_objects: List[str] = field(default_factory=list)
    produced_by_verb: Dict[str, str] = field(default_factory=dict)
    consumed_objects: List[str] = field(default_factory=list)
    object_modifiers: Dict[str, Set[str]] = field(default_factory=dict)
    technical_terms: List[str] = field(default_factory=list)
    provided_technical_terms: List[str] = field(default_factory=list)
    optional_clauses: List[Dict[str, Any]] = field(default_factory=list)


def _norm_lemma(token) -> str:
    return (getattr(token, "lemma_", "") or getattr(token, "text", "")).strip().casefold()


def _lemmatize_as_verb(word: str) -> str:
    """Lemmatize a participial/hyphenated word in a verb frame using spaCy."""
    clean = (word or "").strip().casefold()
    if not clean:
        return ""
    try:
        nlp = get_nlp()
        doc = nlp(f"they {clean}")
        if len(doc) >= 2:
            return (doc[1].lemma_ or clean).strip().casefold()
    except Exception:
        pass
    return clean


def _collect_noun_object_lemmas(verb_token) -> List[str]:
    """Collect head lemmas of direct objects or prepositional objects attached to a verb."""
    objs: List[str] = []
    for child in verb_token.children:
        if child.dep_ in {"dobj", "obj", "attr", "oprd"} and child.pos_ in {"NOUN", "PROPN"}:
            objs.append(_norm_lemma(child))
        elif child.dep_ == "prep":
            for gc in child.children:
                if gc.dep_ == "pobj" and gc.pos_ in {"NOUN", "PROPN"}:
                    objs.append(_norm_lemma(gc))
    return list(dict.fromkeys(o for o in objs if o))


def _collect_dobj_input_nouns(verb_token) -> Tuple[List[str], List[str]]:
    """Collect (input_nouns, destination_nouns) under a verb or its direct object."""
    inputs: List[str] = []
    dests: List[str] = []
    for child in verb_token.children:
        if child.dep_ in {"dobj", "obj"} and child.pos_ in {"NOUN", "PROPN"}:
            for sub in child.subtree:
                if sub is child:
                    continue
                if sub.dep_ == "pobj" and sub.pos_ in {"NOUN", "PROPN"}:
                    if sub.head.dep_ == "prep" and sub.head.text.casefold() == "to":
                        dests.append(_norm_lemma(sub))
                    else:
                        inputs.append(_norm_lemma(sub))
        elif child.dep_ == "prep" and child.text.casefold() in {"for", "from", "in", "with"}:
            for sub in child.subtree:
                if sub.dep_ == "pobj" and sub.pos_ in {"NOUN", "PROPN"}:
                    inputs.append(_norm_lemma(sub))
    return (
        list(dict.fromkeys(i for i in inputs if i)),
        list(dict.fromkeys(d for d in dests if d)),
    )


def extract_requirement_features(
    req_id: str,
    parsed: ParsedRequirement,
    patterns: Optional[Dict[str, Any]] = None,
) -> DependencyFeatures:
    """Extract domain-general dependency features from an already-parsed requirement."""
    cfg = patterns or load_dependency_patterns()
    doc = parsed.doc
    boilerplate_actors = set(cfg.get("boilerplate_actors", []))
    generic_verbs = set(cfg.get("generic_verbs", []))
    produce_verbs = set(cfg.get("produce_verbs", []))
    consume_verbs = set(cfg.get("consume_verbs", []))
    provide_verbs = set(cfg.get("provide_verbs", []))
    modal_words = set(cfg.get("modal_words", []))
    measure_units = {u.casefold() for u in cfg.get("measure_units", [])}
    markers = sorted(cfg.get("precondition_markers", []), key=len, reverse=True)
    marker_words = {m.casefold() for m in markers}

    # 1. Actor(s): subjects, preferring non-boilerplate actor if present
    subj_tokens = [
        tok for tok in doc
        if tok.dep_ in {"nsubj", "nsubjpass", "csubj"} and tok.pos_ in {"NOUN", "PROPN", "PRON"}
    ]
    actor_lemmas = list(dict.fromkeys(_norm_lemma(t) for t in subj_tokens if _norm_lemma(t)))
    non_boiler = [a for a in actor_lemmas if a not in boilerplate_actors]
    actor = non_boiler[0] if non_boiler else (actor_lemmas[0] if actor_lemmas else "")

    # 2. Main action: lemma of the main verb (skipping generic wrapper verbs)
    verb_tokens = [
        tok for tok in doc
        if tok.pos_ == "VERB" and tok.dep_ in {"ROOT", "xcomp", "ccomp", "conj", "advcl", "relcl", "acl"}
    ]
    root_verbs = [tok for tok in doc if tok.pos_ == "VERB" and tok.dep_ == "ROOT"]
    main_verb_tok = root_verbs[0] if root_verbs else (verb_tokens[0] if verb_tokens else None)
    if main_verb_tok is not None and _norm_lemma(main_verb_tok) in generic_verbs:
        xcomp_verbs = [
            c for c in main_verb_tok.children
            if c.pos_ == "VERB" and c.dep_ in {"xcomp", "ccomp"}
        ]
        if not xcomp_verbs:
            for c in main_verb_tok.children:
                if c.dep_ in {"dobj", "obj"}:
                    xcomp_verbs.extend(
                        gc for gc in c.children
                        if gc.pos_ == "VERB" and gc.dep_ in {"xcomp", "acl", "relcl"}
                    )
        if xcomp_verbs:
            main_verb_tok = xcomp_verbs[0]
    main_action = _norm_lemma(main_verb_tok) if main_verb_tok is not None else ""

    action_lemmas = list(dict.fromkeys(
        _norm_lemma(t)
        for t in doc
        if t.pos_ == "VERB" and _norm_lemma(t) not in generic_verbs and _norm_lemma(t) not in modal_words
    ))

    # 3. Direct object head lemma (and all object lemmas, excluding measure units)
    obj = ""
    if main_verb_tok is not None:
        main_objs = [o for o in _collect_noun_object_lemmas(main_verb_tok) if o not in measure_units]
        if main_objs:
            obj = main_objs[0]
    all_obj_tokens = [
        tok for tok in doc
        if tok.dep_ in {"dobj", "obj", "pobj", "attr"} and tok.pos_ in {"NOUN", "PROPN"}
    ]
    object_lemmas = list(dict.fromkeys(
        _norm_lemma(t) for t in all_obj_tokens if _norm_lemma(t) and _norm_lemma(t) not in measure_units
    ))
    if not obj and object_lemmas:
        obj = object_lemmas[0]

    # 4. Precondition clauses after markers
    precondition_clauses: List[Dict[str, Any]] = []
    text_lower = parsed.normalized_text.casefold()
    for marker in markers:
        pattern = re.compile(rf"\b{re.escape(marker)}\b\s+([^.;]+)", re.IGNORECASE)
        for match in pattern.finditer(parsed.normalized_text):
            clause_text = match.group(1).strip()
            span_start = match.start()
            if any(abs(pc["start"] - span_start) <= 2 for pc in precondition_clauses):
                continue
            start_char = match.start(1)
            end_char = match.end(1)
            clause_tokens = [
                tok for tok in doc
                if tok.idx >= start_char and (tok.idx + len(tok.text)) <= end_char and not tok.is_space and not tok.is_punct
            ]
            clause_lemmas = list(dict.fromkeys(_norm_lemma(t) for t in clause_tokens))
            clause_verbs = list(dict.fromkeys(
                _norm_lemma(t)
                for t in clause_tokens
                if t.pos_ in {"VERB", "ADJ"} and _norm_lemma(t) not in modal_words and _norm_lemma(t) != "be"
            ))
            clause_nouns = list(dict.fromkeys(
                _norm_lemma(t) for t in clause_tokens
                if t.pos_ in {"NOUN", "PROPN"} and t.dep_ != "compound" and _norm_lemma(t) not in measure_units
            ))
            state_subjects = list(dict.fromkeys(
                _norm_lemma(t)
                for t in clause_tokens
                if t.pos_ in {"NOUN", "PROPN"} and t.dep_ == "nsubj" and t.head.pos_ in {"ADJ", "AUX"}
                and _norm_lemma(t) not in measure_units
            ))
            precondition_clauses.append({
                "marker": marker.casefold(),
                "text": clause_text,
                "start": span_start,
                "lemmas": clause_lemmas,
                "verbs": clause_verbs,
                "nouns": clause_nouns,
                "state_subjects": state_subjects,
            })

    # 5. State words: past participle or adjective modifying actor or object (excluding precondition marker words)
    state_words: List[Dict[str, str]] = []
    seen_state = set()
    for tok in doc:
        if tok.text.casefold() in marker_words:
            continue
        if tok.dep_ in {"amod", "acl"} and tok.head.pos_ in {"NOUN", "PROPN"}:
            if tok.tag_ in {"VBN", "VBD", "JJ"} or tok.pos_ in {"ADJ", "VERB"}:
                st_lemma = _norm_lemma(tok)
                if tok.tag_ in {"VBN", "VBD", "JJ"} and st_lemma.endswith("ed"):
                    st_lemma = _lemmatize_as_verb(tok.text)
                head_lemma = _norm_lemma(tok.head)
                if st_lemma and st_lemma not in modal_words and (st_lemma, head_lemma) not in seen_state:
                    seen_state.add((st_lemma, head_lemma))
                    state_words.append({
                        "word": tok.text,
                        "lemma": st_lemma,
                        "modifies": head_lemma,
                    })
    for match in re.finditer(r"\b([a-z]+-[a-z]+)\s+([a-z]+)\b", text_lower):
        mod_word, noun_word = match.group(1), match.group(2)
        base_verb = _lemmatize_as_verb(mod_word.split("-", 1)[0])
        matched_noun = next((t for t in doc if t.text.casefold() == noun_word and t.pos_ in {"NOUN", "PROPN"}), None)
        if matched_noun is not None:
            head_lemma = _norm_lemma(matched_noun)
            if (base_verb, head_lemma) not in seen_state:
                seen_state.add((base_verb, head_lemma))
                state_words.append({
                    "word": mod_word,
                    "lemma": base_verb,
                    "modifies": head_lemma,
                })

    # 6. Produced & consumed objects (excluding measure units and passive participles modifying nouns)
    state_modified_nouns = {sw["modifies"] for sw in state_words if sw.get("modifies")}
    produced_objects: List[str] = []
    produced_by_verb: Dict[str, str] = {}
    consumed_objects: List[str] = []
    object_modifiers: Dict[str, Set[str]] = {}
    for tok in doc:
        if tok.pos_ in {"NOUN", "PROPN"}:
            head_l = _norm_lemma(tok)
            if head_l and head_l not in measure_units:
                mods = {
                    _norm_lemma(c)
                    for c in tok.children
                    if c.dep_ in {"compound", "amod"} and _norm_lemma(c)
                }
                if mods:
                    object_modifiers.setdefault(head_l, set()).update(mods)
    for tok in doc:
        if tok.pos_ != "VERB":
            continue
        # Passive participle modifying a noun (e.g. "passwords stored in the database") is not active production
        is_passive_modifier = tok.dep_ in {"amod", "acl"} and tok.tag_ in {"VBN", "VBD"}
        v_lemma = _norm_lemma(tok)
        in_nouns, dest_nouns = _collect_dobj_input_nouns(tok)
        in_nouns = [n for n in in_nouns if n not in measure_units]
        dest_nouns = [n for n in dest_nouns if n not in measure_units]
        if v_lemma not in generic_verbs:
            consumed_objects.extend(in_nouns)
        if v_lemma in produce_verbs and not is_passive_modifier:
            for obj_tok_lemma in _collect_noun_object_lemmas(tok):
                if obj_tok_lemma in measure_units:
                    continue
                # An object modified by a prior-action state word (e.g. "verified item") is already existing, not newly produced
                # unless the verb is a persistence verb (store/save/record) creating the stored record.
                if (
                    v_lemma not in {"store", "save", "record"}
                    and obj_tok_lemma in state_modified_nouns
                    and any(c.dep_ in {"dobj", "obj"} and _norm_lemma(c) == obj_tok_lemma for c in tok.children)
                ):
                    consumed_objects.append(obj_tok_lemma)
                else:
                    produced_objects.append(obj_tok_lemma)
                    produced_by_verb.setdefault(obj_tok_lemma, v_lemma)
            for dn in dest_nouns:
                if dn not in measure_units:
                    produced_objects.append(dn)
                    produced_by_verb.setdefault(dn, v_lemma)
        if v_lemma in consume_verbs:
            consumed_objects.extend(o for o in _collect_noun_object_lemmas(tok) if o not in measure_units)
    produced_objects = list(dict.fromkeys(produced_objects))
    consumed_objects = list(dict.fromkeys(consumed_objects))

    # 7. Technical terms & provided technical terms
    tech_list = cfg.get("technical_terms", [])
    tech_terms = [t for t in tech_list if re.search(rf"\b{re.escape(t)}\b", text_lower)]
    provided_tech_terms: List[str] = []
    if tech_terms and (main_action in provide_verbs or main_action in produce_verbs):
        for t in tech_terms:
            if t == obj or t in produced_objects or any(t in o for o in object_lemmas):
                provided_tech_terms.append(t)

    # 8. Optional clauses
    optional_clauses: List[Dict[str, Any]] = []
    for opt_marker in cfg.get("optional_markers", []):
        pattern = re.compile(rf"\b{re.escape(opt_marker)}\b\s+([^.;]+)", re.IGNORECASE)
        for match in pattern.finditer(parsed.normalized_text):
            start_char = match.start(1)
            end_char = match.end(1)
            clause_tokens = [
                tok for tok in doc
                if tok.idx >= start_char and (tok.idx + len(tok.text)) <= end_char and not tok.is_space and not tok.is_punct
            ]
            optional_clauses.append({
                "marker": opt_marker,
                "text": match.group(1).strip(),
                "verbs": list(dict.fromkeys(
                    _norm_lemma(t) for t in clause_tokens if t.pos_ == "VERB" and _norm_lemma(t) not in modal_words
                )),
                "nouns": list(dict.fromkeys(
                    _norm_lemma(t) for t in clause_tokens if t.pos_ in {"NOUN", "PROPN"}
                )),
            })

    return DependencyFeatures(
        req_id=req_id,
        text=parsed.normalized_text,
        actor=actor,
        actor_lemmas=actor_lemmas,
        main_action=main_action,
        action_lemmas=action_lemmas,
        obj=obj,
        object_lemmas=object_lemmas,
        precondition_clauses=precondition_clauses,
        state_words=state_words,
        produced_objects=produced_objects,
        produced_by_verb=produced_by_verb,
        consumed_objects=consumed_objects,
        object_modifiers=object_modifiers,
        technical_terms=tech_terms,
        provided_technical_terms=provided_tech_terms,
        optional_clauses=optional_clauses,
    )


def extract_features_batch(
    req_ids: Sequence[str],
    parsed_reqs: Sequence[ParsedRequirement],
    patterns: Optional[Dict[str, Any]] = None,
) -> List[DependencyFeatures]:
    """Extract dependency features for a sequence of parsed requirements."""
    cfg = patterns or load_dependency_patterns()
    return [
        extract_requirement_features(rid, parsed, patterns=cfg)
        for rid, parsed in zip(req_ids, parsed_reqs)
    ]


def _add_dep(
    edges: Dict[Tuple[str, str], Dict[str, Any]],
    source_id: str,
    target_id: str,
    dep_type: str,
    rule_id: str,
    evidence: str,
) -> None:
    if not source_id or not target_id or source_id == target_id:
        return
    key = (source_id, target_id)
    if key not in edges:
        edges[key] = {
            "source_id": source_id,
            "target_id": target_id,
            "type": dep_type,
            "rule_id": rule_id,
            "evidence": evidence,
            "direct": True,
        }


def detect_dependencies(
    req_ids: Sequence[str],
    parsed_reqs: Sequence[ParsedRequirement],
    patterns: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Detect directed dependencies (R1-R6), transitive closure, and cycles."""
    cfg = patterns or load_dependency_patterns()
    generic_verbs = set(cfg.get("generic_verbs", []))
    boilerplate_actors = set(cfg.get("boilerplate_actors", []))
    features = extract_features_batch(req_ids, parsed_reqs, patterns=cfg)
    edges: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for a in features:
        a_state_lemmas = {
            sw["lemma"]: sw for sw in a.state_words
            if sw.get("lemma") and sw["lemma"] not in generic_verbs and len(sw["lemma"]) > 2
        }

        for b in features:
            if a.req_id == b.req_id:
                continue

            # R1 State (mandatory): A's precondition clause or state word has the same lemma
            # as B's main action (excluding generic/stop lemmas) and matching modified entity when present.
            b_entities = set(b.object_lemmas) | {a_lem for a_lem in b.actor_lemmas if a_lem not in boilerplate_actors}
            r1_matched = False
            for st_lemma, sw in a_state_lemmas.items():
                if b.main_action and st_lemma == b.main_action:
                    mod_noun = sw.get("modifies", "")
                    if mod_noun and b_entities and mod_noun not in b_entities:
                        continue
                    _add_dep(
                        edges, a.req_id, b.req_id, "mandatory", "R1",
                        f"'{sw['word']} {sw['modifies']}' -> '{b.main_action}'",
                    )
                    r1_matched = True
                    break
            if not r1_matched:
                for pc in a.precondition_clauses:
                    if pc["marker"] in {"after", "before", "using", "via", "through", "based on"}:
                        continue
                    for v in pc["verbs"]:
                        if v and v not in generic_verbs and v == b.main_action:
                            if pc["nouns"] and b.object_lemmas and not (set(pc["nouns"]) & set(b.object_lemmas)):
                                continue
                            _add_dep(
                                edges, a.req_id, b.req_id, "mandatory", "R1",
                                f"precondition '{pc['marker']} {pc['text']}' -> '{v}'",
                            )
                            r1_matched = True
                            break
                    if r1_matched:
                        break

            # R2 Temporal (mandatory): A's precondition uses "after"/"once"/"until" and B's main action appears in it -> A -> B.
            # If A's precondition uses "before", direction is reversed: B -> A.
            for pc in a.precondition_clauses:
                marker = pc["marker"]
                if marker in {"after", "only after", "once", "until"}:
                    matched_action = b.main_action and b.main_action not in generic_verbs and b.main_action in pc["verbs"]
                    # Also match when B's direct object is the subject of an adjective/state predicate in the clause (e.g. "payment is successful")
                    matched_pred_noun = (
                        not matched_action
                        and b.obj
                        and b.obj in pc["nouns"]
                        and b.obj in pc.get("state_subjects", [])
                    )
                    if matched_action or matched_pred_noun:
                        ev = b.main_action if matched_action else b.obj
                        _add_dep(
                            edges, a.req_id, b.req_id, "mandatory", "R2",
                            f"'{marker} {pc['text']}' -> '{ev}'",
                        )
                        break
                elif marker == "before":
                    if b.main_action and b.main_action not in generic_verbs and b.main_action in pc["verbs"]:
                        _add_dep(
                            edges, b.req_id, a.req_id, "mandatory", "R2",
                            f"'before {pc['text']}' -> '{b.main_action}'",
                        )
                        break

            # R3 Data: A consumes an object that B produces, requiring B's producing verb to be in produce_verbs
            # and the shared object head noun not to be a measure unit.
            produce_verbs = set(cfg.get("produce_verbs", []))
            measure_units = {u.casefold() for u in cfg.get("measure_units", [])}
            shared_data = [
                obj for obj in a.consumed_objects
                if obj not in measure_units
                and obj in b.produced_objects
                and b.produced_by_verb.get(obj) in produce_verbs
                and not (
                    a.object_modifiers.get(obj)
                    and b.object_modifiers.get(obj)
                    and a.object_modifiers[obj].isdisjoint(b.object_modifiers[obj])
                )
            ]
            if shared_data:
                _add_dep(
                    edges, a.req_id, b.req_id, "data", "R3",
                    f"consumes '{shared_data[0]}' produced by '{b.produced_by_verb.get(shared_data[0])}' in {b.req_id}",
                )

            # R4 Functional: A's precondition uses "using", "via", "through", or "based on" matching B's main action or object.
            for pc in a.precondition_clauses:
                if pc["marker"] in {"using", "via", "through", "based on"}:
                    match_verb = b.main_action and b.main_action not in generic_verbs and b.main_action in pc["verbs"]
                    match_obj = b.obj and b.obj in pc["nouns"]
                    if match_verb or match_obj:
                        ev = b.main_action if match_verb else b.obj
                        _add_dep(
                            edges, a.req_id, b.req_id, "functional", "R4",
                            f"'{pc['marker']} {pc['text']}' -> '{ev}'",
                        )
                        break

            # R5 Technical: A mentions a technology/component term in technical_terms, and B provides/produces that component.
            shared_tech = [t for t in a.technical_terms if t in b.provided_technical_terms]
            if shared_tech:
                _add_dep(
                    edges, a.req_id, b.req_id, "technical", "R5",
                    f"uses technical component '{shared_tech[0]}'",
                )

            # R6 Optional: A's precondition contains optional marker with B's main action.
            for oc in a.optional_clauses:
                if b.main_action and b.main_action not in generic_verbs and (
                    b.main_action in oc["verbs"] or (b.obj and b.obj in oc["nouns"])
                ):
                    _add_dep(
                        edges, a.req_id, b.req_id, "optional", "R6",
                        f"optional '{oc['marker']}' -> '{b.main_action}'",
                    )
                    break

    direct_deps = list(edges.values())
    transitive_deps = compute_transitive_closure(req_ids, direct_deps)
    cycles = detect_circular_dependencies(req_ids, direct_deps)
    return {
        "features": features,
        "direct_dependencies": direct_deps,
        "transitive_dependencies": transitive_deps,
        "cycles": cycles,
    }


def compute_transitive_closure(
    req_ids: Sequence[str],
    direct_deps: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Compute indirect (transitive) dependencies with explicit shortest paths."""
    adj: Dict[str, List[str]] = {rid: [] for rid in req_ids}
    direct_pairs: Set[Tuple[str, str]] = set()
    for d in direct_deps:
        src, dst = d["source_id"], d["target_id"]
        direct_pairs.add((src, dst))
        adj.setdefault(src, []).append(dst)

    indirect: List[Dict[str, Any]] = []
    for src in req_ids:
        visited: Dict[str, List[str]] = {src: [src]}
        q = deque([src])
        while q:
            cur = q.popleft()
            for nxt in adj.get(cur, []):
                if nxt not in visited:
                    visited[nxt] = visited[cur] + [nxt]
                    q.append(nxt)
        for dst in req_ids:
            if dst != src and dst in visited and (src, dst) not in direct_pairs:
                path_list = visited[dst]
                indirect.append({
                    "source_id": src,
                    "target_id": dst,
                    "type": "transitive",
                    "rule_id": "T",
                    "direct": False,
                    "path": " → ".join(path_list),
                    "evidence": " → ".join(path_list),
                })
    return indirect


def detect_circular_dependencies(
    req_ids: Sequence[str],
    direct_deps: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Detect directed cycles in O(V + E) using Tarjan's SCC + BFS shortest cycle per SCC."""
    adj: Dict[str, List[str]] = {rid: [] for rid in req_ids}
    for d in direct_deps:
        src, dst = d["source_id"], d["target_id"]
        if src != dst:
            adj.setdefault(src, []).append(dst)

    index_counter = [0]
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    sccs: List[List[str]] = []

    def strongconnect(start_node: str) -> None:
        call_stack: List[Tuple[str, int]] = [(start_node, 0)]
        indices[start_node] = lowlink[start_node] = index_counter[0]
        index_counter[0] += 1
        stack.append(start_node)
        on_stack.add(start_node)

        while call_stack:
            v, idx = call_stack[-1]
            neighbors = adj.get(v, [])
            if idx < len(neighbors):
                call_stack[-1] = (v, idx + 1)
                w = neighbors[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter[0]
                    index_counter[0] += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    comp: List[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) >= 2:
                        sccs.append(comp)

    for rid in req_ids:
        if rid not in indices:
            strongconnect(rid)

    cycles: List[Dict[str, Any]] = []
    for comp in sccs:
        comp_set = set(comp)
        start = sorted(comp)[0]
        # BFS inside SCC to find shortest cycle back to start
        q = deque([(start, [start])])
        visited: Set[str] = set()
        found_path: Optional[List[str]] = None
        while q and found_path is None:
            cur, path = q.popleft()
            for nxt in adj.get(cur, []):
                if nxt not in comp_set:
                    continue
                if nxt == start and len(path) >= 2:
                    found_path = path + [start]
                    break
                if nxt not in visited and nxt != start:
                    visited.add(nxt)
                    q.append((nxt, path + [nxt]))
        if found_path:
            chain = " → ".join(found_path)
            cycles.append({
                "nodes": sorted(comp),
                "path": chain,
                "message": f"Circular dependency: {chain}. Neither can be built first.",
            })
    return cycles


def compute_impact_query(
    target_req_id: str,
    direct_deps: Sequence[Dict[str, Any]],
    transitive_deps: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Return requirements that depend on target_req_id directly or indirectly."""
    direct = [d for d in direct_deps if d["target_id"] == target_req_id]
    indirect = [t for t in transitive_deps if t["target_id"] == target_req_id]
    return {"direct": direct, "indirect": indirect}


def detect_dependencies_from_texts(
    texts: Sequence[str],
    req_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Convenience helper for standalone evaluation scripts and tests."""
    ids = list(req_ids) if req_ids is not None else [f"REQ-{i:03d}" for i in range(1, len(texts) + 1)]
    parsed = preprocess_requirements_batch(list(texts), batch_size=64) if texts else []
    return detect_dependencies(ids, parsed)
