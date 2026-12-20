"""Build 200 rows per issue type, 200 duplicate pairs and 200 contradiction pairs
from test.txt and testd.txt. Every row keeps its base sentence and the edit used."""
import csv
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "dataset"
N = 200
random.seed(2026)

SUBJECT = re.compile(r"^the (system|product) shall ", re.IGNORECASE)
NUMBER = re.compile(r"\d+(\.\d+)?\s*(%|seconds?|minutes?|hours?|days?|milliseconds?)?")
CONDITION = re.compile(r"\s(after|when|if|once|before|unless)\b.*$", re.IGNORECASE)
CATEGORIES = {"LF", "US", "PE", "A", "FT", "SC", "PO", "SE", "L"}
VAGUE = ["in an efficient manner", "adequately", "in a user-friendly way",
         "quickly", "as needed", "where possible"]
SYNONYMS = {"allow": "let", "display": "show", "store": "save", "delete": "remove",
            "create": "make", "view": "see", "send": "deliver"}
OPPOSITES = {"allow": "prevent", "create": "delete", "display": "hide",
             "store": "delete", "send": "block", "add": "remove", "publish": "withdraw"}


def clean(text):
    return re.sub(r"\s+", " ", text.replace("\ufffd", "'")).strip()


def load():
    categories, rows = {}, []
    for name, has_category in (("test.txt", True), ("testd.txt", False)):
        for line in (RAW / name).read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            parts = line.split(",")
            label = parts[0].strip().upper()
            if has_category and parts[-1].strip().upper() in CATEGORIES:
                category = parts[-1].strip().upper()
                text = clean(",".join(parts[1:-1]))
                categories[text.lower()] = category
            else:
                category, text = "", clean(",".join(parts[1:]))
            rows.append((label, category, text))
    seen, out = set(), []
    for label, category, text in rows:
        key = text.lower()
        if len(text) < 15 or key in seen:
            continue
        seen.add(key)
        out.append({"label": label, "category": category or categories.get(key, ""), "text": text})
    return out


def strip_numbers(t):
    t = NUMBER.sub("", t)
    t = re.sub(r"\b(within|in|under|than|no later)\s*\.", ".", t)
    t = re.sub(r"\s+", " ", t).replace(" .", ".").strip()
    return t if t.endswith(".") else t + "."


def edit(issue, base, other):
    t = base["text"]
    body = SUBJECT.sub("", t).rstrip(".")
    if issue == "clean":
        return t, "none (base sentence unchanged)"
    if issue == "ambiguity":
        word = random.choice(VAGUE)
        return f"The system shall {body} {word}.", f"added vague wording: {word}"
    if issue == "missing_actor":
        return body[:1].upper() + body[1:] + ".", "removed the subject"
    if issue == "missing_action":
        return "The system shall " + " ".join(body.split()[1:]) + ".", "removed the main verb"
    if issue == "missing_object":
        m = re.search(r"\bto \w+", body)
        cut = body[: m.end()] if m else " ".join(body.split()[:-2])
        return f"The system shall {cut}.", "removed the object"
    if issue == "multiple_actions":
        second = SUBJECT.sub("", other["text"]).rstrip(".")
        return f"The system shall {body} and {second}.", "joined a second action"
    if issue == "no_measurable_target":
        return strip_numbers(t), "removed the number and unit"
    if issue == "no_condition":
        return CONDITION.sub("", t.rstrip(".")) + ".", "removed the condition clause"
    if issue == "placeholder":
        if NUMBER.search(t):
            return NUMBER.sub("TBD", t, count=1), "replaced a value with TBD"
        return t.rstrip(".") + " TBD.", "added TBD"
    if issue == "unresolved_pronoun":
        return SUBJECT.sub("It shall ", t), "replaced the subject with a pronoun"
    if issue == "zero_target":
        return NUMBER.sub("0", t, count=1), "set the value to 0"
    raise ValueError(issue)


def build_issues(src):
    suitable = [s for s in src if SUBJECT.match(s["text"])] or src
    pools = {
        "clean": src,
        "ambiguity": suitable,
        "missing_actor": suitable,
        "missing_action": suitable,
        "missing_object": suitable,
        "multiple_actions": suitable,
        "no_measurable_target": [s for s in src if NUMBER.search(s["text"])],
        "no_condition": [s for s in src if CONDITION.search(s["text"])],
        "placeholder": suitable,
        "unresolved_pronoun": suitable,
        "zero_target": [s for s in src if NUMBER.search(s["text"])],
        "long": suitable,
    }
    rows = []
    for issue, pool in pools.items():
        if not pool:
            print(f"WARNING: no base sentences for {issue}")
            continue
        for k in range(N):
            base, other = pool[k % len(pool)], pool[(k + 1) % len(pool)]
            if issue == "long":
                parts = [base["text"], other["text"], pool[(k + 2) % len(pool)]["text"]]
                text = " ".join(p.rstrip(".") + "." for p in parts)
                note = "joined three sentences"
            else:
                text, note = edit(issue, base, other)
            rows.append({"id": f"{issue}-{k + 1:03d}", "issue": "none" if issue == "clean" else issue,
                         "text": text, "base_text": base["text"], "edit": note,
                         "label_status": "draft-unverified"})
    return rows


def build_pairs(src):
    suitable = [s["text"] for s in src if SUBJECT.match(s["text"])] or [s["text"] for s in src]
    dups, cons = [], []

    # Duplicates: same meaning by rewording.
    for base in suitable * 3:
        if len(dups) >= 100:
            break
        alt = base
        for a, b in SYNONYMS.items():
            alt, n = re.subn(rf"\b{a}\b", b, base, count=1)
            if n:
                break
        if alt != base:
            dups.append({"relation": "duplicate", "text_a": base, "text_b": alt, "pair_type": "reworded"})

    # Not duplicates: opposite action, or same action with a different actor.
    for base in suitable:
        if len([d for d in dups if d["relation"] == "not_duplicate"]) >= 100:
            break
        alt, kind = None, ""
        for a, b in OPPOSITES.items():
            if re.search(rf"\b{a}\b", base):
                alt, kind = re.sub(rf"\b{a}\b", b, base, count=1), "opposite action"
                break
        if alt is None:
            alt = re.sub(r"^the (system|product)", "The administrator", base, count=1, flags=re.I)
            kind = "different actor"
        if alt != base:
            dups.append({"relation": "not_duplicate", "text_a": base, "text_b": alt, "pair_type": kind})

    # Contradictions: negation, or a zero limit.
    for base in suitable * 3:
        if len([c for c in cons if c["relation"] == "contradiction"]) >= 100:
            break
        neg = re.sub(r"^the (system|product) shall ", lambda m: m.group(0) + "not ",
                     base, count=1, flags=re.I)
        cons.append({"relation": "contradiction", "text_a": base, "text_b": neg,
                     "pair_type": "negation"})
        if NUMBER.search(base) and len([c for c in cons if c["relation"] == "contradiction"]) < 100:
            cons.append({"relation": "contradiction", "text_a": base,
                         "text_b": NUMBER.sub("0", base, count=1), "pair_type": "zero limit"})

    # Non-contradictions: different non-zero limit, or two unrelated statements.
    for base in suitable:
        if len([c for c in cons if c["relation"] == "no_contradiction"]) >= 100:
            break
        if NUMBER.search(base):
            n = random.choice([3, 5, 7, 9])
            alt = NUMBER.sub(str(n), base, count=1)
            cons.append({"relation": "no_contradiction", "text_a": base, "text_b": alt,
                         "pair_type": "different non-zero limit"})
        else:
            other = random.choice(suitable)
            if other.split()[3:4] != base.split()[3:4]:
                cons.append({"relation": "no_contradiction", "text_a": base, "text_b": other,
                             "pair_type": "unrelated statements"})
    return dups, cons


def write(name, rows, fields):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"written {OUT / name}: {len(rows)} rows")


def main():
    src = load()
    issues = build_issues(src)
    dups, cons = build_pairs(src)
    for i, r in enumerate(dups, 1):
        r["pair_id"] = f"D{i:03d}"
        r["label_status"] = "draft-unverified"
    for i, r in enumerate(cons, 1):
        r["pair_id"] = f"C{i:03d}"
        r["label_status"] = "draft-unverified"

    write("issues_200_each.csv", issues,
          ["id", "issue", "text", "base_text", "edit", "label_status"])
    write("duplicates_200.csv", dups,
          ["pair_id", "relation", "text_a", "text_b", "pair_type", "label_status"])
    write("contradictions_200.csv", cons,
          ["pair_id", "relation", "text_a", "text_b", "pair_type", "label_status"])

    print("base sentences available:", len(src))
    print("distinct base sentences used in issues:", len({r["base_text"] for r in issues}))
    print("issue counts:", {k: sum(1 for r in issues if r["id"].startswith(k + "-"))
                            for k in sorted({r["id"].rsplit("-", 1)[0] for r in issues})})
    print("duplicate relations:", {k: sum(1 for d in dups if d["relation"] == k)
                                   for k in ("duplicate", "not_duplicate")})
    print("contradiction relations:", {k: sum(1 for c in cons if c["relation"] == k)
                                       for k in ("contradiction", "no_contradiction")})


if __name__ == "__main__":
    main()