"""Check completeness, labeler count, and minimum sample thresholds for labeled CSVs."""

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REQ_MIN = 100
PAIR_MIN = 50


def inspect_labeled_file(path: str, kind: str, minimum: int) -> dict:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    total_rows = len(rows)
    completed = 0
    labelers = set()

    for r in rows:
        labeler = (r.get("labeler") or "").strip()
        if labeler:
            labelers.add(labeler)
        if kind == "requirements":
            label_cols = [
                "ambiguity", "missing_actor", "missing_action", "missing_object",
                "multiple_actions", "word_limit", "vague_nfr", "incomplete_criteria", "placeholder",
            ]
            if any((r.get(c) or "").strip() != "" for c in label_cols):
                completed += 1
        else:
            if (r.get("label") or "").strip() != "":
                completed += 1

    meets_min = completed >= minimum
    return {
        "file": path,
        "kind": kind,
        "total_rows": total_rows,
        "completed_labels": completed,
        "distinct_labelers": len(labelers),
        "minimum_required": minimum,
        "meets_minimum": meets_min,
    }


def main():
    req_info = inspect_labeled_file(
        os.path.join(ROOT, "data", "labeled", "requirements_labeled.csv"),
        "requirements",
        REQ_MIN,
    )
    pair_info = inspect_labeled_file(
        os.path.join(ROOT, "data", "labeled", "pairs_labeled.csv"),
        "pairs",
        PAIR_MIN,
    )
    for info in (req_info, pair_info):
        print(
            f"{info['file']}: rows={info['total_rows']}, "
            f"completed={info['completed_labels']}, "
            f"distinct_labelers={info['distinct_labelers']}, "
            f"minimum={info['minimum_required']}, "
            f"meets_minimum={info['meets_minimum']}"
        )


if __name__ == "__main__":
    main()
