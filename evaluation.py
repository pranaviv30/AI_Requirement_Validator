"""Evaluation metrics, deterministic 60/40 split, threshold calibration, and provisional warnings."""

import csv
import json
import os
import random
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from conflict_detector import detailed_conflict_detection
from duplicate_detector import get_embedding
from requirement_validator import validate_requirement_detailed

PROVISIONAL_WARNING = "Metrics are provisional. Labels have not been verified by a second person."
ILLUSTRATIVE_WARNING = "Illustrative only. Seed files have fewer than 100 requirements or 50 pairs."
REQ_MINIMUM = 100
PAIR_MINIMUM = 50
PAPER_DEFAULT_THRESHOLD = 0.78

_DEFECT_TO_ISSUE = {
    "ambiguity": "Ambiguity",
    "missing_actor": "Missing Actor",
    "missing_action": "Missing Action",
    "missing_object": "Missing Object",
    "multiple_actions": "Multiple Actions",
    "word_limit": "Word Limit",
    "vague_nfr": "Vague Non-Functional Requirement",
    "incomplete_criteria": "Incomplete Acceptance Criteria",
    "placeholder": "Placeholder Term",
}


def load_labels(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def split_dataset(rows: List[Any], tuning_ratio: float = 0.60, seed: int = 42) -> tuple[List[Any], List[Any]]:
    """Deterministic 60% tuning / 40% test split with fixed seed."""
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    cutoff = int(len(rows) * tuning_ratio)
    tuning = [rows[i] for i in indices[:cutoff]]
    test = [rows[i] for i in indices[cutoff:]]
    return tuning, test


def binary_metrics(actual: List[int], predicted: List[int], include_accuracy: bool = True, illustrative: bool = False) -> Dict[str, Any]:
    actual = [int(a) for a in actual]
    predicted = [int(p) for p in predicted]
    tp = sum(a == p == 1 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    tn = sum(a == p == 0 for a, p in zip(actual, predicted))

    precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0
    accuracy = round((tp + tn) / len(actual), 4) if actual else 0.0

    out: Dict[str, Any] = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": [[tn, fp], [fn, tp]]},
        "support": len(actual),
    }
    if include_accuracy:
        out["accuracy"] = accuracy
    if illustrative:
        out["note"] = "Illustrative only."
    return out


def compute_cohens_kappa(
    labels_a: List[str],
    labels_b: List[str],
) -> Any:
    """Compute Cohen's kappa only when two label sets exist."""
    if not labels_a or not labels_b or len(labels_a) != len(labels_b):
        return "Not computed: only one labeler."
    n = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    cats = set(labels_a) | set(labels_b)
    expected = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1.0 - expected), 4)


def _label_status_summary(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for r in rows:
        st = (r.get("label_status") or "seed-unverified").strip()
        counts[st] = counts.get(st, 0) + 1
    has_unverified = any(k != "verified" for k in counts)
    return {
        "total_rows": len(rows),
        "status_counts": counts,
        "has_unverified": has_unverified,
        "warning": PROVISIONAL_WARNING if has_unverified else None,
    }


def evaluate_requirements(
    req_path: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate per-defect detection metrics on the 40% held-out test split."""
    req_path = req_path or os.path.join("data", "labeled", "requirements_labeled.csv")
    rows = load_labels(req_path)
    if not rows:
        return {"error": f"No rows in {req_path}"}

    _, test_rows = split_dataset(rows, tuning_ratio=0.60, seed=seed)
    status_info = _label_status_summary(rows)
    below_min = len(rows) < REQ_MINIMUM

    per_defect: Dict[str, Any] = {}
    predicted_issues_per_row = [
        {iss["issue_type"] for iss in validate_requirement_detailed(r["text"])}
        for r in test_rows
    ]

    for col, issue_name in _DEFECT_TO_ISSUE.items():
        actual = [int(r.get(col, 0)) for r in test_rows]
        predicted = [1 if issue_name in iss_set else 0 for iss_set in predicted_issues_per_row]
        per_defect[col] = binary_metrics(
            actual,
            predicted,
            include_accuracy=not below_min,
            illustrative=below_min,
        )

    return {
        "dataset": req_path,
        "total_rows": len(rows),
        "meets_minimum_100": not below_min,
        "test_support": len(test_rows),
        "label_status": status_info,
        "per_defect": per_defect,
    }


def evaluate_pairs_and_calibrate(
    pairs_path: Optional[str] = None,
    req_path: Optional[str] = None,
    start: float = 0.70,
    end: float = 0.95,
    step: float = 0.01,
    seed: int = 42,
) -> Dict[str, Any]:
    """Tune duplicate threshold on 60% dev split (0.70..0.95 step 0.01), then report on 40% test split."""
    pairs_path = pairs_path or os.path.join("data", "labeled", "pairs_labeled.csv")
    req_path = req_path or os.path.join("data", "labeled", "requirements_labeled.csv")

    pairs = load_labels(pairs_path)
    reqs = load_labels(req_path)
    if not pairs or not reqs:
        return {"error": "Missing pairs or requirements labeled CSV"}

    req_text_map = {r["req_id"]: r["text"] for r in reqs}
    status_info = _label_status_summary(pairs)
    below_min = len(pairs) < PAIR_MINIMUM or len(reqs) < REQ_MINIMUM

    tuning_pairs, test_pairs = split_dataset(pairs, tuning_ratio=0.60, seed=seed)

    def _pair_sim(p: Dict[str, str]) -> float:
        t1 = req_text_map.get(p["req_id_a"], "")
        t2 = req_text_map.get(p["req_id_b"], "")
        e1, e2 = get_embedding(t1), get_embedding(t2)
        return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

    tuning_sims = [_pair_sim(p) for p in tuning_pairs]
    tuning_dup_actual = [1 if p["label"] == "duplicate" else 0 for p in tuning_pairs]

    # Choose lowest threshold in [0.70, 0.95] where dev precision >= 0.80; else keep paper default 0.78
    chosen_thresh = None
    sweep = []
    curr = start
    while curr <= end + 1e-9:
        t = round(curr, 2)
        preds = [1 if s >= t else 0 for s in tuning_sims]
        m = binary_metrics(
            tuning_dup_actual,
            preds,
            include_accuracy=not below_min,
            illustrative=below_min,
        )
        sweep.append({"threshold": t, **m})
        if chosen_thresh is None and (m["tp"] + m["fp"]) > 0 and m["precision"] >= 0.80:
            chosen_thresh = t
        curr += step

    if chosen_thresh is None:
        chosen_thresh = PAPER_DEFAULT_THRESHOLD
        threshold_note = (
            f"No threshold in {start:.2f}..{end:.2f} reached precision >= 0.80 on dev split; "
            f"keeping paper default {PAPER_DEFAULT_THRESHOLD:.2f}."
        )
    else:
        threshold_note = f"Lowest threshold on dev split with precision >= 0.80 is {chosen_thresh:.2f}."

    # Report ONLY on held-out 40% test split
    test_sims = [_pair_sim(p) for p in test_pairs]
    test_dup_actual = [1 if p["label"] == "duplicate" else 0 for p in test_pairs]
    test_dup_pred = [1 if s >= chosen_thresh else 0 for s in test_sims]
    test_dup_metrics = binary_metrics(
        test_dup_actual,
        test_dup_pred,
        include_accuracy=not below_min,
        illustrative=below_min,
    )

    all_sims = tuning_sims + test_sims
    related_band_count = sum(1 for s in all_sims if 0.70 <= s < chosen_thresh)
    related_band_test_count = sum(1 for s in test_sims if 0.70 <= s < chosen_thresh)

    # Conflict evaluation on held-out test split
    test_cnf_actual = [1 if p["label"] == "conflict" else 0 for p in test_pairs]
    test_cnf_pred = []
    for p in test_pairs:
        t1 = req_text_map.get(p["req_id_a"], "")
        t2 = req_text_map.get(p["req_id_b"], "")
        found = detailed_conflict_detection([t1, t2], enable_nli=False)
        test_cnf_pred.append(1 if found else 0)
    test_cnf_metrics = binary_metrics(
        test_cnf_actual,
        test_cnf_pred,
        include_accuracy=not below_min,
        illustrative=below_min,
    )

    return {
        "dataset": pairs_path,
        "total_pairs": len(pairs),
        "meets_minimum_50": len(pairs) >= PAIR_MINIMUM,
        "tuning_support": len(tuning_pairs),
        "test_support": len(test_pairs),
        "label_status": status_info,
        "optimal_threshold_from_tuning": chosen_thresh,
        "threshold_selection_note": threshold_note,
        "related_manual_band_0_70_to_threshold": related_band_count,
        "related_manual_band_test_count": related_band_test_count,
        "tuning_sweep": sweep,
        "test_duplicate_metrics": test_dup_metrics,
        "test_conflict_metrics": test_cnf_metrics,
    }


def run_full_evaluation(
    second_label_path: Optional[str] = None,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full evaluation on 60/40 split and emit provisional warning when unverified."""
    req_eval = evaluate_requirements()
    pair_eval = evaluate_pairs_and_calibrate()

    cohens_kappa: Any = "Not computed: only one labeler."
    if second_label_path and os.path.exists(second_label_path):
        primary_rows = load_labels(os.path.join("data", "labeled", "requirements_labeled.csv"))
        second_rows = load_labels(second_label_path)
        if len(primary_rows) == len(second_rows):
            a_vals = [r.get("ambiguity", "0") for r in primary_rows]
            b_vals = [r.get("ambiguity", "0") for r in second_rows]
            cohens_kappa = compute_cohens_kappa(a_vals, b_vals)

    has_unverified = bool(
        req_eval.get("label_status", {}).get("has_unverified")
        or pair_eval.get("label_status", {}).get("has_unverified")
    )
    below_min = (
        not req_eval.get("meets_minimum_100", False)
        or not pair_eval.get("meets_minimum_50", False)
    )
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provisional_warning": PROVISIONAL_WARNING if has_unverified else None,
        "dataset_size_notice": (
            f"Seed files contain {req_eval.get('total_rows', 0)} requirements (minimum {REQ_MINIMUM}) "
            f"and {pair_eval.get('total_pairs', 0)} pairs (minimum {PAIR_MINIMUM}). "
            "Illustrative only."
        ) if below_min else None,
        "cohens_kappa": cohens_kappa,
        "requirements_evaluation": req_eval,
        "pairs_evaluation": pair_eval,
    }

    target_path = save_path or os.path.join("data", "evaluation_results.json")
    save_results(results, target_path)
    return results


def save_results(results: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    out = run_full_evaluation()
    print(json.dumps(out, indent=2))
