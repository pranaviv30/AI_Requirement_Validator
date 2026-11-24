"""Evaluation metrics, labeled dataset benchmarking, and semantic threshold calibration sweep."""

import csv
import json
import os
import random
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from duplicate_detector import get_embedding
from requirement_classifier import classify_category
from requirement_validator import validate_requirement_detailed


EVALUATION_COLUMNS = [
    "requirement_id", "text", "category_label",
    "ambiguity_label", "duplicate_group", "conflict_label",
]


def load_labels(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def binary_metrics(actual: List[int], predicted: List[int]) -> Dict[str, Any]:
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

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": len(actual),
    }


def classification_metrics(actual: List[str], predicted: List[str]) -> Dict[str, Any]:
    labels = sorted(set(actual).union(predicted))
    matrix = {expected: {observed: 0 for observed in labels} for expected in labels}
    correct = 0
    for expected, observed in zip(actual, predicted):
        matrix[expected][observed] += 1
        if expected == observed:
            correct += 1

    accuracy = round(correct / len(actual), 4) if actual else 0.0
    return {
        "labels": labels,
        "confusion_matrix": matrix,
        "accuracy": accuracy,
        "support": len(actual),
    }


def save_results(results: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)


def run_threshold_sweep(
    pairs_path: Optional[str] = None,
    start: float = 0.70,
    end: float = 0.95,
    step: float = 0.02,
    split_ratio: float = 0.60,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Sweep cosine similarity threshold on labeled requirement pairs and identify optimal F1 operating point."""
    if not pairs_path:
        pairs_path = os.path.join("data", "labeled", "pairs_labeled.csv")
        if not os.path.exists(pairs_path):
            pairs_path = "semantic_evaluation.csv"

    pairs = load_labels(pairs_path)
    if not pairs:
        return {"error": f"No data in {pairs_path}"}

    # Deterministic train/test split
    rng = random.Random(random_seed)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    split_idx = int(len(pairs) * split_ratio)
    train_indices = set(indices[:split_idx])

    # Compute cosine similarities for each pair
    pair_sims = []
    actual_labels = []
    for item in pairs:
        t1 = item.get("first_text", "")
        t2 = item.get("second_text", "")
        expected = int(item.get("expected_duplicate", 0))

        emb1 = get_embedding(t1)
        emb2 = get_embedding(t2)
        sim = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
        pair_sims.append(sim)
        actual_labels.append(expected)

    # Threshold sweep from start to end by step
    thresholds = []
    curr = start
    while curr <= end + 1e-5:
        thresholds.append(round(curr, 2))
        curr += step

    sweep_results = []
    best_train_f1 = -1.0
    optimal_thresh = 0.85

    for th in thresholds:
        train_actual = [actual_labels[i] for i in range(len(pairs)) if i in train_indices]
        train_pred = [1 if pair_sims[i] >= th else 0 for i in range(len(pairs)) if i in train_indices]
        train_metrics = binary_metrics(train_actual, train_pred)

        test_actual = [actual_labels[i] for i in range(len(pairs)) if i not in train_indices]
        test_pred = [1 if pair_sims[i] >= th else 0 for i in range(len(pairs)) if i not in train_indices]
        test_metrics = binary_metrics(test_actual, test_pred)

        if train_metrics["f1"] > best_train_f1:
            best_train_f1 = train_metrics["f1"]
            optimal_thresh = th

        sweep_results.append({
            "threshold": th,
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
        })

    # Final evaluation at optimal threshold on test partition
    test_actual = [actual_labels[i] for i in range(len(pairs)) if i not in train_indices]
    test_pred = [1 if pair_sims[i] >= optimal_thresh else 0 for i in range(len(pairs)) if i not in train_indices]
    final_test_metrics = binary_metrics(test_actual, test_pred)

    return {
        "optimal_threshold": optimal_thresh,
        "best_train_f1": best_train_f1,
        "test_performance": final_test_metrics,
        "sweep_curve": sweep_results,
        "total_pairs": len(pairs),
        "train_count": len(train_indices),
        "test_count": len(pairs) - len(train_indices),
    }


def evaluate_requirements(requirements_path: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate ambiguity detection and requirement category classification against labeled ground truth."""
    if not requirements_path:
        requirements_path = os.path.join("data", "labeled", "requirements_labeled.csv")
        if not os.path.exists(requirements_path):
            requirements_path = "evaluation_schema.csv"

    rows = load_labels(requirements_path)
    if not rows:
        return {"error": f"No data in {requirements_path}"}

    actual_ambiguity = []
    pred_ambiguity = []
    actual_categories = []
    pred_categories = []

    for row in rows:
        text = row.get("text", "")
        # Ground truth labels
        actual_amb = int(row.get("ambiguity_label", 0))
        actual_cat = row.get("category_label", "Functional").strip()
        actual_ambiguity.append(actual_amb)
        actual_categories.append(actual_cat)

        # Run system pipeline
        issues = validate_requirement_detailed(text)
        has_ambiguity = any(
            i.get("rule_id") in {"AMB-01", "AMB-02", "AMB-03", "TST-01"}
            or "Ambiguity" in i.get("issue_type", "")
            or "Vague" in i.get("issue_type", "")
            for i in issues
        )
        pred_ambiguity.append(1 if has_ambiguity else 0)

        pred_cat = classify_category(text)
        pred_categories.append(pred_cat)

    amb_metrics = binary_metrics(actual_ambiguity, pred_ambiguity)
    cat_metrics = classification_metrics(actual_categories, pred_categories)

    return {
        "ambiguity_detection": amb_metrics,
        "category_classification": cat_metrics,
        "total_requirements": len(rows),
    }


def run_full_evaluation() -> Dict[str, Any]:
    """Execute complete benchmarking suite and persist data/evaluation_results.json."""
    sweep_results = run_threshold_sweep()
    req_results = evaluate_requirements()

    full_results = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "semantic_duplicate_evaluation": sweep_results,
        "requirement_validation_evaluation": req_results,
    }

    out_path = os.path.join("data", "evaluation_results.json")
    save_results(full_results, out_path)
    return full_results


if __name__ == "__main__":
    results = run_full_evaluation()
    print("Full evaluation complete!")
    print(f"Optimal duplicate threshold: {results['semantic_duplicate_evaluation'].get('optimal_threshold')}")
    print(f"Duplicate Test F1: {results['semantic_duplicate_evaluation'].get('test_performance', {}).get('f1')}")
    print(f"Ambiguity F1: {results['requirement_validation_evaluation'].get('ambiguity_detection', {}).get('f1')}")
    print(f"Category Accuracy: {results['requirement_validation_evaluation'].get('category_classification', {}).get('accuracy')}")
