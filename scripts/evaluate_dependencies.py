"""Evaluate one or more dependency detectors on labelled CSV datasets and write docs/dependency_comparison.md."""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detectors.contract import RequirementRecord
from detectors.registry import load_detector_entries, run_dependency_detectors
from nlp_preprocessing import normalize_requirement, preprocess_requirements_batch


def load_labelled_csv(csv_path: Path) -> Tuple[List[RequirementRecord], Set[Tuple[str, str]], Dict[Tuple[str, str], str], Dict[str, str]]:
    """Load requirements, expected directed pairs, expected types, and label_status from a labelled CSV."""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    texts = [r["text"].strip() for r in rows]
    parsed = preprocess_requirements_batch(texts) if texts else []

    records: List[RequirementRecord] = []
    expected_pairs: Set[Tuple[str, str]] = set()
    expected_types: Dict[Tuple[str, str], str] = {}
    label_statuses: Dict[str, str] = {}

    for idx, row in enumerate(rows):
        rid = row["req_id"].strip()
        txt = row["text"].strip()
        label_statuses[rid] = (row.get("label_status") or "seed-unverified").strip()
        records.append(
            RequirementRecord(
                id=rid,
                text=txt,
                normalized_text=parsed[idx].normalized_text if idx < len(parsed) else normalize_requirement(txt),
                parse=parsed[idx] if idx < len(parsed) else None,
            )
        )
        targets = [t.strip() for t in (row.get("expected_targets") or "").split(";") if t.strip()]
        types = [t.strip() for t in (row.get("expected_types") or "").split(";") if t.strip()]
        for tidx, tgt in enumerate(targets):
            expected_pairs.add((rid, tgt))
            expected_types[(rid, tgt)] = types[tidx] if tidx < len(types) else "mandatory"

    return records, expected_pairs, expected_types, label_statuses


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return prec, rec, f1


def evaluate_detector_on_csv(detector_entry: Dict[str, Any], csv_path: Path) -> Dict[str, Any]:
    """Run a single detector entry on a labelled CSV and return overall + per-type metrics."""
    records, expected_pairs, expected_types, label_statuses = load_labelled_csv(csv_path)
    entry = dict(detector_entry)
    entry["enabled"] = True

    results, merged = run_dependency_detectors(records, entries=[entry])
    res = results[0]
    predicted_pairs = {(d.source_id, d.target_id) for d in res.dependencies} if res.status == "ok" else set()
    predicted_by_pair = {(d.source_id, d.target_id): d.type for d in res.dependencies} if res.status == "ok" else {}

    tp = len(predicted_pairs & expected_pairs)
    fp = len(predicted_pairs - expected_pairs)
    fn = len(expected_pairs - predicted_pairs)
    prec, rec, f1 = _prf(tp, fp, fn)

    all_types = sorted(set(expected_types.values()) | set(predicted_by_pair.values()))
    per_type: Dict[str, Dict[str, Any]] = {}
    for dtype in all_types:
        exp_t = {p for p, t in expected_types.items() if t == dtype}
        pred_t = {p for p, t in predicted_by_pair.items() if t == dtype}
        t_tp = len(exp_t & pred_t)
        t_fp = len(pred_t - exp_t)
        t_fn = len(exp_t - pred_t)
        t_p, t_r, t_f1 = _prf(t_tp, t_fp, t_fn)
        per_type[dtype] = {
            "tp": t_tp, "fp": t_fp, "fn": t_fn,
            "precision": t_p, "recall": t_r, "f1": t_f1,
        }

    return {
        "dataset": csv_path.name,
        "label_status": ", ".join(sorted(set(label_statuses.values()))),
        "detector": res.detector_name,
        "version": res.detector_version,
        "status": res.status,
        "elapsed_ms": res.elapsed_ms,
        "failures": 0 if res.status == "ok" else 1,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": prec, "recall": rec, "f1": f1,
        "per_type": per_type,
    }


def write_comparison_markdown(rows: List[Dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# Dependency Detector Comparison",
        "",
        "| Dataset | Label Status | Detector | Status | Precision | Recall | F1 | Time (ms) | Failures |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['label_status']} | {r['detector']} v{r['version']} | {r['status']} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['elapsed_ms']:.2f} | {r['failures']} |"
        )
    lines.append("")
    lines.append("## Per-Type Breakdown")
    lines.append("")
    lines.append("| Dataset | Detector | Type | TP | FP | FN | Precision | Recall | F1 |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        for dtype, m in r["per_type"].items():
            lines.append(
                f"| {r['dataset']} | {r['detector']} | {dtype} | {m['tp']} | {m['fp']} | {m['fn']} | "
                f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate dependency detectors on labelled CSVs.")
    parser.add_argument(
        "--detectors",
        nargs="+",
        default=["rule_needs_produces"],
        help="Detector names from config.yaml",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "tests/data/dependency_rdm_8.csv",
            "evaluation/unverified/dependency_test12_unverified.csv",
            "evaluation/unverified/dependency_hospital_unverified.csv",
            "evaluation/unverified/dependency_university_unverified.csv",
        ],
        help="Labelled CSV paths",
    )
    parser.add_argument(
        "--out",
        default="docs/dependency_comparison.md",
        help="Output markdown path",
    )
    args = parser.parse_args()

    entries_by_name = {e["name"]: e for e in load_detector_entries()}
    all_rows: List[Dict[str, Any]] = []
    for det_name in args.detectors:
        if det_name not in entries_by_name:
            raise SystemExit(f"Unknown detector '{det_name}'. Available: {sorted(entries_by_name)}")
        for ds in args.datasets:
            p = Path(ds)
            if not p.is_absolute():
                p = ROOT / p
            res = evaluate_detector_on_csv(entries_by_name[det_name], p)
            all_rows.append(res)
            print(
                f"{res['dataset']} [{res['detector']}]: P={res['precision']:.4f} R={res['recall']:.4f} "
                f"F1={res['f1']:.4f} ({res['elapsed_ms']:.2f}ms, failures={res['failures']})"
            )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    write_comparison_markdown(all_rows, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
