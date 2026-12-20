"""Detector registry, config hashing, budgeted execution, caching, and result merging."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import importlib
import json
import logging
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from dependency_detector import compute_transitive_closure, detect_circular_dependencies
from detectors.contract import (
    Dependency,
    DetectorContext,
    DetectorResult,
    RequirementRecord,
    compute_config_hash,
)

LOGGER = logging.getLogger(__name__)


def load_detector_entries(yaml_config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Return configured dependency_detectors entries from config.yaml."""
    if yaml_config is None:
        import config
        yaml_config = getattr(config, "_APP_CFG", {}) or {}
    entries = yaml_config.get("dependency_detectors")
    if isinstance(entries, list) and entries:
        return entries
    return [
        {
            "name": "rule_needs_produces",
            "enabled": True,
            "class": "detectors.rule_needs_produces.RuleNeedsProducesDetector",
            "version": "1.0.0",
            "settings": {"timeout_sec": 10.0},
        }
    ]


def _import_detector_class(class_path: str):
    """Import a detector class by dotted path."""
    if not class_path or "." not in class_path:
        raise ImportError(f"Invalid detector class path: '{class_path}'")
    mod_path, cls_name = class_path.rsplit(".", 1)
    module = importlib.import_module(mod_path)
    return getattr(module, cls_name)


def _run_with_timeout(fn: Callable[[], DetectorResult], timeout_sec: float) -> DetectorResult:
    """Execute detector function within a wall-clock timeout budget."""
    if timeout_sec <= 0:
        return fn()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dep_detector")
    future = pool.submit(fn)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run_dependency_detectors(
    requirements: Sequence[RequirementRecord],
    entries: Optional[Sequence[Dict[str, Any]]] = None,
    embeddings: Optional[Any] = None,
    patterns: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    cache_get: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    cache_set: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Tuple[List[DetectorResult], Dict[str, Any]]:
    """Run all enabled detectors and merge their results."""
    cfg_entries = list(entries) if entries is not None else load_detector_entries()
    results: List[DetectorResult] = []
    req_list = list(requirements)
    req_ids = [r.id for r in req_list]

    for entry in cfg_entries:
        name = str(entry.get("name") or "unknown")
        version = str(entry.get("version") or "1.0.0")
        enabled = bool(entry.get("enabled", False))
        class_path = str(entry.get("class") or "")
        settings = dict(entry.get("settings") or {})
        cfg_hash = compute_config_hash(settings)
        timeout_sec = float(settings.get("timeout_sec", 30.0))
        entry_warnings: List[str] = []
        if settings.get("warning"):
            entry_warnings.append(str(settings["warning"]))

        if not enabled:
            results.append(
                DetectorResult(
                    detector_name=name,
                    detector_version=version,
                    config_hash=cfg_hash,
                    status="disabled",
                    dependencies=[],
                    warnings=entry_warnings,
                    elapsed_ms=0.0,
                    error="Disabled in configuration.",
                )
            )
            continue

        # Import only when enabled
        try:
            cls = _import_detector_class(class_path)
            detector = cls()
        except Exception as exc:
            results.append(
                DetectorResult(
                    detector_name=name,
                    detector_version=version,
                    config_hash=cfg_hash,
                    status="disabled",
                    dependencies=[],
                    warnings=entry_warnings,
                    elapsed_ms=0.0,
                    error=f"Unavailable ({exc}).",
                )
            )
            continue

        det_version = str(getattr(detector, "version", version))
        ctx = DetectorContext(
            settings=settings,
            config_hash=cfg_hash,
            embeddings=embeddings,
            patterns=patterns,
            timeout_sec=timeout_sec,
            progress_cb=progress_cb,
            cache_get=cache_get,
            cache_set=cache_set,
        )

        if progress_cb:
            total_pairs = max(0, len(req_list) * (len(req_list) - 1))
            progress_cb(name, 0, total_pairs)

        t0 = perf_counter()
        try:
            res = _run_with_timeout(lambda: detector.analyze(req_list, ctx), timeout_sec)
            if not res.config_hash:
                res.config_hash = cfg_hash
            if entry_warnings:
                res.warnings = list(dict.fromkeys(entry_warnings + list(res.warnings or [])))
            results.append(res)
        except FutureTimeoutError:
            elapsed = round((perf_counter() - t0) * 1000.0, 2)
            results.append(
                DetectorResult(
                    detector_name=name,
                    detector_version=det_version,
                    config_hash=cfg_hash,
                    status="timeout",
                    dependencies=[],
                    warnings=entry_warnings,
                    elapsed_ms=elapsed,
                    error=f"Timed out after {timeout_sec:.1f}s.",
                )
            )
        except Exception as exc:
            elapsed = round((perf_counter() - t0) * 1000.0, 2)
            LOGGER.warning("Detector %s failed: %s", name, exc)
            results.append(
                DetectorResult(
                    detector_name=name,
                    detector_version=det_version,
                    config_hash=cfg_hash,
                    status="failed",
                    dependencies=[],
                    warnings=entry_warnings,
                    elapsed_ms=elapsed,
                    error=str(exc),
                )
            )

    merged = merge_detector_results(req_ids, results)
    return results, merged


def merge_detector_results(
    req_ids: Sequence[str],
    results: Sequence[DetectorResult],
) -> Dict[str, Any]:
    """Merge dependencies across detectors by (source_id, target_id, type).

    Preserves every method that found each link without overwriting.
    Computes transitive closure and circular dependencies on the merged direct links.
    """
    ok_count = sum(1 for r in results if r.status == "ok")
    evaluated = ok_count > 0

    grouped: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for res in results:
        if res.status != "ok":
            continue
        for dep in res.dependencies:
            if dep.source_id == dep.target_id:
                continue
            key = (dep.source_id, dep.target_id, dep.type)
            method_entry = {
                "method": dep.method,
                "detector_name": dep.detector_name,
                "detector_version": dep.detector_version,
                "rule_id": dep.rule_id,
                "confidence": dep.confidence,
                "evidence_source": dep.evidence_source,
                "evidence_target": dep.evidence_target,
            }
            if key not in grouped:
                ev_parts = [p for p in (dep.evidence_source, dep.evidence_target) if p]
                ev_text = " -> ".join(ev_parts) if len(ev_parts) == 2 else (ev_parts[0] if ev_parts else "")
                grouped[key] = {
                    "source_id": dep.source_id,
                    "target_id": dep.target_id,
                    "type": dep.type,
                    "rule_id": dep.rule_id or "",
                    "evidence": ev_text,
                    "evidence_source": dep.evidence_source,
                    "evidence_target": dep.evidence_target,
                    "direct": True,
                    "methods": [method_entry],
                }
            else:
                existing_methods = grouped[key]["methods"]
                sig = (
                    method_entry["method"],
                    method_entry["detector_name"],
                    method_entry["detector_version"],
                    method_entry["rule_id"],
                )
                if not any(
                    (m["method"], m["detector_name"], m["detector_version"], m["rule_id"]) == sig
                    for m in existing_methods
                ):
                    existing_methods.append(method_entry)

    direct_deps = list(grouped.values())
    transitive_deps = compute_transitive_closure(req_ids, direct_deps) if evaluated else []
    cycles = detect_circular_dependencies(req_ids, direct_deps) if evaluated else []

    return {
        "evaluated": evaluated,
        "ok_detector_count": ok_count,
        "direct_dependencies": direct_deps,
        "transitive_dependencies": transitive_deps,
        "cycles": cycles,
        "detector_runs": [
            {
                "detector_name": r.detector_name,
                "detector_version": r.detector_version,
                "config_hash": r.config_hash,
                "status": r.status,
                "elapsed_ms": r.elapsed_ms,
                "error": r.error,
                "warnings": list(r.warnings),
                "dependency_count": len(r.dependencies),
            }
            for r in results
        ],
    }
