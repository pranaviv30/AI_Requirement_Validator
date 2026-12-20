"""Rule-based dependency detector implementing the shared DependencyDetector contract."""

from time import perf_counter
from typing import Any, List, Sequence, Tuple

from dependency_detector import detect_dependencies
from detectors.contract import (
    Dependency,
    DetectorContext,
    DetectorResult,
    RequirementRecord,
)
from nlp_preprocessing import preprocess_requirements_batch


def _split_evidence(raw_evidence: str) -> Tuple[str, str]:
    """Split 'source_phrase -> target_phrase' evidence into (evidence_source, evidence_target)."""
    text = (raw_evidence or "").strip()
    if "->" in text:
        left, right = text.split("->", 1)
        return left.strip(), right.strip()
    return text, ""


class RuleNeedsProducesDetector:
    """Wraps the domain-general R1-R6 dependency rules behind the shared detector protocol."""

    name = "rule_needs_produces"
    version = "1.0.0"
    required_capabilities = ("text", "parse")

    def analyze(
        self,
        requirements: Sequence[RequirementRecord],
        context: DetectorContext,
    ) -> DetectorResult:
        t0 = perf_counter()
        req_list = list(requirements)
        if not req_list:
            return DetectorResult(
                detector_name=self.name,
                detector_version=self.version,
                config_hash=context.config_hash,
                status="ok",
                dependencies=[],
                warnings=[],
                elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
                error=None,
            )

        req_ids = [r.id for r in req_list]
        parsed_reqs: List[Any] = []
        missing_indices: List[int] = []
        for idx, rec in enumerate(req_list):
            if rec.parse is not None:
                parsed_reqs.append(rec.parse)
            else:
                parsed_reqs.append(None)
                missing_indices.append(idx)

        if missing_indices:
            batch_parsed = preprocess_requirements_batch([req_list[i].text for i in missing_indices])
            for pos, orig_idx in enumerate(missing_indices):
                parsed_reqs[orig_idx] = batch_parsed[pos]

        raw = detect_dependencies(req_ids, parsed_reqs, patterns=context.patterns)
        deps: List[Dependency] = []
        for item in raw.get("direct_dependencies", []):
            ev_src, ev_tgt = _split_evidence(str(item.get("evidence", "")))
            deps.append(
                Dependency(
                    source_id=str(item["source_id"]),
                    target_id=str(item["target_id"]),
                    type=str(item.get("type", "mandatory")),
                    method="rule",
                    detector_name=self.name,
                    detector_version=self.version,
                    evidence_source=ev_src,
                    evidence_target=ev_tgt,
                    confidence=None,
                    rule_id=str(item.get("rule_id") or "") or None,
                )
            )

        return DetectorResult(
            detector_name=self.name,
            detector_version=self.version,
            config_hash=context.config_hash,
            status="ok",
            dependencies=deps,
            warnings=[],
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
            error=None,
        )
