"""Remote LLM adapter stub (disabled by default; explicit flag + env key required; never logs text)."""

import logging
import os
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence

from detectors.contract import (
    VALID_DEPENDENCY_TYPES,
    Dependency,
    DetectorContext,
    DetectorResult,
    RequirementRecord,
    compute_pair_cache_key,
)

LOGGER = logging.getLogger(__name__)


class RemoteLLMDetector:
    """Optional outbound LLM detector. Never logs requirement text."""

    name = "remote_llm"
    version = "1.0.0"
    required_capabilities = ("text", "network")

    def __init__(self, backend: Optional[Callable[[str, str, str], Dict[str, Any]]] = None):
        self._backend = backend

    def analyze(
        self,
        requirements: Sequence[RequirementRecord],
        context: DetectorContext,
    ) -> DetectorResult:
        t0 = perf_counter()
        settings = context.settings or {}
        warning_msg = str(
            settings.get("warning")
            or "Warning: requirement text leaves this machine when remote_llm is enabled."
        )

        if not bool(settings.get("allow_outbound", False)):
            return DetectorResult(
                detector_name=self.name,
                detector_version=self.version,
                config_hash=context.config_hash,
                status="disabled",
                dependencies=[],
                warnings=[warning_msg],
                elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
                error="Disabled: allow_outbound is false.",
            )

        api_key_env = str(settings.get("api_key_env") or "REQVERIFY_REMOTE_LLM_KEY")
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            return DetectorResult(
                detector_name=self.name,
                detector_version=self.version,
                config_hash=context.config_hash,
                status="disabled",
                dependencies=[],
                warnings=[warning_msg],
                elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
                error=f"Disabled: environment variable {api_key_env} is not set.",
            )

        if self._backend is None:
            return DetectorResult(
                detector_name=self.name,
                detector_version=self.version,
                config_hash=context.config_hash,
                status="disabled",
                dependencies=[],
                warnings=[warning_msg],
                elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
                error="No remote LLM transport configured.",
            )

        req_list = list(requirements)
        total_pairs = max(0, len(req_list) * (len(req_list) - 1))
        done = 0
        deps: List[Dependency] = []

        # Log only aggregate count; never log requirement text
        LOGGER.info("Running remote_llm detector across %d requirements.", len(req_list))

        for a in req_list:
            for b in req_list:
                if a.id == b.id:
                    continue
                done += 1
                if context.progress_cb:
                    context.progress_cb(self.name, done, total_pairs)

                cache_key = compute_pair_cache_key(self.name, self.version, context.config_hash, a.text, b.text)
                cached = context.cache_get(cache_key) if context.cache_get else None
                if cached is not None:
                    parsed = cached
                else:
                    parsed = self._backend(a.text, b.text, api_key)
                    if context.cache_set:
                        context.cache_set(cache_key, parsed)

                ans = str(parsed.get("answer", "")).strip().lower()
                if ans == "yes" or parsed.get("depends") is True:
                    dep_type = str(parsed.get("type") or "mandatory").strip().lower()
                    if dep_type not in VALID_DEPENDENCY_TYPES:
                        dep_type = "mandatory"
                    deps.append(
                        Dependency(
                            source_id=a.id,
                            target_id=b.id,
                            type=dep_type,
                            method="remote_llm",
                            detector_name=self.name,
                            detector_version=self.version,
                            evidence_source=str(parsed.get("quote_a") or ""),
                            evidence_target=str(parsed.get("quote_b") or ""),
                            confidence=parsed.get("confidence"),
                            rule_id=None,
                        )
                    )

        return DetectorResult(
            detector_name=self.name,
            detector_version=self.version,
            config_hash=context.config_hash,
            status="ok",
            dependencies=deps,
            warnings=[warning_msg],
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
            error=None,
        )
