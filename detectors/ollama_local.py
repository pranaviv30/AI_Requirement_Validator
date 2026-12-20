"""Local Ollama adapter for dependency detection (127.0.0.1 only, no retries)."""

import json
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse
import urllib.request

from detectors.contract import (
    VALID_DEPENDENCY_TYPES,
    Dependency,
    DetectorContext,
    DetectorResult,
    RequirementRecord,
    compute_pair_cache_key,
)


def _validate_loopback_host(host: str) -> str:
    parsed = urlparse(host.strip())
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1":
        raise ValueError(f"ollama_local only allows http://127.0.0.1, got '{host}'.")
    return host.rstrip("/")


class OllamaLocalDetector:
    """Calls a local Ollama instance on 127.0.0.1 with format='json', stream=False, no retries."""

    name = "ollama_local"
    version = "1.0.0"
    required_capabilities = ("text", "local_model")

    def __init__(self, backend: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None):
        self._backend = backend

    def _http_call(self, host: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        if self._backend is not None:
            return self._backend(payload, timeout_sec)
        url = f"{host}/api/chat"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def analyze(self, requirements, context: DetectorContext) -> DetectorResult:
        t0 = perf_counter()
        settings = context.settings or {}
        try:
            host = _validate_loopback_host(str(settings.get("host") or "http://127.0.0.1:11434"))
        except ValueError as exc:
            return DetectorResult(
                detector_name=self.name,
                detector_version=self.version,
                config_hash=context.config_hash,
                status="disabled",
                dependencies=[],
                warnings=[],
                elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
                error=str(exc),
            )

        model = str(settings.get("model") or "qwen2.5:1.5b")
        temperature = float(settings.get("temperature", 0))
        max_tokens = int(settings.get("max_tokens", 200))
        timeout_sec = float(settings.get("pair_timeout_sec", context.timeout_sec or 30.0))

        req_list = list(requirements)
        total_pairs = max(0, len(req_list) * (len(req_list) - 1))
        done = 0
        deps: List[Dependency] = []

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
                    payload = {
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Does Requirement A depend on Requirement B?\nRequirement A: {a.text}\nRequirement B: {b.text}",
                            }
                        ],
                        "format": "json",
                        "stream": False,
                        "options": {"temperature": temperature, "num_predict": max_tokens},
                    }
                    raw_resp = self._http_call(host, payload, timeout_sec)
                    content = raw_resp.get("message", {}).get("content", "{}")
                    parsed = json.loads(content) if isinstance(content, str) else dict(content)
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
                            method="ollama",
                            detector_name=self.name,
                            detector_version=self.version,
                            evidence_source=str(parsed.get("quote_a") or ""),
                            evidence_target=str(parsed.get("quote_b") or ""),
                            confidence=None,
                            rule_id=None,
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
