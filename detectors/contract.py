"""Shared dependency detector contract, data types, and hashing helpers."""

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

VALID_DEPENDENCY_TYPES = ("mandatory", "optional", "functional", "technical", "data")
VALID_STATUSES = ("ok", "failed", "timeout", "disabled")
VALID_CAPABILITIES = ("text", "parse", "embeddings", "local_model", "network")


@dataclass(frozen=True)
class RequirementRecord:
    """Read-only requirement record passed to detectors (never DB-backed)."""

    id: str
    text: str
    normalized_text: str
    parse: Optional[Any] = None


@dataclass(frozen=True)
class Dependency:
    """Single directed dependency produced by one detector."""

    source_id: str
    target_id: str
    type: str
    method: str
    detector_name: str
    detector_version: str
    evidence_source: str = ""
    evidence_target: str = ""
    confidence: Optional[float] = None
    rule_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "type": self.type,
            "method": self.method,
            "detector_name": self.detector_name,
            "detector_version": self.detector_version,
            "evidence_source": self.evidence_source,
            "evidence_target": self.evidence_target,
            "confidence": self.confidence,
            "rule_id": self.rule_id,
        }


@dataclass
class DetectorResult:
    """Standardized output returned by every dependency detector."""

    detector_name: str
    detector_version: str
    config_hash: str
    status: str
    dependencies: List[Dependency] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detector_name": self.detector_name,
            "detector_version": self.detector_version,
            "config_hash": self.config_hash,
            "status": self.status,
            "dependencies": [d.to_dict() for d in self.dependencies],
            "warnings": list(self.warnings),
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
        }


@dataclass
class DetectorContext:
    """Execution context passed to detectors (read-only inputs + cache/progress hooks)."""

    settings: Dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    embeddings: Optional[Any] = None
    patterns: Optional[Dict[str, Any]] = None
    timeout_sec: float = 30.0
    progress_cb: Optional[Callable[[str, int, int], None]] = None
    cache_get: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None
    cache_set: Optional[Callable[[str, Dict[str, Any]], None]] = None


@runtime_checkable
class DependencyDetector(Protocol):
    """Protocol that every dependency detector must implement."""

    name: str
    version: str
    required_capabilities: Tuple[str, ...]

    def analyze(
        self,
        requirements: Sequence[RequirementRecord],
        context: DetectorContext,
    ) -> DetectorResult:
        ...


def compute_config_hash(settings: Optional[Dict[str, Any]]) -> str:
    """Return a stable SHA-256 hex digest of a detector's settings dictionary."""
    payload = json.dumps(settings or {}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_pair_cache_key(
    detector_name: str,
    detector_version: str,
    config_hash: str,
    text_a: str,
    text_b: str,
) -> str:
    """Return SHA-256 key for (detector_name, detector_version, config_hash, text_a, text_b)."""
    payload = "\x1f".join([detector_name, detector_version, config_hash, text_a, text_b])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
