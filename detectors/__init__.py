"""Pluggable dependency detector package for ReqVerify."""

from detectors.contract import (
    VALID_CAPABILITIES,
    VALID_DEPENDENCY_TYPES,
    VALID_STATUSES,
    Dependency,
    DependencyDetector,
    DetectorContext,
    DetectorResult,
    RequirementRecord,
    compute_config_hash,
    compute_pair_cache_key,
)

__all__ = [
    "VALID_CAPABILITIES",
    "VALID_DEPENDENCY_TYPES",
    "VALID_STATUSES",
    "Dependency",
    "DependencyDetector",
    "DetectorContext",
    "DetectorResult",
    "RequirementRecord",
    "compute_config_hash",
    "compute_pair_cache_key",
]
