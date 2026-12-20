"""Local Hugging Face NLI adapter for dependency detection (offline-only)."""

import os
from time import perf_counter
from typing import Any, Callable, List, Optional, Sequence, Tuple

from detectors.contract import (
    Dependency,
    DetectorContext,
    DetectorResult,
    RequirementRecord,
    compute_pair_cache_key,
)


def _resolve_local_model_dir(model_name: str, models_dir: str) -> str:
    """Resolve a model name to its local snapshot directory inside models/hub."""
    if os.path.isdir(model_name):
        return model_name
    slug = f"models--{model_name.replace('/', '--')}"
    hub_dir = os.path.join(models_dir, "hub", slug)
    snapshots_dir = os.path.join(hub_dir, "snapshots")
    if os.path.isdir(snapshots_dir):
        snaps = sorted(os.listdir(snapshots_dir))
        if snaps:
            return os.path.join(snapshots_dir, snaps[-1])
    raise FileNotFoundError(f"Local model '{model_name}' not found under {models_dir}.")


class HFLocalNLIDetector:
    """Offline Hugging Face pair-scoring adapter (local_files_only=True)."""

    name = "hf_local_nli"
    version = "1.0.0"
    required_capabilities = ("text", "local_model")

    def __init__(self, backend: Optional[Callable[[str, str], Tuple[bool, float]]] = None):
        self._backend = backend

    def _build_default_backend(self, model_name: str, models_dir: str, threshold: float) -> Callable[[str, str], Tuple[bool, float]]:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        local_dir = _resolve_local_model_dir(model_name, models_dir)

        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(local_dir, local_files_only=True)
        model.eval()

        def _predict(text_a: str, text_b: str) -> Tuple[bool, float]:
            inputs = tokenizer(text_a, text_b, return_tensors="pt", truncation=True)
            with torch.no_grad():
                logits = model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=-1)
                entail_prob = float(probs[-1].item())
            return entail_prob >= threshold, round(entail_prob, 4)

        return _predict

    def judge_pair(
        self,
        text_a: str,
        text_b: str,
        backend: Callable[[str, str], Tuple[bool, float]],
    ) -> Tuple[bool, float]:
        """Score one ordered pair (A, B) -> (depends, probability)."""
        depends, prob = backend(text_a, text_b)
        return bool(depends), float(prob)

    def analyze(
        self,
        requirements: Sequence[RequirementRecord],
        context: DetectorContext,
    ) -> DetectorResult:
        t0 = perf_counter()
        settings = context.settings or {}
        model_name = str(settings.get("model_name") or "cross-encoder/nli-deberta-v3-base")
        threshold = float(settings.get("threshold", 0.5))
        default_models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        models_dir = str(settings.get("models_dir") or default_models_dir)

        backend = self._backend
        if backend is None:
            try:
                backend = self._build_default_backend(model_name, models_dir, threshold)
            except Exception as exc:
                return DetectorResult(
                    detector_name=self.name,
                    detector_version=self.version,
                    config_hash=context.config_hash,
                    status="disabled",
                    dependencies=[],
                    warnings=[],
                    elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
                    error=f"Local model unavailable: {exc}",
                )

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
                    depends = bool(cached.get("depends", False))
                    prob = float(cached.get("confidence", 0.0))
                else:
                    depends, prob = self.judge_pair(a.text, b.text, backend)
                    if context.cache_set:
                        context.cache_set(cache_key, {"depends": depends, "confidence": prob})

                if depends:
                    deps.append(
                        Dependency(
                            source_id=a.id,
                            target_id=b.id,
                            type="mandatory",
                            method="nli",
                            detector_name=self.name,
                            detector_version=self.version,
                            evidence_source=a.text,
                            evidence_target=b.text,
                            confidence=prob,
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
