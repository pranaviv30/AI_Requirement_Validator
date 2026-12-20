"""Model loading, local models/ caching, thread tuning, and background warm-up state for ReqVerify."""

from functools import lru_cache
import logging
import os
import threading
import time

LOGGER = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
HUB_DIR = os.path.join(MODELS_DIR, "hub")
os.makedirs(HUB_DIR, exist_ok=True)
os.environ["HF_HOME"] = MODELS_DIR
os.environ["HF_HUB_CACHE"] = HUB_DIR
os.environ["SENTENCE_TRANSFORMERS_HOME"] = MODELS_DIR
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_LOAD_LOCK = threading.Lock()
_WARMUP_STARTED = False
_START_TIME = time.time()
_MODEL_LOAD_STATE = {
    "loaded": False,
    "core_ready": False,
    "nli_ready": False,
    "all_ready": False,
    "stage": "Initializing models...",
    "error": None,
    "started_at": _START_TIME,
    "timings_ms": {
        "spacy_ms": None,
        "semantic_ms": None,
        "nli_ms": None,
        "core_ready_ms": None,
    },
    "models": {
        "spacy": {"loaded": False, "time_ms": None, "error": None},
        "semantic": {"loaded": False, "time_ms": None, "error": None},
        "nli": {"loaded": False, "time_ms": None, "error": None},
    },
}


def get_models_status() -> dict:
    """Return current startup model loading status and per-model timings."""
    with _LOAD_LOCK:
        state = {
            "loaded": _MODEL_LOAD_STATE["loaded"],
            "core_ready": _MODEL_LOAD_STATE["core_ready"],
            "nli_ready": _MODEL_LOAD_STATE["nli_ready"],
            "all_ready": _MODEL_LOAD_STATE["all_ready"],
            "stage": _MODEL_LOAD_STATE["stage"],
            "error": _MODEL_LOAD_STATE["error"],
            "elapsed_seconds": int(max(0, time.time() - _MODEL_LOAD_STATE["started_at"])),
            "timings_ms": dict(_MODEL_LOAD_STATE["timings_ms"]),
            "models": {k: dict(v) for k, v in _MODEL_LOAD_STATE["models"].items()},
        }
        return state


def _set_model_state(
    loaded: bool,
    stage: str,
    error: str | None = None,
    core_ready: bool | None = None,
    nli_ready: bool | None = None,
    all_ready: bool | None = None,
) -> None:
    with _LOAD_LOCK:
        _MODEL_LOAD_STATE["loaded"] = loaded
        _MODEL_LOAD_STATE["core_ready"] = loaded if core_ready is None else core_ready
        if nli_ready is not None:
            _MODEL_LOAD_STATE["nli_ready"] = nli_ready
        if all_ready is not None:
            _MODEL_LOAD_STATE["all_ready"] = all_ready
        _MODEL_LOAD_STATE["stage"] = stage
        _MODEL_LOAD_STATE["error"] = error


def _record_model_timing(key: str, loaded: bool, time_ms: float | None, error: str | None = None) -> None:
    with _LOAD_LOCK:
        _MODEL_LOAD_STATE["models"][key] = {
            "loaded": loaded,
            "time_ms": round(time_ms, 1) if time_ms is not None else None,
            "error": error,
        }
        _MODEL_LOAD_STATE["timings_ms"][f"{key}_ms"] = round(time_ms, 1) if time_ms is not None else None


def _configure_torch_threads() -> None:
    """Limit PyTorch CPU threads to prevent oversubscription on local hardware."""
    try:
        import torch
        target_threads = max(1, min(4, os.cpu_count() or 2))
        if torch.get_num_threads() > target_threads:
            torch.set_num_threads(target_threads)
    except Exception:
        pass


@lru_cache(maxsize=1)
def get_nlp():
    """Load spaCy English pipeline with unused NER component disabled for speed."""
    try:
        import spacy
        return spacy.load("en_core_web_sm", disable=["ner"])
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is missing. Run: python -m pip install -r requirements.txt"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "The spaCy model is missing. Run: python scripts/download_models.py"
        ) from exc


def _resolve_local_model_path(model_name: str) -> str:
    """Resolve a HuggingFace repo ID to its local snapshot directory inside models/hub/ if present."""
    folder_name = "models--" + model_name.replace("/", "--")
    snapshots_dir = os.path.join(HUB_DIR, folder_name, "snapshots")
    if os.path.isdir(snapshots_dir):
        subdirs = [
            os.path.join(snapshots_dir, d)
            for d in os.listdir(snapshots_dir)
            if os.path.isdir(os.path.join(snapshots_dir, d))
        ]
        if subdirs:
            return subdirs[0]
    return model_name


@lru_cache(maxsize=2)
def get_semantic_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Load pretrained SentenceTransformer embedding model from local models/ cache only."""
    _configure_torch_threads()
    try:
        from sentence_transformers import SentenceTransformer
        resolved = _resolve_local_model_path(model_name)
        return SentenceTransformer(resolved, local_files_only=True)
    except ImportError as exc:
        raise RuntimeError(
            "Semantic detection needs sentence-transformers. Install requirements.txt."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Local model '{model_name}' not found in {MODELS_DIR}. "
            "Run: python scripts/download_models.py"
        ) from exc


@lru_cache(maxsize=1)
def get_nli_model(model_name: str = "cross-encoder/nli-deberta-v3-base"):
    """Load pretrained CrossEncoder NLI model from local models/ cache only."""
    _configure_torch_threads()
    try:
        from sentence_transformers import CrossEncoder
        resolved = _resolve_local_model_path(model_name)
        return CrossEncoder(resolved, local_files_only=True)
    except Exception as exc:
        LOGGER.info("NLI model '%s' not in local cache %s (skipping NLI): %s", model_name, MODELS_DIR, exc)
        return None


def ensure_warmup_started() -> None:
    """Start background model warm-up once if it has not been started yet."""
    global _WARMUP_STARTED
    with _LOAD_LOCK:
        if _WARMUP_STARTED or _MODEL_LOAD_STATE["core_ready"]:
            return
        _WARMUP_STARTED = True
    threading.Thread(target=warmup_models, daemon=True, name="reqverify_warmup").start()


def warmup_models() -> None:
    """Pre-warm spaCy and embedding models first (core_ready), then NLI in background."""
    global _WARMUP_STARTED
    with _LOAD_LOCK:
        _WARMUP_STARTED = True
        _MODEL_LOAD_STATE["started_at"] = time.time()

    t_start = time.perf_counter()
    try:
        _set_model_state(False, "Loading spaCy language pipeline...", core_ready=False)
        t0 = time.perf_counter()
        nlp = get_nlp()
        _ = nlp("The student system shall authenticate users within 2 seconds.")
        _record_model_timing("spacy", True, (time.perf_counter() - t0) * 1000)
    except Exception as exc:
        LOGGER.warning("spaCy warm-up failed: %s", exc)
        _record_model_timing("spacy", False, None, str(exc))
        _set_model_state(False, "spaCy failed to load", str(exc), core_ready=False)
        return

    try:
        _set_model_state(False, "Loading semantic similarity model...", core_ready=False)
        t0 = time.perf_counter()
        model = get_semantic_model()
        try:
            import torch
            with torch.inference_mode():
                _ = model.encode(
                    ["The system shall authenticate users.", "Users shall be authenticated by system."],
                    batch_size=32,
                    normalize_embeddings=True,
                )
        except ImportError:
            _ = model.encode(
                ["The system shall authenticate users.", "Users shall be authenticated by system."],
                batch_size=32,
                normalize_embeddings=True,
            )
        _record_model_timing("semantic", True, (time.perf_counter() - t0) * 1000)
    except Exception as exc:
        LOGGER.warning("SentenceTransformer warm-up failed: %s", exc)
        _record_model_timing("semantic", False, None, str(exc))
        _set_model_state(False, "Embedding model failed to load", str(exc), core_ready=False)
        return

    core_ms = round((time.perf_counter() - t_start) * 1000, 1)
    with _LOAD_LOCK:
        _MODEL_LOAD_STATE["timings_ms"]["core_ready_ms"] = core_ms
    _set_model_state(
        True,
        "Core models ready (loading NLI model in background...)",
        core_ready=True,
        nli_ready=False,
        all_ready=False,
    )

    try:
        t0 = time.perf_counter()
        nli = get_nli_model()
        nli_ms = (time.perf_counter() - t0) * 1000
        _record_model_timing("nli", nli is not None, nli_ms)
        _set_model_state(
            True,
            "Models ready",
            core_ready=True,
            nli_ready=nli is not None,
            all_ready=True,
        )
    except Exception as exc:
        LOGGER.warning("NLI warm-up skipped: %s", exc)
        _record_model_timing("nli", False, None, str(exc))
        _set_model_state(True, "Models ready", core_ready=True, nli_ready=False, all_ready=True)

    LOGGER.info("Model warm-up finished (core_ready_ms=%.1f).", core_ms)
