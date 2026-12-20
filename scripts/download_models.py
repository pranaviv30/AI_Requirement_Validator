"""Download (or copy from local HF cache) spaCy, MiniLM, and NLI cross-encoder models into models/."""

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
HUB_DIR = MODELS_DIR / "hub"
HUB_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(MODELS_DIR)
os.environ["HF_HUB_CACHE"] = str(HUB_DIR)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(MODELS_DIR)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def _ensure_hf_model(repo_id: str) -> Path:
    folder_name = "models--" + repo_id.replace("/", "--")
    target = HUB_DIR / folder_name
    if not target.exists():
        default_cache = Path.home() / ".cache" / "huggingface" / "hub" / folder_name
        if default_cache.exists():
            shutil.copytree(default_cache, target)
        else:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo_id, cache_dir=str(HUB_DIR))
    return target


def main():
    import spacy
    if not spacy.util.is_package("en_core_web_sm"):
        from spacy.cli import download
        download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")
    spacy_path = Path(nlp.path)
    print(f"en_core_web_sm: {spacy_path} ({_dir_size_mb(spacy_path):.2f} MB)")

    from nlp_loader import _resolve_local_model_path
    from sentence_transformers import CrossEncoder, SentenceTransformer

    sem_name = "sentence-transformers/all-MiniLM-L6-v2"
    sem_path = _ensure_hf_model(sem_name)
    _ = SentenceTransformer(_resolve_local_model_path(sem_name), local_files_only=True)
    print(f"{sem_name}: {sem_path} ({_dir_size_mb(sem_path):.2f} MB)")

    nli_name = "cross-encoder/nli-deberta-v3-base"
    nli_path = _ensure_hf_model(nli_name)
    _ = CrossEncoder(_resolve_local_model_path(nli_name), local_files_only=True)
    print(f"{nli_name}: {nli_path} ({_dir_size_mb(nli_path):.2f} MB)")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
