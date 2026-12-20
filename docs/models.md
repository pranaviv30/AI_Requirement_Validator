# Local Models in ReqVerify

All NLP and transformer models are stored locally inside the `models/` folder (`HF_HOME` and `SENTENCE_TRANSFORMERS_HOME` are set to `models/` in `nlp_loader.py`) and loaded with `local_files_only=True` so runtime requests never make network calls.

## Installed Models
1. **spaCy (`en_core_web_sm`)**: Linguistic preprocessing (tokenization, POS tagging, lemmatization, dependency parsing; `ner` disabled).
2. **Sentence-Transformers (`sentence-transformers/all-MiniLM-L6-v2`)**: 384-dimensional embeddings for semantic duplicate detection.
3. **Cross-Encoder NLI (`cross-encoder/nli-deberta-v3-base`)**: Background natural-language-inference contradiction verification for conflict candidates.

## Rewrite Suggestions (Section 3.8 Note)
Rewrite suggestions use **predefined rules and explicit placeholders** (`improvement_generator.py`) only—no generative or sequence-to-sequence rewrite model is used.
