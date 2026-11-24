# ReqVerify Performance & Optimization Architecture

## 1. Overview
ReqVerify is engineered for low latency, zero external API costs, and predictable throughput when analyzing large requirement specifications (up to 1,000 requirements per batch). This document details the technical performance optimizations implemented across the stack.

---

## 2. Startup Warmup & Latency Amortization

### The Problem
Transformer models and spaCy syntactic pipelines incur substantial initialization overhead (loading weights from disk, building PyTorch computation graphs, allocating tensor memory). When performed inside a web request, the initial analysis suffers an unacceptable 10–30 second delay.

### The Solution: `nlp_loader.warmup_models()`
During application startup (`app.py` context or `run_production.py`), the system triggers an asynchronous warmup routine:
1. **spaCy `en_core_web_sm`**: Loaded into memory and primed with a warm-up sentence to compile rule caches.
2. **`SentenceTransformer('all-MiniLM-L6-v2')`**: Loaded with `local_files_only=True` and tested with an embedding encoding pass.

Subsequent HTTP requests execute instantaneously with zero cold-start penalty.

---

## 3. Asynchronous Job Processing (`job_service.py`)

For large requirement uploads, analysis runs in a background thread via `ThreadPoolExecutor(max_workers=1)`:
1. Client submits requirements $\rightarrow$ Server assigns a unique UUID4 job ID and returns HTTP 202 Accepted immediately.
2. Background thread executes syntactic parsing, semantic encoding, and conflict detection.
3. Frontend polls `/api/v1/jobs/<job_id>` with progressive status indicator and redirects to `/results` on completion.
4. Eliminates HTTP 504 gateway timeout risks across slow or congested proxy connections.

---

## 4. Vectorized Dot-Product Similarity ($E \times E^T$)

### Algorithmic Comparison
- **Legacy Implementation**: Nested Python loops executing $N \times (N-1) / 2$ individual cosine similarity computations. For $N = 1000$, this requires 499,500 loop iterations in interpreted Python.
- **Optimized Implementation**: Single vectorized matrix multiplication:
  $$S = E \times E^T \quad \text{where } E \in \mathbb{R}^{N \times 384}$$
  Because all row vectors in $E$ are L2-normalized ($\|e_i\|_2 = 1$), the dot product directly equals the cosine similarity. The upper triangular matrix is sliced in NumPy using BLAS vector instructions, achieving sub-100 millisecond execution for 1,000 requirements.

---

## 5. SQLite Embedding Vector Caching (`EmbeddingsCache`)

- Each requirement string is hashed via SHA-256 combined with the model identifier:
  $$\text{Key} = \text{SHA256}(\text{"model:text"})$$
- Embeddings are persisted in the `embeddings_cache` table as raw 32-bit floating point byte buffers (`np.float32.tobytes()`).
- When re-analyzing documents with unchanged requirements, tensor inference is bypassed entirely, reducing CPU load to near zero.

---

## 6. Multi-Threaded Production WSGI (`run_production.py`)

Production deployments utilize **Waitress**, a pure-Python production-grade WSGI server:
```bash
python run_production.py
```
- Multi-threaded request dispatching (`REQVERIFY_THREADS=4` by default).
- Resilient socket buffering preventing slowloris and slow-client exhaustion.
- Binds to `127.0.0.1:5000` with zero external web server dependencies.
