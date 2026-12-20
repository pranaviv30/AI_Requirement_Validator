"""Reliable single-process benchmark script for ReqVerify (1, 5, 10, 100 requirements)."""

import ctypes
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE_REQS = [
    "The system shall load pages quickly.",
    "The system shall load the dashboard within 2 seconds for 95% of requests.",
    "Admin can create a user account and send a confirmation email.",
    "The system must allow login without a password.",
    "The system must require a password.",
    "The student can view attendance records.",
    "Students are able to see attendance records.",
    "The platform shall encrypt all stored user passwords using Argon2id.",
    "It shall validate the input before saving to the database.",
    "The maximum concurrent session limit is TBD.",
]


def _get_cpu_usage_percent(interval: float = 0.5) -> float:
    """Measure current system-wide CPU usage without spawning external processes."""
    try:
        import psutil
        return float(psutil.cpu_percent(interval=interval))
    except ImportError:
        pass

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    def _ft_to_int(ft: FILETIME) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    def _sample():
        idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        )
        return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)

    try:
        i1, k1, u1 = _sample()
        time.sleep(interval)
        i2, k2, u2 = _sample()
        idle_delta = i2 - i1
        total_delta = (k2 - k1) + (u2 - u1)
        if total_delta <= 0:
            return 0.0
        return round(max(0.0, min(100.0, (1.0 - idle_delta / total_delta) * 100.0)), 1)
    except Exception:
        return 0.0


def make_batch(n: int) -> list[str]:
    return [f"[Item {i + 1}] {BASE_REQS[i % len(BASE_REQS)]}" for i in range(n)]


def main():
    cpu_pct = _get_cpu_usage_percent(0.5)
    print(f"Current CPU usage: {cpu_pct:.1f}%")
    if cpu_pct > 30.0:
        print("WARNING: CPU usage is above 30%. Please close other programs for reliable timings.")

    run_semantic = True
    enable_nli = True
    print(f"Configuration: semantic_model={'enabled' if run_semantic else 'disabled'}, NLI={'enabled' if enable_nli else 'disabled'}")

    from nlp_loader import get_nlp, warmup_models
    from analysis_service import analyze_requirements

    t_warm0 = time.perf_counter()
    warmup_models()
    server_ready_ms = round((time.perf_counter() - t_warm0) * 1000, 1)
    print(f"Server-ready time (warmup_models): {server_ready_ms:.1f} ms")

    nlp = get_nlp()
    print(f"Active spaCy pipeline components: {nlp.pipe_names}")
    print(
        "Note: 'ner' is disabled (unused). 'parser' is kept active because "
        "nlp_preprocessing.py uses token.dep_ for subjects, actions, objects, negations, and conditions."
    )
    print()

    print(f"{'Size':>6} | {'Median (ms)':>12} | {'Range Min-Max (ms)':>22} | {'Median spaCy (ms)':>17} | {'Median Embed (ms)':>17}")
    print("-" * 86)
    for n in (1, 5, 10, 100):
        totals = []
        spacy_times = []
        embed_times = []
        batch = make_batch(n)
        for _ in range(3):
            t0 = time.perf_counter()
            res = analyze_requirements(batch, run_semantic=run_semantic, enable_nli=enable_nli)
            t1 = time.perf_counter()
            totals.append((t1 - t0) * 1000)
            timings = res.get("timings", {})
            spacy_times.append(timings.get("spacy_ms", 0.0))
            embed_times.append(timings.get("embedding_ms", 0.0))

        med_total = statistics.median(totals)
        min_t, max_t = min(totals), max(totals)
        med_spacy = statistics.median(spacy_times)
        med_embed = statistics.median(embed_times)
        print(
            f"{n:>6} | {med_total:>12.1f} | {f'{min_t:.1f} - {max_t:.1f}':>22} | "
            f"{med_spacy:>17.1f} | {med_embed:>17.1f}"
        )


if __name__ == "__main__":
    main()
