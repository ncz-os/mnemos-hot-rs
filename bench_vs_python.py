"""Microbench mnemos_hot.cosine_batch vs pure Python equivalent.

Run via:
    .venv-ci/bin/python /private/tmp/mnemos-hot-rs/bench_vs_python.py

Workload mirrors the SQLite UDF call pattern: query + N candidates,
scored sequentially. Each candidate is a 384-dim float vector
(typical sentence-transformers shape).
"""
from __future__ import annotations

import math
import os
import time

import mnemos_hot

DIM = 384
N_CANDS_LIST = (256, 1024, 4096)


def py_cosine_one(a: list[float], b: list[float]) -> float:
    """Mirror of mnemos/persistence/sqlite.py:_cosine_similarity."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def gen_vectors(n: int, dim: int = DIM) -> tuple[list[float], list[list[float]]]:
    q = [math.sin(i + 1) for i in range(dim)]
    cands = [
        [math.cos((i + j * 7) + 1) for i in range(dim)]
        for j in range(n)
    ]
    return q, cands


def bench(label, fn, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - t0
        best = min(best, elapsed)
    return best


def main() -> None:
    print(f"=== mnemos_hot.cosine_batch vs Python equivalent ({DIM}-dim) ===")
    print(f"mnemos_hot version: {mnemos_hot.__version__}")
    print(f"PID {os.getpid()}\n")
    print(f"{'N':>8} {'Python (ms)':>14} {'Rust (ms)':>14} {'Speedup':>10}")

    for n in N_CANDS_LIST:
        q, cands = gen_vectors(n)

        py_time = bench(
            f"py_{n}",
            lambda: [py_cosine_one(q, c) for c in cands],
        )
        rs_time = bench(
            f"rs_{n}",
            lambda: mnemos_hot.cosine_batch(q, cands),
        )

        speedup = py_time / rs_time if rs_time > 0 else float("inf")
        print(f"{n:>8} {py_time*1000:>14.2f} {rs_time*1000:>14.2f} {speedup:>9.1f}x")

    # Sanity: outputs match within float tolerance.
    q, cands = gen_vectors(256)
    py_scores = [py_cosine_one(q, c) for c in cands]
    rs_scores = mnemos_hot.cosine_batch(q, cands)
    deltas = [abs(p - r) for p, r in zip(py_scores, rs_scores)]
    print(f"\nMax |py - rs| over 256 vectors: {max(deltas):.2e}")
    assert max(deltas) < 1e-9, "Rust and Python diverged beyond tolerance"
    print("OK — outputs agree.")


if __name__ == "__main__":
    main()
