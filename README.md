# mnemos-hot-rs

Server-side Rust hot-path extensions for [MNEMOS](https://github.com/mnemos-os/mnemos).

## Why

The MNEMOS server stays Python (per `project_mnemos_rust_clients.md`).
But selected CPU-bound paths run inside the SQLite UDF callback per row
or in the federation receive path on every event — those are real Rust
wins without rewriting the application.

This crate exposes a pyo3 extension module `mnemos_hot` that the Python
server imports as an optional accelerator. The Python fallbacks in MNEMOS
stay the source of truth; the Rust path is opt-in via
`MNEMOS_HOT_RS_ENABLED=1`.

## Status

v0.2 surface:
- `cosine(a, b) -> float`
- `cosine_batch(query, candidates) -> list[float]`
- `top_k(query, candidates, k) -> list[(int, float)]`
- `parse_embedding(value) -> list[float]`
- `normalize_embeddings(vectors) -> list[list[float]]`
- `rerank_composite(query, candidates, recency_boost, weight_cos, weight_recency, k) -> list[(int, float)]`
- `judge_deterministic_score(reference, candidate, weights=None) -> dict[str, float]`
- `sha256_batch(payloads) -> list[str]`

The arithmetic is hand-fused so LLVM auto-vectorizes the f64 mul-adds
on both x86_64 (AVX2) and aarch64 (NEON). No explicit SIMD intrinsics —
the crate stays portable across the fleet's macOS arm64 + Linux x86_64
+ Linux arm64 build matrix.

## Build

```bash
maturin develop --release       # in-place install into the active venv
maturin build --release --strip # produce wheels in target/wheels
```

## Bench

```bash
cargo bench --bench cosine
cargo bench --bench v02
```

Reference numbers (M2 Pro, criterion median from v0.2 completion run):

| Workload                              | Rust median |
|---------------------------------------|-------------|
| judge_deterministic_score (4KB)       | 19.8 ms     |
| normalize_embeddings (1024 × 384)     | 445.6 µs    |
| rerank_composite (1024 × 384, top20)  | 306.2 µs    |
| sha256_batch (2048 small payloads)    | 674.6 µs    |

## License

Apache-2.0.
