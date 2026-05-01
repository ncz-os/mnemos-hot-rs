# mnemos-hot-rs

Server-side Rust hot-path extensions for [MNEMOS](https://github.com/mnemos-os/mnemos).

## Why

The MNEMOS server stays Python (per `project_mnemos_rust_clients.md`).
But selected CPU-bound paths run inside the SQLite UDF callback per row
or in the federation receive path on every event — those are real Rust
wins without rewriting the application.

This crate exposes a pyo3 extension module `mnemos_hot` that the Python
server imports as an optional accelerator. The Python fallback in
`mnemos/persistence/sqlite.py:_cosine_similarity` stays the source of
truth; the Rust path is opt-in via `MNEMOS_HOT_RS_ENABLED=1`.

## Status

Slice 1 (this commit):
- `cosine(a, b) -> float`
- `cosine_batch(query, candidates) -> list[float]`
- `top_k(query, candidates, k) -> list[(int, float)]`
- `parse_embedding(value) -> list[float]`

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
```

Reference numbers (M2 Pro, criterion median):

| Workload                       | Pure Python | Rust (this crate) | Speedup |
|--------------------------------|-------------|-------------------|---------|
| cosine_one (512-dim)           | (TBD)       | (TBD)             | (TBD)   |
| cosine_batch (1024 × 512-dim)  | (TBD)       | (TBD)             | (TBD)   |

(Filled in after first run on the build host.)

## License

Apache-2.0.
