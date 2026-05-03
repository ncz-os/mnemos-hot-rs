//! pyo3 wrappers for `mnemos_hot`.
//!
//! Compiled only when the `extension-module` feature is on (i.e.
//! during the `maturin build` Python-wheel build path). This keeps
//! `cargo test` / `cargo bench` independent of a host Python install
//! — the pure-Rust math in `lib.rs` is the testable surface.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{
    cosine_one, judge_deterministic_score_inner, normalize_embeddings_inner, parse_embedding_text,
    rerank_composite_inner, sha256_batch_inner, top_k_inner,
};

/// `cosine(a, b) -> float`
#[pyfunction]
fn cosine(a: Vec<f64>, b: Vec<f64>) -> PyResult<f64> {
    Ok(cosine_one(&a, &b))
}

/// `cosine_batch(query, candidates) -> list[float]`
///
/// Releases the GIL during compute so concurrent Python callers don't
/// serialize behind us.
#[pyfunction]
fn cosine_batch(py: Python<'_>, query: Vec<f64>, candidates: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
    py.allow_threads(|| Ok(candidates.iter().map(|c| cosine_one(&query, c)).collect()))
}

/// `top_k(query, candidates, k) -> list[(int, float)]`
///
/// Returns top-k indices+scores sorted by descending similarity. k=0
/// means "all, sorted". Tie-break favors lower index for determinism.
#[pyfunction]
fn top_k(
    py: Python<'_>,
    query: Vec<f64>,
    candidates: Vec<Vec<f64>>,
    k: usize,
) -> PyResult<Vec<(usize, f64)>> {
    py.allow_threads(|| Ok(top_k_inner(&query, &candidates, k)))
}

/// `judge_deterministic_score(reference, candidate, weights=None) -> dict[str, float]`
#[pyfunction]
#[pyo3(signature = (reference, candidate, weights=None))]
fn judge_deterministic_score(
    py: Python<'_>,
    reference: String,
    candidate: String,
    weights: Option<(f64, f64, f64)>,
) -> PyResult<Py<PyDict>> {
    let score =
        py.allow_threads(|| judge_deterministic_score_inner(&reference, &candidate, weights));
    let out = PyDict::new_bound(py);
    out.set_item("bigram_overlap", score.bigram_overlap)?;
    out.set_item("edit_distance_ratio", score.edit_distance_ratio)?;
    out.set_item("length_ratio", score.length_ratio)?;
    out.set_item("composite", score.composite)?;
    Ok(out.unbind())
}

/// `normalize_embeddings(vectors) -> list[list[float]]`
#[pyfunction]
fn normalize_embeddings(py: Python<'_>, vectors: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
    py.allow_threads(|| Ok(normalize_embeddings_inner(vectors)))
}

/// `rerank_composite(query, candidates, recency_boost, weight_cos, weight_recency, k)`
#[pyfunction]
fn rerank_composite(
    py: Python<'_>,
    query: Vec<f64>,
    candidates: Vec<Vec<f64>>,
    recency_boost: Vec<f64>,
    weight_cos: f64,
    weight_recency: f64,
    k: usize,
) -> PyResult<Vec<(usize, f64)>> {
    py.allow_threads(|| {
        Ok(rerank_composite_inner(
            &query,
            &candidates,
            &recency_boost,
            weight_cos,
            weight_recency,
            k,
        ))
    })
}

/// `sha256_batch(payloads) -> list[str]`
#[pyfunction]
fn sha256_batch(py: Python<'_>, payloads: Vec<Vec<u8>>) -> PyResult<Vec<String>> {
    py.allow_threads(|| Ok(sha256_batch_inner(&payloads)))
}

/// `parse_embedding(value) -> list[float]`
///
/// Mirrors `mnemos/persistence/sqlite.py:_parse_embedding` semantics.
/// Accepts a Python list[float] (returned as-is via extract) OR a
/// JSON-array-shaped string (parsed via `parse_embedding_text`). None
/// → empty vec. Anything else → ValueError.
#[pyfunction]
fn parse_embedding(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    use pyo3::types::{PyList, PyString};
    if value.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(list) = value.downcast::<PyList>() {
        let mut out: Vec<f64> = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(item.extract::<f64>()?);
        }
        return Ok(out);
    }
    if let Ok(s) = value.downcast::<PyString>() {
        let text = s.to_str()?;
        return parse_embedding_text(text)
            .map_err(|e| PyValueError::new_err(format!("could not parse embedding: {e}")));
    }
    Err(PyValueError::new_err(
        "embedding value must be None, a list[float], or a JSON-array string",
    ))
}

#[pymodule]
fn mnemos_hot(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cosine, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_batch, m)?)?;
    m.add_function(wrap_pyfunction!(top_k, m)?)?;
    m.add_function(wrap_pyfunction!(judge_deterministic_score, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_embeddings, m)?)?;
    m.add_function(wrap_pyfunction!(rerank_composite, m)?)?;
    m.add_function(wrap_pyfunction!(sha256_batch, m)?)?;
    m.add_function(wrap_pyfunction!(parse_embedding, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
