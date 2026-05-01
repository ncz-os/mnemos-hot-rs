//! pyo3 wrappers for `mnemos_hot`.
//!
//! Compiled only when the `extension-module` feature is on (i.e.
//! during the `maturin build` Python-wheel build path). This keeps
//! `cargo test` / `cargo bench` independent of a host Python install
//! — the pure-Rust math in `lib.rs` is the testable surface.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{cosine_one, parse_embedding_text, top_k_inner};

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
    m.add_function(wrap_pyfunction!(parse_embedding, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
