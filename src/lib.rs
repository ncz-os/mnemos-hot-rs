//! mnemos_hot — MNEMOS server-side hot-path Rust extensions.
//!
//! First port: cosine similarity batch and top-k selection. Replaces the
//! pure-Python `_cosine_similarity` UDF in `mnemos/persistence/sqlite.py`
//! that runs on every row when sqlite-vec is unavailable.
//!
//! Distribution model: pyo3 extension module loaded via
//!     import mnemos_hot
//! The mnemos persistence layer falls back to the Python implementation
//! if the import fails — operators on architectures without a prebuilt
//! wheel still get correctness, just slower.
//!
//! Charter notes:
//!   * server-side only (clients use mnemos-rs/mnemosctl, separate crate)
//!   * opt-in via env var MNEMOS_HOT_RS_ENABLED — default OFF until soak.
//!   * no GIL-held compute paths beyond the call boundary; we release
//!     the GIL inside cosine_batch via py.allow_threads.
//!
//! Module layout:
//!   * pure-Rust math here in lib.rs — built and tested by `cargo test`
//!     without any Python dependency.
//!   * pyo3 wrappers in `src/py.rs`, only compiled when the
//!     `extension-module` feature is on (i.e. only during the
//!     `maturin build` Python-wheel build path).

/// Cosine similarity for a single (a, b) pair.
///
/// Mirrors the Python fallback semantics:
///   * length mismatch  → 0.0 (safe default; never raises)
///   * empty vector     → 0.0
///   * zero norm either side → 0.0
pub fn cosine_one(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    // Hand-fused loop; LLVM auto-vectorizes the f64 mul-adds well on
    // both x86_64 (AVX2) and aarch64 (NEON). No explicit SIMD intrinsics
    // — keeps the crate portable across the fleet's macOS arm64 + Linux
    // x86_64 + Linux arm64 build matrix.
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Score a query against N candidates and sort by descending cosine.
/// Tie-breaks favor lower index for deterministic output. Used by
/// the pyo3 `top_k` wrapper after the math is done; lifted into a
/// pure-Rust helper so cargo test can exercise it.
pub fn top_k_inner(query: &[f64], candidates: &[Vec<f64>], k: usize) -> Vec<(usize, f64)> {
    let mut scores: Vec<(usize, f64)> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (i, cosine_one(query, c)))
        .collect();
    // f64 isn't Ord — partial_cmp + unwrap_or(Equal) so NaN scores
    // don't panic. Tie-break by lower index for stable output.
    scores.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    if k == 0 || k >= scores.len() {
        scores
    } else {
        scores.into_iter().take(k).collect()
    }
}

/// Parse the on-disk embedding string mnemos sqlite stores.
/// JSON-array-of-floats with optional trailing comma, whitespace
/// tolerated. Empty / blank → empty vec. Anything else → Err.
pub fn parse_embedding_text(text: &str) -> Result<Vec<f64>, &'static str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or("expected JSON array")?;
    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut out: Vec<f64> = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<f64>().map_err(|_| "non-float element")?);
    }
    Ok(out)
}

#[cfg(feature = "extension-module")]
mod py;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_known_values() {
        // Identical vectors → 1.0
        assert!((cosine_one(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-12);
        // Orthogonal → 0.0
        assert!(cosine_one(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-12);
        // Opposite → -1.0
        assert!((cosine_one(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-12);
        // Length mismatch → 0.0 (safe default)
        assert_eq!(cosine_one(&[1.0, 0.0], &[1.0]), 0.0);
        // Either empty → 0.0
        assert_eq!(cosine_one(&[], &[1.0]), 0.0);
        // Zero norm → 0.0
        assert_eq!(cosine_one(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn cosine_high_dim_close_to_python() {
        // Verify the hand-fused loop matches the naive sum/zip
        // implementation across a realistic 384-dim vector. Tolerance
        // 1e-9 since we accumulate 384 multiplications.
        let a: Vec<f64> = (0..384).map(|i| (i as f64 + 1.0).sin()).collect();
        let b: Vec<f64> = (0..384).map(|i| (i as f64 + 7.0).cos()).collect();

        let naive_dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let naive_na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let naive_nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        let naive = naive_dot / (naive_na * naive_nb);

        let ours = cosine_one(&a, &b);
        assert!(
            (ours - naive).abs() < 1e-9,
            "ours={ours} naive={naive} delta={}",
            (ours - naive).abs()
        );
    }

    #[test]
    fn top_k_basic() {
        let q = vec![1.0, 0.0];
        let cands = vec![
            vec![1.0, 0.0],   // 0: identical → 1.0
            vec![0.5, 0.5],   // 1: ~0.707
            vec![0.0, 1.0],   // 2: orthogonal → 0.0
            vec![-1.0, 0.0],  // 3: opposite → -1.0
        ];

        let all = top_k_inner(&q, &cands, 0);
        assert_eq!(all.len(), 4);
        assert_eq!(all[0].0, 0); // best is index 0
        assert_eq!(all[3].0, 3); // worst is index 3

        let top2 = top_k_inner(&q, &cands, 2);
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].0, 0);
        assert_eq!(top2[1].0, 1);
    }

    #[test]
    fn top_k_tie_break_lower_index_wins() {
        let q = vec![1.0, 0.0];
        // All three candidates are identical → all score 1.0 → tie.
        let cands = vec![
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
        ];
        let top1 = top_k_inner(&q, &cands, 1);
        assert_eq!(top1[0].0, 0, "tie must break to lower index");
    }

    #[test]
    fn parse_embedding_text_round_trip() {
        assert_eq!(parse_embedding_text("[]").unwrap(), Vec::<f64>::new());
        assert_eq!(parse_embedding_text("").unwrap(), Vec::<f64>::new());
        assert_eq!(
            parse_embedding_text("[1.5, 2.0, -0.25]").unwrap(),
            vec![1.5, 2.0, -0.25]
        );
        // Trailing comma tolerated.
        assert_eq!(parse_embedding_text("[1.0, 2.0,]").unwrap(), vec![1.0, 2.0]);
        // Invalid text → Err.
        assert!(parse_embedding_text("not an array").is_err());
        assert!(parse_embedding_text("[a, b]").is_err());
    }
}
