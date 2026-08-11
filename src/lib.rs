//! mnemos_hot — MNEMOS server-side hot-path Rust extensions.
//!
//! Hot paths: vector cosine/top-k, embedding parsing and normalization,
//! deterministic compression-judge scoring, composite vector+recency
//! reranking, and batch SHA-256 hashing.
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
//!     the GIL inside batch helpers via py.allow_threads.
//!
//! Module layout:
//!   * pure-Rust math here in lib.rs — built and tested by `cargo test`
//!     without any Python dependency.
//!   * pyo3 wrappers in `src/py.rs`, only compiled when the
//!     `extension-module` feature is on (i.e. only during the
//!     `maturin build` Python-wheel build path).

use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// Cosine similarity for a single (a, b) pair.
///
/// Mirrors the Python fallback semantics:
///   * length mismatch  → 0.0 (safe default; never raises)
///   * empty vector     → 0.0
///   * zero norm either side → 0.0
///   * non-finite component → NaN (so ranked results place it last)
pub fn cosine_one(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    if a.iter().chain(b).any(|value| !value.is_finite()) {
        return f64::NAN;
    }
    let scale_a = a
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    let scale_b = b
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if scale_a == 0.0 || scale_b == 0.0 {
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
        let scaled_a = a[i] / scale_a;
        let scaled_b = b[i] / scale_b;
        dot += scaled_a * scaled_b;
        na += scaled_a * scaled_a;
        nb += scaled_b * scaled_b;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn compare_scores_descending(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    match (a.1.is_finite(), b.1.is_finite()) {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        (false, false) => a.0.cmp(&b.0),
        (true, true) => {
            b.1.partial_cmp(&a.1)
                .expect("finite scores are comparable")
                .then_with(|| a.0.cmp(&b.0))
        }
    }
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
    // Non-finite scores rank last; equal scores favor lower indices.
    scores.sort_by(compare_scores_descending);
    if k == 0 || k >= scores.len() {
        scores
    } else {
        scores.into_iter().take(k).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JudgeDeterministicScore {
    pub bigram_overlap: f64,
    pub edit_distance_ratio: f64,
    pub length_ratio: f64,
    pub composite: f64,
}

fn char_bigrams(text: &str) -> HashSet<(char, char)> {
    let chars: Vec<char> = text.chars().collect();
    chars
        .windows(2)
        .map(|window| (window[0], window[1]))
        .collect()
}

pub fn bigram_overlap(reference: &str, candidate: &str) -> f64 {
    let ref_bigrams = char_bigrams(reference);
    let cand_bigrams = char_bigrams(candidate);
    let union_count = ref_bigrams.union(&cand_bigrams).count();
    if union_count == 0 {
        return if reference == candidate { 1.0 } else { 0.0 };
    }
    let intersection_count = ref_bigrams.intersection(&cand_bigrams).count();
    intersection_count as f64 / union_count as f64
}

pub fn levenshtein_chars(left: &str, right: &str) -> usize {
    let left_chars: Vec<char> = left.chars().collect();
    let right_chars: Vec<char> = right.chars().collect();
    if left_chars.is_empty() {
        return right_chars.len();
    }
    if right_chars.is_empty() {
        return left_chars.len();
    }

    let mut prev: Vec<usize> = (0..=right_chars.len()).collect();
    let mut curr: Vec<usize> = vec![0; right_chars.len() + 1];
    for (i, lc) in left_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, rc) in right_chars.iter().enumerate() {
            let substitution_cost = if lc == rc { 0 } else { 1 };
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + substitution_cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[right_chars.len()]
}

pub fn edit_distance_ratio(reference: &str, candidate: &str) -> f64 {
    let max_len = reference.chars().count().max(candidate.chars().count());
    if max_len == 0 {
        return 1.0;
    }
    1.0 - (levenshtein_chars(reference, candidate) as f64 / max_len as f64)
}

pub fn length_ratio(reference: &str, candidate: &str) -> f64 {
    let ref_len = reference.chars().count();
    let cand_len = candidate.chars().count();
    if ref_len == 0 && cand_len == 0 {
        return 1.0;
    }
    if ref_len == 0 || cand_len == 0 {
        return 0.0;
    }
    let forward = cand_len as f64 / ref_len as f64;
    let backward = ref_len as f64 / cand_len as f64;
    forward.min(backward)
}

pub fn judge_deterministic_score_inner(
    reference: &str,
    candidate: &str,
    weights: Option<(f64, f64, f64)>,
) -> JudgeDeterministicScore {
    let (w_bigram, w_edit, w_length) = weights.unwrap_or((0.4, 0.4, 0.2));
    let bigram = bigram_overlap(reference, candidate);
    let edit = edit_distance_ratio(reference, candidate);
    let length = length_ratio(reference, candidate);
    JudgeDeterministicScore {
        bigram_overlap: bigram,
        edit_distance_ratio: edit,
        length_ratio: length,
        composite: w_bigram * bigram + w_edit * edit + w_length * length,
    }
}

pub fn normalize_embeddings_inner(mut vectors: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    for vector in vectors.iter_mut() {
        let scale = vector
            .iter()
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        if scale == 0.0 {
            continue;
        }
        let scaled_norm = vector
            .iter()
            .map(|value| (value / scale).powi(2))
            .sum::<f64>()
            .sqrt();
        for value in vector.iter_mut() {
            *value = (*value / scale) / scaled_norm;
        }
    }
    vectors
}

pub fn rerank_composite_inner(
    query: &[f64],
    candidates: &[Vec<f64>],
    recency_boost: &[f64],
    weight_cos: f64,
    weight_recency: f64,
    k: usize,
) -> Vec<(usize, f64)> {
    let mut scores: Vec<(usize, f64)> = candidates
        .iter()
        .enumerate()
        .map(|(i, candidate)| {
            let cosine = cosine_one(query, candidate);
            let recency = recency_boost.get(i).copied().unwrap_or(0.0);
            (i, weight_cos * cosine + weight_recency * recency)
        })
        .collect();
    scores.sort_by(compare_scores_descending);
    if k == 0 || k >= scores.len() {
        scores
    } else {
        scores.into_iter().take(k).collect()
    }
}

fn hex_digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_batch_inner(payloads: &[Vec<u8>]) -> Vec<String> {
    payloads
        .iter()
        .map(|payload| {
            let digest = Sha256::digest(payload);
            hex_digest(&digest)
        })
        .collect()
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
    let parts: Vec<&str> = inner.split(',').collect();
    for (index, part) in parts.iter().enumerate() {
        let p = part.trim();
        if p.is_empty() {
            if index + 1 == parts.len() {
                continue;
            }
            return Err("empty element");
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
            vec![1.0, 0.0],  // 0: identical → 1.0
            vec![0.5, 0.5],  // 1: ~0.707
            vec![0.0, 1.0],  // 2: orthogonal → 0.0
            vec![-1.0, 0.0], // 3: opposite → -1.0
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
        let cands = vec![vec![1.0, 0.0], vec![1.0, 0.0], vec![1.0, 0.0]];
        let top1 = top_k_inner(&q, &cands, 1);
        assert_eq!(top1[0].0, 0, "tie must break to lower index");
    }

    #[test]
    fn top_k_handles_large_finite_vectors_without_overflow() {
        let q = vec![1e308, 1e308];
        let cands = vec![vec![0.0, 1.0], vec![1e308, 1e308]];
        let top1 = top_k_inner(&q, &cands, 1);
        assert_eq!(top1[0].0, 1);
        assert!((top1[0].1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn top_k_ranks_non_finite_scores_last() {
        let q = vec![1.0, 0.0];
        let cands = vec![vec![f64::INFINITY, 0.0], vec![1.0, 0.0]];
        assert_eq!(top_k_inner(&q, &cands, 1)[0].0, 1);
    }

    #[test]
    fn top_k_ranks_all_nan_candidate_below_finite_negative_score() {
        let q = vec![1.0, 0.0];
        let cands = vec![vec![f64::NAN, f64::NAN], vec![-1.0, 0.0]];
        let top1 = top_k_inner(&q, &cands, 1);
        assert_eq!(top1, vec![(1, -1.0)]);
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
        assert!(parse_embedding_text("[1,,2]").is_err());
        assert!(parse_embedding_text("[,]").is_err());
        // Invalid text → Err.
        assert!(parse_embedding_text("not an array").is_err());
        assert!(parse_embedding_text("[a, b]").is_err());
    }

    #[test]
    fn deterministic_judge_known_values() {
        let score = judge_deterministic_score_inner("abcd", "abxd", None);
        assert!((score.bigram_overlap - 0.2).abs() < 1e-12);
        assert!((score.edit_distance_ratio - 0.75).abs() < 1e-12);
        assert!((score.length_ratio - 1.0).abs() < 1e-12);
        assert!((score.composite - 0.58).abs() < 1e-12);

        let exact = judge_deterministic_score_inner("x", "x", None);
        assert_eq!(exact.bigram_overlap, 1.0);
        assert_eq!(exact.edit_distance_ratio, 1.0);
        assert_eq!(exact.length_ratio, 1.0);
        assert_eq!(exact.composite, 1.0);
    }

    #[test]
    fn levenshtein_unicode_chars() {
        assert_eq!(levenshtein_chars("kitten", "sitting"), 3);
        assert_eq!(levenshtein_chars("é", "e"), 1);
    }

    #[test]
    fn normalize_embeddings_handles_zero_vector() {
        let out = normalize_embeddings_inner(vec![vec![3.0, 4.0], vec![0.0, 0.0]]);
        assert!((out[0][0] - 0.6).abs() < 1e-12);
        assert!((out[0][1] - 0.8).abs() < 1e-12);
        assert_eq!(out[1], vec![0.0, 0.0]);
    }

    #[test]
    fn normalize_embeddings_handles_extreme_finite_values() {
        let out = normalize_embeddings_inner(vec![vec![1e308, 1e308], vec![1e-300, 0.0]]);
        let expected = 1.0 / 2.0_f64.sqrt();
        assert!((out[0][0] - expected).abs() < 1e-12);
        assert!((out[0][1] - expected).abs() < 1e-12);
        assert_eq!(out[1], vec![1.0, 0.0]);
    }

    #[test]
    fn rerank_composite_tie_breaks_by_index() {
        let q = vec![1.0, 0.0];
        let cands = vec![vec![1.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
        let out = rerank_composite_inner(&q, &cands, &[0.0, 0.0, 10.0], 1.0, 0.0, 0);
        assert_eq!(out[0].0, 0);
        assert_eq!(out[1].0, 1);

        let boosted = rerank_composite_inner(&q, &cands, &[0.0, 0.0, 10.0], 0.5, 0.5, 1);
        assert_eq!(boosted, vec![(2, 5.0)]);
    }

    #[test]
    fn sha256_batch_known_digest() {
        let out = sha256_batch_inner(&[b"abc".to_vec(), Vec::new()]);
        assert_eq!(
            out[0],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            out[1],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
