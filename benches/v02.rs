use criterion::{black_box, criterion_group, criterion_main, Criterion};
use mnemos_hot::{
    judge_deterministic_score_inner, normalize_embeddings_inner, rerank_composite_inner,
    sha256_batch_inner,
};

fn vectors(rows: usize, dims: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|r| {
            (0..dims)
                .map(|i| ((r + 1) as f64 * (i + 3) as f64).sin())
                .collect()
        })
        .collect()
}

fn bench_judge_deterministic(c: &mut Criterion) {
    let reference = "Alice joined Acme as a senior engineer last week. ".repeat(80);
    let candidate = "Alice joined Acme as an engineer last week. ".repeat(80);
    c.bench_function("judge_deterministic_score_4kb", |bencher| {
        bencher.iter(|| {
            let r = judge_deterministic_score_inner(
                black_box(&reference),
                black_box(&candidate),
                black_box(None),
            );
            black_box(r);
        })
    });
}

fn bench_normalize_embeddings(c: &mut Criterion) {
    let input = vectors(1024, 384);
    c.bench_function("normalize_embeddings_1024_x_384", |bencher| {
        bencher.iter(|| {
            let r = normalize_embeddings_inner(black_box(input.clone()));
            black_box(r);
        })
    });
}

fn bench_rerank_composite(c: &mut Criterion) {
    let query: Vec<f64> = (0..384).map(|i| (i as f64 + 1.0).sin()).collect();
    let candidates = vectors(1024, 384);
    let recency: Vec<f64> = (0..1024).map(|i| 1.0 / (1.0 + i as f64)).collect();
    c.bench_function("rerank_composite_1024_x_384_top20", |bencher| {
        bencher.iter(|| {
            let r = rerank_composite_inner(
                black_box(&query),
                black_box(&candidates),
                black_box(&recency),
                black_box(0.85),
                black_box(0.15),
                black_box(20),
            );
            black_box(r);
        })
    });
}

fn bench_sha256_batch(c: &mut Criterion) {
    let payloads: Vec<Vec<u8>> = (0..2048)
        .map(|i| format!("memory-version:{i}:{}", "payload".repeat(12)).into_bytes())
        .collect();
    c.bench_function("sha256_batch_2048_small_payloads", |bencher| {
        bencher.iter(|| {
            let r = sha256_batch_inner(black_box(&payloads));
            black_box(r);
        })
    });
}

criterion_group!(
    benches,
    bench_judge_deterministic,
    bench_normalize_embeddings,
    bench_rerank_composite,
    bench_sha256_batch
);
criterion_main!(benches);
