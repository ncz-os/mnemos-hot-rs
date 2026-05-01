use criterion::{black_box, criterion_group, criterion_main, Criterion};

// Re-export the inner function for benchmarking — we don't bench the
// pyo3 boundary (that's overhead we measure separately), we bench the
// arithmetic itself.
use mnemos_hot::*;

fn bench_cosine_512(c: &mut Criterion) {
    // 512-dim is the typical sentence-transformers shape mnemos stores.
    let a: Vec<f64> = (0..512).map(|i| (i as f64 + 1.0).sin()).collect();
    let b: Vec<f64> = (0..512).map(|i| (i as f64 + 7.0).cos()).collect();

    c.bench_function("cosine_one_512", |bencher| {
        bencher.iter(|| {
            // black_box prevents the optimizer from constant-folding the
            // result across iterations.
            let r = cosine_one_pub(black_box(&a), black_box(&b));
            black_box(r)
        })
    });
}

fn bench_cosine_batch_1024_x_512(c: &mut Criterion) {
    let q: Vec<f64> = (0..512).map(|i| (i as f64 + 1.0).sin()).collect();
    let cands: Vec<Vec<f64>> = (0..1024)
        .map(|j| {
            (0..512)
                .map(|i| ((i + j) as f64 + 7.0).cos())
                .collect::<Vec<f64>>()
        })
        .collect();

    c.bench_function("cosine_batch_1024_x_512", |bencher| {
        bencher.iter(|| {
            let scores: Vec<f64> = cands
                .iter()
                .map(|c| cosine_one_pub(black_box(&q), black_box(c)))
                .collect();
            black_box(scores)
        })
    });
}

criterion_group!(benches, bench_cosine_512, bench_cosine_batch_1024_x_512);
criterion_main!(benches);
