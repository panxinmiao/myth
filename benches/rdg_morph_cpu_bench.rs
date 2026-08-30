//! Real `Mesh::prepare_morph_uniforms` CPU regression guard.
//!
//! Fixture construction, influence setters, temporal commits and the first
//! lazy-buffer materialization all occur before Criterion starts timing. Each
//! sample therefore measures only the production morph packing operation.
//!
//! Run with:
//! `cargo bench --bench rdg_morph_cpu_bench --features rdg_bench_support`

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

#[path = "support/morph_prepare.rs"]
mod morph_prepare;

use morph_prepare::{MORPH_PREPARE_CASES, MorphPrepareFixture};

fn bench_morph_prepare_cpu(c: &mut Criterion) {
    let mut group = c.benchmark_group("MorphPrepareCpu");
    group.sample_size(20);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));

    for case in MORPH_PREPARE_CASES {
        group.throughput(Throughput::Elements(
            u64::try_from(case.source_target_count())
                .expect("morph benchmark target count exceeds u64"),
        ));
        group.bench_function(BenchmarkId::new(case.label(), case.parameter()), |b| {
            let fixture = MorphPrepareFixture::new(case);
            b.iter(|| {
                fixture.prepare();
                black_box(());
            });
            fixture.validate();
            black_box(fixture.observation());
        });
    }

    group.finish();
}

criterion_group!(benches, bench_morph_prepare_cpu);
criterion_main!(benches);
