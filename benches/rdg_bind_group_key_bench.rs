//! Zero-GPU benchmarks for RenderGraph bind-group key construction and lookup.
//!
//! These cases intentionally exercise resource recipes that are common in the
//! prepare path without creating a WGPU device. The two-buffer shape protects
//! the inline-storage fast path; the screen shapes cover the widest built-in
//! manual key.

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use myth_render::core::binding::BindGroupKey;
use rustc_hash::FxHashMap;

#[inline]
fn push_resource_entry(key: &mut BindGroupKey, binding: u32, resource_id: u64) {
    key.push_resource_entry(binding, resource_id);
}

#[inline]
fn push_buffer_entry(
    key: &mut BindGroupKey,
    binding: u32,
    resource_id: u64,
    offset: u64,
    size: Option<u64>,
) {
    key.push_buffer_entry(binding, resource_id, offset, size);
}

#[inline]
fn two_buffer_key() -> BindGroupKey {
    two_buffer_key_for(0)
}

#[inline]
fn two_buffer_key_for(seed: u64) -> BindGroupKey {
    let mut key = BindGroupKey::new(0x1000);
    push_buffer_entry(&mut key, 0, 0x2000 + seed * 2, 0, Some(256));
    push_buffer_entry(&mut key, 1, 0x3000 + seed * 2, 256, Some(512));
    key
}

#[inline]
fn screen_key(clustered: bool) -> BindGroupKey {
    let (layout_id, entry_recipe_bytes, resource_word_count) = if clustered {
        (0x4001, 15, 33)
    } else {
        (0x4000, 12, 21)
    };
    let mut key = BindGroupKey::with_capacities(layout_id, entry_recipe_bytes, resource_word_count);
    push_resource_entry(&mut key, 0, 0x5000);
    push_resource_entry(&mut key, 1, 0x5001);
    push_resource_entry(&mut key, 2, 0x5002);
    push_resource_entry(&mut key, 3, 0x5003);
    push_resource_entry(&mut key, 4, 0x5004);
    push_resource_entry(&mut key, 5, 0x5005);
    push_buffer_entry(&mut key, 6, 0x5006, 0, Some(64));
    push_buffer_entry(&mut key, 7, 0x5007, 0, None);
    push_resource_entry(&mut key, 11, 0x500b);
    push_buffer_entry(&mut key, 12, 0x500c, 0, Some(128));
    push_resource_entry(&mut key, 13, 0x500d);
    push_resource_entry(&mut key, 14, 0x500e);

    if clustered {
        // Match the production screen-key construction order: optional cluster
        // bindings are appended after the base recipe even though their slots
        // precede 11..14 in the WGPU descriptor.
        push_buffer_entry(&mut key, 8, 0x5008, 0, Some(32));
        push_buffer_entry(&mut key, 9, 0x5009, 0, None);
        push_buffer_entry(&mut key, 10, 0x500a, 0, None);
    }
    key
}

fn bench_bind_group_keys(c: &mut Criterion) {
    let mut group = c.benchmark_group("RdgBindGroupKey");

    group.bench_function("two_buffers/key_build", |b| {
        b.iter(|| black_box(two_buffer_key()));
    });

    let two_buffer = two_buffer_key();
    group.bench_function("two_buffers/key_clone", |b| {
        b.iter(|| black_box(two_buffer.clone()));
    });

    let mut cache = FxHashMap::default();
    cache.insert(two_buffer.clone(), 0x6000_u64);
    group.bench_function("two_buffers/prebuilt_warm_hit", |b| {
        b.iter(|| black_box(cache.get(black_box(&two_buffer))));
    });
    group.bench_function("two_buffers/build_and_warm_hit", |b| {
        b.iter(|| {
            let key = two_buffer_key();
            black_box(cache.get(black_box(&key)))
        });
    });

    let many_keys: Vec<_> = (0..256).map(two_buffer_key_for).collect();
    let many_cache: FxHashMap<_, _> = many_keys
        .iter()
        .cloned()
        .enumerate()
        .map(|(index, key)| (key, index as u64))
        .collect();
    let mut cursor = 0_usize;
    group.bench_function("two_buffers/256_key_warm_hit", |b| {
        b.iter(|| {
            cursor = (cursor + 1) & 255;
            black_box(many_cache.get(black_box(&many_keys[cursor])))
        });
    });

    let mut first_prepare_global = FxHashMap::default();
    first_prepare_global.insert(two_buffer.clone(), 0x6000_u64);
    let mut first_prepare_local = FxHashMap::default();
    first_prepare_local.reserve(1);
    group.bench_function("two_buffers/first_prepare_global_hit", |b| {
        b.iter(|| {
            first_prepare_local.clear();
            let key = two_buffer_key();
            let id = first_prepare_local.get(&key).copied().unwrap_or_else(|| {
                let id = *first_prepare_global
                    .entry(key.clone())
                    .or_insert(0x6000_u64);
                first_prepare_local.insert(key, id);
                id
            });
            black_box(id)
        });
    });

    group.bench_function("screen_nonclustered/key_build", |b| {
        b.iter(|| black_box(screen_key(false)));
    });
    group.bench_function("screen_clustered/key_build", |b| {
        b.iter(|| black_box(screen_key(true)));
    });

    let clustered = screen_key(true);
    let mut screen_cache = FxHashMap::default();
    screen_cache.insert(clustered.clone(), 0x7000_u64);
    group.bench_function("screen_clustered/prebuilt_warm_hit", |b| {
        b.iter(|| black_box(screen_cache.get(black_box(&clustered))));
    });

    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(2))
        .measurement_time(Duration::from_secs(8))
        .sample_size(100);
    targets = bench_bind_group_keys
}
criterion_main!(benches);
