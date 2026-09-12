# GPU-Driven Clustered Lighting

In complex 3D scenes, as the number of dynamic lights grows, traditional forward rendering degrades sharply in performance, while deferred rendering struggles with transparency and MSAA.

Myth supports a GPU-compute **Clustered Forward Lighting** path alongside the classic forward local-light loop. The renderer selects the effective path per frame through `ClusteredShadingMode`; the default is `Auto { threshold: 32 }`.

## 1. Principle & Advantages

Clustered lighting divides the camera frustum into many sub-frusta (clusters) in 3D space. When the effective mode enables clustered shading, the engine dispatches compute work to record the local lights affecting each cluster, including GPU-only lists and empty lists under `ForceOn`.

- **Bounded per-pixel light loops:** In the clustered path, each pixel iterates over its cluster's compact light list instead of every local light. The benefit depends on the scene's spatial distribution and cluster occupancy.
- **Capacity-aware culling:** Conservative bounds reduce missed intersections, while per-cluster and global index capacity remain finite. Extremely dense scenes can exhaust the compact index budget, so the path does not promise artifact-free output for every workload.

## 2. Hybrid Light Injection System

A Myth scene typically blends CPU-driven analytic lights with lights generated entirely on the GPU:

```rust
// 1. Standard CPU-driven light
scene.add_light(Light::new_point(Vec3::new(1.0, 0.8, 0.6), 100.0, 0.0));
```

For extreme effects (e.g. a swarm of point lights from a GPU particle explosion), you can inject a GPU local-light track directly at the low level through the Render Graph's `FrameComposer`:

```rust
// 2. Inject GPU-driven particle lights
composer.inject_gpu_local_lights(move |ctx| {
    Some(ctx.graph.add_pass("GpuSwarmLights", |builder| {
        // Create and bind the GPU-generated light buffer
        // ...
    }))
});
```

The engine routes these inputs automatically. Pure-CPU and pure-GPU inputs bypass the merge pass; when both are present, the graph adds an explicit merge pass and transient buffers before the selected classic or clustered forward-lighting path. `Auto` evaluates the extracted CPU local-light count before this injection hook. Use `ClusteredShadingMode::ForceOn` for GPU-only populations.

Point, spot and [rectangular area lights](/advanced/area-lights) share this local-light list. Area-light bounds include the transformed panel extent and its finite range. GPU producers should use the generated WGSL light struct and `size_of::<GpuLightStorage>()`; the record now also carries two world-space area half-axes.

For GPU-only fields, set a finite camera far plane covering the receivers. The infinite-camera cluster depth estimate uses CPU lights and otherwise a limited fallback interval; it does not inspect injected GPU records to infer their extent.

## Next Steps

- Add sky and shadows to your scene → [Procedural Sky & Atmosphere](/advanced/procedural-sky)
- Inject custom GPU passes → [Custom Shaders & Post FX](/advanced/custom-shader)
