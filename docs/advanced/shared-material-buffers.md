# Shared material storage buffers

`SharedBuffer` owns immutable CPU payload generations for storage data used by several custom materials. The renderer uploads a generation before creating its material bindings, including the first visible frame. No initialization pass or hidden prewarm frame is required.

This API adds to `ResourceBuilder::add_storage_buffer`; that existing API and its borrowed-byte behavior are unchanged. The shared API contains no application-specific lighting types.

## Creating and publishing an owner

```rust
use std::sync::Arc;
use myth::resources::SharedBuffer;

// Every material in this sharing domain retains a clone of this Arc.
let shared_rows = Arc::new(SharedBuffer::new(
    Arc::new(vec![[0.0_f32; 4]; 128]),
    Some("scene rows"),
));

// Before rendering the next frame, replace the immutable payload.
// This retains the logical buffer id and advances its version.
shared_rows.publish(Arc::new(vec![[1.0_f32; 4]; 256]));
```

Payload elements must implement `bytemuck::Pod + Send + Sync + 'static`. The byte length must be nonzero and divisible by four. These checks do not validate a shader's struct layout: WGSL field alignment, element stride, device binding limits and data meaning remain the caller's responsibility. The buffer uses `STORAGE | COPY_DST`.

`snapshot()` clones an `Arc` and small metadata. It does not clone the vector. A snapshot borrows its bytes from the retained immutable owner and remains valid after a later `publish`. The application allocates the replacement vector when publishing; this is not an allocation-free mutation API.

## Binding from a custom material

The following is an excerpt from a custom `RenderableMaterialTrait` implementation whose `shared_rows` field is `Arc<SharedBuffer>`. Define its ordinary uniform and texture bindings as usual, then add the shared resource:

```rust
fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
    self.base.define_bindings(builder);
    let snapshot = self.shared_rows.snapshot();
    builder.add_shared_storage_buffer(
        "shared_rows",
        &snapshot,
        true, // read-only storage
        wgpu::ShaderStages::FRAGMENT,
        Some(WgslStructName::Name("vec4<f32>".into())),
    );
}
```

Import `ResourceBuilder` and `WgslStructName` from `myth::resources`. The builder retains the snapshot, so this local `snapshot` need not outlive the callback. The example WGSL type denotes rows of `vec4<f32>`; use the generated storage binding and its runtime array in the shader.

Custom materials with this extra binding must return `None` from `canonical_binding_stamp` (the trait default). Do not forward a base material's canonical stamp: that stamp describes only its canonical uniform/texture layout and would bypass discovery of the extra resource. Every logical material still owns a distinct `MaterialPublicationGate`; sharing the storage owner does not mean sharing material gates.

## Optional material-binding sharing

A custom material that implements `shared_storage_binding_snapshot` can also
return `true` from `share_material_binding_snapshot` to permit physical binding
sharing. The default is `false`; ordinary built-in and canonical-only materials
are not opted in. This is useful when distinct logical materials often publish
identical primary constants and use the same shared storage, textures and samplers.

The renderer compares all primary uniform bytes and the exact layout, physical
resources and binding ranges. Equal owners can share one immutable uniform range
and bind group. Each material retains its own publication gate, version and
publication token; sharing does not merge logical owners or change draw order.

First captures can share immediately. On an edit, a matching immutable value can
be reused; otherwise the owner gets a private writable range. Further edits update
that private range. After eight renderer frames with the same content stamp, the
current renderer policy recaptures that owner once and attempts sharing again.
The interval debounces animated edits and is not a public timing guarantee.

The mutable recapture deadline lives in the uniform pool's logical-owner entry.
GPU range leases remain immutable. A warm exact lookup checks the current owner,
stamp, lease and deadline together without reading uniform bytes or adding a
second lookup. Full-byte capture and hashing occur on cold preparation, actual
edits or the one scheduled recapture. Unique values may add CPU keys and uniform
ranges, so applications should opt in based on measured reuse. The existing
64 MiB live uniform-page budget and private-buffer fallback still apply.

## Coherence and lifecycle

1. Publish the owner before the frame's first extraction. Materials in the same publication must agree on the owner's generation. A background task can prepare the next vector and install it before the next extraction.
2. A generic material recipe retains the immutable snapshot instead of appending its payload to the per-material byte arena. Metadata and ordinary uniform/inline-buffer copies still exist. This is payload sharing, not a claim of zero allocations or zero copies anywhere in the renderer.
3. Live material preparation first checks for an obsolete snapshot, then ensures the shared resource before computing its physical fingerprint or building its bind group. The resource store deduplicates writes by logical id and version. Separate materials reading the same generation share one GPU allocation.
4. Growing beyond GPU capacity replaces the allocation and its physical id; dependent material bind groups are rebuilt. A same-size content update retains the allocation and bind groups. Shrinking binds the new logical byte length explicitly and includes that length in the fingerprint, so `arrayLength` cannot observe the unused old allocation tail.
5. Within a live-material preparation attempt, incompatible snapshots of one logical id reject every affected candidate, including ones staged earlier in the attempt. A snapshot older than an already uploaded GPU generation is also rejected. Rejected candidates export no frame-local material interface; an older cached bind group is not permission to draw.
6. Candidate preparation can upload bytes before a later conflict, material mutation or publication failure rejects it. Those uploads can remain in the persistent cache. A later coherent preparation revalidates the cached allocations and bindings.

These rules preserve the existing render-graph phases. Material preparation still precedes custom pass preparation. `SharedBuffer` does not move upload responsibility into a custom pass or expose mutable access to the renderer's resource manager.

Do not bind this owner's exposed `BufferRef` through the legacy raw-buffer API, forge an alias with its id, or queue-write its GPU allocation. Such aliases bypass snapshot conflict detection and versioned reconstruction. The accessor is useful for identity and diagnostics; every material consumer must use `add_shared_storage_buffer`.

### Retained view replay

A custom material participating in detached extraction opts in with `supports_extracted_rendering()` and exposes the shared inputs that its bindings use. A retained view holds the selected primary uniform and storage generations. The receiving renderer can restore those bytes even after it has used a newer generation, then restore the latest version when that view is submitted again. Replaying old generations can require extra uploads or change the physical binding when the required size changes.

An owner represents a single content generation within one publication. Use distinct owners for different contents needed by materials in the same attempt. Older publications can be replayed on an independent view or after restarting the view's sequence, subject to the view's submission frontier. Use explicit resource ownership and ordering for external GPU writes and device replacement.

## Persistence boundary

The generic `myth_scene_io::ShaderMaterialContract` capture currently rejects a shared binding through its unsupported-binding fallback. It does not serialize the owner, silently flatten it into duplicated buffers, or reconstruct a sharing domain on load. Applications should rebuild transient shared data at runtime or provide an explicit codec when persistence is required. This API does not change existing SceneIO formats.

## Verification and implementation pointers

The initial six focused engine tests passed on 2026-10-29. They cover retained payload identity, immutable old generations, first-frame initialization, physical reallocation, same-size updates, shrink ranges, conflicts and recovery. The retained replay test also checks alternating old and new material generations, explicit binding lengths, and recovery of the latest bytes.

```powershell
cargo test -p myth_resources --lib shared_buffer
cargo test -p myth_render --lib shared_storage
cargo test -p myth_render --lib shared_buffers
cargo test -p myth_render --lib retained_shared_material_replays_both_uniform_and_storage_then_restores_latest
```

The consumer repository's `shared_light_buffer_repro` example also passed real native headless draws with two distinct materials. Its `owned` mode has zero prewarm frames and zero upload-pass preparations. Both halves produced 1,394 expected-color pixels in each stage: red on frame zero, green after same-size publication, blue after growth from 917,840 to 1,835,680 bytes, and yellow after shrink to 112 bytes. The shader checks the first and last rows and runtime array length. Growth changed the physical id; shrink retained GPU capacity while changing both bind groups. The report is `myth_survivors/artifacts/shared-light-buffer/owned-api/report.json` in the sibling consumer repository. Its `cpu_recipe_copies_measured=false` field is intentional: pointer retention and recipe-size assertions establish sharing, while the example is not allocation instrumentation.

This result does not enable the consumer's source lighting, fog or final color pipeline. Web compilation, actual Web rendering, device recreation, adversarial multi-view publication and long-running performance are distinct validation layers.

- `crates/myth_resources/src/shared_buffer.rs`: immutable owner, snapshot and publication.
- `crates/myth_resources/src/builder.rs`: shared storage binding entry point.
- `crates/myth_render/src/core/gpu/material.rs`: retained recipes, upload-before-binding and physical/length fingerprints.
- `crates/myth_render/src/core/gpu/binding.rs`: upload and explicit logical binding range.
- `crates/myth_render/src/graph/material_plan/shared_buffers.rs`: attempt-local conflict detection.
- `crates/myth_render/src/graph/material_plan/tests/shared_buffer_tests.rs`: real material-plan regressions.
