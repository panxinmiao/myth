use super::*;
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use myth_resources::SharedBuffer;
use myth_resources::material::{MaterialPublicationGate, MaterialTrait, UnlitMaterial};
use slotmap::KeyData;
use std::{
    any::Any,
    sync::atomic::{AtomicUsize, Ordering},
};

const ASSET_VERSION: u32 = 7;
const ASSET_IDENTITY: u64 = 11;

#[derive(Debug)]
struct SharedTailMaterial {
    base: UnlitMaterial,
    storage: [Arc<SharedBuffer>; 2],
    define_calls: Arc<AtomicUsize>,
}

impl MaterialTrait for SharedTailMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl RenderableMaterialTrait for SharedTailMaterial {
    fn shader_name(&self) -> &'static str {
        self.base.shader_name()
    }
    fn publication_gate(&self) -> &MaterialPublicationGate {
        self.base.publication_gate()
    }
    fn version(&self) -> u64 {
        self.base.version()
    }
    fn shader_defines(&self) -> ShaderDefines {
        self.base.shader_defines()
    }
    fn settings(&self) -> MaterialSettings {
        self.base.settings()
    }
    fn visit_textures(&self, visitor: &mut dyn FnMut(&TextureSource)) {
        self.base.visit_textures(visitor);
    }
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        self.define_calls.fetch_add(1, Ordering::Relaxed);
        self.base.define_bindings(builder);
        for (name, buffer) in ["frame", "probes"].into_iter().zip(&self.storage) {
            builder.add_shared_storage_buffer(
                name,
                &buffer.snapshot(),
                true,
                wgpu::ShaderStages::VERTEX_FRAGMENT,
                Some(WgslStructName::Name("vec4<f32>".into())),
            );
        }
    }
    fn uniform_buffer(&self) -> BufferRef {
        self.base.uniform_buffer()
    }
    fn with_uniform_bytes(&self, visitor: &mut dyn FnMut(&[u8])) {
        self.base.with_uniform_bytes(visitor);
    }
    fn shared_storage_binding_snapshot(&self) -> Option<SharedStorageMaterialBindingSnapshot> {
        Some(SharedStorageMaterialBindingSnapshot::new(
            self.base.canonical_binding_stamp()?,
            self.storage.iter().map(|buffer| buffer.snapshot()),
        ))
    }
}

fn shared_tail_resources() -> ResourceManager {
    let context = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        None,
    ))
    .expect("headless GPU context required");
    ResourceManager::new(context.device.clone(), context.queue.clone(), 1)
}

fn prepare_shared_tail(
    resources: &mut ResourceManager,
    material: &Material,
    handle: MaterialHandle,
) -> (bool, u64) {
    let version = material.data.version();
    let pipeline = resources
        .exact_material_recipe_cache(handle, ASSET_VERSION, ASSET_IDENTITY, version, &[])
        .map(|(pipeline, _)| pipeline);
    let shared = resources.exact_shared_storage_material_cache(
        handle,
        ASSET_VERSION,
        ASSET_IDENTITY,
        version,
        &[],
    );
    let mut recipe = PlannedMaterialRecipe::new();
    recipe
        .capture(material, version, &[], pipeline, None, shared.as_ref())
        .expect("coherent shared-tail recipe");
    let fast = recipe.shared_fast_path;
    let mut candidates = PlannedMaterialCandidateBatch::new();
    let candidate = resources.prepare_planned_material_candidate(
        &mut candidates,
        handle,
        ASSET_VERSION,
        ASSET_IDENTITY,
        version,
        &recipe,
        &[],
    );
    resources.publish_planned_material_candidates(&mut candidates, &[true]);
    assert!(
        candidates.result(candidate),
        "shared-tail publication failed"
    );
    (fast, resources.get_material(handle).unwrap().bind_group_id)
}

fn assert_shared_tail_uploaded(
    resources: &ResourceManager,
    handle: MaterialHandle,
    storage: &[Arc<SharedBuffer>; 2],
) {
    let material = resources.get_material(handle).expect("resident material");
    let ids = material.resource_ids.as_slice();
    assert_eq!(ids.len(), 5, "one uniform followed by two shared buffers");
    for (index, buffer) in storage.iter().enumerate() {
        let snapshot = buffer.snapshot();
        let cpu = snapshot.buffer();
        let gpu = resources
            .get_gpu_buffer_by_cpu_id(cpu.id)
            .expect("resident shared storage");
        assert_eq!(gpu.last_uploaded_version, cpu.version);
        assert_eq!(ids[1 + index * 2], gpu.id, "ordered storage owner");
        assert_eq!(ids[2 + index * 2], cpu.size as u64, "binding length");
    }
}

#[test]
fn shared_storage_cache_reuses_content_and_recovers_binding_lifecycle() {
    let mut resources = shared_tail_resources();
    resources.frame_index = 1;
    let handle = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 731));
    let storage = [
        Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 4]), Some("frame"))),
        Arc::new(SharedBuffer::new(Arc::new(vec![2u32; 8]), Some("probes"))),
    ];
    let calls = Arc::new(AtomicUsize::new(0));
    let material = Material::new_custom(SharedTailMaterial {
        base: UnlitMaterial::new(glam::Vec4::ONE),
        storage: storage.clone(),
        define_calls: calls.clone(),
    });
    assert!(material.data.canonical_binding_stamp().is_none());

    let (fast, original_group) = prepare_shared_tail(&mut resources, &material, handle);
    assert!(!fast);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_shared_tail_uploaded(&resources, handle, &storage);

    let (fast, warm_group) = prepare_shared_tail(&mut resources, &material, handle);
    assert!(fast);
    assert_eq!(warm_group, original_group);
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Content advances without changing the logical owner or binding length.
    storage[0].publish(Arc::new(vec![9u32; 4]));
    let (fast, updated_group) = prepare_shared_tail(&mut resources, &material, handle);
    assert!(fast);
    assert_eq!(updated_group, original_group);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_shared_tail_uploaded(&resources, handle, &storage);

    // Growth needs a new physical allocation; shrinking still changes the
    // bound range even when the backing GPU capacity remains sufficient.
    for (length, expected_calls) in [(1024, 2), (4, 3)] {
        let old_group = resources.get_material(handle).unwrap().bind_group_id;
        storage[0].publish(Arc::new(vec![3u32; length]));
        let (fast, group) = prepare_shared_tail(&mut resources, &material, handle);
        assert!(!fast);
        assert_ne!(group, old_group);
        assert_eq!(calls.load(Ordering::Relaxed), expected_calls);
        assert_shared_tail_uploaded(&resources, handle, &storage);
    }

    // The independent shared contract must not suppress a changed primary
    // uniform, even though its material pipeline epoch may remain unchanged.
    material
        .as_custom::<SharedTailMaterial>()
        .unwrap()
        .base
        .set_color(glam::Vec4::splat(0.5));
    assert!(!prepare_shared_tail(&mut resources, &material, handle).0);
    assert_eq!(calls.load(Ordering::Relaxed), 4);
    let uniform = material.data.uniform_buffer();
    let primary_stamp = material
        .data
        .shared_storage_binding_snapshot()
        .unwrap()
        .primary
        .uniform;
    let resident = resources.get_material(handle).unwrap();
    assert!(resources.material_uniform_is_exact(
        resident,
        primary_stamp,
        resident.resource_ids.as_slice()[0],
    ));
    assert!(resources.get_gpu_buffer_by_cpu_id(uniform.id).is_none());
    assert!(prepare_shared_tail(&mut resources, &material, handle).0);
    assert_eq!(calls.load(Ordering::Relaxed), 4);

    // Keep only the material and its primary uniform alive across independent
    // buffer TTL. A stale Group 1 must not authorize missing shared bindings.
    let before_eviction_group = resources.get_material(handle).unwrap().bind_group_id;
    let version = material.data.version();
    let pipeline = resources
        .exact_material_recipe_cache(handle, ASSET_VERSION, ASSET_IDENTITY, version, &[])
        .unwrap()
        .0;
    let cache = resources
        .exact_shared_storage_material_cache(handle, ASSET_VERSION, ASSET_IDENTITY, version, &[])
        .unwrap();
    let mut recipe = PlannedMaterialRecipe::new();
    recipe
        .capture(&material, version, &[], Some(pipeline), None, Some(&cache))
        .unwrap();
    assert!(recipe.shared_fast_path);
    let mut candidates = PlannedMaterialCandidateBatch::new();
    let stale = resources.prepare_planned_material_candidate(
        &mut candidates,
        handle,
        ASSET_VERSION,
        ASSET_IDENTITY,
        version,
        &recipe,
        &[],
    );
    assert_eq!(calls.load(Ordering::Relaxed), 4);
    resources.frame_index = 2;
    resources
        .resources
        .material_mut(handle)
        .unwrap()
        .last_used_frame = 2;
    // Its primary region is retained by the live material instead of an
    // independent private-buffer TTL entry.
    assert!(
        resources
            .get_material(handle)
            .unwrap()
            .uniform_page
            .is_some()
    );
    resources.resources.prune(2);
    for buffer in &storage {
        assert!(
            resources
                .get_gpu_buffer_by_cpu_id(buffer.snapshot().buffer().id)
                .is_none()
        );
    }
    assert!(resources.get_material(handle).is_some());
    resources.publish_planned_material_candidates(&mut candidates, &[true]);
    assert!(
        !candidates.result(stale),
        "an allocation evicted after prepare must reject the warm candidate"
    );
    let (fast, recovered_group) = prepare_shared_tail(&mut resources, &material, handle);
    assert!(!fast);
    assert_ne!(recovered_group, before_eviction_group);
    assert_eq!(calls.load(Ordering::Relaxed), 5);
    assert_shared_tail_uploaded(&resources, handle, &storage);
    assert!(prepare_shared_tail(&mut resources, &material, handle).0);
    assert_eq!(calls.load(Ordering::Relaxed), 5);
}
