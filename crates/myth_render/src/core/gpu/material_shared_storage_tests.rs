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
struct SharedTailMaterial<const N: usize = 2> {
    base: UnlitMaterial,
    storage: [Arc<SharedBuffer>; N],
    define_calls: Arc<AtomicUsize>,
}

impl<const N: usize> MaterialTrait for SharedTailMaterial<N> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl<const N: usize> RenderableMaterialTrait for SharedTailMaterial<N> {
    fn supports_extracted_rendering(&self) -> bool {
        true
    }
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
    fn share_material_binding_snapshot(&self) -> bool {
        true
    }

    fn uniform_buffer(&self) -> BufferRef {
        self.base.uniform_buffer()
    }
    fn with_uniform_bytes(&self, visitor: &mut dyn FnMut(&[u8])) {
        self.base.with_uniform_bytes(visitor);
    }
    fn shared_storage_binding_snapshot(&self) -> Option<SharedStorageMaterialBindingSnapshot> {
        if self.storage.is_empty() {
            return None;
        }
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
    prepare_shared_owner(resources, material, handle, ASSET_IDENTITY)
}

fn prepare_shared_owner(
    resources: &mut ResourceManager,
    material: &Material,
    handle: MaterialHandle,
    owner: u64,
) -> (bool, u64) {
    prepare_shared_owner_textures(resources, material, handle, owner, &[])
}

fn prepare_shared_owner_textures(
    resources: &mut ResourceManager,
    material: &Material,
    handle: MaterialHandle,
    owner: u64,
    textures: &[PlannedMaterialTexture],
) -> (bool, u64) {
    let version = material.data.version();
    let topology: Vec<_> = textures.iter().map(|texture| texture.source).collect();
    let mut recipe = PlannedMaterialRecipe::new();
    let mut candidates = PlannedMaterialCandidateBatch::new();
    let candidate = resources
        .capture_and_prepare_planned_material_candidate(
            &mut candidates,
            handle,
            ASSET_VERSION,
            owner,
            version,
            material,
            &topology,
            &mut recipe,
            textures,
            |_| true,
        )
        .expect("coherent shared-tail capture")
        .expect("accepted recipe");
    let fast = recipe.shared_fast_path;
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
fn detached_private_uniform_replays_previous_versions_and_restores_live_contents() {
    use super::uniform_page_tests::draw_primary;
    let mut resources = shared_tail_resources();
    let handle = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 810));
    let mat = Material::new_custom(SharedTailMaterial {
        base: UnlitMaterial::new(glam::Vec4::new(1., 0., 0., 1.)),
        storage: [],
        define_calls: Default::default(),
    });
    let base = &mat.as_custom::<SharedTailMaterial<0>>().unwrap().base;
    let capture = || {
        let mut recipe = PlannedMaterialRecipe::new();
        recipe
            .capture(&mat, mat.data.version(), &[], None, None, None)
            .unwrap();
        recipe.extracted_primary_uniform().unwrap();
        recipe
    };
    let red = capture();
    base.set_color(glam::Vec4::new(0., 1., 0., 1.));
    let green = capture();
    base.set_color(glam::Vec4::new(0., 0., 1., 1.));
    let (_, group) = prepare_shared_tail(&mut resources, &mat, handle);
    let pixel = |resources: &ResourceManager| {
        let gpu = resources.get_material(handle).unwrap();
        assert_eq!(gpu.bind_group_id, group);
        draw_primary(resources, gpu)
    };
    assert_eq!(pixel(&resources), [0, 0, 255, 255]);
    BUILDER_MATERIALIZATIONS.with(|n| n.set(0));
    for (recipe, expected) in [
        (&green, [0, 255, 0, 255]),
        (&red, [255, 0, 0, 255]),
        (&green, [0, 255, 0, 255]),
    ] {
        let mut candidates = PlannedMaterialCandidateBatch::new();
        let candidate = resources.prepare_planned_material_candidate(
            &mut candidates,
            handle,
            ASSET_VERSION,
            ASSET_IDENTITY,
            mat.data.version(),
            (recipe, recipe.captured_storage()),
            &[],
        );
        resources.publish_planned_material_candidates(&mut candidates, &[true]);
        assert!(candidates.result(candidate));
        assert_eq!(pixel(&resources), expected);
    }
    assert_eq!(
        BUILDER_MATERIALIZATIONS.with(|n| n.get()),
        0,
        "resident A/B/A replay rebuilt the binding recipe"
    );
    prepare_shared_tail(&mut resources, &mat, handle);
    assert_eq!(pixel(&resources), [0, 0, 255, 255]);
}

#[test]
fn shared_material_snapshots_keep_owner_edits_and_storage_ranges_independent() {
    use super::uniform_page_tests::draw_primary;
    let mut resources = shared_tail_resources();
    let handle = |index| MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | index));
    let storage = [
        Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 4]), Some("frame"))),
        Arc::new(SharedBuffer::new(Arc::new(vec![2u32; 8]), Some("probes"))),
    ];
    let new_material = |storage| {
        Material::new_custom(SharedTailMaterial {
            base: UnlitMaterial::new(glam::Vec4::new(1., 0., 0., 1.)),
            storage,
            define_calls: Default::default(),
        })
    };
    let a = new_material(storage.clone());
    let b = new_material(storage.clone());
    let c = new_material([
        storage[0].clone(),
        Arc::new(SharedBuffer::new(
            Arc::new(vec![2u32; 8]),
            Some("other owner"),
        )),
    ]);
    let first = prepare_shared_owner(&mut resources, &a, handle(811), 21).1;
    let second = prepare_shared_owner(&mut resources, &b, handle(812), 22).1;
    prepare_shared_owner(&mut resources, &c, handle(813), 23);
    let phys = |r: &ResourceManager, idx| {
        r.get_material(handle(idx))
            .unwrap()
            .physical_bind_group_id()
    };
    assert_ne!(first, second, "publication CAS tokens remain per owner");
    assert_eq!(phys(&resources, 811), phys(&resources, 812));
    assert_ne!(
        phys(&resources, 811),
        phys(&resources, 813),
        "storage owner is part of the physical group"
    );
    let old_group = phys(&resources, 812);
    let color = |r: &ResourceManager, idx| draw_primary(r, r.get_material(handle(idx)).unwrap());
    assert_eq!(color(&resources, 811), [255, 0, 0, 255]);
    let primary = &a.as_custom::<SharedTailMaterial>().unwrap().base;
    let red = glam::Vec4::new(1., 0., 0., 1.);
    let blue = glam::Vec4::new(0., 0., 1., 1.);
    let lease = |r: &ResourceManager, idx| {
        r.get_material(handle(idx))
            .unwrap()
            .uniform_page
            .clone()
            .unwrap()
    };
    let original = lease(&resources, 811);
    let other = lease(&resources, 812);
    assert!(original.immutable() && original.same_allocation(&other));
    assert!(!Arc::ptr_eq(&original, &other));

    // Both writes happened before capture. The newer stamp still belongs to
    // this owner's original immutable lease.
    primary.set_color(blue);
    primary.set_color(red);
    assert_eq!(
        prepare_shared_owner(&mut resources, &a, handle(811), 21).1,
        first
    );
    let stamp = primary.canonical_binding_stamp().unwrap().uniform;
    let exact = |r: &ResourceManager, stamp, lease: &Arc<MaterialUniformRegion>| {
        r.material_uniform_pages
            .is_exact(21, stamp, lease, lease.physical_id())
    };
    assert!(exact(&resources, stamp, &original));
    assert!(!exact(&resources, stamp, &other));

    // Preparing an abandoned blue edit advances the pool while the resident
    // material still holds the old red lease.
    primary.set_color(blue);
    let mut recipe = PlannedMaterialRecipe::new();
    let mut candidates = PlannedMaterialCandidateBatch::new();
    let rejected = resources
        .capture_and_prepare_planned_material_candidate(
            &mut candidates,
            handle(811),
            ASSET_VERSION,
            21,
            a.data.version(),
            &a,
            &[],
            &mut recipe,
            &[],
            |_| true,
        )
        .unwrap()
        .unwrap();
    resources.publish_planned_material_candidates(&mut candidates, &[false]);
    assert!(!candidates.result(rejected));
    assert_eq!(
        resources.get_material(handle(811)).unwrap().bind_group_id,
        first
    );
    primary.set_color(red);
    assert_ne!(
        prepare_shared_owner(&mut resources, &a, handle(811), 21).1,
        first
    );
    let recovered = lease(&resources, 811);
    assert!(recovered.same_allocation(&original) && !Arc::ptr_eq(&recovered, &original));
    let stamp = primary.canonical_binding_stamp().unwrap().uniform;
    assert!(exact(&resources, stamp, &recovered));
    assert!(!exact(&resources, stamp, &original));
    assert_eq!(phys(&resources, 811), old_group);
    for (i, rgba) in [
        ([0., 1., 0., 1.], [0, 255, 0, 255]),
        ([0., 0., 1., 1.], [0, 0, 255, 255]),
    ] {
        a.as_custom::<SharedTailMaterial>()
            .unwrap()
            .base
            .set_color(glam::Vec4::from_array(i));
        prepare_shared_owner(&mut resources, &a, handle(811), 21);
        assert_eq!(color(&resources, 811), rgba);
        assert_eq!(color(&resources, 812), [255, 0, 0, 255]);
        assert_eq!(phys(&resources, 812), old_group);
        assert_ne!(phys(&resources, 811), old_group);
    }
}

#[test]
fn private_animated_material_joins_a_shared_range_after_settling() {
    use super::uniform_page_tests::draw_primary;
    let mut resources = shared_tail_resources();
    let storage = [
        Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 4]), Some("frame"))),
        Arc::new(SharedBuffer::new(Arc::new(vec![2u32; 8]), Some("probes"))),
    ];
    let owners: Vec<_> = (0..2)
        .map(|index| {
            let material = Material::new_custom(SharedTailMaterial {
                base: UnlitMaterial::new(glam::Vec4::ONE),
                storage: storage.clone(),
                define_calls: Default::default(),
            });
            let handle = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 821 + index));
            (material, handle, 61 + index)
        })
        .collect();
    for (material, handle, owner) in &owners {
        prepare_shared_owner(&mut resources, material, *handle, *owner);
    }
    for frame in 1..=16 {
        resources.next_frame();
        for (material, handle, owner) in &owners {
            material
                .as_custom::<SharedTailMaterial>()
                .unwrap()
                .base
                .set_color(glam::Vec4::new(frame as f32 / 16., 0., 0., 1.));
            prepare_shared_owner(&mut resources, material, *handle, *owner);
            assert!(
                resources
                    .get_material(*handle)
                    .unwrap()
                    .shared_group
                    .is_none()
            );
        }
    }
    let before: Vec<_> = owners
        .iter()
        .map(|(_, handle, _)| {
            let gpu = resources.get_material(*handle).unwrap();
            (gpu.bind_group_id, gpu.sort_bind_group_id)
        })
        .collect();
    for _ in 0..8 {
        resources.next_frame();
        for (material, handle, owner) in &owners {
            prepare_shared_owner(&mut resources, material, *handle, *owner);
        }
    }
    let mut common = None;
    for ((material, handle, owner), (old_cas, old_order)) in owners.iter().zip(before) {
        let gpu = resources.get_material(*handle).unwrap();
        assert_ne!(gpu.bind_group_id, old_cas);
        assert_eq!(gpu.sort_bind_group_id, old_order);
        assert!(gpu.shared_group.is_some());
        assert_eq!(
            gpu.physical_bind_group_id(),
            *common.get_or_insert(gpu.physical_bind_group_id())
        );
        assert_eq!(draw_primary(&resources, gpu), [255, 0, 0, 255]);
        assert!(prepare_shared_owner(&mut resources, material, *handle, *owner).0);
    }
}

#[test]
fn retained_shared_material_replays_both_uniform_and_storage_then_restores_latest() {
    use super::uniform_page_tests::draw_primary;
    let mut resources = shared_tail_resources();
    let handle = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 730));
    let storage = Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 512]), None));
    let material = Material::new_custom(SharedTailMaterial {
        base: UnlitMaterial::new(glam::Vec4::new(1., 0., 0., 1.)),
        storage: [Arc::clone(&storage)],
        define_calls: Default::default(),
    });
    let capture = || {
        let mut recipe = PlannedMaterialRecipe::new();
        recipe
            .capture(&material, material.data.version(), &[], None, None, None)
            .unwrap();
        recipe
    };
    let a = capture();
    material
        .as_custom::<SharedTailMaterial<1>>()
        .unwrap()
        .base
        .set_color(glam::Vec4::new(0., 1., 0., 1.));
    storage.publish(Arc::new(vec![2u32; 4]));
    let b = capture();
    let mut last = None;
    for (recipe, color) in [
        (&b, [0, 255, 0, 255]),
        (&a, [255, 0, 0, 255]),
        (&b, [0, 255, 0, 255]),
        (&b, [0, 255, 0, 255]),
    ] {
        let mut batch = PlannedMaterialCandidateBatch::new();
        let candidate = resources.prepare_planned_material_candidate(
            &mut batch,
            handle,
            ASSET_VERSION,
            ASSET_IDENTITY,
            material.data.version(),
            (recipe, recipe.captured_storage()),
            &[],
        );
        resources.publish_planned_material_candidates(&mut batch, &[true]);
        assert!(batch.result(candidate));
        let material = resources.get_material(handle).unwrap();
        assert_eq!(draw_primary(&resources, material), color);
        let selected = recipe.captured_storage()[0].buffer();
        let gpu = resources.get_gpu_buffer_by_cpu_id(selected.id).unwrap();
        assert_eq!(gpu.last_uploaded_version, selected.version);
        assert!(gpu.size >= selected.size as u64);
        assert_eq!(
            material.resource_ids.as_slice()[1..],
            [gpu.id, selected.size as u64]
        );
        if let Some((previous, physical)) = last
            && previous == selected.version
        {
            assert_eq!(material.physical_bind_group_id(), physical);
        }
        last = Some((selected.version, material.physical_bind_group_id()));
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
        (&recipe, recipe.captured_storage()),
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

#[test]
fn owned_shared_capture_veto_precedes_upload_and_cache_eviction_recovers() {
    let mut resources = shared_tail_resources();
    resources.frame_index = 1;
    let handle = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 841));
    let storage = [
        Arc::new(SharedBuffer::new(
            Arc::new(vec![1u32; 4]),
            Some("owned frame"),
        )),
        Arc::new(SharedBuffer::new(
            Arc::new(vec![2u32; 8]),
            Some("owned probes"),
        )),
    ];
    let material = Material::new_custom(SharedTailMaterial {
        base: UnlitMaterial::new(glam::Vec4::ONE),
        storage: storage.clone(),
        define_calls: Default::default(),
    });
    let (_, original_group) = prepare_shared_tail(&mut resources, &material, handle);
    let initial = storage[0].snapshot();
    storage[0].publish(Arc::new(vec![9u32; 4]));
    let mut recipe = PlannedMaterialRecipe::new();
    let mut candidates = PlannedMaterialCandidateBatch::new();
    let vetoed = resources
        .capture_and_prepare_planned_material_candidate(
            &mut candidates,
            handle,
            ASSET_VERSION,
            ASSET_IDENTITY,
            material.data.version(),
            &material,
            &[],
            &mut recipe,
            &[],
            |recipe| {
                assert!(
                    recipe.shared_fast_path,
                    "this rejects an actual warm shared recipe"
                );
                false
            },
        )
        .expect("coherent capture");
    assert!(vetoed.is_none());
    assert!(
        candidates.is_empty(),
        "rejection precedes candidate staging"
    );
    assert_eq!(
        resources
            .get_gpu_buffer_by_cpu_id(initial.buffer().id)
            .unwrap()
            .last_uploaded_version,
        initial.buffer().version,
        "veto must not upload the newer shared payload"
    );
    assert_eq!(
        resources.get_material(handle).unwrap().bind_group_id,
        original_group
    );
    let (fast, updated_group) = prepare_shared_tail(&mut resources, &material, handle);
    assert!(fast);
    assert_eq!(updated_group, original_group);
    assert_shared_tail_uploaded(&resources, handle, &storage);

    // Destroy the actual resident Material and buffers between owned calls.
    // No transient proof may survive and authorize this missing generation.
    resources.resources.prune(2);
    assert!(resources.get_material(handle).is_none());
    assert!(
        resources
            .get_gpu_buffer_by_cpu_id(initial.buffer().id)
            .is_none()
    );
    resources.frame_index = 2;
    let (fast, recovered_group) = prepare_shared_tail(&mut resources, &material, handle);
    assert!(!fast);
    assert_ne!(recovered_group, original_group);
    assert_shared_tail_uploaded(&resources, handle, &storage);
}

#[test]
fn owned_shared_capture_reproves_rematerialized_texture_before_fast_reuse() {
    use myth_assets::AssetServer;
    use myth_resources::image::{Image, ImageDimension, PixelFormat};
    use myth_resources::texture::Texture;
    let mut resources = shared_tail_resources();
    let assets = AssetServer::new();
    let image = |size: u32| {
        Image::new(
            size,
            size,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![127; (size * size * 4) as usize]),
        )
    };
    let image_handle = assets.images.add(image(4));
    let texture = assets
        .textures
        .add(Texture::new_2d(Some("owned texture"), image_handle));
    let handle = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 842));
    let base = UnlitMaterial::new(glam::Vec4::ONE);
    base.set_map(Some(texture));
    let material = Material::new_custom(SharedTailMaterial {
        base,
        storage: [
            Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 4]), Some("frame"))),
            Arc::new(SharedBuffer::new(Arc::new(vec![2u32; 8]), Some("probes"))),
        ],
        define_calls: Default::default(),
    });
    let material_version = material.data.version();
    let materialize = |resources: &mut ResourceManager| {
        let state = crate::core::gpu::snapshot_asset_texture_state(&assets, texture);
        let ready = state.ready.expect("ready source texture");
        let prepared = resources.materialize_asset_texture_for_graph(&assets, ready);
        PlannedMaterialTexture {
            source: TextureSource::Asset(texture),
            asset: Some(state),
            physical: prepared
                .texture
                .as_ref()
                .map(crate::core::gpu::MaterializedAssetTexture::physical_binding),
        }
    };
    let first = [materialize(&mut resources)];
    let (fast, first_group) =
        prepare_shared_owner_textures(&mut resources, &material, handle, ASSET_IDENTITY, &first);
    assert!(!fast);
    assert!(
        prepare_shared_owner_textures(&mut resources, &material, handle, ASSET_IDENTITY, &first).0
    );
    // Same-spec content/owner replacement advances the content generation,
    // but its physical view allocation and the existing BindGroup stay valid.
    assets.images.insert_ready(image_handle, image(4));
    let content = [materialize(&mut resources)];
    let first_binding = first[0].physical.expect("initial physical binding");
    let content_binding = content[0].physical.expect("updated physical binding");
    assert_eq!(
        first_binding.generation_key.allocation,
        content_binding.generation_key.allocation
    );
    assert_ne!(first_binding.generation_key, content_binding.generation_key);
    let (fast, content_group) =
        prepare_shared_owner_textures(&mut resources, &material, handle, ASSET_IDENTITY, &content);
    assert!(
        fast,
        "same allocation content refresh preserves the warm binding"
    );
    assert_eq!(content_group, first_group);

    // A real descriptor/size change must allocate a different physical image,
    // so the owned transaction must independently prove/rebuild its binding.
    assets.images.insert_ready(image_handle, image(8));
    let second = [materialize(&mut resources)];
    assert_ne!(
        first_binding.generation_key.allocation,
        second[0]
            .physical
            .expect("resized physical binding")
            .generation_key
            .allocation,
        "the fixture must actually replace the texture allocation"
    );
    assert_ne!(
        first[0].physical, second[0].physical,
        "actual image owner rematerialization"
    );
    assert_eq!(
        material.data.version(),
        material_version,
        "independent Texture change"
    );
    let (fast, second_group) =
        prepare_shared_owner_textures(&mut resources, &material, handle, ASSET_IDENTITY, &second);
    assert!(!fast, "old physical proof must not cross owned calls");
    assert_ne!(second_group, first_group);
    assert!(
        prepare_shared_owner_textures(&mut resources, &material, handle, ASSET_IDENTITY, &second).0
    );
}
