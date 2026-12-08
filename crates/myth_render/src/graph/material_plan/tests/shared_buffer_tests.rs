use super::*;
use myth_resources::material::{
    MaterialPublicationGate, MaterialSettings, MaterialTrait, SharedStorageMaterialBindingSnapshot,
    SharedStorageMaterialSources,
};
use myth_resources::shader_defines::ShaderDefines;
use myth_resources::{
    BufferRef, ResourceBuilder, SharedBuffer, SharedBufferSnapshot, WgslStructName,
};
use std::any::Any;

#[derive(Debug)]
enum Payload {
    Live(Arc<SharedBuffer>),
    Frozen(SharedBufferSnapshot),
}

#[derive(Debug)]
struct SharedMaterial {
    base: UnlitMaterial,
    payload: Payload,
    portable: bool,
}

impl MaterialTrait for SharedMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl RenderableMaterialTrait for SharedMaterial {
    fn supports_extracted_rendering(&self) -> bool {
        self.portable
    }
    fn shared_storage_sources(&self) -> Option<SharedStorageMaterialSources<'_>> {
        match &self.payload {
            Payload::Live(owner) if self.portable => Some(SharedStorageMaterialSources::new(
                self.base.canonical_binding_stamp()?,
                [owner.as_ref()],
            )),
            _ => None,
        }
    }
    fn shared_storage_binding_snapshot(&self) -> Option<SharedStorageMaterialBindingSnapshot> {
        match &self.payload {
            Payload::Frozen(snapshot) if self.portable => {
                Some(SharedStorageMaterialBindingSnapshot::new(
                    self.base.canonical_binding_stamp()?,
                    [snapshot.clone()],
                ))
            }
            _ => self
                .shared_storage_sources()
                .map(|sources| sources.snapshot()),
        }
    }
    fn shader_name(&self) -> &'static str {
        "test/shared-storage"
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
        self.base.define_bindings(builder);
        let snapshot = match &self.payload {
            Payload::Live(owner) => owner.snapshot(),
            Payload::Frozen(snapshot) => snapshot.clone(),
        };
        builder.add_shared_storage_buffer(
            "shared",
            &snapshot,
            true,
            wgpu::ShaderStages::FRAGMENT,
            Some(WgslStructName::Name("vec4<f32>".into())),
        );
    }
    fn uniform_buffer(&self) -> BufferRef {
        self.base.uniform_buffer()
    }
    fn with_uniform_bytes(&self, visitor: &mut dyn FnMut(&[u8])) {
        self.base.with_uniform_bytes(visitor);
    }
}

fn material(payload: Payload) -> Material {
    Material::new_custom(SharedMaterial {
        base: UnlitMaterial::new(glam::Vec4::ONE),
        payload,
        portable: false,
    })
}

#[test]
fn detached_capture_checks_embedded_storage_against_owners_after_a_failed_attempt() {
    use crate::graph::asset_frame::{ExtractedAssets, ExtractedMaterialRecipes, RenderAssetSource};
    let assets = AssetServer::new();
    let owner = Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 4]), None));
    let first = owner.snapshot();
    let portable = |payload| {
        Material::new_custom(SharedMaterial {
            base: UnlitMaterial::new(glam::Vec4::ONE),
            payload,
            portable: true,
        })
    };
    let live = assets.materials.add(portable(Payload::Live(owner.clone())));
    let fixed = assets
        .materials
        .add(portable(Payload::Frozen(first.clone())));
    let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
    let (_, gv, gi) = assets.geometries.get_entry_with_identity(geometry).unwrap();
    let mut recipes = ExtractedMaterialRecipes::default();
    let mut capture = |handles: &[MaterialHandle]| {
        let rows: Vec<_> = handles
            .iter()
            .map(|&handle| {
                let (material, av, ai) = assets.materials.get_entry_with_identity(handle).unwrap();
                extracted_item(geometry, gv, gi, handle, av, ai, material.data.version())
            })
            .collect();
        ExtractedAssets::capture(&assets, &rows, &[], None, &mut recipes)
    };
    let old = capture(&[live, fixed]).unwrap();
    owner.publish(Arc::new(vec![2u32; 8]));
    for _ in 0..2 {
        assert!(
            capture(&[live, fixed])
                .err()
                .unwrap()
                .contains("conflicting shared storage")
        );
    }
    capture(&[live]).unwrap();
    let next = owner.snapshot();
    assets
        .materials
        .insert_ready(fixed, portable(Payload::Frozen(next.clone())));
    let current = capture(&[live, fixed]).unwrap();
    for handle in [live, fixed] {
        let (_, old_storage) = RenderAssetSource::Extracted(&old).recipe(handle).unwrap();
        let (_, new_storage) = RenderAssetSource::Extracted(&current)
            .recipe(handle)
            .unwrap();
        assert!(old_storage[0].same_snapshot(&first));
        assert!(new_storage[0].same_snapshot(&next));
    }
    assets
        .materials
        .insert_ready(fixed, material(Payload::Frozen(first)));
    assert!(
        capture(&[live, fixed])
            .err()
            .unwrap()
            .contains("publication contract")
    );
}

fn prepare(
    assets: &AssetServer,
    resources: &mut ResourceManager,
    materials: &[MaterialHandle],
) -> MaterialPlanStore {
    let geometry = assets.geometries.add(Geometry::new());
    let (_, gv, gi) = assets.geometries.get_entry_with_identity(geometry).unwrap();
    let mut scene = ExtractedScene::new();
    let mut lists = RenderLists::new();
    let mut sources = Vec::new();
    for (i, &handle) in materials.iter().enumerate() {
        let (owner, av, ai) = assets.materials.get_entry_with_identity(handle).unwrap();
        scene.render_items.push(extracted_item(
            geometry,
            gv,
            gi,
            handle,
            av,
            ai,
            owner.data.version(),
        ));
        sources
            .push(lists.intern_frame_source(crate::graph::frame::ExtractedSourceId::from_index(i)));
    }
    let mut geometry_frames = crate::graph::asset_frame::GeometryFrameStore::new();
    geometry_frames.capture_visible(assets, &scene, &lists);
    let mut store = MaterialPlanStore::new();
    let mut textures = capture_test_plans(
        &mut store,
        assets,
        &scene,
        &lists,
        geometry_frames.eligibility(&scene, &lists),
    );
    store.prepare_live(assets, &mut textures, resources, &sources);
    store
}

#[test]
fn shared_storage_recipe_retains_exact_owner_without_per_material_payload_copy() {
    let bytes = Arc::new(vec![[1.0f32, 0.0, 0.0, 1.0]; 57365]);
    let owner = Arc::new(SharedBuffer::new(bytes.clone(), None));
    let a = material(Payload::Live(owner.clone()));
    let b = material(Payload::Live(owner.clone()));
    let mut first = PlannedMaterialRecipe::new();
    let mut second = PlannedMaterialRecipe::new();
    first
        .capture(&a, a.data.version(), &[], None, None, None)
        .unwrap();
    second
        .capture(&b, b.data.version(), &[], None, None, None)
        .unwrap();
    let sa = first.shared_buffers().next().unwrap();
    let sb = second.shared_buffers().next().unwrap();
    assert!(sa.same_snapshot(sb));
    assert_eq!(sa.bytes().as_ptr(), bytes.as_ptr().cast::<u8>());
    assert!(first.active_bytes() < 4096);
    assert!(second.active_bytes() < 4096);
    owner.publish(Arc::new(vec![[0.0f32, 1.0, 0.0, 1.0]; 65536]));
    assert_eq!(
        sa.bytes().len(),
        917840,
        "captured payload must remain immutable"
    );
}

#[test]
fn shared_storage_first_live_frame_update_and_resize_prepare_before_binding() {
    let assets = AssetServer::new();
    let mut resources = headless_resource_manager();
    let owner = Arc::new(SharedBuffer::new(Arc::new(vec![[1.0f32; 4]; 4]), None));
    let handles = [
        assets.materials.add(material(Payload::Live(owner.clone()))),
        assets.materials.add(material(Payload::Live(owner.clone()))),
    ];
    let first = prepare(&assets, &mut resources, &handles);
    assert_eq!(
        first.interfaces.len(),
        2,
        "no prewarm frame or pass required"
    );
    let id = owner.snapshot().buffer().id;
    let original = resources.get_gpu_buffer_by_cpu_id(id).unwrap().id;
    let old_groups: Vec<_> = handles
        .iter()
        .map(|&h| resources.get_material(h).unwrap().bind_group_id)
        .collect();
    for h in handles {
        assert_eq!(
            resources
                .get_material(h)
                .unwrap()
                .resource_ids
                .as_slice()
                .iter()
                .rev()
                .nth(1),
            Some(&original)
        );
    }

    owner.publish(Arc::new(vec![[0.0f32, 1.0, 0.0, 1.0]; 4096]));
    let resized = prepare(&assets, &mut resources, &handles);
    assert_eq!(resized.interfaces.len(), 2);
    let gpu = resources.get_gpu_buffer_by_cpu_id(id).unwrap();
    let replacement = gpu.id;
    assert_ne!(replacement, original);
    assert!(gpu.size >= 65536);
    assert_eq!(gpu.last_uploaded_version, 1);
    let new_groups: Vec<_> = handles
        .iter()
        .map(|&h| resources.get_material(h).unwrap().bind_group_id)
        .collect();
    for (i, &h) in handles.iter().enumerate() {
        assert_ne!(old_groups[i], new_groups[i]);
        assert_eq!(
            resources
                .get_material(h)
                .unwrap()
                .resource_ids
                .as_slice()
                .iter()
                .rev()
                .nth(1),
            Some(&replacement)
        );
    }
    owner.publish(Arc::new(vec![[0.0f32, 0.0, 1.0, 1.0]; 4096]));
    let updated = prepare(&assets, &mut resources, &handles);
    assert_eq!(updated.interfaces.len(), 2);
    assert_eq!(
        resources.get_gpu_buffer_by_cpu_id(id).unwrap().id,
        replacement
    );
    assert_eq!(
        resources
            .get_gpu_buffer_by_cpu_id(id)
            .unwrap()
            .last_uploaded_version,
        2
    );
    for (i, &h) in handles.iter().enumerate() {
        assert_eq!(
            resources.get_material(h).unwrap().bind_group_id,
            new_groups[i]
        );
    }
    // Shrinking cannot expose the old allocation tail to arrayLength(). The
    // logical binding range, unlike physical capacity, must shrink and rebuild.
    owner.publish(Arc::new(vec![[0.5f32; 4]; 4]));
    let shrunk = prepare(&assets, &mut resources, &handles);
    assert_eq!(shrunk.interfaces.len(), 2);
    assert_eq!(
        resources.get_gpu_buffer_by_cpu_id(id).unwrap().id,
        replacement
    );
    for (i, &h) in handles.iter().enumerate() {
        let material = resources.get_material(h).unwrap();
        assert_ne!(material.bind_group_id, new_groups[i]);
        assert_eq!(material.resource_ids.as_slice().last(), Some(&64));
    }
}

#[test]
fn shared_storage_conflicting_frame_rejects_all_users_and_fresh_frame_recovers() {
    let assets = AssetServer::new();
    let mut resources = headless_resource_manager();
    let owner = Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 4]), None));
    let old = owner.snapshot();
    owner.publish(Arc::new(vec![2u32; 8]));
    let mixed = [
        assets.materials.add(material(Payload::Frozen(old.clone()))),
        assets.materials.add(material(Payload::Live(owner.clone()))),
    ];
    let rejected = prepare(&assets, &mut resources, &mixed);
    assert!(rejected.interfaces.is_empty());
    for h in mixed {
        assert!(resources.get_material(h).is_none());
    }
    let current = assets.materials.add(material(Payload::Live(owner.clone())));
    assert_eq!(
        prepare(&assets, &mut resources, &[current])
            .interfaces
            .len(),
        1
    );
    // A retained old snapshot cannot silently observe the newer resident data.
    let stale = assets.materials.add(material(Payload::Frozen(old)));
    assert!(
        prepare(&assets, &mut resources, &[stale])
            .interfaces
            .is_empty()
    );
    assert!(resources.get_material(stale).is_none());
}

#[test]
fn shared_storage_conflict_never_exports_a_previous_cached_bind_group() {
    let assets = AssetServer::new();
    let mut resources = headless_resource_manager();
    let owner = Arc::new(SharedBuffer::new(Arc::new(vec![1u32; 4]), None));
    let old = owner.snapshot();
    let handles = [
        assets.materials.add(material(Payload::Frozen(old))),
        assets.materials.add(material(Payload::Live(owner.clone()))),
    ];
    assert_eq!(
        prepare(&assets, &mut resources, &handles).interfaces.len(),
        2
    );
    let previous_groups: Vec<_> = handles
        .iter()
        .map(|&h| resources.get_material(h).unwrap().bind_group_id)
        .collect();

    owner.publish(Arc::new(vec![2u32; 8]));
    let rejected = prepare(&assets, &mut resources, &handles);
    assert!(rejected.interfaces.is_empty());
    // Cache residency is not permission to draw. Rejected candidates retain
    // the previous cache owners but export no frame-local interface.
    for (i, &h) in handles.iter().enumerate() {
        assert_eq!(
            resources.get_material(h).unwrap().bind_group_id,
            previous_groups[i]
        );
    }
    assert_eq!(
        prepare(&assets, &mut resources, &handles[1..])
            .interfaces
            .len(),
        1
    );
    // Once the new generation is uploaded, the retained old cached material
    // must still fail closed, instead of binding its previous physical owner.
    assert!(
        prepare(&assets, &mut resources, &handles[..1])
            .interfaces
            .is_empty()
    );
}
