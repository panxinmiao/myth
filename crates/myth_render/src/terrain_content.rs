//! Renderer-owned surface placements. Author resources are shared; no generated
//! scene nodes or per-placement geometry assets are created.
use crate::{
    graph::extracted::{ExtractedRenderItem, ItemShaderFeatures, capture_coherent_material_facts},
    terrain::{TerrainFrameSnapshot, TerrainViewInput, same_cell_size},
};
use glam::{Affine3A, DVec3, Mat4, Quat, Vec3};
use myth_assets::{
    AssetServer,
    terrain::{
        TerrainContentConfig, TerrainContentFocus, TerrainContentSnapshot,
        TerrainContentSourceLimits, TerrainContentSourceRequest, TerrainContentStats,
        TerrainContentStreamer, TerrainOwnerInput,
    },
};
use myth_core::NodeHandle;
use myth_resources::BoundingBox;
use myth_scene::{Scene, TerrainInstance, WorldOrigin};
use myth_terrain::{
    ContentRef,
    content::{CONTENT_REF_KIND, ContentKind, ContentSuppressionSnapshot},
};
use serde::Serialize;
use slotmap::Key as _;
use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
    time::Instant,
};
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the public switches are independent, including when content is disabled"
)]
pub struct TerrainContentRenderConfig {
    pub enabled: bool,
    /// Includes opening and cancelled/draining streams.
    pub max_streams: usize,
    pub max_draw_instances: usize,
    pub source: TerrainContentSourceLimits,
    pub residency: TerrainContentConfig,
    pub grass: bool,
    pub rocks: bool,
    pub trees: bool,
    pub tree_shadows: bool,
}
impl Default for TerrainContentRenderConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_streams: 32,
            max_draw_instances: 20_000,
            source: TerrainContentSourceLimits::default(),
            residency: TerrainContentConfig::default(),
            grass: true,
            rocks: true,
            trees: true,
            tree_shadows: true,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainContentRenderStats {
    pub streams: usize,
    pub retiring_streams: usize,
    pub pending_manifests: usize,
    pub manifest_reservation_bytes: usize,
    pub draw_instances: usize,
    pub shadow_instances: usize,
    pub suppressed_instances: usize,
    pub grass_instances: usize,
    pub tree_instances: usize,
    pub rock_instances: usize,
    pub extraction_bytes: usize,
    /// Host time for admission, polling, transform preparation and extraction.
    pub prepare_ms: f64,
    pub prepare_high_water_ms: f64,
    pub is_settled: bool,
    pub last_error: Option<String>,
    pub residency: Vec<TerrainContentStats>,
}

/// Application selection identity, valid only for this source revision/origin.
#[derive(Clone, Debug)]
pub struct TerrainContentVisibleObject {
    pub instance_id: Uuid,
    pub namespace: Uuid,
    pub object_id: String,
    pub kind: ContentKind,
    pub interactive: bool,
    pub position: [f32; 3],
    pub world_matrix: [f32; 16],
    pub source_revision: String,
    pub origin_epoch: u64,
    scene_id: u32,
    owner: NodeHandle,
    instance: Arc<TerrainInstance>,
    translation: [f64; 3],
    terrain_identity: u64,
    content_snapshot: Weak<TerrainContentSnapshot>,
    visibility_epoch: Weak<()>,
}
impl TerrainContentVisibleObject {
    /// Reject delayed interaction after removal, rebasing, author movement or
    /// source replacement. Harvest state still validates the recipe separately.
    pub fn is_current(&self, scene: &Scene, assets: &AssetServer) -> bool {
        scene.id() == self.scene_id
            && self.visibility_epoch.upgrade().is_some()
            && scene.node(self.owner).is_some_and(|node| node.visible)
            && scene.world_origin().epoch == self.origin_epoch
            && scene.terrain_instance(self.owner) == Some(self.instance.as_ref())
            && TerrainOwnerInput::ancestor_translation(scene, self.owner)
                .is_some_and(|v| v == DVec3::from_array(self.translation))
            && self
                .content_snapshot
                .upgrade()
                .is_some_and(|snapshot| snapshot.is_current())
            && assets
                .terrains
                .get_entry_with_identity(self.instance.asset)
                .is_some_and(|(terrain, _, identity)| {
                    identity == self.terrain_identity
                        && terrain.root.content_refs.iter().any(|r| {
                            r.id == self.namespace.to_string() && r.sha256 == self.source_revision
                        })
                })
    }
}

type Key = (u32, NodeHandle, String);
struct Entry {
    terrain_identity: u64,
    reference: ContentRef,
    instance_id: Uuid,
    source_config: TerrainContentSourceLimits,
    residency_config: TerrainContentConfig,
    request: Option<TerrainContentSourceRequest>,
    stream: Option<TerrainContentStreamer>,
    error: Option<String>,
}
impl Entry {
    fn cancel(&mut self) {
        if let Some(request) = &self.request {
            request.cancel();
        }
        if let Some(stream) = &mut self.stream {
            stream.remove();
        }
    }
    fn drain(&mut self) -> bool {
        if let Some(request) = &mut self.request {
            let _ = request.poll();
        }
        if let Some(stream) = &mut self.stream {
            stream.poll_retired();
        }
        self.request
            .as_ref()
            .is_some_and(TerrainContentSourceRequest::is_pending)
            || self
                .stream
                .as_ref()
                .is_some_and(TerrainContentStreamer::is_pending)
    }
}

pub(crate) struct ReadyContentStream {
    snapshot: Arc<TerrainContentSnapshot>,
    terrain_identity: u64,
    namespace: Uuid,
    instance: Uuid,
    state: Option<ContentSuppressionSnapshot>,
    visibility_epoch: Weak<()>,
}

impl ReadyContentStream {
    fn new(
        entry: &Entry,
        states: &BTreeMap<(Uuid, Uuid), ContentSuppressionSnapshot>,
        epoch: &Arc<()>,
        snapshot: Arc<TerrainContentSnapshot>,
    ) -> Option<Self> {
        let namespace = Uuid::parse_str(&snapshot.source.manifest.recipe.namespace).ok()?;
        Some(Self {
            snapshot,
            terrain_identity: entry.terrain_identity,
            namespace,
            instance: entry.instance_id,
            state: states.get(&(entry.instance_id, namespace)).cloned(),
            visibility_epoch: Arc::downgrade(epoch),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append(
        &self,
        owner_input: &TerrainOwnerInput,
        assets: &AssetServer,
        config: &TerrainContentRenderConfig,
        camera_position: Vec3,
        frame: &mut TerrainFrameSnapshot,
        mut visible: Option<&mut Vec<TerrainContentVisibleObject>>,
        stats: &mut TerrainContentRenderStats,
    ) -> Result<(), &'static str> {
        let instance = &owner_input.instance;
        let Some((_, source)) =
            owner_input
                .current_source_with_identity(assets)
                .filter(|(identity, _)| {
                    *identity == self.terrain_identity && self.instance == instance.instance_id
                })
        else {
            return Err("terrain content source or instance changed");
        };
        let Some(translation) = owner_input.translation.filter(|_| {
            same_cell_size(owner_input.origin.cell_size_m, source.root.grid.cell_size_m)
        }) else {
            return Err("terrain content placement changed");
        };
        let snapshot = &self.snapshot;
        let manifest = &snapshot.source.manifest;
        let suppression = self.state.as_ref();
        if suppression.is_some_and(|state| !state.matches_manifest(instance.instance_id, manifest))
        {
            return Err("content state recipe mismatch; explicitly migrate or clear state");
        }
        let enabled = match manifest.kind {
            ContentKind::Grass => config.grass,
            ContentKind::Rock => config.rocks,
            ContentKind::Tree => config.trees,
        };
        if !enabled {
            return Ok(());
        }
        let geometries = assets.geometries.read_lock();
        let materials = assets.materials.read_lock();
        let instance_snapshot = visible.as_ref().map(|_| Arc::new(instance.clone()));
        for page in snapshot.pages.values() {
            for object in &page.instances {
                if suppression.is_some_and(|s| s.suppressed_ids.contains(&object.object_id)) {
                    stats.suppressed_instances += 1;
                    continue;
                }
                if stats.draw_instances >= config.max_draw_instances {
                    stats.last_error = Some("content draw instance budget reached".into());
                    break;
                }
                let Some(prototype) = manifest
                    .prototypes
                    .iter()
                    .find(|p| p.id == object.prototype_id)
                else {
                    continue;
                };
                let Some(binding) = instance.content_bindings.get(&prototype.binding_slot) else {
                    stats.last_error = Some(format!(
                        "unbound content prototype {}",
                        prototype.binding_slot
                    ));
                    continue;
                };
                let Some(geometry) = geometries.get_loaded(binding.geometry) else {
                    stats.last_error = Some(format!(
                        "content geometry is unavailable: {}",
                        prototype.binding_slot
                    ));
                    continue;
                };
                let Some(material) = materials.get_loaded(binding.material) else {
                    stats.last_error = Some(format!(
                        "content material is unavailable: {}",
                        prototype.binding_slot
                    ));
                    continue;
                };
                if geometry.has_morph_targets()
                    || geometry
                        .attributes()
                        .values()
                        .any(|a| a.step_mode == wgpu::VertexStepMode::Instance)
                {
                    stats.last_error =
                        Some("content prototype requires static non-instanced geometry".into());
                    continue;
                }
                let Some(facts) = capture_coherent_material_facts(material, false) else {
                    stats.last_error = Some(format!(
                        "content material is not ready: {}",
                        prototype.binding_slot
                    ));
                    continue;
                };
                let mut position = [0.0; 3];
                for axis in 0..2 {
                    let delta = i128::from(object.position_base_cell[axis])
                        + i128::from(instance.anchor_tile[axis])
                            * i128::from(source.root.grid.tile_cells)
                        - i128::from(owner_input.origin.base_cells[axis]);
                    position[axis * 2] = delta as f64 * manifest.cell_size_m[axis]
                        + object.offset_m[axis * 2]
                        + instance.anchor_offset_m[axis * 2]
                        + translation[axis * 2];
                }
                position[1] = object.offset_m[1] + instance.anchor_offset_m[1] + translation.y
                    - owner_input.origin.height_m;
                let precise_position = DVec3::from_array(position);
                if precise_position.distance(camera_position.as_dvec3()) > prototype.load_distance_m
                {
                    continue;
                }
                let position = Vec3::from_array(position.map(|v| v as f32));
                if !position.is_finite()
                    || (precise_position - position.as_dvec3()).abs().max_element() > 0.001
                {
                    stats.last_error = Some(
                        "content visible placement exceeds 1 mm precision; rebase the world origin"
                            .into(),
                    );
                    continue;
                }
                let rotation = Quat::from_rotation_arc(Vec3::Y, Vec3::from_array(object.normal))
                    * Quat::from_rotation_y(object.yaw_radians);
                let world = Mat4::from_scale_rotation_translation(
                    Vec3::splat(object.scale),
                    rotation,
                    position,
                );
                let bounds = geometry.bounding_box.transform(&Affine3A::from_mat4(world));
                let casts = instance.cast_shadows
                    && facts.casts_shadows
                    && (manifest.kind != ContentKind::Tree || config.tree_shadows);
                if casts {
                    stats.shadow_instances += 1;
                    frame.caster_bounds =
                        Some(frame.caster_bounds.map_or(bounds, |old| BoundingBox {
                            min: old.min.min(bounds.min),
                            max: old.max.max(bounds.max),
                        }));
                }
                frame.items.push(ExtractedRenderItem {
                    node_handle: owner_input.owner,
                    world_matrix: world,
                    geometry: binding.geometry,
                    material: binding.material,
                    geometry_asset_version: geometry.version,
                    geometry_asset_identity: geometry.identity,
                    geometry_structure_version: geometry.structure_version(),
                    geometry_layout_version: geometry.layout_version(),
                    geometry_topology: geometry.topology,
                    geometry_index_format: geometry.index_attribute().map(|a| a.format),
                    geometry_index_count: geometry.index_attribute().map_or(0, |a| a.count),
                    geometry_has_morph_targets: false,
                    morph: None,
                    geometry_has_vertex_attributes: !geometry.attributes().is_empty(),
                    geometry_has_instanced_attributes: false,
                    material_asset_version: material.version,
                    material_asset_identity: material.identity,
                    material_version: facts.material_version,
                    material_gpu_scene_compatible: false,
                    material_index: binding.material.data().as_ffi() as u32,
                    material_classification: facts.classification,
                    skeleton: None,
                    item_variant_flags: 0,
                    item_shader_features: if instance.receive_shadows {
                        ItemShaderFeatures::RECEIVE_SHADOWS
                    } else {
                        ItemShaderFeatures::empty()
                    },
                    cast_shadows: casts,
                    receive_shadows: instance.receive_shadows,
                    world_aabb: bounds,
                });
                stats.draw_instances += 1;
                match manifest.kind {
                    ContentKind::Grass => stats.grass_instances += 1,
                    ContentKind::Tree => stats.tree_instances += 1,
                    ContentKind::Rock => stats.rock_instances += 1,
                }
                if let (Some(visible), Some(instance_snapshot)) =
                    (visible.as_deref_mut(), &instance_snapshot)
                {
                    visible.push(TerrainContentVisibleObject {
                        instance_id: instance.instance_id,
                        namespace: self.namespace,
                        object_id: object.object_id.clone(),
                        kind: manifest.kind,
                        interactive: prototype.interactive,
                        position: position.to_array(),
                        world_matrix: world.to_cols_array(),
                        source_revision: snapshot.source.revision.clone(),
                        origin_epoch: owner_input.origin.epoch,
                        scene_id: owner_input.scene_id,
                        owner: owner_input.owner,
                        instance: instance_snapshot.clone(),
                        translation: translation.to_array(),
                        terrain_identity: self.terrain_identity,
                        content_snapshot: Arc::downgrade(snapshot),
                        visibility_epoch: self.visibility_epoch.clone(),
                    });
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct TerrainContentRenderRuntime {
    entries: BTreeMap<Key, Entry>,
    retiring: Vec<Entry>,
    states: BTreeMap<(Uuid, Uuid), ContentSuppressionSnapshot>,
    stats: TerrainContentRenderStats,
    visible: Vec<TerrainContentVisibleObject>,
    visibility_epoch: Arc<()>,
}
impl TerrainContentRenderRuntime {
    pub(crate) fn publish(
        &self,
        config: &TerrainContentRenderConfig,
    ) -> BTreeMap<Key, ReadyContentStream> {
        if !config.enabled || self.entries.len() > config.max_streams {
            return BTreeMap::new();
        }
        self.entries
            .iter()
            .filter_map(|(key, entry)| {
                if entry.source_config != config.source
                    || entry.residency_config != config.residency
                {
                    return None;
                }
                let snapshot = entry
                    .stream
                    .as_ref()?
                    .snapshot()
                    .filter(|s| s.is_current())?;
                Some((
                    key.clone(),
                    ReadyContentStream::new(entry, &self.states, &self.visibility_epoch, snapshot)?,
                ))
            })
            .collect()
    }

    pub(crate) fn set_state(
        &mut self,
        state: ContentSuppressionSnapshot,
    ) -> Result<(), &'static str> {
        let key = (state.instance_id, state.namespace);
        let count = self
            .states
            .iter()
            .filter(|(old, _)| **old != key)
            .map(|(_, old)| old.suppressed_ids.len())
            .sum::<usize>();
        if state.instance_id.is_nil()
            || state.namespace.is_nil()
            || state.suppressed_ids.len() > 100_000usize.saturating_sub(count)
            || (!self.states.contains_key(&key) && self.states.len() >= 1024)
            || Uuid::parse_str(&state.dataset_id).is_err()
            || state.recipe_version == 0
            || myth_terrain::parse_digest(&state.recipe_hash).is_err()
            || state
                .suppressed_ids
                .iter()
                .any(|id| myth_terrain::parse_digest(id).is_err())
        {
            return Err("content state identity or aggregate budget invalid");
        }
        self.states
            .insert((state.instance_id, state.namespace), state);
        self.invalidate_visible();
        Ok(())
    }
    pub(crate) fn clear_state(&mut self, instance: Uuid, namespace: Uuid) {
        self.states.remove(&(instance, namespace));
        self.invalidate_visible();
    }
    pub(crate) fn stats(&self) -> TerrainContentRenderStats {
        self.stats.clone()
    }
    pub(crate) fn visible(&self) -> &[TerrainContentVisibleObject] {
        &self.visible
    }
    pub(crate) fn invalidate_visible(&mut self) {
        // A resident cell can stay unchanged while suppression, visibility or
        // camera selection changes. Residency alone cannot authorize a delayed
        // interaction with an object extracted in an earlier frame.
        self.visibility_epoch = Arc::new(());
        self.visible.clear();
    }
    pub(crate) fn clear(&mut self) {
        for (_, mut entry) in std::mem::take(&mut self.entries) {
            entry.cancel();
            if entry.drain() {
                self.retiring.push(entry);
            }
        }
        self.invalidate_visible();
        self.retiring.retain_mut(Entry::drain);
        self.stats = TerrainContentRenderStats {
            retiring_streams: self.retiring.len(),
            is_settled: self.retiring.is_empty(),
            ..Default::default()
        };
    }

    pub(crate) fn prepare(
        &mut self,
        input: &TerrainViewInput<'_>,
        assets: &AssetServer,
        config: &TerrainContentRenderConfig,
        frame: &mut TerrainFrameSnapshot,
    ) {
        let started = Instant::now();
        let high = self.stats.prepare_high_water_ms;
        self.stats = TerrainContentRenderStats {
            is_settled: true,
            ..Default::default()
        };
        self.invalidate_visible();
        self.retiring.retain_mut(Entry::drain);
        if !config.enabled {
            self.clear();
            return;
        }
        if self.entries.len() > config.max_streams {
            // Cancelled requests remain in retiring and still consume admission
            // slots until drained; lowering a live limit cannot retain old
            // streams indefinitely or admit replacements over that limit.
            self.clear();
        }
        if !input.terrain.duplicate_instances.is_empty() {
            self.stats.last_error =
                Some("duplicate terrain instance identity; content withheld".into());
        }
        let wanted = crate::terrain::attachments::requested_streams(
            input.terrain.attachment_owners(),
            assets,
            CONTENT_REF_KIND,
            &mut self.stats.last_error,
        );
        for (key, mut entry) in std::mem::take(&mut self.entries) {
            let current = wanted
                .get(&key)
                .is_some_and(|(identity, _, reference, owner_input)| {
                    *identity == entry.terrain_identity
                        && *reference == &entry.reference
                        && owner_input.instance.instance_id == entry.instance_id
                        && entry.source_config == config.source
                        && entry.residency_config == config.residency
                });
            if current {
                self.entries.insert(key, entry);
            } else {
                entry.cancel();
                if entry.drain() {
                    self.retiring.push(entry);
                }
            }
        }
        for (key, (terrain_identity, source, reference, owner_input)) in &wanted {
            let instance = &owner_input.instance;
            if !self.entries.contains_key(key) {
                if self.entries.len() + self.retiring.len() >= config.max_streams {
                    self.stats.last_error = Some("content stream admission limit reached".into());
                    self.stats.is_settled = false;
                    continue;
                }
                let (request, error) = match TerrainContentSourceRequest::start(
                    Arc::clone(source),
                    (*reference).clone(),
                    config.source,
                ) {
                    Ok(request) => (Some(request), None),
                    Err(e) => (None, Some(e.to_string())),
                };
                self.entries.insert(
                    key.clone(),
                    Entry {
                        terrain_identity: *terrain_identity,
                        reference: (*reference).clone(),
                        instance_id: instance.instance_id,
                        source_config: config.source,
                        residency_config: config.residency,
                        request,
                        stream: None,
                        error,
                    },
                );
            }
            let entry = self.entries.get_mut(key).unwrap();
            if let Some(result) = entry
                .request
                .as_mut()
                .and_then(TerrainContentSourceRequest::poll)
            {
                entry.request = None;
                match result.and_then(|source| {
                    TerrainContentStreamer::new(
                        source,
                        instance.instance_id.to_string(),
                        config.residency,
                    )
                }) {
                    Ok(stream) => entry.stream = Some(stream),
                    Err(e) => entry.error = Some(e.to_string()),
                }
            }
            if let Some(error) = &entry.error {
                self.stats.last_error = Some(error.clone());
                self.stats.is_settled = false;
            }
            let Some(stream) = &mut entry.stream else {
                self.stats.is_settled = false;
                continue;
            };
            let Some(translation) = owner_input.translation else {
                stream.clear();
                self.stats.last_error =
                    Some("content requires translation-only terrain ancestors".into());
                continue;
            };
            if !same_cell_size(owner_input.origin.cell_size_m, source.root.grid.cell_size_m) {
                stream.clear();
                self.stats.last_error = Some("content origin metric differs from terrain".into());
                continue;
            }
            let Some(foci) = focuses(
                owner_input.origin,
                instance,
                &source.root,
                translation,
                input.cameras,
                std::convert::identity,
            ) else {
                stream.clear();
                self.stats.last_error = Some("content focus outside address range".into());
                continue;
            };
            if let Err(error) = stream.update(&foci) {
                self.stats.last_error = Some(error.to_string());
                stream.clear();
            }
            let resident = stream.stats();
            self.stats.is_settled &= resident.is_settled && resident.last_error.is_none();
            if resident.last_error.is_some() {
                self.stats.last_error.clone_from(&resident.last_error);
            }
            self.stats.residency.push(resident);
            let Some(snapshot) = stream.snapshot().filter(|s| s.is_current()) else {
                continue;
            };
            if input.collect_draws
                && let Some(ready) =
                    ReadyContentStream::new(entry, &self.states, &self.visibility_epoch, snapshot)
                && let Err(error) = ready.append(
                    owner_input,
                    assets,
                    config,
                    input.cameras[0].position,
                    frame,
                    Some(&mut self.visible),
                    &mut self.stats,
                )
            {
                self.stats.last_error = Some(error.into());
            }
        }
        self.stats.streams = self.entries.len();
        self.stats.extraction_bytes = self.visible.capacity()
            * std::mem::size_of::<TerrainContentVisibleObject>()
            + self
                .visible
                .iter()
                .map(|o| o.object_id.capacity() + o.source_revision.capacity())
                .sum::<usize>()
            + self.stats.draw_instances * std::mem::size_of::<ExtractedRenderItem>();
        self.stats.retiring_streams = self.retiring.len();
        for entry in self.entries.values().chain(&self.retiring) {
            if let Some(request) = &entry.request {
                self.stats.pending_manifests += usize::from(request.is_pending());
                self.stats.manifest_reservation_bytes += request.reservation_bytes();
            }
        }
        self.stats.is_settled &= self.stats.pending_manifests == 0
            && self.retiring.is_empty()
            && self.stats.last_error.is_none();
        self.stats.prepare_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.stats.prepare_high_water_ms = high.max(self.stats.prepare_ms);
    }
}

pub(crate) fn focuses<T>(
    origin: WorldOrigin,
    instance: &TerrainInstance,
    root: &myth_terrain::Root,
    translation: DVec3,
    cameras: &[crate::terrain::TerrainCamera],
    convert: impl Fn(TerrainContentFocus) -> T,
) -> Option<smallvec::SmallVec<[T; 1]>> {
    cameras
        .iter()
        .map(|camera| focus(origin, instance, root, translation, camera.position).map(&convert))
        .collect()
}

fn focus(
    origin: WorldOrigin,
    instance: &TerrainInstance,
    root: &myth_terrain::Root,
    translation: DVec3,
    camera: Vec3,
) -> Option<TerrainContentFocus> {
    let local = camera.as_dvec3() - translation - DVec3::from_array(instance.anchor_offset_m);
    let mut base_cells = [0; 2];
    let mut offset_m = [0.0; 2];
    for axis in 0..2 {
        let metric = root.grid.cell_size_m[axis];
        let cell = (local[axis * 2] / metric).floor();
        if !cell.is_finite() || cell.abs() > myth_terrain::MAX_ADDRESS as f64 {
            return None;
        }
        let value = i128::from(origin.base_cells[axis])
            - i128::from(instance.anchor_tile[axis]) * i128::from(root.grid.tile_cells)
            + cell as i128;
        base_cells[axis] = i64::try_from(value).ok()?;
        offset_m[axis] = local[axis * 2] - cell * metric;
    }
    Some(TerrainContentFocus {
        base_cells,
        offset_m,
    })
}
