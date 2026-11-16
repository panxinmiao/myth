//! Synchronous handoff of an explicit cohort of rigid opaque meshes.
//!
//! Capture while the source publication is alive, release it, then apply the
//! packet to a persistent rendering projection. The projection feeds the normal
//! RDG renderer. Nodes outside the supplied cohort are deliberately excluded.
//! No reference to the simulation scene or its asset server crosses the handoff.
//! The projection preserves the source material sort index. Coplanar surfaces
//! whose winner depends on pipeline creation order or equal draw keys across
//! different nodes are outside this prototype's ordering guarantee.

use std::{mem::size_of_val, sync::Arc};

use glam::Affine3A;
use myth_assets::{AssetServer, GeometryHandle, MaterialHandle};
use myth_core::NodeHandle;
use myth_resources::{Mesh, ToneMappingMode, tone_mapping::ToneMappingUniforms};
use myth_scene::{
    BackgroundMode, CameraSample, Environment, Light, Scene, SceneFrame, SceneFrameId,
    SceneMutationCursor, background::SkyboxParamsUniforms,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    Renderer,
    frozen_assets::{FrozenAssetCache, FrozenAssetWorld, FrozenAssets},
    graph::FrameComposer,
    renderer::FrameTime,
    view::ViewInstance,
};

/// Reason this packet specifies the complete cohort rather than a delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrozenOpaqueFullReason {
    FirstCapture,
    SceneChanged,
    ScopeChanged,
    Requested,
    JournalFallback,
    CursorGap,
}

/// Packet payload accounting. Held bytes include shared asset backing data
/// once per packet. Allocator overhead, producer scratch, driver allocations,
/// and persistent renderer caches are outside this measure.
#[derive(Debug, Clone, Copy)]
pub struct FrozenOpaqueStats {
    pub selected_nodes: usize,
    pub changed_nodes: usize,
    pub removed_nodes: usize,
    pub copied_bytes: usize,
    pub held_bytes: usize,
    pub asset_copied_bytes: usize,
    pub asset_held_bytes: usize,
    /// Number of material recipes newly captured after a cache miss.
    pub material_recaptures: usize,
    pub full: bool,
    pub full_reason: Option<FrozenOpaqueFullReason>,
}

#[derive(Clone, Copy, PartialEq)]
struct RigidMesh {
    geometry: GeometryHandle,
    material: MaterialHandle,
    material_sort_index: u32,
    cast_shadows: bool,
    receive_shadows: bool,
    render_order: i32,
}

#[derive(Clone, Copy, PartialEq)]
struct RigidNode {
    world: Affine3A,
    visible: bool,
    mesh: RigidMesh,
}

impl RigidNode {
    fn capture(scene: &Scene, handle: NodeHandle) -> Result<Self, String> {
        let node = scene.node(handle).ok_or("selected node was removed")?;
        let mesh = scene.mesh(handle).ok_or("selected node has no mesh")?;
        if !node.world_matrix().is_finite() {
            return Err("selected node has a non-finite transform".into());
        }
        if scene.skins.contains_key(handle)
            || mesh.morph_generation() != 0
            || scene
                .morph_weights(handle)
                .is_some_and(|weights| !weights.is_empty())
        {
            return Err("selected node uses skeletal or morph deformation".into());
        }
        Ok(Self {
            world: *node.world_matrix(),
            visible: node.visible && mesh.visible,
            mesh: RigidMesh {
                geometry: mesh.geometry,
                material: mesh.material,
                material_sort_index: mesh.material_sort_index(),
                cast_shadows: mesh.cast_shadows,
                receive_shadows: mesh.receive_shadows,
                render_order: mesh.render_order,
            },
        })
    }
}

struct FrozenGlobals {
    environment: Environment,
    background: BackgroundMode,
    sky: SkyboxParamsUniforms,
    tone_mode: ToneMappingMode,
    tone: ToneMappingUniforms,
    lights: Vec<(NodeHandle, Light, Affine3A)>,
}

impl FrozenGlobals {
    fn capture(scene: &Scene) -> Result<Self, String> {
        if scene.environment.has_env_map()
            || !matches!(
                scene.background.mode,
                BackgroundMode::Color(_) | BackgroundMode::Gradient { .. }
            )
            || scene.tone_mapping.lut_texture.is_some()
            || scene.bloom.enabled
            || scene.ssao.enabled
            || scene.ssgi.enabled
            || scene.ssr.enabled
            || scene.ssss.enabled
            || (scene.outline.enabled && !scene.outline.targets.is_empty())
            || !scene.world_marker_batches().is_empty()
            || !scene.helper_batches().is_empty()
        {
            return Err("source uses scene effects outside the frozen opaque cohort".into());
        }
        let mut lights = Vec::new();
        for (handle, light) in &scene.lights {
            let Some(node) = scene.node(handle).filter(|node| node.visible) else {
                continue;
            };
            if !node.world_matrix().is_finite() {
                return Err("visible light has a non-finite transform".into());
            }
            lights.push((handle, light.clone(), *node.world_matrix()));
        }
        Ok(Self {
            environment: scene.environment.clone(),
            background: scene.background.mode.clone(),
            sky: *scene.background.uniforms.read(),
            tone_mode: scene.tone_mapping.mode,
            tone: *scene.tone_mapping.uniforms.read(),
            lights,
        })
    }

    fn apply(&self, scene: &mut Scene, light_nodes: &mut FxHashMap<NodeHandle, NodeHandle>) {
        scene.environment = self.environment.clone();
        scene.background.mode = self.background.clone();
        if bytemuck::bytes_of(&*scene.background.uniforms.read()) != bytemuck::bytes_of(&self.sky) {
            *scene.background.uniforms.write() = self.sky;
        }
        scene.tone_mapping.mode = self.tone_mode;
        if bytemuck::bytes_of(&*scene.tone_mapping.uniforms.read())
            != bytemuck::bytes_of(&self.tone)
        {
            *scene.tone_mapping.uniforms.write() = self.tone;
        }
        light_nodes.retain(|source, local| {
            let keep = self.lights.iter().any(|(id, _, _)| id == source);
            if !keep {
                scene.remove_node(*local);
            }
            keep
        });
        for (source, light, world) in &self.lights {
            let local = *light_nodes
                .entry(*source)
                .or_insert_with(|| scene.add_node(myth_scene::Node::new()));
            scene.set_light(local, light.clone());
            scene.set_node_local_affine_override(local, Some(*world));
        }
    }
}

/// Owned camera samples, scene edits and assets for a single source publication.
pub struct FrozenOpaqueFrame {
    stream: Arc<()>,
    sequence: u64,
    source: SceneFrameId,
    changes: Vec<(NodeHandle, RigidNode)>,
    removed: Vec<NodeHandle>,
    assets: FrozenAssets,
    globals: Option<Box<FrozenGlobals>>,
    views: Vec<CameraSample>,
    time: FrameTime,
    stats: FrozenOpaqueStats,
}

impl FrozenOpaqueFrame {
    #[must_use]
    pub fn stats(&self) -> FrozenOpaqueStats {
        self.stats
    }
    #[must_use]
    pub fn source_frame_id(&self) -> SceneFrameId {
        self.source
    }
}

/// One ordered stream of publications. The node list is authoritative for
/// membership; omitting a previously selected node sends a removal. Each
/// capture checks current values, including changes through a parent transform.
#[derive(Default)]
pub struct FrozenOpaqueProducer {
    stream: Arc<()>,
    sequence: u64,
    previous: Option<(SceneFrameId, SceneMutationCursor, bool)>,
    force_full: bool,
    last: FxHashMap<NodeHandle, RigidNode>,
    seen: FxHashSet<NodeHandle>,
    pairs: FxHashSet<(GeometryHandle, MaterialHandle)>,
    asset_inputs: Vec<(GeometryHandle, MaterialHandle)>,
    assets: FrozenAssetCache,
}

impl FrozenOpaqueProducer {
    /// Request a complete packet after a consumer missed an incremental one.
    pub fn force_full(&mut self) {
        self.force_full = true;
    }

    /// Capture the selected meshes, ordinary lights, solid/gradient background
    /// and tone settings. Unsupported global effects or selected assets fail
    /// the entire capture without advancing the publication stream.
    pub fn capture(
        &mut self,
        source: &SceneFrame<'_>,
        assets: &AssetServer,
        nodes: &[NodeHandle],
        views: &[CameraSample],
        time: FrameTime,
    ) -> Result<FrozenOpaqueFrame, String> {
        let globals = Box::new(FrozenGlobals::capture(source.scene())?);
        self.capture_inner(source, assets, nodes, views, time, Some(globals))
    }

    /// Isolate the selected cohort against default scene globals. Useful for
    /// measuring real asset payloads in a larger unsupported scene. External
    /// lights, sky, overlay passes and other meshes are outside this projection.
    pub fn capture_isolated(
        &mut self,
        source: &SceneFrame<'_>,
        assets: &AssetServer,
        nodes: &[NodeHandle],
        views: &[CameraSample],
        time: FrameTime,
    ) -> Result<FrozenOpaqueFrame, String> {
        self.capture_inner(source, assets, nodes, views, time, None)
    }

    fn capture_inner(
        &mut self,
        source: &SceneFrame<'_>,
        assets: &AssetServer,
        nodes: &[NodeHandle],
        views: &[CameraSample],
        time: FrameTime,
        globals: Option<Box<FrozenGlobals>>,
    ) -> Result<FrozenOpaqueFrame, String> {
        if views.is_empty() {
            return Err("a frozen packet requires a view".into());
        }
        let source_id = source.id();
        let batch = source.mutations();
        let isolated = globals.is_none();
        let reason = match self.previous {
            None => Some(FrozenOpaqueFullReason::FirstCapture),
            Some((old, _, _)) if old.scene_id() != source_id.scene_id() => {
                Some(FrozenOpaqueFullReason::SceneChanged)
            }
            Some((old, _, _)) if old.publication() >= source_id.publication() => {
                return Err("source publication must advance".into());
            }
            Some((_, _, old_scope)) if old_scope != isolated => {
                Some(FrozenOpaqueFullReason::ScopeChanged)
            }
            _ if self.force_full => Some(FrozenOpaqueFullReason::Requested),
            _ if batch.requires_full_rebuild => Some(FrozenOpaqueFullReason::JournalFallback),
            Some((_, cursor, _)) if !batch.covers_cursor(cursor) => {
                Some(FrozenOpaqueFullReason::CursorGap)
            }
            _ => None,
        };

        self.seen.clear();
        self.pairs.clear();
        self.asset_inputs.clear();
        let mut changes = Vec::new();
        for &handle in nodes {
            if !self.seen.insert(handle) {
                return Err("duplicate node in frozen opaque cohort".into());
            }
            let value = RigidNode::capture(source.scene(), handle)?;
            let pair = (value.mesh.geometry, value.mesh.material);
            if self.pairs.insert(pair) {
                self.asset_inputs.push(pair);
            }
            if reason.is_some() || self.last.get(&handle) != Some(&value) {
                changes.push((handle, value));
            }
        }
        let removed: Vec<_> = if reason.is_none() {
            self.last
                .keys()
                .filter(|id| !self.seen.contains(id))
                .copied()
                .collect()
        } else {
            Vec::new()
        };
        let frozen = self.assets.capture(assets, &self.asset_inputs)?;
        if reason.is_some() {
            self.last.clear();
        }
        for handle in &removed {
            self.last.remove(handle);
        }
        self.last.extend(changes.iter().copied());
        self.sequence = self
            .sequence
            .checked_add(1)
            .expect("frozen publication stream exhausted");
        self.previous = Some((source_id, batch.cursor, isolated));
        self.force_full = false;
        let payload = size_of::<FrozenOpaqueFrame>()
            + size_of_val(changes.as_slice())
            + size_of_val(removed.as_slice())
            + size_of_val(views)
            + globals.as_ref().map_or(0, |g| {
                size_of::<FrozenGlobals>() + size_of_val(g.lights.as_slice())
            });
        let stats = FrozenOpaqueStats {
            selected_nodes: nodes.len(),
            changed_nodes: changes.len(),
            removed_nodes: removed.len(),
            asset_copied_bytes: frozen.copied_bytes(),
            asset_held_bytes: frozen.held_bytes(),
            material_recaptures: frozen.recaptured_materials(),
            copied_bytes: payload + frozen.copied_bytes(),
            held_bytes: payload + frozen.held_bytes(),
            full: reason.is_some(),
            full_reason: reason,
        };
        Ok(FrozenOpaqueFrame {
            stream: Arc::clone(&self.stream),
            sequence: self.sequence,
            source: source_id,
            changes,
            removed,
            assets: frozen,
            globals,
            views: views.to_vec(),
            time,
            stats,
        })
    }
}

/// A persistent render-side projection. A source handle and its generation map
/// to one local node for its lifetime. Stable nodes retain their normal
/// RenderWorld and per-view submitted history between publications.
/// Use a dedicated persistent `Renderer` and its `ViewInstance`s for this
/// world. Its asset handles belong to a private server and may equal handles
/// in the original scene or another projection.
#[derive(Default)]
pub struct FrozenOpaqueWorld {
    scene: Scene,
    assets: FrozenAssetWorld,
    nodes: FxHashMap<NodeHandle, NodeHandle>,
    light_nodes: FxHashMap<NodeHandle, NodeHandle>,
    stream: Option<Arc<()>>,
    sequence: u64,
    source: Option<SceneFrameId>,
    isolated: bool,
    views: Vec<CameraSample>,
    time: FrameTime,
}

impl FrozenOpaqueWorld {
    /// Applies the next packet. Gaps need a fresh full packet from the same
    /// producer. A different producer starts with a new consumer.
    pub fn apply(&mut self, frame: &FrozenOpaqueFrame) -> Result<(), String> {
        if self
            .stream
            .as_ref()
            .is_some_and(|s| !Arc::ptr_eq(s, &frame.stream))
            || frame.sequence <= self.sequence
            || (!frame.stats.full && self.sequence.checked_add(1) != Some(frame.sequence))
        {
            return Err("out-of-order or foreign frozen opaque packet".into());
        }
        let isolated = frame.globals.is_none();
        let switched = self
            .source
            .is_some_and(|old| old.scene_id() != frame.source.scene_id())
            || self.source.is_some() && self.isolated != isolated;
        if switched {
            self.scene = Scene::new();
            self.nodes.clear();
            self.light_nodes.clear();
        }
        if frame.stats.full {
            // A full recovery may skip both removal and re-add records. Keep
            // unchanged generations so accepted view history is not lost.
            let present: FxHashSet<_> = frame.changes.iter().map(|(node, _)| *node).collect();
            self.nodes.retain(|source, local| {
                if present.contains(source) {
                    true
                } else {
                    self.scene.remove_node(*local);
                    false
                }
            });
        } else {
            for source in &frame.removed {
                if let Some(local) = self.nodes.remove(source) {
                    self.scene.remove_node(local);
                }
            }
        }
        self.assets.apply(&frame.assets);
        for &(source, node) in &frame.changes {
            let local = *self
                .nodes
                .entry(source)
                .or_insert_with(|| self.scene.add_node(myth_scene::Node::new()));
            let (geo, mat) = self
                .assets
                .mesh_handles(node.mesh.geometry, node.mesh.material)
                .expect("frozen packet contains every selected mesh asset");
            let update_mesh = self.scene.mesh(local).is_none_or(|mesh| {
                (
                    mesh.geometry,
                    mesh.material,
                    mesh.material_sort_index(),
                    mesh.cast_shadows,
                    mesh.receive_shadows,
                    mesh.render_order,
                ) != (
                    geo,
                    mat,
                    node.mesh.material_sort_index,
                    node.mesh.cast_shadows,
                    node.mesh.receive_shadows,
                    node.mesh.render_order,
                )
            });
            if update_mesh {
                let mut mesh = Mesh::new(geo, mat);
                mesh.set_source_material_sort_index(node.mesh.material_sort_index);
                mesh.cast_shadows = node.mesh.cast_shadows;
                mesh.receive_shadows = node.mesh.receive_shadows;
                mesh.render_order = node.mesh.render_order;
                self.scene.set_mesh(local, mesh);
            }
            self.scene.edit_node(local).set_visible(node.visible);
            self.scene
                .set_node_local_affine_override(local, Some(node.world));
        }
        if let Some(globals) = &frame.globals {
            globals.apply(&mut self.scene, &mut self.light_nodes);
        }
        self.stream = Some(Arc::clone(&frame.stream));
        self.sequence = frame.sequence;
        self.source = Some(frame.source);
        self.isolated = isolated;
        self.views.clone_from(&frame.views);
        self.time = frame.time;
        Ok(())
    }

    /// Local node identity for inspecting the corresponding renderer history.
    #[must_use]
    pub fn projected_node(&self, source: NodeHandle) -> Option<NodeHandle> {
        self.nodes.get(&source).copied()
    }

    /// Share one local publication between multiple views of this packet.
    pub fn publish_views(&mut self) -> Option<FrozenOpaqueViews<'_>> {
        let source = self.source?;
        Some(FrozenOpaqueViews {
            frame: self.scene.publish_frame(),
            source,
            assets: self.assets.assets(),
            views: &self.views,
            time: self.time,
        })
    }

    /// Single-view convenience. Use `publish_views` for multiple views.
    pub fn begin_view<'a>(
        &'a mut self,
        renderer: &'a mut Renderer,
        view: &'a mut ViewInstance,
        index: usize,
    ) -> Option<FrameComposer<'a>> {
        let sample = self.views.get(index)?;
        renderer.begin_view_frame(
            &mut self.scene,
            view,
            sample,
            self.assets.assets(),
            self.time,
        )
    }
}

/// Borrowed from the rendering projection only, after the source was released.
pub struct FrozenOpaqueViews<'a> {
    frame: SceneFrame<'a>,
    source: SceneFrameId,
    assets: &'a AssetServer,
    views: &'a [CameraSample],
    time: FrameTime,
}

impl FrozenOpaqueViews<'_> {
    #[must_use]
    pub fn source_frame_id(&self) -> SceneFrameId {
        self.source
    }

    pub fn begin_view<'a>(
        &'a self,
        renderer: &'a mut Renderer,
        view: &'a mut ViewInstance,
        index: usize,
    ) -> Option<FrameComposer<'a>> {
        renderer.begin_view(
            &self.frame,
            view,
            self.views.get(index)?,
            self.assets,
            self.time,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::extracted::ExtractedScene;
    use myth_resources::{Geometry, Material};
    use myth_scene::Camera;
    use slotmap::Key;

    #[test]
    fn projected_material_slots_do_not_change_opaque_sort_order() {
        let mut scene = Scene::new();
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
        let low = assets.materials.add(Material::new_unlit(glam::Vec4::X));
        let high = assets.materials.add(Material::new_unlit(glam::Vec4::Y));
        let a = scene.add_mesh(Mesh::new(geometry, low));
        let b = scene.add_mesh(Mesh::new(geometry, high));
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let cameras = [camera.sample()];
        let render_camera = camera.extract_render_camera();
        let mut producer = FrozenOpaqueProducer::default();
        let mut world = FrozenOpaqueWorld::default();
        let mut extracted = ExtractedScene::new();
        let index = |handle: MaterialHandle| handle.data().as_ffi() as u32;

        // Introduce the higher sort index first, so projection slots for the
        // two identical, coplanar meshes are guaranteed to be reversed.
        let mut publish =
            |scene: &mut Scene, world: &mut FrozenOpaqueWorld, nodes: &[NodeHandle]| {
                let frame = producer
                    .capture_isolated(
                        &scene.publish_frame(),
                        &assets,
                        nodes,
                        &cameras,
                        FrameTime::default(),
                    )
                    .unwrap();
                world.apply(&frame).unwrap();
            };
        publish(&mut scene, &mut world, &[b]);
        publish(&mut scene, &mut world, &[b, a]);
        let local_a = world.projected_node(a).unwrap();
        let local_b = world.projected_node(b).unwrap();
        assert!(index(low) < index(high));
        assert!(
            index(world.scene.mesh(local_b).unwrap().material)
                < index(world.scene.mesh(local_a).unwrap().material)
        );
        let mut extracted_order = |world: &mut FrozenOpaqueWorld| {
            extracted.extract_into(
                &mut world.scene,
                &render_camera,
                world.assets.assets(),
                0.0,
                16,
                false,
            );
            let mut items: Vec<_> = extracted
                .render_items
                .iter()
                .map(|item| (item.material_index, item.node_handle))
                .collect();
            items.sort_unstable_by_key(|item| item.0);
            items
        };
        assert_eq!(
            extracted_order(&mut world),
            [(index(low), local_a), (index(high), local_b)]
        );

        scene.mesh_mut(a).unwrap().material = high;
        scene.mesh_mut(b).unwrap().material = low;
        publish(&mut scene, &mut world, &[a, b]);
        assert_eq!(
            extracted_order(&mut world),
            [(index(low), local_b), (index(high), local_a)]
        );
    }

    #[test]
    fn consuming_a_gap_requires_a_new_complete_packet() {
        let mut scene = Scene::new();
        let assets = AssetServer::new();
        let mut producer = FrozenOpaqueProducer::default();
        let mut world = FrozenOpaqueWorld::default();
        let cameras = [Camera::new_perspective(60.0, 1.0, 0.1).sample()];
        let mut capture = |producer: &mut FrozenOpaqueProducer| {
            producer
                .capture_isolated(
                    &scene.publish_frame(),
                    &assets,
                    &[],
                    &cameras,
                    FrameTime::default(),
                )
                .unwrap()
        };
        let first = capture(&mut producer);
        world.apply(&first).unwrap();
        drop(capture(&mut producer));
        let unbased = capture(&mut producer);
        assert!(!unbased.stats().full);
        assert!(world.apply(&unbased).is_err());
        assert_eq!(
            world.publish_views().unwrap().source_frame_id(),
            first.source_frame_id()
        );
        producer.force_full();
        let recovery = capture(&mut producer);
        assert_eq!(
            recovery.stats().full_reason,
            Some(FrozenOpaqueFullReason::Requested)
        );
        world.apply(&recovery).unwrap();
        assert!(world.apply(&unbased).is_err());
        assert!(world.apply(&recovery).is_err());
        let other = capture(&mut FrozenOpaqueProducer::default());
        assert!(other.stats().full);
        assert!(world.apply(&other).is_err());
    }
}
