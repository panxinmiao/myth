use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use glam::Affine3A;
use myth_assets::AssetServer;
use myth_core::NodeHandle;
use myth_resources::Mesh;
use myth_scene::Scene;

use crate::{
    AssetDocument, AssetId, CameraDocument, LightDocument, MeshDocument, NodeDocument, NodeId,
    ResolvedAssets, Result, SceneDocument, SceneIoError, SceneSettingsDocument,
    resolve_assets_with_codecs, snapshot_assets_with_codecs,
};

/// Provenance needed to capture a running scene. Callers with existing runtime
/// scenes can register source-described assets here; unknown handles are errors.
#[derive(Clone, Default)]
pub struct SceneBindings {
    /// Runtime scene scope. Set on first successful capture; never serialized.
    pub scene_id: Option<u32>,
    pub nodes: BTreeMap<NodeId, NodeHandle>,
    pub assets: ResolvedAssets,
    pub asset_documents: BTreeMap<AssetId, AssetDocument>,
    /// Authoring defaults and action startup policy, separate from frame state.
    pub animation: crate::AnimationDocument,
    /// Original behavior data, including implementations unavailable to this host.
    pub behaviors: Vec<crate::BehaviorDocument>,
    /// Instances deliberately kept as data during this load. Registering a codec
    /// later does not silently discard them; reload explicitly to activate it.
    pub preserved_behavior_ids: BTreeSet<String>,
    pub editor_metadata: BTreeMap<String, serde_json::Value>,
    pub registries: crate::SceneRegistries,
}

/// A fully loaded, isolated scene plus source metadata for subsequent saves.
pub struct LoadedScene {
    pub scene: Scene,
    pub assets: AssetServer,
    pub bindings: SceneBindings,
    pub behavior_diagnostics: Vec<crate::BehaviorDiagnostic>,
    pub(crate) asset_base: PathBuf,
}

impl LoadedScene {
    pub(crate) async fn instantiate(
        document: &SceneDocument,
        asset_base: &Path,
        registries: &crate::SceneRegistries,
    ) -> Result<Self> {
        Self::instantiate_with_policy(
            document,
            asset_base,
            registries,
            crate::BehaviorLoadPolicy::Strict,
        )
        .await
    }

    pub(crate) async fn instantiate_with_policy(
        document: &SceneDocument,
        asset_base: &Path,
        registries: &crate::SceneRegistries,
        policy: crate::BehaviorLoadPolicy,
    ) -> Result<Self> {
        document.validate()?;
        registries
            .behaviors
            .validate_with_policy(&document.behaviors, policy)?;
        #[cfg(not(target_arch = "wasm32"))]
        let asset_base = crate::file::absolute_directory(asset_base)?;
        #[cfg(target_arch = "wasm32")]
        let asset_base = asset_base.to_path_buf();
        let assets = AssetServer::new();
        let resolved = resolve_assets_with_codecs(
            &document.assets,
            &asset_base,
            &assets,
            &registries.materials,
        )
        .await?;
        let origin = document.world_origin.to_runtime()?;
        #[cfg(feature = "terrain")]
        let origin = {
            let mut origin = origin;
            let mut metric = None;
            // Both terrain and world-origin validation require positive finite sizes.
            let same_metric =
                |left: [f64; 2], right: [f64; 2]| left.map(f64::to_bits) == right.map(f64::to_bits);
            // Resolve only terrain instances actually referenced by this Scene.
            // Old v9 scenes (and omitted v10 origins) have no authored grid;
            // establish it from their common terrain metric without moving any
            // local position. Explicit v10 origins remain strict, including zero.
            for terrain in document
                .nodes
                .iter()
                .filter_map(|node| node.terrain.as_ref())
            {
                let asset = assets
                    .terrains
                    .get(resolved.terrains[&terrain.asset])
                    .ok_or_else(|| SceneIoError::Invalid("terrain asset unavailable".into()))?;
                let current = asset.root.grid.cell_size_m;
                if metric.is_some_and(|previous| !same_metric(previous, current)) {
                    return Err(SceneIoError::Invalid(
                        "terrain instances must share one Scene world-origin metric".into(),
                    ));
                }
                metric = Some(current);
            }
            if let Some(metric) = metric {
                if document.world_origin.is_default() {
                    origin.cell_size_m = metric;
                } else if !same_metric(origin.cell_size_m, metric) {
                    return Err(SceneIoError::Invalid(
                        "explicit world-origin metric differs from referenced terrain".into(),
                    ));
                }
            }
            origin
        };
        let mut scene = Scene::new();
        scene
            .set_initial_world_origin(origin)
            .map_err(|error| SceneIoError::Invalid(error.to_string()))?;
        let mut nodes = BTreeMap::new();
        let mut affine_overrides = Vec::new();
        // Allocate every identity before resolving hierarchy/component references.
        for item in &document.nodes {
            let handle = scene.create_node();
            if let Some(name) = &item.name {
                scene.set_name(handle, name);
            }
            let authored = item.transform.to_runtime()?;
            scene.edit_node_transform(handle, |transform| *transform = authored);
            if let Some(matrix) = &item.local_affine_override {
                affine_overrides.push((handle, matrix, &item.id));
            }
            scene.edit_node(handle).set_visible(item.visible);
            nodes.insert(item.id.clone(), handle);
        }
        for item in &document.nodes {
            let handle = nodes[&item.id];
            for child in &item.children {
                scene.attach(nodes[child], handle);
            }
            if let Some(data) = &item.mesh {
                let mut mesh = Mesh::new(
                    resolved.geometries[&data.geometry],
                    resolved.materials[&data.material],
                );
                mesh.name.clone_from(&data.name);
                mesh.visible = data.visible;
                mesh.cast_shadows = data.cast_shadows;
                mesh.receive_shadows = data.receive_shadows;
                mesh.render_order = data.render_order;
                if let Some(geometry) = assets.geometries.get(mesh.geometry)
                    && geometry.has_morph_targets()
                {
                    mesh.init_morph_targets(
                        geometry.morph_target_count(),
                        geometry.morph_vertex_count(),
                    );
                }
                scene.set_mesh(handle, mesh);
            }
            if let Some(data) = &item.camera {
                scene.set_camera(handle, data.to_runtime()?);
            }
            if let Some(data) = &item.light {
                scene.set_light(handle, data.to_runtime()?);
            }
            if item.split_primitive {
                scene.mark_as_split_primitive(handle);
            }
            #[cfg(feature = "3dgs")]
            if let Some(data) = &item.gaussian {
                scene.set_gaussian_instance(
                    handle,
                    data.to_runtime(resolved.gaussians[&data.asset])?,
                );
            }
            #[cfg(feature = "terrain")]
            if let Some(data) = &item.terrain {
                let asset = resolved.terrains[&data.asset];
                let metadata = assets
                    .terrains
                    .get(asset)
                    .ok_or_else(|| SceneIoError::Asset("terrain metadata is unavailable".into()))?;
                data.validate_material_slots(&metadata)?;
                scene.set_terrain_instance(
                    handle,
                    data.to_runtime(
                        asset,
                        |id| {
                            resolved.materials.get(id).copied().ok_or_else(|| {
                                SceneIoError::Invalid(format!("missing terrain material '{id}'"))
                            })
                        },
                        |id| {
                            resolved.geometries.get(id).copied().ok_or_else(|| {
                                SceneIoError::Invalid(format!(
                                    "missing terrain content geometry '{id}'"
                                ))
                            })
                        },
                    )?,
                );
            }
        }
        for root in &document.roots {
            scene.push_root_node(nodes[root]);
        }
        scene.active_camera = document.active_camera.as_ref().map(|id| nodes[id]);
        document.settings.apply(&mut scene, |id| {
            resolved
                .textures
                .get(id)
                .copied()
                .ok_or_else(|| SceneIoError::Asset(format!("missing texture {id}")))
        })?;
        scene.update_matrix_world();
        document
            .animation
            .instantiate(&mut scene, &assets, &nodes)?;
        if !affine_overrides.is_empty() {
            // Sampling the initial animation pose may edit TRS. Apply the exact
            // corrections afterward so their fallback is the initialized pose.
            for (handle, matrix, id) in affine_overrides {
                if !scene
                    .set_node_local_affine_override(handle, Some(Affine3A::from_cols_array(matrix)))
                {
                    return Err(SceneIoError::Invalid(format!(
                        "failed to restore local affine override on node '{id}'"
                    )));
                }
            }
            scene.update_matrix_world();
            scene.update_skeletons();
        }
        scene.replace_world_marker_batches(
            document
                .world_markers
                .iter()
                .map(|batch| {
                    batch.to_runtime(|id| {
                        resolved.textures.get(id).copied().ok_or_else(|| {
                            SceneIoError::Asset(format!("missing world-marker atlas {id}"))
                        })
                    })
                })
                .collect::<Result<_>>()?,
        );
        let behavior_diagnostics = registries.behaviors.restore_with_policy(
            &document.behaviors,
            &mut scene,
            &nodes,
            &resolved,
            &assets,
            policy,
        )?;
        scene.update_matrix_world();
        let scene_id = Some(scene.id());
        let preserved_behavior_ids = behavior_diagnostics
            .iter()
            .map(|diagnostic| diagnostic.id.clone())
            .collect();
        Ok(Self {
            scene,
            assets,
            asset_base,
            behavior_diagnostics,
            bindings: SceneBindings {
                scene_id,
                nodes,
                assets: resolved,
                asset_documents: document.assets.clone(),
                animation: document.animation.clone(),
                behaviors: document.behaviors.clone(),
                preserved_behavior_ids,
                editor_metadata: document.editor_metadata.clone(),
                registries: registries.clone(),
            },
        })
    }

    pub fn node(&self, id: &str) -> Option<NodeHandle> {
        self.bindings
            .nodes
            .get(id)
            .copied()
            .filter(|&handle| self.scene.node(handle).is_some())
    }

    pub fn asset_base(&self) -> &Path {
        &self.asset_base
    }

    /// Capture current authored properties, including runtime edits and newly
    /// added ordinary nodes. Existing IDs and resource sharing are preserved.
    pub fn snapshot(&mut self) -> Result<SceneDocument> {
        capture_scene(&self.scene, &self.assets, &mut self.bindings)
    }
}

/// Capture an existing runtime scene using explicit resource provenance.
/// No resource URI can be inferred reliably from a slot handle alone.
pub fn capture_scene(
    scene: &Scene,
    assets: &AssetServer,
    bindings: &mut SceneBindings,
) -> Result<SceneDocument> {
    #[cfg(feature = "3dgs")]
    if !bindings.assets.pending_gaussians.is_empty() {
        return Err(SceneIoError::Unsupported(
            "new Gaussian resources must be written with save_to_file before a JSON-only snapshot"
                .into(),
        ));
    }
    if !bindings.assets.pending_geometries.is_empty()
        || !bindings.assets.pending_textures.is_empty()
    {
        return Err(SceneIoError::Unsupported(
            "new CPU resources must be written with save_to_file before a JSON-only snapshot"
                .into(),
        ));
    }
    if bindings.scene_id.is_some_and(|id| id != scene.id()) {
        return Err(SceneIoError::Invalid(
            "bindings belong to another runtime scene".into(),
        ));
    }
    reject_unsupported(scene)?;
    let mut identities = bindings.nodes.clone();
    identities.retain(|_, handle| {
        scene.node(*handle).is_some() && !scene.is_terrain_generated_node(*handle)
    });
    let mut reverse: HashMap<NodeHandle, String> = HashMap::new();
    for (id, handle) in &identities {
        crate::document::validate_id(id)?;
        if reverse.insert(*handle, id.clone()).is_some() {
            return Err(SceneIoError::Invalid(
                "multiple persistent IDs refer to the same runtime node".into(),
            ));
        }
    }
    for (handle, _) in scene.nodes() {
        if scene.is_terrain_generated_node(handle) {
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(entry) = reverse.entry(handle) {
            let id = uuid::Uuid::new_v4().to_string();
            entry.insert(id.clone());
            identities.insert(id, handle);
        }
    }
    // Both hierarchy directions must agree; saving a corrupt graph must not
    // accidentally repair it by discarding one side.
    let root_handles: HashSet<_> = scene.root_nodes().iter().copied().collect();
    for (handle, node) in scene.nodes() {
        match node.parent() {
            Some(parent) => {
                if scene
                    .node(parent)
                    .is_none_or(|p| !p.children().contains(&handle))
                {
                    return Err(SceneIoError::Invalid(
                        "inconsistent runtime parent/child links".into(),
                    ));
                }
            }
            None if !root_handles.contains(&handle) => {
                return Err(SceneIoError::Invalid(
                    "runtime node is missing from the root list".into(),
                ));
            }
            None => {}
        }
        for &child in node.children() {
            if scene.node(child).is_none_or(|c| c.parent() != Some(handle)) {
                return Err(SceneIoError::Invalid(
                    "inconsistent runtime child/parent links".into(),
                ));
            }
        }
    }
    let id_for = |handle: NodeHandle| -> Result<String> {
        reverse
            .get(&handle)
            .cloned()
            .ok_or_else(|| SceneIoError::Invalid("dangling runtime node reference".into()))
    };
    let mut document = SceneDocument::new();
    document
        .editor_metadata
        .clone_from(&bindings.editor_metadata);
    document.assets.clone_from(&bindings.asset_documents);
    snapshot_assets_with_codecs(
        &mut document.assets,
        &bindings.assets,
        assets,
        &bindings.registries.materials,
    )?;
    document.animation =
        crate::AnimationDocument::capture(scene, assets, &identities, Some(&bindings.animation))?;
    document.behaviors =
        bindings
            .registries
            .behaviors
            .capture(scene, &identities, &bindings.assets, assets)?;
    // Unavailable factories have no runtime instance. Retain their original data
    // by stable ID, preserving their slots while respecting live instance order.
    let captured_ids: HashSet<_> = document
        .behaviors
        .iter()
        .map(|behavior| behavior.id.clone())
        .collect();
    for (index, original) in bindings.behaviors.iter().enumerate() {
        if !captured_ids.contains(&original.id)
            && (bindings.preserved_behavior_ids.contains(&original.id)
                || !bindings
                    .registries
                    .behaviors
                    .is_registered(&original.type_id, original.version))
        {
            // A missing implementation still belongs to its owner. Deleting
            // that node removes the component just as Scene::remove_node does
            // for instantiated behaviors. Only a previously bound, now removed
            // owner authorizes removal; other dangling references must fail
            // document validation instead of silently discarding their users.
            if let crate::BehaviorOwner::Node(owner) = &original.owner
                && bindings.nodes.contains_key(owner)
                && !identities.contains_key(owner)
            {
                continue;
            }
            document
                .behaviors
                .insert(index.min(document.behaviors.len()), original.clone());
        }
    }
    document.world_markers = scene
        .world_marker_batches()
        .iter()
        .map(|batch| {
            crate::WorldMarkerBatchDocument::capture(batch, |handle| {
                asset_id(bindings.assets.texture_id(handle), "world-marker atlas")
            })
        })
        .collect::<Result<_>>()?;
    document.world_origin = scene.world_origin().into();
    document.settings = SceneSettingsDocument::capture(scene, |handle| {
        asset_id(bindings.assets.texture_id(handle), "texture")
    })?;
    document.roots = scene
        .root_nodes()
        .iter()
        .filter(|&&handle| !scene.is_terrain_generated_node(handle))
        .map(|&h| id_for(h))
        .collect::<Result<_>>()?;
    document.active_camera = scene.active_camera.map(id_for).transpose()?;
    // Slot allocation order survives loading; hierarchy order is explicit.
    for (handle, node) in scene.nodes() {
        if scene.is_terrain_generated_node(handle) {
            continue;
        }
        let mut item = NodeDocument::new(id_for(handle)?);
        item.name = scene.name(handle).map(str::to_owned);
        item.capture_transform(&node.transform)?;
        if let Some(authored) = document.animation.authored_transform(&item.id) {
            item.transform.clone_from(authored);
        }
        item.visible = node.visible;
        item.children = node
            .children()
            .iter()
            .filter(|&&handle| !scene.is_terrain_generated_node(handle))
            .map(|&h| id_for(h))
            .collect::<Result<_>>()?;
        item.split_primitive = scene.split_primitive_tags.contains_key(handle);
        if let Some(mesh) = scene.mesh(handle) {
            item.mesh = Some(MeshDocument {
                geometry: asset_id(bindings.assets.geometry_id(mesh.geometry), "geometry")?,
                material: asset_id(bindings.assets.material_id(mesh.material), "material")?,
                name: mesh.name.clone(),
                visible: mesh.visible,
                cast_shadows: mesh.cast_shadows,
                receive_shadows: mesh.receive_shadows,
                render_order: mesh.render_order,
            });
        }
        item.camera = scene
            .camera(handle)
            .map(CameraDocument::from_runtime)
            .transpose()?;
        item.light = scene
            .light(handle)
            .map(LightDocument::from_runtime)
            .transpose()?;
        #[cfg(feature = "3dgs")]
        if let Some(instance) = scene.gaussian_instance(handle) {
            item.gaussian = Some(crate::GaussianDocument::from_runtime(
                instance,
                asset_id(bindings.assets.gaussian_id(instance.asset), "Gaussian")?,
            )?);
        }
        #[cfg(feature = "terrain")]
        if let Some(instance) = scene.terrain_instance(handle) {
            let terrain = crate::TerrainDocument::from_runtime(
                instance,
                asset_id(bindings.assets.terrain_id(instance.asset), "terrain")?,
                |handle| asset_id(bindings.assets.material_id(handle), "terrain material"),
                |handle| {
                    asset_id(
                        bindings.assets.geometry_id(handle),
                        "terrain content geometry",
                    )
                },
            )?;
            let metadata = assets
                .terrains
                .get(instance.asset)
                .ok_or_else(|| SceneIoError::Asset("terrain metadata is unavailable".into()))?;
            terrain.validate_material_slots(&metadata)?;
            item.terrain = Some(terrain);
        }
        document.nodes.push(item);
    }
    document.validate()?;
    // Commit identity changes only after the entire snapshot passes validation.
    bindings.nodes = identities;
    // Newly registered players need an authoring baseline too. Subsequent
    // playback (for example Once auto-pausing) must not rewrite startup policy.
    bindings.animation.clone_from(&document.animation);
    bindings.behaviors.clone_from(&document.behaviors);
    bindings.preserved_behavior_ids.retain(|id| {
        !captured_ids.contains(id) && document.behaviors.iter().any(|behavior| behavior.id == *id)
    });
    bindings.scene_id = Some(scene.id());
    Ok(document)
}

fn asset_id(id: Option<&String>, kind: &str) -> Result<String> {
    id.cloned().ok_or_else(|| {
        SceneIoError::Unsupported(format!(
            "{kind} handle has no registered source description"
        ))
    })
}

fn reject_unsupported(scene: &Scene) -> Result<()> {
    #[cfg(not(feature = "terrain"))]
    if scene.has_terrain_instances() {
        return Err(SceneIoError::Unsupported(
            "terrain components require the myth_scene_io 'terrain' feature".into(),
        ));
    }
    // Dependency feature unification may enable runtime content without its
    // corresponding document codec. Never silently omit that content.
    #[cfg(not(feature = "3dgs"))]
    if scene.has_gaussian_assets() {
        return Err(SceneIoError::Unsupported(
            "Gaussian components require the myth_scene_io '3dgs' feature".into(),
        ));
    }
    #[cfg(not(feature = "debug_view"))]
    if scene.has_debug_view_overrides() {
        return Err(SceneIoError::Unsupported(
            "camera debug view overrides require the myth_scene_io 'debug_view' feature".into(),
        ));
    }
    macro_rules! check_owners {
        ($($field:ident),+ $(,)?) => {$({
            if scene.$field.iter().any(|(handle, _)| scene.node(handle).is_none()) {
                return Err(SceneIoError::Invalid(concat!("orphaned runtime component in ", stringify!($field)).into()));
            }
        })+};
    }
    check_owners!(names, meshes, cameras, lights, split_primitive_tags);
    #[cfg(feature = "3dgs")]
    check_owners!(gaussian_instances);
    #[cfg(feature = "terrain")]
    check_owners!(terrain_instances);
    // Helper batches are documented editor overlays, intentionally not authored scene data.
    Ok(())
}
