use std::collections::{HashMap, HashSet};
use std::path::Path;

use myth_assets::{AssetServer, GltfLoader};

use crate::{
    AnimationActionDocument, AnimationClipDocument, AnimationPlayerDocument, AssetDocument,
    GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, NodeId, Result, SceneDocument,
    SceneIoError, SkeletonDocument, SkinBindMode, SkinDocument, TransformDocument,
    resolve_asset_uri,
};

impl SceneDocument {
    /// Import a glTF model's hierarchy, geometry, materials and animation beneath a
    /// named document root. Subresource references retain the source URI; neither
    /// vertex buffers nor embedded images are copied into the scene JSON.
    ///
    /// Node indices are scoped to this source/importer version. Reimporting an
    /// externally modified model requires an explicit reimport operation.
    /// Curves are copied into native animation documents; track bindings and
    /// joints use persistent NodeIds, independent of source names. Mutation is transactional.
    pub async fn import_gltf(
        &mut self,
        uri: impl Into<String>,
        asset_base: impl AsRef<Path>,
        root_id: impl Into<NodeId>,
    ) -> Result<NodeId> {
        self.validate()?;
        let uri = uri.into();
        let root_id = root_id.into();
        crate::document::validate_id(&root_id)?;
        let server = AssetServer::new();
        let prefab = GltfLoader::load_async(
            resolve_asset_uri(asset_base.as_ref(), &uri)?,
            server.clone(),
        )
        .await
        .map_err(|error| SceneIoError::Asset(format!("glTF '{uri}': {error}")))?;
        let mut candidate = self.clone();
        let node_id = |index: usize| format!("{root_id}/node/{index}");
        let mut reachable = HashSet::new();
        let mut source_roots = prefab.root_indices.clone();
        let mut parents = vec![None; prefab.nodes.len()];
        for (index, node) in prefab.nodes.iter().enumerate() {
            for &child in &node.children_indices {
                let parent = parents
                    .get_mut(child)
                    .ok_or_else(|| SceneIoError::Asset("invalid glTF child index".into()))?;
                if parent.replace(index).is_some() {
                    return Err(SceneIoError::Asset("glTF node has multiple parents".into()));
                }
            }
        }
        // Joints and animated nodes may be dependencies outside the selected scene
        // roots. Include their ancestor trees rather than creating dangling IDs.
        let dependencies = prefab
            .skeletons
            .iter()
            .flat_map(|skin| skin.bone_indices.iter().copied())
            .chain(prefab.animation_target_nodes.iter().flatten().copied());
        for mut dependency in dependencies {
            if dependency >= parents.len() {
                return Err(SceneIoError::Asset(
                    "glTF animation/joint node index is out of range".into(),
                ));
            }
            let mut seen = HashSet::new();
            while let Some(parent) = parents[dependency] {
                if !seen.insert(dependency) {
                    return Err(SceneIoError::Asset("glTF node dependency cycle".into()));
                }
                dependency = parent;
            }
            if !source_roots.contains(&dependency) {
                source_roots.push(dependency);
            }
        }
        let mut stack = source_roots.clone();
        while let Some(index) = stack.pop() {
            if !reachable.insert(index) {
                continue;
            }
            let node = prefab
                .nodes
                .get(index)
                .ok_or_else(|| SceneIoError::Asset("invalid glTF prefab child index".into()))?;
            stack.extend(&node.children_indices);
        }
        let mut root = NodeDocument::new(&root_id);
        root.name = Some(root_id.clone());
        root.children = source_roots.iter().map(|&i| node_id(i)).collect();
        candidate.roots.push(root_id.clone());
        candidate.nodes.push(root);
        let mut geometries = HashMap::new();
        let mut materials = HashMap::new();
        for (index, source) in prefab.nodes.iter().enumerate() {
            if !reachable.contains(&index) {
                continue;
            }
            let mut node = NodeDocument::new(node_id(index));
            node.name.clone_from(&source.name);
            node.transform = TransformDocument::from_runtime(&source.transform)?;
            node.children = source
                .children_indices
                .iter()
                .map(|&i| node_id(i))
                .collect();
            node.split_primitive = source.is_split_primitive;
            if let Some(weights) = &source.morph_weights {
                candidate
                    .animation
                    .morph_weights
                    .insert(node.id.clone(), weights.clone());
            }
            if let Some(skeleton) = source.skin_index {
                candidate.animation.skins.insert(
                    node.id.clone(),
                    SkinDocument {
                        skeleton: format!("{root_id}/skeleton/{skeleton}"),
                        bind_mode: SkinBindMode::Attached,
                        bind_matrix_inv: glam::Mat4::IDENTITY.to_cols_array(),
                    },
                );
            }
            if let Some(mesh) = &source.mesh {
                let geometry = geometries
                    .entry(mesh.geometry)
                    .or_insert_with(|| format!("{root_id}/geometry/{index}"));
                let material = materials
                    .entry(mesh.material)
                    .or_insert_with(|| format!("{root_id}/material/{index}"));
                if self.assets.contains_key(geometry) {
                    return Err(SceneIoError::Invalid(format!(
                        "import asset ID collision: {geometry}"
                    )));
                }
                insert_asset(
                    &mut candidate,
                    geometry,
                    AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
                        uri: uri.clone(),
                        node_index: index,
                    }),
                )?;
                // A repeated material uses the first source node as its locator.
                if !candidate.assets.contains_key(material) {
                    candidate.assets.insert(
                        material.clone(),
                        AssetDocument::Material(MaterialDocument::Gltf {
                            uri: uri.clone(),
                            node_index: index,
                            overrides: None,
                        }),
                    );
                } else if self.assets.contains_key(material) {
                    return Err(SceneIoError::Invalid(format!(
                        "import asset ID collision: {material}"
                    )));
                }
                node.mesh = Some(MeshDocument {
                    geometry: geometry.clone(),
                    material: material.clone(),
                    name: mesh.name.clone(),
                    visible: mesh.visible,
                    cast_shadows: mesh.cast_shadows,
                    receive_shadows: mesh.receive_shadows,
                    render_order: mesh.render_order,
                });
            }
            candidate.nodes.push(node);
        }
        for (index, source) in prefab.skeletons.iter().enumerate() {
            let id = format!("{root_id}/skeleton/{index}");
            if candidate.animation.skeletons.contains_key(&id) {
                return Err(SceneIoError::Invalid(format!(
                    "import skeleton ID collision: {id}"
                )));
            }
            candidate.animation.skeletons.insert(
                id,
                SkeletonDocument {
                    name: source.name.clone(),
                    bones: source
                        .bone_indices
                        .iter()
                        .map(|&index| node_id(index))
                        .collect(),
                    inverse_bind_matrices: source
                        .inverse_bind_matrices
                        .iter()
                        .map(|matrix| glam::Mat4::from(*matrix).to_cols_array())
                        .collect(),
                    root_bone_index: source.root_bone_index,
                },
            );
        }
        if !prefab.animations.is_empty() {
            if candidate.animation.players.contains_key(&root_id) {
                return Err(SceneIoError::Invalid(
                    "import animation player ID collision".into(),
                ));
            }
            let mut player = AnimationPlayerDocument::default();
            for (index, clip) in prefab.animations.iter().enumerate() {
                let id = format!("{root_id}/clip/{index}");
                if candidate.animation.clips.contains_key(&id) {
                    return Err(SceneIoError::Invalid(format!(
                        "import clip ID collision: {id}"
                    )));
                }
                let targets = prefab
                    .animation_target_nodes
                    .get(index)
                    .filter(|targets| targets.len() == clip.tracks.len())
                    .ok_or_else(|| {
                        SceneIoError::Asset(
                            "glTF clip lost its source node identity mapping".into(),
                        )
                    })?;
                for (&target, track) in targets.iter().zip(&clip.tracks) {
                    if track.meta.target != myth_animation::TargetPath::Weights {
                        candidate.animation.rest_transforms.insert(
                            node_id(target),
                            TransformDocument::from_runtime(&prefab.nodes[target].transform)?,
                        );
                    } else if let myth_animation::TrackData::MorphWeights(weights) = &track.data {
                        candidate
                            .animation
                            .morph_weights
                            .entry(node_id(target))
                            .or_insert_with(|| {
                                vec![
                                    0.0;
                                    weights
                                        .values
                                        .first()
                                        .map_or(0, |value| value.weights.len())
                                ]
                            });
                    }
                }
                candidate
                    .animation
                    .clips
                    .insert(id.clone(), AnimationClipDocument::from_runtime(clip)?);
                let mut name = if clip.name.is_empty() {
                    format!("animation_{index}")
                } else {
                    clip.name.clone()
                };
                let original_name = name.clone();
                let mut suffix = 1;
                while player.actions.contains_key(&name) {
                    name = format!("{original_name}_{suffix}");
                    suffix += 1;
                }
                let mut action = AnimationActionDocument::new(
                    id,
                    targets.iter().map(|&target| node_id(target)).collect(),
                );
                // Match the existing Prefab API: import registers clips; callers
                // explicitly choose which ones play on load.
                action.enabled = false;
                player.actions.insert(name, action);
            }
            candidate.animation.players.insert(root_id.clone(), player);
        }
        candidate.validate()?;
        *self = candidate;
        Ok(root_id)
    }
}

fn insert_asset(document: &mut SceneDocument, id: &str, source: AssetDocument) -> Result<()> {
    if let Some(existing) = document.assets.get(id) {
        // Shared handles may have another equivalent source-node locator; keep
        // the first locator. Nonmatching URI/kind is never a valid alias.
        if let (
            AssetDocument::Geometry(GeometryDocument::GltfPrimitive { uri: a, .. }),
            AssetDocument::Geometry(GeometryDocument::GltfPrimitive { uri: b, .. }),
        ) = (existing, &source)
            && a == b
        {
            return Ok(());
        }
        return Err(SceneIoError::Invalid(format!(
            "import asset ID collision: {id}"
        )));
    }
    document.assets.insert(id.to_owned(), source);
    Ok(())
}
