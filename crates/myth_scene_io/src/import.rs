use std::collections::{HashMap, HashSet};
use std::path::Path;

use myth_assets::AssetServer;

use crate::{
    AssetDocument, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, NodeId, Result,
    SceneDocument, SceneIoError, TransformDocument, load_static_gltf,
};

impl SceneDocument {
    /// Import a static glTF model's hierarchy, geometry and materials beneath a
    /// named document root. Subresource references retain the source URI; neither
    /// vertex buffers nor embedded images are copied into the scene JSON.
    ///
    /// Node indices are scoped to this source/importer version. Reimporting an
    /// externally modified model is not an automatic version 1 operation.
    /// Animation, skins and morph targets are rejected. Mutation is transactional.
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
        let prefab = load_static_gltf(&uri, asset_base.as_ref(), &server).await?;
        let mut candidate = self.clone();
        let node_id = |index: usize| format!("{root_id}/node/{index}");
        let mut reachable = HashSet::new();
        let mut stack = prefab.root_indices.clone();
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
        root.children = prefab.root_indices.iter().map(|&i| node_id(i)).collect();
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
