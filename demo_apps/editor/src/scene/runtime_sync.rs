//! Conservative document-to-runtime edits for Inspector gestures.
//! Structural/source/extension changes use the asynchronous rebuild path instead.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::{Quat, Vec3, Vec4};
use myth::resources::Material;
use myth::scene_io::{
    AssetDocument, LoadedScene, MaterialDocument, Result, SceneDocument, SceneIoError,
};

/// True only for edits that this module can apply without reconstructing assets.
#[must_use]
pub fn can_patch(before: &SceneDocument, after: &SceneDocument) -> bool {
    if before.nodes.len() != after.nodes.len() || before.assets.len() != after.assets.len() {
        return false;
    }
    let mut remainder = after.clone();
    remainder.active_camera.clone_from(&before.active_camera);
    remainder.settings.clone_from(&before.settings);
    if before.animation.morph_weights.len() != after.animation.morph_weights.len()
        || before.animation.morph_weights.iter().any(|(id, weights)| {
            after
                .animation
                .morph_weights
                .get(id)
                .is_none_or(|next| next.len() != weights.len())
        })
    {
        return false;
    }
    remainder
        .animation
        .morph_weights
        .clone_from(&before.animation.morph_weights);
    for ((old, new), remaining) in before
        .nodes
        .iter()
        .zip(&after.nodes)
        .zip(&mut remainder.nodes)
    {
        if old.id != new.id {
            return false;
        }
        remaining.name.clone_from(&old.name);
        remaining.visible = old.visible;
        remaining.transform.clone_from(&old.transform);
        if old.camera.is_some() == new.camera.is_some() {
            remaining.camera.clone_from(&old.camera);
        }
        if old.light.is_some() == new.light.is_some() {
            remaining.light.clone_from(&old.light);
        }
        if let (Some(old_mesh), Some(new_mesh)) = (&old.mesh, &mut remaining.mesh) {
            new_mesh.visible = old_mesh.visible;
            new_mesh.cast_shadows = old_mesh.cast_shadows;
            new_mesh.receive_shadows = old_mesh.receive_shadows;
        }
        if let (Some(old_gaussian), Some(new_gaussian)) = (&old.gaussian, &new.gaussian)
            && old_gaussian.asset == new_gaussian.asset
        {
            remaining.gaussian.clone_from(&old.gaussian);
        }
        // Animated nodes have two authored representations; accept the paired
        // edit, but never quietly overwrite a different explicitly edited rest.
        if old.transform != new.transform
            && let Some(old_rest) = before.animation.rest_transforms.get(&old.id)
        {
            if after.animation.rest_transforms.get(&old.id) != Some(&new.transform) {
                return false;
            }
            remainder
                .animation
                .rest_transforms
                .insert(old.id.clone(), old_rest.clone());
        }
    }
    for (id, new) in &after.assets {
        let Some(old) = before.assets.get(id) else {
            return false;
        };
        if old != new {
            let (AssetDocument::Material(old), AssetDocument::Material(new)) = (old, new) else {
                return false;
            };
            if !can_patch_material(old, new) {
                return false;
            }
            remainder
                .assets
                .insert(id.clone(), AssetDocument::Material(old.clone()));
        }
    }
    remainder == *before
}

fn can_patch_material(before: &MaterialDocument, after: &MaterialDocument) -> bool {
    let mut remainder = after.clone();
    match (before, &mut remainder) {
        (MaterialDocument::Unlit(old), MaterialDocument::Unlit(new)) => {
            new.parameters.color = old.parameters.color;
            new.parameters.opacity = old.parameters.opacity;
        }
        (MaterialDocument::Phong(old), MaterialDocument::Phong(new)) => {
            new.parameters.color = old.parameters.color;
            new.parameters.opacity = old.parameters.opacity;
            new.parameters.specular = old.parameters.specular;
            new.parameters.shininess = old.parameters.shininess;
            new.parameters.emissive = old.parameters.emissive;
            new.parameters.emissive_intensity = old.parameters.emissive_intensity;
        }
        (MaterialDocument::Physical(old), MaterialDocument::Physical(new)) => {
            new.data.parameters.color = old.data.parameters.color;
            new.data.parameters.opacity = old.data.parameters.opacity;
            new.data.parameters.roughness = old.data.parameters.roughness;
            new.data.parameters.metalness = old.data.parameters.metalness;
            new.data.parameters.emissive = old.data.parameters.emissive;
            new.data.parameters.emissive_intensity = old.data.parameters.emissive_intensity;
        }
        (
            MaterialDocument::Gltf {
                uri: old_uri,
                node_index: old_node,
                overrides: Some(old),
            },
            MaterialDocument::Gltf {
                uri,
                node_index,
                overrides: Some(new),
            },
        ) if uri.as_str() == old_uri.as_str()
            && *node_index == *old_node
            && can_patch_material(old, new) =>
        {
            new.clone_from(old);
        }
        _ => return false,
    }
    remainder == *before
}

fn concrete_material(document: &MaterialDocument) -> &MaterialDocument {
    match document {
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => value,
        value => value,
    }
}

fn correct_material_type(material: &Material, document: &MaterialDocument) -> bool {
    match concrete_material(document) {
        MaterialDocument::Unlit(_) => material.as_unlit().is_some(),
        MaterialDocument::Phong(_) => material.as_phong().is_some(),
        MaterialDocument::Physical(_) => material.as_physical().is_some(),
        _ => false,
    }
}

/// Validate every dependency and prepare fallible conversions before mutation.
/// Arc material leases survive storage replacement; updates use the material's
/// own publication guard without replacing its handle or texture bindings.
pub fn patch(
    loaded: &mut LoadedScene,
    before: &SceneDocument,
    after: &SceneDocument,
) -> Result<()> {
    after.validate()?;
    if !can_patch(before, after) {
        return Err(SceneIoError::Unsupported(
            "This editor change requires rebuilding the runtime scene".into(),
        ));
    }
    if loaded.bindings.scene_id != Some(loaded.scene.id()) {
        return Err(invalid("scene bindings belong to another runtime scene"));
    }
    let mut cameras = Vec::new();
    let mut lights = Vec::new();
    let mut gaussians = Vec::new();
    let mut changed_nodes = Vec::new();
    for (old, new) in before.nodes.iter().zip(&after.nodes) {
        let handle = loaded
            .node(&new.id)
            .ok_or_else(|| invalid("missing node binding"))?;
        if loaded.scene.node(handle).is_none()
            || new.camera.is_some() != loaded.scene.cameras.contains_key(handle)
            || new.light.is_some() != loaded.scene.lights.contains_key(handle)
            || new.mesh.is_some() != loaded.scene.mesh(handle).is_some()
            || new.gaussian.is_some() != loaded.scene.gaussian_instance(handle).is_some()
        {
            return Err(invalid(
                "runtime node components no longer match the document",
            ));
        }
        if old != new {
            changed_nodes.push((handle, old, new));
        }
        if old.camera != new.camera
            && let Some(camera) = &new.camera
        {
            cameras.push((handle, camera.to_runtime()?));
        }
        if old.light != new.light
            && let Some(light) = &new.light
        {
            lights.push((handle, light.to_runtime()?));
        }
        if old.gaussian != new.gaussian
            && let Some(gaussian) = &new.gaussian
        {
            let asset = *loaded
                .bindings
                .assets
                .gaussians
                .get(&gaussian.asset)
                .ok_or_else(|| invalid("missing Gaussian asset binding"))?;
            if loaded.assets.gaussian_assets.get(asset).is_none()
                || loaded.scene.gaussian_asset(handle) != Some(asset)
            {
                return Err(invalid(
                    "runtime Gaussian asset no longer matches the document",
                ));
            }
            gaussians.push((handle, gaussian.to_runtime(asset)?));
        }
    }
    let active = after
        .active_camera
        .as_ref()
        .map(|id| {
            loaded
                .node(id)
                .ok_or_else(|| invalid("missing active camera binding"))
        })
        .transpose()?;
    let mut texture_bindings = BTreeMap::new();
    if before.settings != after.settings {
        for id in after.settings.texture_references() {
            let handle = *loaded
                .bindings
                .assets
                .textures
                .get(id)
                .ok_or_else(|| invalid("missing settings texture binding"))?;
            if loaded.assets.textures.get(handle).is_none() {
                return Err(invalid("settings texture is unavailable"));
            }
            texture_bindings.insert(id.to_owned(), handle);
        }
    }
    let mut materials: Vec<(Arc<Material>, &MaterialDocument)> = Vec::new();
    let mut morphs = Vec::new();
    for (id, weights) in &after.animation.morph_weights {
        if before.animation.morph_weights.get(id) == Some(weights) {
            continue;
        }
        let node = loaded
            .node(id)
            .ok_or_else(|| invalid("missing morph node"))?;
        if loaded
            .scene
            .morph_weights
            .get(node)
            .is_none_or(|current| current.len() != weights.len())
        {
            return Err(invalid("runtime morph weights do not match the document"));
        }
        validate_morph_meshes(loaded, node, weights.len())?;
        morphs.push((node, weights.clone()));
    }
    for (id, asset) in &after.assets {
        if before.assets.get(id) == Some(asset) {
            continue;
        }
        let AssetDocument::Material(document) = asset else {
            unreachable!("can_patch checked asset kinds");
        };
        let handle = *loaded
            .bindings
            .assets
            .materials
            .get(id)
            .ok_or_else(|| invalid("missing material binding"))?;
        // Distinct logical assets that alias one allocation can have conflicting
        // authoring values. Let a rebuild separate them instead of mutating an
        // unchanged logical asset behind the document's back.
        if loaded
            .bindings
            .assets
            .materials
            .values()
            .filter(|&&other| other == handle)
            .count()
            != 1
        {
            return Err(SceneIoError::Unsupported(
                "Aliased material documents require rebuilding before editing".into(),
            ));
        }
        let material = loaded
            .assets
            .materials
            .get(handle)
            .ok_or_else(|| invalid("material is unavailable"))?;
        if !correct_material_type(&material, document) {
            return Err(invalid("runtime material type does not match the document"));
        }
        materials.push((material, document));
    }

    // apply() resolves and validates settings before its first mutation. Every
    // operation below this call is infallible after the preflight above.
    if before.settings != after.settings {
        after.settings.apply(&mut loaded.scene, |id| {
            texture_bindings
                .get(id)
                .copied()
                .ok_or_else(|| invalid("missing settings texture binding"))
        })?;
    }
    for (handle, old, new) in changed_nodes {
        if old.name != new.name {
            if let Some(name) = &new.name {
                loaded.scene.set_name(handle, name);
            } else {
                loaded.scene.names.remove(handle);
            }
        }
        if old.visible != new.visible {
            loaded.scene.edit_node(handle).set_visible(new.visible);
        }
        if old.transform != new.transform {
            let _ = loaded.scene.edit_node_transform(handle, |transform| {
                transform.position = Vec3::from_array(new.transform.translation);
                transform.rotation = Quat::from_array(new.transform.rotation);
                transform.scale = Vec3::from_array(new.transform.scale);
            });
            if let Some(rest) = after.animation.rest_transforms.get(&new.id) {
                loaded
                    .scene
                    .rest_transforms
                    .insert(handle, rest.to_runtime().expect("validated TRS"));
            }
        }
        if old.mesh != new.mesh
            && let Some(document) = &new.mesh
        {
            let mesh = loaded.scene.mesh_mut(handle).expect("preflight mesh");
            mesh.visible = document.visible;
            mesh.cast_shadows = document.cast_shadows;
            mesh.receive_shadows = document.receive_shadows;
        }
    }
    for (handle, prepared) in lights {
        let light = loaded
            .scene
            .lights
            .get_mut(handle)
            .expect("preflight light");
        // Keep the runtime light UUID stable for shadow history and caches.
        light.color = prepared.color;
        light.intensity = prepared.intensity;
        light.set_distance_decay(prepared.distance_decay());
        light.kind = prepared.kind;
        light.flags = prepared.flags;
        light.cast_shadows = prepared.cast_shadows;
        light.shadow = prepared.shadow;
    }
    for (handle, prepared) in cameras {
        loaded.scene.cameras.insert(handle, prepared);
    }
    for (handle, prepared) in gaussians {
        loaded
            .scene
            .edit_gaussian_instance(handle, |instance| *instance = prepared)
            .expect("preflight Gaussian instance");
    }
    loaded.scene.active_camera = active;
    for (node, weights) in morphs {
        loaded.scene.set_morph_weights(node, weights);
    }
    for (material, document) in materials {
        apply_material(&material, document);
    }
    // Bindings retain URIs relative to loaded.asset_base(), which can differ
    // from the authoring document's base after Save As. Hot edits never change
    // resource provenance; snapshots capture updated material values directly.
    loaded.bindings.animation.clone_from(&after.animation);
    loaded.scene.update_matrix_world();
    // New camera objects need their existing node's world matrix even when the
    // node TRS itself did not change during this edit.
    for node in &after.nodes {
        if node.camera.is_some() {
            let handle = loaded.node(&node.id).expect("preflight node");
            let world = loaded
                .scene
                .world_transform(handle)
                .expect("preflight world transform");
            loaded
                .scene
                .cameras
                .get_mut(handle)
                .expect("preflight camera")
                .update_view_projection(&world);
        }
    }
    loaded.scene.prepare_render();
    Ok(())
}

fn validate_morph_meshes(
    loaded: &LoadedScene,
    node: myth::prelude::NodeHandle,
    count: usize,
) -> Result<()> {
    let meshes: Vec<_> = if let Some(mesh) = loaded.scene.mesh(node) {
        vec![mesh]
    } else {
        loaded
            .scene
            .node(node)
            .into_iter()
            .flat_map(myth::scene::Node::children)
            .filter(|child| loaded.scene.split_primitive_tags.contains_key(**child))
            .filter_map(|child| loaded.scene.mesh(*child))
            .collect()
    };
    if meshes.is_empty() {
        return Err(invalid("runtime morph target has no mesh"));
    }
    for mesh in meshes {
        let geometry = loaded
            .assets
            .geometries
            .get(mesh.geometry)
            .ok_or_else(|| invalid("runtime morph geometry is unavailable"))?;
        if geometry.morph_target_count() as usize != count
            || mesh.morph_target_influences().len() != count
        {
            return Err(invalid(
                "runtime morph geometry does not match the document",
            ));
        }
    }
    Ok(())
}

fn apply_material(material: &Material, document: &MaterialDocument) {
    match concrete_material(document) {
        MaterialDocument::Unlit(data) => {
            let mut uniforms = material
                .as_unlit()
                .expect("preflight material type")
                .uniforms_mut();
            uniforms.color = Vec4::from_array(data.parameters.color);
            uniforms.opacity = data.parameters.opacity;
        }
        MaterialDocument::Phong(data) => {
            let mut uniforms = material
                .as_phong()
                .expect("preflight material type")
                .uniforms_mut();
            uniforms.color = Vec4::from_array(data.parameters.color);
            uniforms.opacity = data.parameters.opacity;
            uniforms.specular = Vec3::from_array(data.parameters.specular);
            uniforms.shininess = data.parameters.shininess;
            uniforms.emissive = Vec3::from_array(data.parameters.emissive);
            uniforms.emissive_intensity = data.parameters.emissive_intensity;
        }
        MaterialDocument::Physical(data) => {
            let mut uniforms = material
                .as_physical()
                .expect("preflight material type")
                .uniforms_mut();
            uniforms.color = Vec4::from_array(data.data.parameters.color);
            uniforms.opacity = data.data.parameters.opacity;
            uniforms.roughness = data.data.parameters.roughness;
            uniforms.metalness = data.data.parameters.metalness;
            uniforms.emissive = Vec3::from_array(data.data.parameters.emissive);
            uniforms.emissive_intensity = data.data.parameters.emissive_intensity;
        }
        _ => unreachable!("preflight only admits built-in material edits"),
    }
}

fn invalid(message: &str) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}

#[cfg(test)]
mod tests {
    // These comparisons verify exact copies of authored values, not arithmetic.
    #![allow(clippy::float_cmp)]

    use super::*;
    use myth::scene_io::{GeometryDocument, MeshDocument, NodeDocument};

    fn document() -> SceneDocument {
        let mut document = SceneDocument::new();
        document.assets.insert(
            "box".into(),
            AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
        );
        document.assets.insert(
            "paint".into(),
            AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
        );
        let mut node = NodeDocument::new("box");
        node.mesh = Some(MeshDocument::new("box", "paint"));
        document.nodes.push(node);
        document.roots.push("box".into());
        document
    }

    #[test]
    fn classifier_rejects_structure_sources_and_unhandled_material_changes() {
        let before = document();
        let mut after = before.clone();
        after.nodes[0].transform.translation[0] = 3.0;
        after.nodes[0].mesh.as_mut().unwrap().visible = false;
        assert!(can_patch(&before, &after));
        after.assets.insert(
            "box".into(),
            AssetDocument::Geometry(GeometryDocument::Sphere {
                radius: 2.0,
                width_segments: 16,
                height_segments: 8,
            }),
        );
        assert!(!can_patch(&before, &after));
        let mut after = before.clone();
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            after.assets.get_mut("paint").unwrap()
        else {
            unreachable!();
        };
        material.data.parameters.roughness = 0.8;
        assert!(can_patch(&before, &after));
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            after.assets.get_mut("paint").unwrap()
        else {
            unreachable!();
        };
        material.data.parameters.ior = 1.8;
        assert!(!can_patch(&before, &after));
        let mut after = before.clone();
        after.nodes.push(NodeDocument::new("new"));
        after.roots.push("new".into());
        assert!(!can_patch(&before, &after));
    }

    #[test]
    fn gltf_source_locator_is_preserved_and_animated_rest_edits_are_paired() {
        let before = MaterialDocument::Gltf {
            uri: "model.glb".into(),
            node_index: 2,
            overrides: Some(Box::new(MaterialDocument::unlit([1.0; 4]))),
        };
        let mut after = before.clone();
        if let MaterialDocument::Gltf {
            overrides: Some(material),
            ..
        } = &mut after
            && let MaterialDocument::Unlit(material) = material.as_mut()
        {
            material.parameters.opacity = 0.2;
        }
        assert!(can_patch_material(&before, &after));
        if let MaterialDocument::Gltf { uri, .. } = &mut after {
            *uri = "other.glb".into();
        }
        assert!(!can_patch_material(&before, &after));
        let mut before = document();
        before
            .animation
            .rest_transforms
            .insert("box".into(), before.nodes[0].transform.clone());
        let mut after = before.clone();
        after.nodes[0].transform.translation[0] = 4.0;
        assert!(!can_patch(&before, &after));
        after
            .animation
            .rest_transforms
            .insert("box".into(), after.nodes[0].transform.clone());
        assert!(can_patch(&before, &after));
    }

    #[tokio::test]
    async fn patch_updates_shared_material_and_node_without_replacing_handles() {
        let before = document();
        let mut loaded = before.instantiate(std::path::Path::new(".")).await.unwrap();
        let node_handle = loaded.node("box").unwrap();
        let material_handle = loaded.bindings.assets.materials["paint"];
        let material = loaded.assets.materials.get(material_handle).unwrap();
        let mut after = before.clone();
        after.nodes[0].name = Some("Edited".into());
        after.nodes[0].transform.translation = [2.0, 3.0, 4.0];
        after.nodes[0].mesh.as_mut().unwrap().cast_shadows = false;
        after.settings.environment.intensity = 3.0;
        let AssetDocument::Material(MaterialDocument::Physical(data)) =
            after.assets.get_mut("paint").unwrap()
        else {
            unreachable!();
        };
        data.data.parameters.color = [0.1, 0.2, 0.3, 1.0];
        data.data.parameters.roughness = 0.9;
        patch(&mut loaded, &before, &after).unwrap();
        assert_eq!(loaded.node("box"), Some(node_handle));
        assert!(Arc::ptr_eq(
            &material,
            &loaded.assets.materials.get(material_handle).unwrap()
        ));
        assert_eq!(material.as_physical().unwrap().roughness(), 0.9);
        assert_eq!(loaded.scene.name(node_handle), Some("Edited"));
        assert_eq!(
            loaded.scene.node(node_handle).unwrap().transform.position,
            Vec3::new(2.0, 3.0, 4.0)
        );
        assert_eq!(loaded.snapshot().unwrap(), after);
    }

    #[tokio::test]
    async fn invalid_runtime_material_leaves_node_and_settings_untouched() {
        let before = document();
        let mut loaded = before.instantiate(std::path::Path::new(".")).await.unwrap();
        let mut after = before.clone();
        after.nodes[0].transform.translation[0] = 7.0;
        after.settings.environment.intensity = 8.0;
        let AssetDocument::Material(MaterialDocument::Physical(data)) =
            after.assets.get_mut("paint").unwrap()
        else {
            unreachable!();
        };
        data.data.parameters.roughness = 0.9;
        let wrong = loaded.assets.materials.add(Material::new_unlit(Vec4::ONE));
        loaded
            .bindings
            .assets
            .materials
            .insert("paint".into(), wrong);
        assert!(patch(&mut loaded, &before, &after).is_err());
        assert_eq!(
            loaded
                .scene
                .node(loaded.node("box").unwrap())
                .unwrap()
                .transform
                .position,
            Vec3::ZERO
        );
        assert_eq!(
            loaded.scene.environment.intensity,
            before.settings.environment.intensity
        );
    }

    struct MorphFixture {
        base: std::path::PathBuf,
        document: SceneDocument,
    }

    impl MorphFixture {
        fn new() -> Self {
            use myth::resources::{Attribute, Geometry, VertexFormat};
            use myth::scene_io::{
                AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
                AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument,
                AnimationValues,
            };

            let base =
                std::env::temp_dir().join(format!("myth-editor-morph-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&base).unwrap();
            let mut geometry = Geometry::new();
            geometry.set_attribute(
                "position",
                Attribute::new_planar(
                    &[[0.0_f32; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    VertexFormat::Float32x3,
                ),
            );
            geometry.set_indices(&[0, 1, 2]);
            geometry
                .set_morph_storage_data(2, 3, Some(vec![0.1; 18]), None, None)
                .unwrap();
            geometry.compute_bounding_volume();
            std::fs::write(
                base.join("morph.myth-geometry"),
                myth::assets::native_geometry::encode_geometry(&geometry).unwrap(),
            )
            .unwrap();
            let mut document = document();
            document.assets.insert(
                "box".into(),
                AssetDocument::Geometry(GeometryDocument::Native {
                    uri: "morph.myth-geometry".into(),
                    geometry_id: "morph".into(),
                }),
            );
            document
                .animation
                .morph_weights
                .insert("box".into(), vec![0.2, 0.3]);
            document.animation.clips.insert(
                "morph".into(),
                AnimationClipDocument {
                    name: "Morph".into(),
                    duration: 1.0,
                    tracks: vec![AnimationTrackDocument {
                        property: AnimationProperty::Weights,
                        source_path: vec!["box".into()],
                        interpolation: AnimationInterpolation::Linear,
                        times: vec![0.0, 1.0],
                        values: AnimationValues::MorphWeights(vec![vec![0.0, 0.0], vec![1.0, 1.0]]),
                    }],
                    events: Vec::new(),
                },
            );
            let mut player = AnimationPlayerDocument::default();
            player.actions.insert(
                "Morph".into(),
                AnimationActionDocument::new("morph", vec!["box".into()]),
            );
            document.animation.players.insert("box".into(), player);
            Self { base, document }
        }
    }

    impl Drop for MorphFixture {
        fn drop(&mut self) {
            // Only these two exact paths are owned; no recursive cleanup.
            let _ = std::fs::remove_file(self.base.join("morph.myth-geometry"));
            let _ = std::fs::remove_dir(&self.base);
        }
    }

    #[test]
    fn morph_classifier_requires_the_same_nodes_and_target_counts() {
        let mut before = document();
        before
            .animation
            .morph_weights
            .insert("box".into(), vec![0.0, 0.0]);
        let mut after = before.clone();
        after.animation.morph_weights.get_mut("box").unwrap()[1] = -0.5;
        assert!(can_patch(&before, &after));
        after.animation.morph_weights.get_mut("box").unwrap().pop();
        assert!(!can_patch(&before, &after));
        after.animation.morph_weights.clear();
        after
            .animation
            .morph_weights
            .insert("other".into(), vec![0.0, 0.0]);
        assert!(!can_patch(&before, &after));
    }

    #[tokio::test]
    async fn morph_patch_updates_mesh_and_retains_authored_snapshot_after_animation() {
        let fixture = MorphFixture::new();
        let before = &fixture.document;
        let mut loaded = crate::scene::workflow::instantiate_document(before, &fixture.base)
            .await
            .unwrap();
        let node = loaded.node("box").unwrap();
        let geometry = loaded.scene.mesh(node).unwrap().geometry;
        let mut after = before.clone();
        after
            .animation
            .morph_weights
            .insert("box".into(), vec![0.7, -0.4]);
        patch(&mut loaded, before, &after).unwrap();
        assert_eq!(
            loaded.scene.morph_weights(node),
            Some([0.7, -0.4].as_slice())
        );
        assert_eq!(
            loaded.scene.mesh(node).unwrap().morph_target_influences(),
            &[0.7, -0.4]
        );
        assert_eq!(loaded.scene.mesh(node).unwrap().geometry, geometry);
        assert_eq!(loaded.snapshot().unwrap(), after);
        loaded.scene.update(&myth::resources::Input::default(), 0.5);
        assert_eq!(
            loaded.scene.morph_weights(node),
            Some([0.5, 0.5].as_slice())
        );
        // The snapshot uses bindings' updated authoring defaults for animated
        // targets, rather than persisting the sampled runtime pose.
        assert_eq!(loaded.snapshot().unwrap(), after);
    }

    #[tokio::test]
    async fn long_morph_drag_is_one_undo_and_preserves_earlier_history() {
        use crate::scene::session::EditorSession;

        let fixture = MorphFixture::new();
        let mut session = EditorSession::from_document(
            fixture.document.clone(),
            fixture.base.clone(),
            Some(fixture.base.join("scene.myth-scene.json")),
        )
        .unwrap();
        let mut loaded =
            crate::scene::workflow::instantiate_document(&session.document, &fixture.base)
                .await
                .unwrap();
        let node = loaded.node("box").unwrap();

        let mut renamed = session.document.clone();
        renamed.nodes[0].name = Some("Before dragging".into());
        patch(&mut loaded, &session.document, &renamed).unwrap();
        assert!(
            session
                .apply_document("Rename before Morph drag", renamed)
                .unwrap()
        );
        let before_drag = session.document.clone();
        assert!(session.begin_edit());
        // More samples than the session's 64-command limit. Each sample must
        // update rendering without consuming a history entry.
        for frame in 1..=130 {
            let previous = session.document.clone();
            let mut next = previous.clone();
            next.animation.morph_weights.get_mut("box").unwrap()[0] = 0.2 + frame as f32 / 100.0;
            assert!(session.preview_document(next).unwrap());
            patch(&mut loaded, &previous, &session.document).unwrap();
            assert_eq!(
                loaded.scene.mesh(node).unwrap().morph_target_influences(),
                session.document.animation.morph_weights["box"].as_slice()
            );
        }
        assert!(session.commit_edit("Change Morph default").unwrap());
        let after_drag = session.document.clone();
        assert_eq!(session.undo_label(), Some("Change Morph default"));
        assert!(session.undo());
        patch(&mut loaded, &after_drag, &session.document).unwrap();
        assert_eq!(session.document, before_drag);
        assert_eq!(loaded.snapshot().unwrap(), before_drag);
        assert_eq!(session.undo_label(), Some("Rename before Morph drag"));

        assert!(session.redo());
        patch(&mut loaded, &before_drag, &session.document).unwrap();
        assert_eq!(session.document, after_drag);
        assert_eq!(loaded.snapshot().unwrap(), after_drag);
        assert!(!session.can_redo());

        // Only the gesture and the earlier rename exist in history, and the
        // rename has survived every intermediate sample.
        assert!(session.undo());
        assert!(session.undo());
        patch(&mut loaded, &after_drag, &session.document).unwrap();
        assert_eq!(session.document, fixture.document);
        assert_eq!(loaded.snapshot().unwrap(), fixture.document);
        assert!(!session.can_undo());
        assert!(!session.is_dirty());
    }

    #[tokio::test]
    async fn mismatched_morph_runtime_rejects_before_node_settings_or_material_mutation() {
        let fixture = MorphFixture::new();
        let before = &fixture.document;
        for mismatch_mesh in [false, true] {
            let mut loaded = crate::scene::workflow::instantiate_document(before, &fixture.base)
                .await
                .unwrap();
            let node = loaded.node("box").unwrap();
            if mismatch_mesh {
                loaded
                    .scene
                    .mesh_mut(node)
                    .unwrap()
                    .init_morph_targets(1, 3);
            } else {
                loaded.scene.set_morph_weights(node, vec![0.9]);
            }
            let original_weights = loaded.scene.morph_weights(node).unwrap().to_vec();
            let mut after = before.clone();
            after.animation.morph_weights.get_mut("box").unwrap()[0] = 0.8;
            after.nodes[0].transform.translation[0] = 7.0;
            after.settings.environment.intensity = 8.0;
            let AssetDocument::Material(MaterialDocument::Physical(material)) =
                after.assets.get_mut("paint").unwrap()
            else {
                unreachable!();
            };
            material.data.parameters.roughness = 0.9;
            assert!(patch(&mut loaded, before, &after).is_err());
            assert_eq!(
                loaded.scene.node(node).unwrap().transform.position,
                Vec3::ZERO
            );
            assert_eq!(
                loaded.scene.environment.intensity,
                before.settings.environment.intensity
            );
            assert_eq!(
                loaded.scene.morph_weights(node),
                Some(original_weights.as_slice())
            );
            assert_eq!(loaded.bindings.animation, before.animation);
            assert_eq!(
                loaded
                    .assets
                    .materials
                    .get(loaded.bindings.assets.materials["paint"])
                    .unwrap()
                    .as_physical()
                    .unwrap()
                    .roughness(),
                0.5
            );
        }
    }
}
