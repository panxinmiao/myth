//! Complete static geometry bounds for shot inspection. The general scene
//! subtree query deliberately tolerates missing render data and approximates
//! skinning; photography must not present those results as a verified fit.

use std::collections::HashMap;

use glam::Vec3;
use myth::scene::GeometryQuery;
use myth_scene_io::{LoadedScene, SceneDocument};

use super::framing::WorldBounds;

/// Inspect the caller's already prepared runtime pose. Static imported/native
/// geometry is supported. Reject a whole subject if any visible renderable has
/// unsupported deformation or unavailable bounds, rather than omit its extent.
/// Visibility matches Myth's per-node flags and never hides descendants.
pub fn subject_bounds(
    document: &SceneDocument,
    loaded: &LoadedScene,
    subject_id: &str,
) -> Result<WorldBounds, String> {
    document.validate().map_err(|error| error.to_string())?;
    let nodes: HashMap<_, _> = document
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    if !nodes.contains_key(subject_id) {
        return Err(format!("subject node '{subject_id}' does not exist"));
    }
    let mut pending = vec![subject_id];
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    while let Some(id) = pending.pop() {
        let node = nodes[id];
        pending.extend(node.children.iter().map(String::as_str));
        let handle = loaded
            .node(id)
            .ok_or_else(|| format!("subject node '{id}' is not loaded"))?;
        let runtime = loaded
            .scene
            .node(handle)
            .ok_or_else(|| format!("subject node '{id}' has no runtime transform"))?;
        if runtime.visible != node.visible {
            return Err(format!(
                "subject node '{id}' visibility differs from the inspected document"
            ));
        }
        if !runtime.visible {
            continue;
        }
        if node.gaussian.is_some() || loaded.scene.gaussian_instance(handle).is_some() {
            return Err(format!(
                "subject node '{id}' contains Gaussian content; complete Gaussian bounds are not supported by shot inspection"
            ));
        }
        let Some(authored_mesh) = node.mesh.as_ref() else {
            if loaded.scene.mesh(handle).is_some() {
                return Err(format!(
                    "subject node '{id}' has an unexpected runtime mesh"
                ));
            }
            continue;
        };
        let mesh = loaded
            .scene
            .mesh(handle)
            .ok_or_else(|| format!("subject node '{id}' mesh is not loaded"))?;
        if mesh.visible != authored_mesh.visible {
            return Err(format!(
                "subject node '{id}' mesh visibility differs from the inspected document"
            ));
        }
        if !mesh.visible {
            continue;
        }
        if document.animation.skins.contains_key(id) || loaded.scene.skins.get(handle).is_some() {
            return Err(format!(
                "subject node '{id}' is skinned; bone positions do not provide complete mesh silhouette bounds"
            ));
        }
        if document.animation.morph_weights.contains_key(id)
            || loaded.scene.morph_weights(handle).is_some()
        {
            return Err(format!(
                "subject node '{id}' uses Morph weights; deformed bounds are not supported by shot inspection"
            ));
        }
        if loaded
            .bindings
            .assets
            .geometries
            .get(&authored_mesh.geometry)
            != Some(&mesh.geometry)
        {
            return Err(format!(
                "subject node '{id}' geometry differs from its document binding"
            ));
        }
        // Pin one CPU allocation for both deformation checks and its bounds;
        // do not mix observations from separate asset-store reads.
        let snapshot = loaded
            .assets
            .get_geometry_snapshot(mesh.geometry)
            .ok_or_else(|| format!("subject node '{id}' geometry bounds are unavailable"))?;
        let geometry = &snapshot.geometry;
        if geometry.morph_target_count() > 0 || !geometry.morph_attributes.is_empty() {
            return Err(format!(
                "subject node '{id}' geometry contains Morph targets; deformed bounds are not supported by shot inspection"
            ));
        }
        let local = geometry.bounding_box;
        if geometry
            .get_attribute("position")
            .is_none_or(|position| position.count == 0)
            || !local.is_finite()
            || !local.min.cmple(local.max).all()
            || local.size().max_element() <= 1e-8
        {
            return Err(format!(
                "subject node '{id}' has invalid or empty geometry bounds"
            ));
        }
        if !runtime.world_matrix().is_finite() {
            return Err(format!("subject node '{id}' world transform is not finite"));
        }
        let world = local.transform(runtime.world_matrix());
        if !world.is_finite() || !world.min.cmple(world.max).all() {
            return Err(format!("subject node '{id}' has invalid world bounds"));
        }
        min = min.min(world.min);
        max = max.max(world.max);
    }
    if !min.is_finite() || !max.is_finite() || (max - min).max_element() <= 1e-8 {
        return Err("subject subtree has no visible measurable geometry".into());
    }
    Ok(WorldBounds {
        min: min.to_array(),
        max: max.to_array(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    use myth::resources::{Attribute, Geometry};
    use myth_scene_io::{
        AssetDocument, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument,
    };

    fn fixture() -> SceneDocument {
        let mut document = SceneDocument::new();
        document.assets.insert(
            "left".into(),
            AssetDocument::Geometry(GeometryDocument::Box { size: [2.0; 3] }),
        );
        document.assets.insert(
            "right".into(),
            AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
        );
        document.assets.insert(
            "grey".into(),
            AssetDocument::Material(MaterialDocument::physical([0.5; 4], 0.8, 0.0)),
        );
        let mut group = NodeDocument::new("group");
        group.visible = false;
        group.children = vec!["left".into(), "right".into()];
        let mut left = NodeDocument::new("left");
        left.transform.translation = [-2.0, 0.0, 0.0];
        left.mesh = Some(MeshDocument::new("left", "grey"));
        let mut right = NodeDocument::new("right");
        right.transform.translation = [2.0, 0.0, 0.0];
        right.mesh = Some(MeshDocument::new("right", "grey"));
        document.nodes = vec![group, left, right];
        document.roots.push("group".into());
        document
    }

    async fn load(document: &SceneDocument) -> LoadedScene {
        crate::scene::workflow::instantiate_document(document, std::path::Path::new("."))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn bounds_follow_runtime_pose_and_node_local_visibility() {
        let document = fixture();
        let mut loaded = load(&document).await;
        let bounds = subject_bounds(&document, &loaded, "group").unwrap();
        assert!(Vec3::from_array(bounds.min).abs_diff_eq(Vec3::new(-3.0, -1.0, -1.0), 1e-6));
        assert!(Vec3::from_array(bounds.max).abs_diff_eq(Vec3::new(2.5, 1.0, 1.0), 1e-6));
        let right = loaded.node("right").unwrap();
        loaded.scene.edit_node_transform(right, |transform| {
            transform.position = Vec3::new(4.0, 2.0, 0.0);
            transform.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
            transform.scale = Vec3::new(2.0, 1.0, 1.0);
        });
        loaded.scene.prepare_render();
        let bounds = subject_bounds(&document, &loaded, "group").unwrap();
        assert!(Vec3::from_array(bounds.max).abs_diff_eq(Vec3::new(4.5, 2.5, 1.0), 1e-5));
        assert_eq!(
            document.nodes[2].transform.translation.map(f32::to_bits),
            [2.0_f32, 0.0, 0.0].map(f32::to_bits)
        );
    }

    #[tokio::test]
    async fn unavailable_or_invalid_child_bounds_never_return_partial_subject_fit() {
        let document = fixture();
        let loaded = load(&document).await;
        let geometry = loaded.bindings.assets.geometries["right"];
        loaded.assets.geometries.remove(geometry);
        assert!(
            subject_bounds(&document, &loaded, "group")
                .unwrap_err()
                .contains("unavailable")
        );
        let loaded = load(&document).await;
        let geometry = loaded.bindings.assets.geometries["right"];
        let mut corrupt = Geometry::new_box(1.0, 1.0, 1.0);
        corrupt.bounding_box.min.x = f32::NAN;
        loaded.assets.geometries.update(geometry, corrupt).unwrap();
        assert!(
            subject_bounds(&document, &loaded, "group")
                .unwrap_err()
                .contains("invalid")
        );
    }

    #[tokio::test]
    async fn detects_latent_morph_targets_without_authored_weights() {
        let document = fixture();
        let loaded = load(&document).await;
        let handle = loaded.bindings.assets.geometries["right"];
        let mut geometry = Geometry::new_box(1.0, 1.0, 1.0);
        geometry.add_morph_attribute(
            "position",
            Attribute::new_planar(&[[0.0_f32; 3]; 24], wgpu::VertexFormat::Float32x3),
        );
        loaded.assets.geometries.update(handle, geometry).unwrap();
        assert!(document.animation.morph_weights.is_empty());
        assert!(
            subject_bounds(&document, &loaded, "group")
                .unwrap_err()
                .contains("Morph targets")
        );
    }

    #[tokio::test]
    async fn mixed_gaussian_subject_is_explicitly_rejected() {
        let mut document = fixture();
        let loaded = load(&document).await;
        document.assets.insert(
            "scan".into(),
            AssetDocument::Gaussian(myth_scene_io::GaussianSourceDocument::Ply {
                uri: "scan.ply".into(),
            }),
        );
        document.nodes[2].gaussian =
            Some(
                myth_scene_io::GaussianDocument::from_runtime(
                    &myth::scene::GaussianInstance::new(
                        myth::resources::GaussianAssetHandle::default(),
                    ),
                    "scan".into(),
                )
                .unwrap(),
            );
        assert!(
            subject_bounds(&document, &loaded, "group")
                .unwrap_err()
                .contains("Gaussian")
        );
    }

    #[tokio::test]
    async fn native_geometry_is_inspected_from_loaded_vertices_without_gpu() {
        let folder =
            std::env::temp_dir().join(format!("myth-shot-bounds-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&folder).unwrap();
        let path = folder.join("box.bin");
        std::fs::write(
            &path,
            myth::assets::native_geometry::encode_geometry(&Geometry::new_box(6.0, 2.0, 4.0))
                .unwrap(),
        )
        .unwrap();
        let mut document = fixture();
        document.assets.insert(
            "right".into(),
            AssetDocument::Geometry(GeometryDocument::Native {
                uri: "box.bin".into(),
                geometry_id: "native-box".into(),
            }),
        );
        let loaded = crate::scene::workflow::instantiate_document(&document, &folder)
            .await
            .unwrap();
        let bounds = subject_bounds(&document, &loaded, "right").unwrap();
        assert!(Vec3::from_array(bounds.min).abs_diff_eq(Vec3::new(-1.0, -1.0, -2.0), 1e-6));
        assert!(Vec3::from_array(bounds.max).abs_diff_eq(Vec3::new(5.0, 1.0, 2.0), 1e-6));
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(folder).unwrap();
    }
}
