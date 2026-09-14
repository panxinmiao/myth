//! Authored camera operations and editor-only camera viewing preferences.

use std::collections::BTreeMap;

use egui::Rect;
use glam::{Affine3A, Mat4, Quat, Vec3};
use myth::prelude::NodeHandle;
use myth::scene_io::{CameraDocument, LoadedScene, NodeId, Result, SceneDocument, SceneIoError};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CameraView {
    #[default]
    Editor,
    ActiveScene,
    Camera(NodeId),
}

/// A viewing preference only; changing it never changes the authored lens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraAspect {
    Viewport,
    #[default]
    Fixed,
}

/// UI metadata from the same runtime cameras used by the viewport. Call after
/// the scene's world-matrix update; invalid cameras are deliberately absent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraUiSnapshot {
    pub active_camera: Option<NodeId>,
    pub aspects: BTreeMap<NodeId, f32>,
}

#[must_use]
pub fn camera_ui_snapshot(loaded: &LoadedScene) -> CameraUiSnapshot {
    let mut snapshot = CameraUiSnapshot::default();
    for (id, &handle) in &loaded.bindings.nodes {
        if valid_camera_world(loaded, handle).is_some() {
            snapshot
                .aspects
                .insert(id.clone(), loaded.scene.cameras[handle].aspect());
            if loaded.scene.active_camera == Some(handle) {
                snapshot.active_camera = Some(id.clone());
            }
        }
    }
    snapshot
}

pub(crate) fn valid_camera_world(loaded: &LoadedScene, handle: NodeHandle) -> Option<Affine3A> {
    CameraDocument::from_runtime(loaded.scene.cameras.get(handle)?).ok()?;
    let world = loaded.scene.world_transform(handle)?;
    let matrix = Mat4::from(world);
    (matrix.is_finite() && matrix.determinant().abs() >= 1.0e-9).then_some(world)
}

/// Fit the authored aspect inside the panel without stretching the image.
#[must_use]
pub fn camera_rect(panel: Rect, aspect: f32) -> Option<Rect> {
    if !panel.is_finite()
        || panel.width() < 1.0
        || panel.height() < 1.0
        || !aspect.is_finite()
        || aspect <= 0.0
    {
        return None;
    }
    let width = panel.width().min(panel.height() * aspect);
    let height = panel.height().min(panel.width() / aspect);
    Some(Rect::from_center_size(
        panel.center(),
        egui::vec2(width, height),
    ))
}

/// Move a camera to the editor's world pose, retaining its lens and references.
/// A parent that would require shear cannot be represented by authored TRS.
pub fn align_camera_to_view(
    document: &SceneDocument,
    node: &str,
    editor_world: Mat4,
) -> Result<SceneDocument> {
    document.validate()?;
    let index = document
        .nodes
        .iter()
        .position(|value| value.id == node)
        .ok_or_else(|| SceneIoError::Invalid("Camera node no longer exists".into()))?;
    if document.nodes[index].camera.is_none() {
        return Err(SceneIoError::Invalid(
            "Selected node is not a camera".into(),
        ));
    }
    let mut parent_world = Mat4::IDENTITY;
    let mut child = node;
    // The validated document has a single parent and no cycles.
    while let Some(parent) = document
        .nodes
        .iter()
        .find(|value| value.children.iter().any(|id| id == child))
    {
        let value = &parent.transform;
        parent_world = Mat4::from_scale_rotation_translation(
            Vec3::from_array(value.scale),
            Quat::from_array(value.rotation),
            Vec3::from_array(value.translation),
        ) * parent_world;
        child = &parent.id;
    }
    if !parent_world.is_finite() || parent_world.determinant().abs() < 1.0e-9 {
        return Err(SceneIoError::Invalid(
            "Camera parent transform is singular".into(),
        ));
    }
    let local = crate::viewport::controller::local_from_world(parent_world.inverse(), editor_world)
        .ok_or_else(|| {
            SceneIoError::Invalid(
                "Aligning this camera would require shear, reflection, or a singular transform"
                    .into(),
            )
        })?;
    let mut candidate = document.clone();
    candidate.nodes[index].transform = local;
    candidate.validate()?;
    Ok(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth::prelude::Camera;
    use myth::scene_io::NodeDocument;

    #[tokio::test]
    async fn snapshot_uses_runtime_active_camera_and_filters_invalid_worlds() {
        let mut document = document();
        let mut other = document.nodes[1].clone();
        other.id = "other".into();
        other.transform.translation = [1.0, 2.0, 3.0];
        document.nodes.push(other);
        document.roots.push("other".into());
        let mut loaded =
            crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
                .await
                .unwrap();
        loaded.scene.update_matrix_world();
        assert_eq!(
            camera_ui_snapshot(&loaded).active_camera.as_deref(),
            Some("camera")
        );
        let other = loaded.node("other").unwrap();
        loaded.scene.active_camera = Some(other);
        loaded.scene.cameras[other].set_aspect(0.5);
        let snapshot = camera_ui_snapshot(&loaded);
        assert_eq!(snapshot.active_camera.as_deref(), Some("other"));
        assert!(snapshot.aspects["other"] > 0.49 && snapshot.aspects["other"] < 0.51);
        loaded.scene.edit_node_transform(other, |value| {
            value.scale = Vec3::ZERO;
        });
        loaded.scene.update_matrix_world();
        let snapshot = camera_ui_snapshot(&loaded);
        assert!(snapshot.active_camera.is_none());
        assert!(!snapshot.aspects.contains_key("other"));
        assert!(snapshot.aspects.contains_key("camera"));
    }

    fn document() -> SceneDocument {
        let mut doc = SceneDocument::default();
        let mut parent = NodeDocument::new("parent");
        parent.transform.translation = [3.0, 1.0, 2.0];
        parent.transform.rotation = Quat::from_rotation_y(0.5).to_array();
        parent.transform.scale = [2.0; 3];
        parent.children.push("camera".into());
        let mut camera = NodeDocument::new("camera");
        camera.camera = Some(
            CameraDocument::from_runtime(&Camera::new_perspective(50.0, 16.0 / 9.0, 0.1)).unwrap(),
        );
        doc.nodes = vec![parent, camera];
        doc.roots = vec!["parent".into()];
        doc.active_camera = Some("camera".into());
        doc
    }

    #[test]
    fn align_resolves_parent_and_preserves_lens_and_original() {
        let original = document();
        let snapshot = original.clone();
        let world =
            Mat4::from_rotation_translation(Quat::from_rotation_x(0.2), Vec3::new(8.0, 3.0, 4.0));
        let edited = align_camera_to_view(&original, "camera", world).unwrap();
        let matrix = |index: usize| {
            let t = &edited.nodes[index].transform;
            Mat4::from_scale_rotation_translation(
                Vec3::from_array(t.scale),
                Quat::from_array(t.rotation),
                Vec3::from_array(t.translation),
            )
        };
        assert!((matrix(0) * matrix(1)).abs_diff_eq(world, 2.0e-5));
        assert_eq!(edited.nodes[1].camera, original.nodes[1].camera);
        assert_eq!(edited.active_camera, original.active_camera);
        assert_eq!(original, snapshot);
    }

    #[test]
    fn align_rejects_non_camera_singular_parent_and_shear() {
        let mut doc = document();
        assert!(align_camera_to_view(&doc, "parent", Mat4::IDENTITY).is_err());
        doc.nodes[0].transform.scale = [0.0; 3];
        assert!(align_camera_to_view(&doc, "camera", Mat4::IDENTITY).is_err());
        doc.nodes[0].transform.scale = [2.0, 1.0, 3.0];
        let before = doc.clone();
        assert!(align_camera_to_view(&doc, "camera", Mat4::IDENTITY).is_err());
        assert_eq!(doc, before);
    }

    #[test]
    fn fixed_aspect_is_centered_in_offset_panel() {
        let panel = Rect::from_min_size(egui::pos2(180.0, 60.0), egui::vec2(800.0, 600.0));
        let landscape = camera_rect(panel, 2.0).unwrap();
        assert_eq!(
            landscape,
            Rect::from_min_max(egui::pos2(180.0, 160.0), egui::pos2(980.0, 560.0))
        );
        let portrait = camera_rect(panel, 0.5).unwrap();
        assert_eq!(portrait.size(), egui::vec2(300.0, 600.0));
        assert_eq!(portrait.center(), panel.center());
        assert!(camera_rect(panel, f32::NAN).is_none());
        assert!(camera_rect(panel, 0.0).is_none());
    }
}
