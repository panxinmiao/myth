//! Transient material workspace. Drafts remain owned by MaterialUiState; only
//! a dependency-sized sample document crosses into the preview renderer.

use myth_scene_io::{GeometryDocument, SceneDocument};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SampleShape {
    #[default]
    Sphere,
    Cube,
    Plane,
}

#[derive(Clone, Debug, Default)]
pub struct MaterialWorkbenchState {
    pub open: bool,
    pub material: Option<String>,
    pub shape: SampleShape,
    pub scene_environment: bool,
    pub preview: crate::assets::workspace::PreviewState,
    pub document: Option<SceneDocument>,
    pub error: Option<String>,
}

impl MaterialWorkbenchState {
    pub fn open_material(&mut self, id: String) {
        if self.material.as_ref() != Some(&id) {
            self.preview.texture = None;
            self.preview.reset = true;
            self.document = None;
        }
        self.material = Some(id);
        self.open = true;
    }

    pub fn prepare(
        &mut self,
        materials: &super::editor::MaterialUiState,
        document: &SceneDocument,
    ) {
        let result = self
            .material
            .as_deref()
            .ok_or_else(|| "Select a material".to_owned())
            .and_then(|id| {
                materials
                    .preview_document(document, id, self.scene_environment)
                    .map_err(|e| e.to_string())
            })
            .and_then(|mut preview| {
                configure_sample(&mut preview, self.shape, self.scene_environment)?;
                Ok(preview)
            });
        match result {
            Ok(preview) => {
                if self.document.as_ref() != Some(&preview) {
                    self.document = Some(preview);
                }
                self.error = None;
            }
            Err(error) => {
                self.document = None;
                self.preview.requested = false;
                self.preview.texture = None;
                self.error = Some(error);
            }
        }
    }
}

fn configure_sample(
    document: &mut SceneDocument,
    shape: SampleShape,
    scene_environment: bool,
) -> Result<(), String> {
    let sample = document
        .nodes
        .iter_mut()
        .find(|node| node.id == super::library::PREVIEW_SPHERE)
        .ok_or("Preview sample is missing")?;
    let mesh = sample.mesh.as_ref().ok_or("Preview sample has no mesh")?;
    let geometry = match shape {
        SampleShape::Sphere => GeometryDocument::Sphere {
            radius: 1.0,
            width_segments: 96,
            height_segments: 64,
        },
        SampleShape::Cube => GeometryDocument::Box { size: [1.7; 3] },
        SampleShape::Plane => GeometryDocument::Plane { size: [2.0; 2] },
    };
    document.assets.insert(
        mesh.geometry.clone(),
        myth_scene_io::AssetDocument::Geometry(geometry),
    );
    if !scene_environment {
        document.settings.environment.texture = None;
    }
    document.validate().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene_io::{AssetDocument, MaterialDocument, NodeDocument};

    #[test]
    fn studio_without_ibl_does_not_load_scene_environment_but_keeps_material_dependencies() {
        let mut document = SceneDocument::new();
        document.assets.insert(
            "paint".into(),
            AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
        );
        document.assets.insert(
            "sky".into(),
            AssetDocument::Texture(myth_scene_io::TextureDocument::Hdr {
                uri: "missing.hdr".into(),
            }),
        );
        document.settings.environment.texture = Some("sky".into());
        let mut state = MaterialWorkbenchState::default();
        state.open_material("paint".into());
        state.prepare(&super::super::editor::MaterialUiState::default(), &document);
        assert!(!state.document.as_ref().unwrap().assets.contains_key("sky"));
        state.scene_environment = true;
        state.prepare(&super::super::editor::MaterialUiState::default(), &document);
        assert!(state.document.as_ref().unwrap().assets.contains_key("sky"));
        state.scene_environment = false;
        let document =
            super::super::editor::assign_texture(&document, "paint", "map", Some("sky")).unwrap();
        state.prepare(&super::super::editor::MaterialUiState::default(), &document);
        let preview = state.document.as_ref().unwrap();
        assert!(preview.assets.contains_key("sky"));
        assert!(preview.settings.environment.texture.is_none());
    }

    #[test]
    fn all_sample_shapes_exclude_authored_nodes_and_leave_source_unchanged() {
        let mut document = SceneDocument::new();
        document.assets.insert(
            "paint".into(),
            AssetDocument::Material(MaterialDocument::physical([0.4; 4], 0.5, 0.0)),
        );
        document.nodes.push(NodeDocument::new("authored-node"));
        document.roots.push("authored-node".into());
        let before = document.clone();
        let mut state = MaterialWorkbenchState::default();
        state.open_material("paint".into());
        for shape in [SampleShape::Sphere, SampleShape::Cube, SampleShape::Plane] {
            state.shape = shape;
            state.prepare(&super::super::editor::MaterialUiState::default(), &document);
            assert!(state.error.is_none(), "{:?}", state.error);
            let preview = state.document.as_ref().unwrap();
            assert!(preview.nodes.iter().all(|node| node.id != "authored-node"));
            assert!(preview.behaviors.is_empty());
            assert!(preview.animation.players.is_empty());
        }
        assert_eq!(document, before);
        state.material = Some("missing".into());
        state.prepare(&super::super::editor::MaterialUiState::default(), &document);
        assert!(state.document.is_none());
        assert!(state.error.is_some());
    }
}
