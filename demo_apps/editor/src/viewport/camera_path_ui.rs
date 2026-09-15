//! Cached trajectory selection. Sampling is revision-driven, outside UI layout.

use super::camera_path::{
    CameraMotionPath, CameraPathAction, build_camera_motion_path, eligible_camera_path_actions,
};
use myth_scene_io::SceneDocument;
use std::sync::Arc;

#[derive(Clone, Debug, Default)]
pub struct CameraPathState {
    pub camera: Option<String>,
    pub action: Option<CameraPathAction>,
    pub actions: Vec<CameraPathAction>,
    pub path: Option<Arc<CameraMotionPath>>,
    pub status: Option<String>,
    stamp: Option<(u64, u32)>,
    sampled_action: Option<CameraPathAction>,
}

impl CameraPathState {
    pub fn refresh(
        &mut self,
        document: &SceneDocument,
        selected: Option<&str>,
        revision: u64,
        scene: u32,
    ) {
        let camera = selected.filter(|id| {
            document
                .nodes
                .iter()
                .any(|node| node.id == *id && node.camera.is_some())
        });
        if self.camera.as_deref() == camera
            && self.stamp == Some((revision, scene))
            && self.sampled_action == self.action
        {
            return;
        }
        if self.camera.as_deref() != camera {
            self.action = None;
        }
        self.camera = camera.map(str::to_owned);
        self.stamp = Some((revision, scene));
        self.path = None;
        self.status = None;
        self.actions.clear();
        if let Some(camera) = camera {
            match eligible_camera_path_actions(document, camera) {
                Ok(actions) => self.actions = actions,
                Err(error) => self.status = Some(error),
            }
            if self
                .action
                .as_ref()
                .is_none_or(|selected| !self.actions.contains(selected))
            {
                self.action = (self.actions.len() == 1).then(|| self.actions[0].clone());
            }
            if let Some(action) = &self.action {
                match build_camera_motion_path(document, camera, std::slice::from_ref(action)) {
                    Ok(path) => self.path = Some(Arc::new(path)),
                    Err(error) => self.status = Some(error),
                }
            }
        } else {
            self.action = None;
        }
        self.sampled_action = self.action.clone();
    }
}

pub fn draw_controls(ui: &mut egui::Ui, state: &mut CameraPathState) {
    ui.strong("Selected camera path");
    if state.camera.is_none() {
        ui.weak("Select a scene camera to inspect its animation path.");
        return;
    }
    let label = state.action.as_ref().map_or_else(
        || "Choose animation…".into(),
        |action| crate::ui::display_name::compact_name(&action.action, 28),
    );
    egui::ComboBox::from_id_salt("camera_path_action")
        .selected_text(label)
        .show_ui(ui, |ui| {
            for action in &state.actions {
                ui.selectable_value(
                    &mut state.action,
                    Some(action.clone()),
                    format!(
                        "{} · {}",
                        crate::ui::display_name::compact_name(&action.player, 20),
                        crate::ui::display_name::compact_name(&action.action, 28)
                    ),
                )
                .on_hover_text(format!(
                    "Player: {}\nAction: {}",
                    action.player, action.action
                ));
            }
        });
    if let Some(error) = &state.status {
        ui.colored_label(egui::Color32::YELLOW, error);
    } else if state.actions.is_empty() {
        ui.weak("No TRS animation targets this camera or its parents.");
    }
    ui.weak("Shows one action at full weight in clip time. Green: start; orange: end. Other actions and SceneLogic are not simulated.");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deselection_and_revision_changes_invalidate_cached_camera_path() {
        let doc = crate::scene::session::EditorSession::new(".".into())
            .unwrap()
            .document;
        let id = doc.active_camera.as_deref().unwrap();
        let mut state = CameraPathState::default();
        state.refresh(&doc, Some(id), 3, 4);
        assert_eq!(state.camera.as_deref(), Some(id));
        assert!(state.actions.is_empty());
        state.action = Some(CameraPathAction {
            player: "missing".into(),
            action: "missing".into(),
        });
        state.refresh(&doc, Some(id), 4, 4);
        assert!(state.action.is_none());
        state.refresh(&doc, None, 4, 4);
        assert!(state.camera.is_none() && state.path.is_none());
    }
}
