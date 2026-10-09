//! Shared animation targets for the timeline, playback dock and key Inspector.
//!
//! A selection is a UI preference. Adopting it never applies or discards a draft.

use myth_scene_io::SceneDocument;

use crate::animation::editor::AnimationUiState;
use crate::animation::keyframes::editor::KeyframeUiState;
use crate::animation::workbench::WorkbenchState;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimationSelection {
    pub player: String,
    pub action: String,
    pub track: Option<usize>,
    pub key: Option<usize>,
}

impl AnimationSelection {
    #[must_use]
    pub fn clip<'a>(&self, document: &'a SceneDocument) -> Option<&'a str> {
        document
            .animation
            .players
            .get(&self.player)?
            .actions
            .get(&self.action)
            .map(|action| action.clip.as_str())
    }

    #[must_use]
    pub fn same_action(&self, other: &Self) -> bool {
        self.player == other.player && self.action == other.action
    }
}

/// Publish one panel's changed selection to all three panels. Call only when a
/// panel selection changes (including initialization), or for an Inspect event.
/// Unapplied clip drafts pause key linking because their key indices can differ
/// from the source timeline. A pending draft also blocks switching actions.
pub fn synchronize(
    requested: &AnimationSelection,
    workbench: &mut WorkbenchState,
    playback: &mut AnimationUiState,
    keyframes: &mut KeyframeUiState,
    document: &SceneDocument,
) -> bool {
    if requested.clip(document).is_none() {
        return false;
    }
    // An Inspector draft can insert, delete or move keys, so its indices no
    // longer identify the source timeline's keys. Freeze linking until Apply
    // or Revert rather than guessing which source key a draft index denotes.
    if keyframes.has_pending_changes() {
        if let Some(previous) = keyframes.selection()
            && !previous.same_action(requested)
        {
            let action_only = AnimationSelection {
                track: None,
                key: None,
                ..previous
            };
            workbench.adopt_selection(&action_only, document);
            playback.adopt_selection(&action_only, document);
        }
        workbench.selection_blocked();
        return false;
    }
    let (blocked, previous) = if playback.can_adopt_selection(requested) {
        (false, None)
    } else {
        (true, playback.selection())
    };
    if blocked {
        if let Some(previous) = previous {
            workbench.adopt_selection(&previous, document);
            playback.adopt_selection(&previous, document);
            keyframes.adopt_selection(&previous, document);
        }
        workbench.selection_blocked();
        return false;
    }
    workbench.adopt_selection(requested, document);
    playback.adopt_selection(requested, document);
    keyframes.adopt_selection(requested, document);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_key_survives_first_inspector_draw_and_tab_changes() {
        let mut document = SceneDocument::new();
        document
            .nodes
            .push(myth_scene_io::NodeDocument::new("camera"));
        document.roots.push("camera".into());
        let document = crate::animation::authoring::create_transform_clip(
            &document,
            "camera",
            crate::animation::authoring::TrsChannels::ALL,
        )
        .unwrap();
        let (action, binding) = document.animation.players["camera"]
            .actions
            .iter()
            .next()
            .unwrap();
        let document = crate::animation::authoring::upsert_key(
            &document,
            &binding.clip,
            2,
            2.0,
            crate::animation::authoring::KeyValue::Vector3([2.0; 3]),
        )
        .unwrap();
        let selected = AnimationSelection {
            player: "camera".into(),
            action: action.clone(),
            track: Some(2),
            key: Some(1),
        };
        let mut workbench = WorkbenchState::default();
        let mut playback = AnimationUiState::default();
        let mut inspector = KeyframeUiState::default();
        assert!(synchronize(
            &selected,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        let context = egui::Context::default();
        for panel in 0..3 {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(950.0, 700.0),
                    )),
                    ..Default::default()
                },
                |ui| match panel {
                    0 => assert!(
                        crate::animation::keyframes::editor::draw(
                            ui,
                            &mut inspector,
                            &document,
                            None,
                            true
                        )
                        .is_empty()
                    ),
                    1 => assert!(
                        crate::animation::editor::draw(
                            ui,
                            &mut playback,
                            &document,
                            None,
                            None,
                            true
                        )
                        .is_empty()
                    ),
                    _ => assert!(
                        crate::animation::workbench::draw(
                            ui,
                            &mut workbench,
                            &document,
                            None,
                            None,
                            true
                        )
                        .is_empty()
                    ),
                },
            );
            assert_eq!(workbench.selection(), Some(selected.clone()));
            assert_eq!(playback.selection(), Some(selected.clone()));
            assert_eq!(inspector.selection(), Some(selected.clone()));
            assert!(!playback.has_pending_changes());
            assert!(!inspector.has_pending_changes());
        }
    }
}
