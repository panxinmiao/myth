//! Native coordination for sequence drafts and isolated timeline audition.

use super::{EditorApp, TaskResult};
use crate::animation::{
    inspection::AnimationInspection,
    preview::PreviewController,
    sequence_panel::{SequenceCommand, SequencePreviewStatus},
};
use crate::scene::workflow;

impl EditorApp {
    pub(super) fn sequence_action(&mut self, command: SequenceCommand) {
        if self.task.is_some()
            || self.modal.is_some()
            || self.review.is_some()
            || self.agent_reviewing()
            || self.viewport.is_dragging()
        {
            return;
        }
        match command {
            SequenceCommand::End => self.stop_viewport_preview(),
            SequenceCommand::Seek { time } => {
                if let Some(loaded) = &mut self.preview {
                    match loaded.scene.seek_sequence(time) {
                        Ok(()) => {
                            self.preview_controller.set_paused(true);
                            self.invalidate_view_history();
                        }
                        Err(error) => self.error = Some(error),
                    }
                }
            }
            SequenceCommand::TogglePlayback => {
                if let Some(loaded) = &mut self.preview {
                    let playing =
                        self.preview_controller.paused() || !loaded.scene.sequence_playing();
                    if playing {
                        if let Some(time) = loaded.scene.sequence_time()
                            && let Some(id) = loaded.scene.active_sequence()
                            && loaded
                                .bindings
                                .animation
                                .sequences
                                .get(id)
                                .is_some_and(|sequence| time >= sequence.duration)
                        {
                            if let Err(error) = loaded.scene.seek_sequence(0.0) {
                                self.error = Some(error);
                                return;
                            }
                        }
                        loaded.scene.set_sequence_playing(true);
                    }
                    self.preview_controller.set_paused(!playing);
                }
            }
            SequenceCommand::Begin {
                sequence,
                time,
                playing,
            } => {
                if self.block_unapplied() {
                    return;
                }
                if self.project_runtime.active() {
                    self.error =
                        Some("Stop the standalone preview before auditioning a sequence.".into());
                    return;
                }
                self.finish_inspector();
                self.end_pose();
                self.stop_viewport_preview();
                self.close_material_preview();
                let document = self.session.document.clone();
                let base = self.session.asset_base.clone();
                self.spawn(async move {
                    let mut loaded = workflow::instantiate_document(&document, &base).await?;
                    AnimationInspection::default()
                        .sample_sequence(&mut loaded, &sequence, time)
                        .map_err(myth_scene_io::SceneIoError::Invalid)?;
                    loaded.scene.set_sequence_playing(true);
                    Ok(TaskResult::Preview {
                        loaded: Box::new(loaded),
                        controller: PreviewController::for_sequence(playing),
                    })
                });
            }
            SequenceCommand::Apply {
                label,
                document,
                expected_revision,
            } => {
                if self.preview.is_some() {
                    return;
                }
                if expected_revision != self.session.revision() {
                    self.error =
                        Some("Scene changed while editing the sequence. Refresh the draft.".into());
                    return;
                }
                let pending: Vec<_> = self
                    .ui_state
                    .pending_panels()
                    .into_iter()
                    .filter(|panel| *panel != "Sequence")
                    .collect();
                if !pending.is_empty() {
                    self.error = Some(format!(
                        "Apply or discard {} changes first.",
                        pending.join(", ")
                    ));
                    return;
                }
                let mut unchanged = (*document).clone();
                unchanged
                    .animation
                    .sequences
                    .clone_from(&self.session.document.animation.sequences);
                unchanged
                    .animation
                    .active_sequence
                    .clone_from(&self.session.document.animation.active_sequence);
                if unchanged != self.session.document {
                    self.error = Some("A sequence draft cannot replace other scene data.".into());
                    return;
                }
                let mut candidate = self.session.clone();
                match candidate.apply_document(&label, *document) {
                    Ok(true) => self.install_candidate(candidate),
                    Ok(false) => (),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
        }
    }

    pub(super) fn refresh_sequence_ui(&mut self) {
        self.ui_state.sequence.revision = self.session.revision();
        self.ui_state.sequence.preview = self.preview.as_ref().and_then(|loaded| {
            let id = loaded.scene.active_sequence()?;
            let sequence = loaded.bindings.animation.sequences.get(id)?;
            Some(SequencePreviewStatus {
                sequence: id.into(),
                time: loaded.scene.sequence_time()?,
                duration: sequence.duration,
                playing: !self.preview_controller.paused() && loaded.scene.sequence_playing(),
            })
        });
    }
}
