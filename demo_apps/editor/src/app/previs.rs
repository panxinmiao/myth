//! Thin desktop coordination for the separate shot workspace.

use std::path::PathBuf;

use tokio::task::JoinHandle;

use super::EditorApp;
use crate::previs::{
    document,
    export::{ExportControl, export_shot},
    panel::PrevisAction,
};

enum JobOutput {
    Still {
        pixels: Vec<u8>,
        size: [usize; 2],
        caption: String,
    },
    Movie(PathBuf),
    Cancelled,
}

struct Job {
    control: ExportControl,
    task: JoinHandle<Result<JobOutput, String>>,
    source_revision: u64,
    total: u32,
    movie: bool,
}

#[derive(Default)]
pub(super) struct PrevisWorkspace {
    job: Option<Job>,
}

impl Drop for PrevisWorkspace {
    fn drop(&mut self) {
        if let Some(job) = &self.job {
            job.control.cancel();
        }
    }
}

impl EditorApp {
    pub(super) fn close_shot_preview(&mut self) {
        if let Some(job) = &self.previs.job
            && !job.movie
        {
            job.control.cancel();
        }
        self.ui_state.previs.preview_active = false;
        self.ui_state.previs.preview_image = None;
        self.ui_state.previs.preview_loading = false;
    }

    pub(super) fn previs_action(&mut self, command: PrevisAction) {
        if matches!(command, PrevisAction::CancelExport | PrevisAction::Restore) {
            if let Some(job) = &self.previs.job
                && (matches!(command, PrevisAction::CancelExport) || !job.movie)
            {
                job.control.cancel();
            }
            if matches!(command, PrevisAction::Restore) {
                self.ui_state.previs.preview_active = false;
                self.ui_state.previs.preview_image = None;
                self.ui_state.previs.preview_loading = false;
                self.ui_state.previs.status = "Shot preview closed.".into();
            }
            return;
        }
        if self.task.is_some()
            || self.modal.is_some()
            || self.review.is_some()
            || self.agent_reviewing()
            || self.preview.is_some()
            || self.viewport.is_dragging()
        {
            return;
        }
        if matches!(
            command,
            PrevisAction::AddProxy(_) | PrevisAction::FrameSubject { .. }
        ) && self.ui_state.previs.has_pending_changes()
        {
            self.error = Some("Save or revert the Shot draft before editing scene objects.".into());
            return;
        }
        // A Shot draft has its own explicit Save/Discard controls. Other panel
        // drafts must be resolved before taking an authored snapshot.
        let pending: Vec<_> = self
            .ui_state
            .pending_panels()
            .into_iter()
            .filter(|name| *name != "Previs")
            .collect();
        if !pending.is_empty() {
            self.error = Some(format!(
                "Apply or discard {} changes first.",
                pending.join(", ")
            ));
            return;
        }
        self.finish_inspector();
        match command {
            PrevisAction::Apply {
                label,
                document,
                expected_metadata,
            } => {
                if self
                    .session
                    .document
                    .editor_metadata
                    .get(document::METADATA_KEY)
                    != expected_metadata.as_ref()
                {
                    self.error = Some("Shots changed while editing; refresh the draft.".into());
                    return;
                }
                let mut structural = (*document).clone();
                structural
                    .editor_metadata
                    .clone_from(&self.session.document.editor_metadata);
                if structural != self.session.document {
                    self.error =
                        Some("Scene changed while editing the shot; refresh the draft.".into());
                    return;
                }
                let result = document::read(&document)
                    .and_then(|shots| document::write(&self.session.document, &shots))
                    .and_then(|candidate| {
                        self.session
                            .apply_document(&label, candidate)
                            .map_err(|error| error.to_string())
                    });
                match result {
                    Ok(_) => {
                        self.loaded
                            .bindings
                            .editor_metadata
                            .clone_from(&self.session.document.editor_metadata);
                        if let Some(pose) = &mut self.pose {
                            pose.loaded
                                .bindings
                                .editor_metadata
                                .clone_from(&self.session.document.editor_metadata);
                        }
                        self.ui_state.record_event(label);
                        self.ui_state.previs.reconcile(&self.session.document);
                        self.ui_state.previs.preview_active = false;
                        self.ui_state.previs.preview_image = None;
                    }
                    Err(error) => self.error = Some(error),
                }
            }
            PrevisAction::AddProxy(kind) => {
                let result =
                    crate::previs::proxies::add_proxy(&self.session.document, kind, [0.0; 3]);
                match result {
                    Ok((document, root)) => {
                        let mut session = self.session.clone();
                        match session.apply_document("Add greybox", document) {
                            Ok(_) => {
                                session.selected = Some(root);
                                self.rebuild(session);
                            }
                            Err(error) => self.error = Some(error.to_string()),
                        }
                    }
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            PrevisAction::FrameSubject {
                camera,
                subject,
                settings,
            } => {
                match crate::previs::framing::frame_subject(
                    &self.session.document,
                    &camera,
                    &subject,
                    &settings,
                ) {
                    Ok((document, _report)) => {
                        let mut session = self.session.clone();
                        match session.apply_document("Frame subject", document) {
                            Ok(_) => self.rebuild(session),
                            Err(error) => self.error = Some(error.to_string()),
                        }
                    }
                    Err(error) => self.error = Some(error),
                }
            }
            PrevisAction::Preview { shot, frame } => {
                if self.previs.job.is_some() {
                    return;
                }
                let control = ExportControl::default();
                let worker_control = control.clone();
                let document = self.session.document.clone();
                let base = self.session.asset_base.clone();
                let revision = self.session.revision();
                self.ui_state.previs.preview_loading = true;
                self.ui_state.previs.status = "Rendering shot frame…".into();
                let task = tokio::task::spawn_blocking(move || {
                    let mut renderer =
                        pollster::block_on(worker_control.renderer(&document, &base, &shot))?;
                    let pixels = renderer.frame(frame, || worker_control.is_cancelled())?;
                    Ok(JobOutput::Still {
                        pixels,
                        size: [shot.width as usize, shot.height as usize],
                        caption: format!(
                            "{} · frame {} · {:.3}s · {} × {} · revision {}",
                            shot.name,
                            frame,
                            shot.time_seconds(frame)?,
                            shot.width,
                            shot.height,
                            revision
                        ),
                    })
                });
                self.previs.job = Some(Job {
                    control,
                    task,
                    source_revision: revision,
                    total: 1,
                    movie: false,
                });
            }
            PrevisAction::Export { shot } => {
                if self.previs.job.is_some() {
                    return;
                }
                let control = ExportControl::default();
                let worker_control = control.clone();
                let document = self.session.document.clone();
                let base = self.session.asset_base.clone();
                let revision = self.session.revision();
                let total = shot.frame_count();
                self.ui_state.previs.export_progress = Some((0, total));
                self.ui_state.previs.status =
                    "Choose a parent folder for the new export package…".into();
                let task = tokio::spawn(async move {
                    let Some(folder) = rfd::AsyncFileDialog::new()
                        .set_title("Export shot — choose parent folder (creates a new package)")
                        .set_directory(&base)
                        .pick_folder()
                        .await
                    else {
                        return Ok(JobOutput::Cancelled);
                    };
                    if worker_control.is_cancelled() {
                        return Ok(JobOutput::Cancelled);
                    }
                    let safe: String = shot
                        .name
                        .chars()
                        .take(48)
                        .map(|ch| {
                            if ch.is_alphanumeric() || ch == '-' {
                                ch
                            } else {
                                '_'
                            }
                        })
                        .collect();
                    let destination = folder
                        .path()
                        .join(format!("shot-{safe}-{}", uuid::Uuid::new_v4().simple()));
                    tokio::task::spawn_blocking(move || {
                        pollster::block_on(export_shot(
                            &document,
                            &base,
                            &shot,
                            &destination,
                            &worker_control,
                        ))?;
                        Ok(JobOutput::Movie(destination))
                    })
                    .await
                    .map_err(|error| error.to_string())?
                });
                self.previs.job = Some(Job {
                    control,
                    task,
                    source_revision: revision,
                    total,
                    movie: true,
                });
            }
            PrevisAction::Restore | PrevisAction::CancelExport => {
                unreachable!("handled cancellation")
            }
        }
    }

    pub(super) fn poll_previs(&mut self) {
        let Some(job) = &self.previs.job else {
            return;
        };
        if job.movie {
            self.ui_state.previs.export_progress = Some((job.control.completed(), job.total));
        }
        if !job.task.is_finished() {
            return;
        }
        let job = self.previs.job.take().expect("finished shot job");
        self.ui_state.previs.preview_loading = false;
        self.ui_state.previs.export_progress = None;
        let result = pollster::block_on(job.task)
            .map_err(|error| error.to_string())
            .and_then(|result| result);
        match result {
            Ok(JobOutput::Movie(path)) => {
                let message = format!(
                    "Exported {} frames from revision {}: {}",
                    job.total,
                    job.source_revision,
                    path.display()
                );
                self.ui_state.previs.status.clone_from(&message);
                self.ui_state.record_event(message);
            }
            _ if job.control.is_cancelled() => {
                self.ui_state.previs.status = "Shot job cancelled; no output published.".into();
            }
            Ok(JobOutput::Still {
                pixels,
                size,
                caption,
            }) => {
                if job.source_revision != self.session.revision() {
                    self.ui_state.previs.status =
                        "Scene changed while rendering. Preview the current shot again.".into();
                    return;
                }
                let image = egui::ColorImage::from_rgba_unmultiplied(size, &pixels);
                self.ui_state.previs.preview_image = Some(self.ui_pass.context().load_texture(
                    "shot-preview",
                    image,
                    egui::TextureOptions::LINEAR,
                ));
                self.ui_state.previs.preview_caption = caption;
                self.ui_state.previs.preview_active = true;
                self.ui_state.previs.status = "Shot frame ready. Authoring scene unchanged.".into();
            }
            Ok(JobOutput::Cancelled) => self.ui_state.previs.status = "Export cancelled.".into(),
            Err(error) => {
                self.ui_state.previs.status = format!("Shot job failed: {error}");
                self.error = Some(error);
            }
        }
    }
}
