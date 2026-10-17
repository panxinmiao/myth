use super::{EditorApp, TaskResult};
use crate::terrain::{panel::TerrainCommand, workflow};
use myth_terrain::edit::{TerrainEditCandidate, TerrainEditSession};
use std::path::PathBuf;

#[derive(Default)]
pub(super) struct TerrainWorkspace {
    pub edits: Option<TerrainEditSession>,
    pub candidate: Option<TerrainEditCandidate>,
    pub preview: Option<myth_scene_io::LoadedScene>,
    pub document: Option<myth_scene_io::SceneDocument>,
    pub base_revision: u64,
    pub node: String,
    pub requested_target: String,
}
impl EditorApp {
    pub(super) fn import_terrain_source(&mut self, path: PathBuf) {
        self.ui_state.terrain.source_path = path.display().to_string();
        self.ui_state.dock = crate::ui::DockTab::Terrain;
        self.spawn(async move {
            let edits = workflow::load(&path)?;
            Ok(TaskResult::TerrainLoaded(Box::new(edits)))
        });
    }
    pub(super) fn sync_terrain_ui(&mut self) {
        let ui = &mut self.ui_state.terrain;
        ui.loaded = self.terrain.edits.is_some();
        ui.can_undo = self
            .terrain
            .edits
            .as_ref()
            .is_some_and(TerrainEditSession::can_undo);
        ui.can_redo = self
            .terrain
            .edits
            .as_ref()
            .is_some_and(TerrainEditSession::can_redo);
        ui.preview = self.terrain.preview.is_some();
        ui.prototype_slots = self
            .terrain
            .edits
            .as_ref()
            .map(|edits| {
                edits
                    .snapshot()
                    .content_sources
                    .iter()
                    .flat_map(|source| {
                        source
                            .prototypes
                            .iter()
                            .map(|prototype| prototype.binding_slot.clone())
                    })
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect()
            })
            .unwrap_or_default();
    }
    pub(super) fn accept_terrain_preview(&mut self, prepared: workflow::PreparedTerrain) {
        if prepared.base_revision != self.session.revision() {
            self.error = Some(
                "Terrain candidate belongs to an older scene revision; rebuild the preview.".into(),
            );
            return;
        }
        self.ui_state.terrain.status = format!(
            "Preview ready: {} page groups rebuilt, {} reused; {} / {} containers reused.",
            prepared.candidate.report.cooked_rebuilt.len(),
            prepared.candidate.report.cooked_reused.len(),
            prepared.candidate.report.reused_containers,
            prepared.candidate.report.containers
        );
        self.terrain.base_revision = prepared.base_revision;
        self.terrain
            .requested_target
            .clone_from(&self.ui_state.terrain.target_node);
        self.terrain.node = prepared.node;
        self.terrain.candidate = Some(prepared.candidate);
        self.terrain.document = Some(prepared.document);
        self.terrain.preview = Some(prepared.loaded);
        self.ui_state.terrain.pending = true;
        self.sync_terrain_ui();
    }
    pub(super) fn terrain_action(&mut self, command: TerrainCommand) {
        if self.task.is_some()
            || self.preview.is_some()
            || self.modal.is_some()
            || self.review.is_some()
        {
            return;
        }
        match command {
            TerrainCommand::Load => {
                let path = PathBuf::from(&self.ui_state.terrain.source_path);
                self.import_terrain_source(path);
            }
            TerrainCommand::LoadSelected => {
                match workflow::source_for_node(&self.session, &self.ui_state.terrain.target_node) {
                    Ok(path) => self.import_terrain_source(path),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            TerrainCommand::Discard => {
                self.terrain = TerrainWorkspace::default();
                self.ui_state.terrain.pending = false;
                self.ui_state.terrain.status =
                    "Terrain workspace discarded; scene retained.".into();
                self.sync_terrain_ui();
            }
            TerrainCommand::BindingsChanged => {
                self.terrain.preview = None;
                self.terrain.document = None;
                self.ui_state.terrain.pending = true;
                self.ui_state.terrain.status =
                    "Terrain bindings changed. Rebuild the preview before applying.".into();
                self.sync_terrain_ui();
            }
            TerrainCommand::Brush(brush) => {
                if let Some(edits) = &mut self.terrain.edits {
                    match edits.brush(&brush) {
                        Ok(changed) => {
                            if changed {
                                self.terrain.preview = None;
                                self.terrain.document = None;
                                self.ui_state.terrain.pending = true;
                                self.ui_state.terrain.status =
                                    "Source edited. Build a preview to inspect before applying."
                                        .into();
                            }
                        }
                        Err(error) => self.error = Some(error.to_string()),
                    }
                }
                self.sync_terrain_ui();
            }
            TerrainCommand::Undo | TerrainCommand::Redo => {
                if let Some(edits) = &mut self.terrain.edits {
                    let changed = if matches!(command, TerrainCommand::Undo) {
                        edits.undo()
                    } else {
                        edits.redo()
                    };
                    if changed {
                        self.terrain.preview = None;
                        self.terrain.document = None;
                        self.ui_state.terrain.pending = true;
                    }
                }
                self.sync_terrain_ui();
            }
            TerrainCommand::SaveRecovery => {
                let Some(edits) = &self.terrain.edits else {
                    return;
                };
                let snapshot = edits.snapshot().clone();
                let path = PathBuf::from(&self.ui_state.terrain.recovery_path);
                self.spawn(async move {
                    snapshot
                        .save_atomic(&path)
                        .map_err(|error| myth_scene_io::SceneIoError::Invalid(error.to_string()))?;
                    Ok(TaskResult::Notice(format!(
                        "Terrain source and recipes saved to {}",
                        path.display()
                    )))
                });
            }
            TerrainCommand::Preview => {
                let Some(edits) = self.terrain.edits.clone() else {
                    return;
                };
                let session = self.session.clone();
                let previous = self.terrain.candidate.clone();
                let target = self.ui_state.terrain.target_node.clone();
                let bindings = self.ui_state.terrain.content_bindings.clone();
                let directory = if self.ui_state.terrain.output_directory.is_empty() {
                    session.asset_base.join("terrain-candidates")
                } else {
                    PathBuf::from(&self.ui_state.terrain.output_directory)
                };
                self.spawn(async move {
                    Ok(TaskResult::TerrainPrepared(Box::new(
                        workflow::prepare_with_bindings(
                            &session,
                            &edits,
                            &target,
                            &directory,
                            previous.as_ref(),
                            Some(&bindings),
                        )
                        .await?,
                    )))
                });
            }
            TerrainCommand::Apply => {
                if self.ui_state.terrain.target_node != self.terrain.requested_target {
                    self.error = Some(
                        "The terrain target changed after preview; rebuild before applying.".into(),
                    );
                    return;
                }
                if self.terrain.base_revision != self.session.revision() {
                    self.error = Some(
                        "The scene changed after the terrain preview; rebuild before applying."
                            .into(),
                    );
                    return;
                }
                let Some(document) = self.terrain.document.as_ref() else {
                    return;
                };
                let mut session = self.session.clone();
                if let Err(error) =
                    session.apply_document("Apply terrain source transaction", document.clone())
                {
                    self.error = Some(error.to_string());
                    return;
                }
                let Some(loaded) = self.terrain.preview.take() else {
                    return;
                };
                session.selected = Some(self.terrain.node.clone());
                let mut workspace = std::mem::take(&mut self.terrain);
                workspace.document = None;
                self.install_scene(session, loaded, false);
                workspace.base_revision = self.session.revision();
                self.ui_state.terrain.target_node = workspace.node.clone();
                self.ui_state.terrain.bindings_target = Some(workspace.node.clone());
                self.terrain = workspace;
                self.ui_state.terrain.pending = false;
                self.ui_state.terrain.status =
                    "Terrain applied. Scene Undo restores the previous source revision.".into();
                self.sync_terrain_ui();
            }
        }
    }
}
