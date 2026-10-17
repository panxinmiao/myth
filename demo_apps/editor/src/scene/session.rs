//! CPU-only scene authoring and bounded command history.
//!
//! The document is authoritative. Runtime scenes and the editor camera belong to
//! the application, so simulation or navigation cannot dirty the authored scene.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use myth::prelude::{Camera, Light, Quat, Vec3};
use myth::scene_io::{
    AssetDocument, BackgroundDocument, BehaviorOwner, CameraDocument, GeometryDocument,
    LightDocument, MaterialDocument, MeshDocument, NodeDocument, NodeId, Result, SceneDocument,
    SceneIoError,
};

use super::node_policy::{self, PolicyIndex};

const HISTORY_LIMIT: usize = 64;
static DOCUMENT_REVISION: AtomicU64 = AtomicU64::new(1);

fn next_revision() -> u64 {
    DOCUMENT_REVISION.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddKind {
    Empty,
    Box,
    Sphere,
    Plane,
    Camera,
    DirectionalLight,
    PointLight,
    SpotLight,
    RectAreaLight,
}

impl AddKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Empty => "Empty",
            Self::Box => "Box",
            Self::Sphere => "Sphere",
            Self::Plane => "Plane",
            Self::Camera => "Camera",
            Self::DirectionalLight => "Directional Light",
            Self::PointLight => "Point Light",
            Self::SpotLight => "Spot Light",
            Self::RectAreaLight => "Rectangle Light",
        }
    }
}

#[derive(Debug, Clone)]
struct Snapshot {
    document: SceneDocument,
    selected: Option<NodeId>,
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    label: String,
    snapshot: Snapshot,
}

#[derive(Debug, Clone)]
pub struct EditorSession {
    /// Change through `apply_document`, or between `begin_edit`/`commit_edit`.
    pub document: SceneDocument,
    pub selected: Option<NodeId>,
    pub path: Option<PathBuf>,
    pub asset_base: PathBuf,
    saved_document: Option<SceneDocument>,
    undo: VecDeque<HistoryEntry>,
    redo: Vec<HistoryEntry>,
    edit_start: Option<Snapshot>,
    next_id: u64,
    revision: u64,
}

impl EditorSession {
    /// Create a self-contained starter scene using procedural resource recipes.
    pub fn new(asset_base: PathBuf) -> Result<Self> {
        let mut session = Self::from_document(SceneDocument::new(), asset_base, None)?;
        let cube = session.add(AddKind::Box)?;
        let sphere = session.add(AddKind::Sphere)?;
        let floor = session.add(AddKind::Plane)?;
        session.add(AddKind::Camera)?;
        session.add(AddKind::DirectionalLight)?;
        for node in &mut session.document.nodes {
            if node.id == cube {
                node.transform.translation = [-1.2, 0.5, 0.0];
            } else if node.id == sphere {
                node.transform.translation = [1.2, 0.75, 0.0];
            } else if node.id == floor {
                node.name = Some("Ground".into());
                node.transform.scale = [8.0, 8.0, 1.0];
                // The engine's plane primitive lies in local XY.
                node.transform.rotation =
                    Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2).to_array();
            }
        }
        session.document.settings.environment.ambient = [0.2, 0.22, 0.28];
        session.document.settings.background = BackgroundDocument::Gradient {
            top: [0.065, 0.085, 0.13, 1.0],
            bottom: [0.025, 0.03, 0.045, 1.0],
        };
        session.document.settings.background_uniforms.color_top = [0.065, 0.085, 0.13, 1.0];
        session.document.settings.background_uniforms.color_bottom = [0.025, 0.03, 0.045, 1.0];
        session.document.validate()?;
        session.selected = Some(cube);
        session.undo.clear();
        session.redo.clear();
        Ok(session)
    }

    /// A document opened from a file starts clean; a new unsaved document is dirty.
    pub fn from_document(
        document: SceneDocument,
        asset_base: PathBuf,
        path: Option<PathBuf>,
    ) -> Result<Self> {
        document.validate()?;
        PolicyIndex::new(&document)?;
        let saved_document = path.as_ref().map(|_| document.clone());
        Ok(Self {
            document,
            selected: None,
            path,
            asset_base,
            saved_document,
            undo: VecDeque::new(),
            redo: Vec::new(),
            edit_start: None,
            next_id: 1,
            revision: next_revision(),
        })
    }

    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.saved_document.as_ref() != Some(&self.document)
    }

    /// A process-local identity for the current authored document. Cloned
    /// candidates keep it until edited; Undo/Redo receive fresh identities so
    /// transient key selections cannot accidentally bind to reused indices.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        self.edit_start.is_none() && !self.undo.is_empty()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.edit_start.is_none() && !self.redo.is_empty()
    }

    #[must_use]
    pub fn undo_label(&self) -> Option<&str> {
        self.undo.back().map(|entry| entry.label.as_str())
    }

    #[must_use]
    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|entry| entry.label.as_str())
    }

    /// Recovery cleanup must protect resources still reachable through Undo,
    /// Redo or a pending property edit, as well as the displayed document.
    pub fn recovery_protected_paths(&self) -> Result<Vec<PathBuf>> {
        let documents = std::iter::once(&self.document)
            .chain(self.saved_document.iter())
            .chain(self.undo.iter().map(|entry| &entry.snapshot.document))
            .chain(self.redo.iter().map(|entry| &entry.snapshot.document))
            .chain(self.edit_start.iter().map(|snapshot| &snapshot.document));
        let base = std::path::absolute(&self.asset_base)?;
        let mut paths = BTreeSet::new();
        if let Some(path) = &self.path {
            paths.insert(std::path::absolute(path)?);
            if path.is_file() {
                let file = myth::scene_io::SceneFileDocument::read_from_file(path)?;
                let base = path.parent().unwrap_or(&self.asset_base);
                for source in file.animation_sources().values() {
                    let uri = myth::scene_io::resolve_asset_uri(base, &source.uri)?;
                    if !uri.starts_with("http://") && !uri.starts_with("https://") {
                        paths.insert(PathBuf::from(uri));
                    }
                }
            }
        }
        for document in documents {
            paths.extend(crate::project::terrain_assets::protection_paths(
                document, &base,
            )?);
            let mut uris = BTreeSet::new();
            for asset in document.assets.values() {
                asset.clone().visit_uris_mut(&mut |uri| {
                    uris.insert(uri.clone());
                });
            }
            for uri in uris {
                let source = myth::scene_io::resolve_asset_uri(&base, &uri)?;
                if !source.starts_with("http://") && !source.starts_with("https://") {
                    paths.insert(PathBuf::from(source));
                }
            }
        }
        Ok(paths.into_iter().collect())
    }

    /// Validate before replacing anything; invalid edits leave history untouched.
    pub fn apply_document(&mut self, label: &str, document: SceneDocument) -> Result<bool> {
        self.apply_document_with_unlock(label, document, None)
    }

    fn apply_document_with_unlock(
        &mut self,
        label: &str,
        mut document: SceneDocument,
        unlock: Option<&str>,
    ) -> Result<bool> {
        self.require_idle_edit()?;
        sync_edited_rest_transforms(&self.document, &mut document);
        crate::assets::reimport::prune_missing_imports(&mut document)?;
        node_policy::prune_missing_nodes(&mut document)?;
        document.validate()?;
        node_policy::validate_edit(&self.document, &document, unlock)?;
        if document == self.document {
            return Ok(false);
        }
        let before = self.snapshot();
        self.document = document;
        self.revision = next_revision();
        self.retain_valid_selection();
        self.push_undo(label, before);
        Ok(true)
    }

    /// A selection marker changes no parent, child or runtime component.
    pub fn set_select_as_unit(&mut self, id: &str, value: bool) -> Result<bool> {
        self.require_idle_edit()?;
        let mut document = self.document.clone();
        node_policy::set_select_as_unit(&mut document, id, value)?;
        self.apply_document(
            if value {
                "Select as whole"
            } else {
                "Stop selecting as whole"
            },
            document,
        )
    }

    /// Only this dedicated command can remove an existing authored lock. A
    /// child's own flag cannot override an inherited parent lock.
    pub fn set_node_locked(&mut self, id: &str, value: bool) -> Result<bool> {
        self.require_idle_edit()?;
        PolicyIndex::new(&self.document)?.require_own_lock_edit(id)?;
        let mut document = self.document.clone();
        node_policy::set_locked(&mut document, id, value)?;
        self.apply_document_with_unlock(
            if value {
                "Lock editing"
            } else {
                "Unlock editing"
            },
            document,
            (!value).then_some(id),
        )
    }

    /// Begin a drag or text edit. Intermediate document changes are not commands.
    pub fn begin_edit(&mut self) -> bool {
        if self.edit_start.is_some() {
            return false;
        }
        self.edit_start = Some(self.snapshot());
        true
    }

    /// Apply one validated intermediate value without creating an undo command.
    /// Invalid previews retain the last valid document and the active edit.
    pub fn preview_document(&mut self, mut document: SceneDocument) -> Result<bool> {
        if self.edit_start.is_none() {
            return Err(SceneIoError::Invalid(
                "begin a property edit before applying its preview".into(),
            ));
        }
        sync_edited_rest_transforms(&self.document, &mut document);
        crate::assets::reimport::prune_missing_imports(&mut document)?;
        node_policy::prune_missing_nodes(&mut document)?;
        document.validate()?;
        node_policy::validate_edit(
            &self
                .edit_start
                .as_ref()
                .expect("checked active edit")
                .document,
            &document,
            None,
        )?;
        node_policy::validate_edit(&self.document, &document, None)?;
        if document == self.document {
            return Ok(false);
        }
        self.document = document;
        self.revision = next_revision();
        self.retain_valid_selection();
        Ok(true)
    }

    /// Commit one command, or restore the start state if validation fails.
    pub fn commit_edit(&mut self, label: &str) -> Result<bool> {
        let Some(before) = self.edit_start.take() else {
            return Ok(false);
        };
        sync_edited_rest_transforms(&before.document, &mut self.document);
        if let Err(error) = crate::assets::reimport::prune_missing_imports(&mut self.document)
            .and_then(|()| node_policy::prune_missing_nodes(&mut self.document))
            .and_then(|()| self.document.validate())
            .and_then(|()| node_policy::validate_edit(&before.document, &self.document, None))
        {
            self.restore(before);
            return Err(error);
        }
        self.retain_valid_selection();
        if self.document == before.document {
            return Ok(false);
        }
        self.revision = next_revision();
        self.push_undo(label, before);
        Ok(true)
    }

    pub fn cancel_edit(&mut self) -> bool {
        let Some(before) = self.edit_start.take() else {
            return false;
        };
        let changed = self.document != before.document;
        self.restore(before);
        changed
    }

    pub fn undo(&mut self) -> bool {
        if !self.can_undo() {
            return false;
        }
        let entry = self.undo.pop_back().expect("checked undo history");
        let current = self.snapshot();
        self.restore(entry.snapshot);
        self.redo.push(HistoryEntry {
            label: entry.label,
            snapshot: current,
        });
        true
    }

    pub fn redo(&mut self) -> bool {
        if !self.can_redo() {
            return false;
        }
        let entry = self.redo.pop().expect("checked redo history");
        let current = self.snapshot();
        self.restore(entry.snapshot);
        self.undo.push_back(HistoryEntry {
            label: entry.label,
            snapshot: current,
        });
        true
    }

    /// Call only after the scene file was successfully committed.
    ///
    /// Every history entry is rebased too: undo after Save As must still resolve
    /// the same source files. Staging keeps the session intact if rebasing fails.
    pub fn mark_saved(
        &mut self,
        path: PathBuf,
        rebased_document: SceneDocument,
        asset_base: PathBuf,
    ) -> Result<()> {
        self.require_idle_edit()?;
        rebased_document.validate()?;
        PolicyIndex::new(&rebased_document)?;
        let mut undo = self.undo.clone();
        let mut redo = self.redo.clone();
        if self.asset_base != asset_base {
            for entry in undo.iter_mut().chain(redo.iter_mut()) {
                crate::project::terrain_assets::rebase_metadata(
                    &mut entry.snapshot.document,
                    &self.asset_base,
                    &asset_base,
                )?;
                crate::assets::browser::rebase_sources(
                    &mut entry.snapshot.document,
                    &self.asset_base,
                    &asset_base,
                )?;
                entry
                    .snapshot
                    .document
                    .rebase_assets(&self.asset_base, &asset_base)?;
            }
        }
        self.document = rebased_document.clone();
        self.revision = next_revision();
        self.saved_document = Some(rebased_document);
        self.path = Some(path);
        self.asset_base = asset_base;
        self.undo = undo;
        self.redo = redo;
        self.retain_valid_selection();
        Ok(())
    }

    /// Add a root object. Primitive resources are authored as reproducible recipes.
    pub fn add(&mut self, kind: AddKind) -> Result<NodeId> {
        self.require_idle_edit()?;
        let mut document = self.document.clone();
        let id = self.unique_id();
        let mut node = NodeDocument::new(id.clone());
        node.name = Some(unique_name(&document, kind.label()));
        let geometry = match kind {
            AddKind::Box => Some(GeometryDocument::Box { size: [1.0; 3] }),
            AddKind::Sphere => Some(GeometryDocument::Sphere {
                radius: 0.75,
                width_segments: 32,
                height_segments: 24,
            }),
            AddKind::Plane => Some(GeometryDocument::Plane { size: [1.0; 2] }),
            _ => None,
        };
        if let Some(geometry) = geometry {
            let geometry_id = unique_asset_id(&document, &format!("{id}-geometry"));
            document
                .assets
                .insert(geometry_id.clone(), AssetDocument::Geometry(geometry));
            let material_id = unique_asset_id(&document, &format!("{id}-material"));
            let color = match kind {
                AddKind::Box => [0.22, 0.46, 0.8, 1.0],
                AddKind::Sphere => [0.8, 0.38, 0.17, 1.0],
                _ => [0.3, 0.32, 0.36, 1.0],
            };
            document.assets.insert(
                material_id.clone(),
                AssetDocument::Material(MaterialDocument::physical(color, 0.5, 0.05)),
            );
            node.mesh = Some(MeshDocument::new(geometry_id, material_id));
        }
        match kind {
            AddKind::Camera => {
                node.camera = Some(CameraDocument::from_runtime(&Camera::new_perspective(
                    50.0,
                    16.0 / 9.0,
                    0.1,
                ))?);
                node.transform.translation = [0.0, 2.0, 6.0];
                node.transform.rotation = Quat::from_rotation_x(-0.2).to_array();
                if document.active_camera.is_none() {
                    document.active_camera = Some(id.clone());
                }
            }
            AddKind::DirectionalLight => {
                node.light = Some(LightDocument::from_runtime(&Light::new_directional(
                    Vec3::new(1.0, 0.96, 0.9),
                    3.0,
                ))?);
                node.transform.rotation =
                    (Quat::from_rotation_y(-0.5) * Quat::from_rotation_x(-0.9)).to_array();
            }
            AddKind::PointLight => {
                node.light = Some(LightDocument::from_runtime(&Light::new_point(
                    Vec3::ONE,
                    20.0,
                    12.0,
                ))?);
                node.transform.translation = [0.0, 2.0, 0.0];
            }
            AddKind::SpotLight => {
                node.light = Some(LightDocument::from_runtime(&Light::new_spot(
                    Vec3::ONE,
                    30.0,
                    15.0,
                    20.0_f32.to_radians(),
                    35.0_f32.to_radians(),
                ))?);
                node.transform.translation = [0.0, 3.0, 2.0];
                node.transform.rotation = Quat::from_rotation_x(-0.8).to_array();
            }
            AddKind::RectAreaLight => {
                node.light = Some(LightDocument::from_runtime(&Light::new_rect_area(
                    Vec3::ONE,
                    10.0,
                    2.0,
                    1.0,
                    15.0,
                ))?);
                node.transform.translation = [0.0, 3.0, 2.0];
                node.transform.rotation = Quat::from_rotation_x(-0.8).to_array();
            }
            _ => {}
        }
        document.roots.push(id.clone());
        document.nodes.push(node);
        self.apply_document(&format!("Add {}", kind.label()), document)?;
        self.selected = Some(id.clone());
        Ok(id)
    }

    /// Copy a static subtree with fresh node/behavior IDs and shared assets.
    /// Owned behaviors follow their nodes; references outside the copied subtree
    /// retain their original targets. External behavior references are protected.
    pub fn duplicate_selected(&mut self) -> Result<Option<NodeId>> {
        self.require_idle_edit()?;
        let Some(selected) = self.selected.clone() else {
            return Ok(None);
        };
        self.document.validate()?;
        let subtree = self.subtree(&selected)?;
        self.require_static_subtree(&subtree)?;
        let mapping: BTreeMap<_, _> = subtree
            .iter()
            .map(|old| (old.clone(), self.unique_id()))
            .collect();
        let new_root = mapping[&selected].clone();
        let mut document = self.document.clone();
        for original in &self.document.nodes {
            if !subtree.contains(&original.id) {
                continue;
            }
            let mut copy = original.clone();
            if let Some(terrain) = &mut copy.terrain {
                terrain.instance_id = uuid::Uuid::new_v4().to_string();
            }
            copy.id.clone_from(&mapping[&original.id]);
            copy.children = original
                .children
                .iter()
                .map(|id| mapping[id].clone())
                .collect();
            copy.name = Some(unique_name(
                &document,
                original.name.as_deref().unwrap_or("Object"),
            ));
            document.nodes.push(copy);
        }
        for original in &self.document.behaviors {
            let BehaviorOwner::Node(owner) = &original.owner else {
                continue;
            };
            let Some(new_owner) = mapping.get(owner) else {
                continue;
            };
            let mut copy = original.clone();
            copy.id = uuid::Uuid::new_v4().to_string();
            copy.owner = BehaviorOwner::Node(new_owner.clone());
            for target in copy.node_refs.values_mut() {
                if let Some(mapped) = mapping.get(target) {
                    target.clone_from(mapped);
                }
            }
            document.behaviors.push(copy);
        }
        if let Some(parent) = document
            .nodes
            .iter_mut()
            .find(|node| node.children.contains(&selected))
        {
            let index = parent
                .children
                .iter()
                .position(|id| id == &selected)
                .unwrap();
            parent.children.insert(index + 1, new_root.clone());
        } else {
            let index = document
                .roots
                .iter()
                .position(|id| id == &selected)
                .unwrap();
            document.roots.insert(index + 1, new_root.clone());
        }
        node_policy::copy_flags(&mut document, &mapping)?;
        if let Some(records) = document
            .editor_metadata
            .get_mut(crate::terrain::workflow::TERRAIN_EDIT_METADATA)
            .and_then(serde_json::Value::as_object_mut)
        {
            for (original, copy) in &mapping {
                if let Some(source) = records.get(original).cloned() {
                    records.insert(copy.clone(), source);
                }
            }
        }
        self.apply_document("Duplicate subtree", document)?;
        self.selected = Some(new_root.clone());
        Ok(Some(new_root))
    }

    /// Delete a subtree only if all remaining scene references stay valid.
    /// Assets are deliberately retained for shared references and undo history.
    pub fn delete_selected(&mut self) -> Result<bool> {
        self.require_idle_edit()?;
        let Some(selected) = self.selected.clone() else {
            return Ok(false);
        };
        if crate::assets::characters::usage::scene_characters(&self.document)?
            .iter()
            .any(|instance| instance.root_id == selected)
        {
            let document =
                crate::assets::characters::usage::remove_character(&self.document, &selected)?;
            return self.apply_document("Delete character", document);
        }
        self.document.validate()?;
        let subtree = self.subtree(&selected)?;
        let mut document = self.document.clone();
        // Ownership is explicit. A reference alone never authorizes deleting
        // another node's behavior or a scene-owned behavior.
        document.behaviors.retain(|behavior| !matches!(&behavior.owner, BehaviorOwner::Node(owner) if subtree.contains(owner)));
        document.nodes.retain(|node| !subtree.contains(&node.id));
        document.roots.retain(|id| !subtree.contains(id));
        for node in &mut document.nodes {
            node.children.retain(|id| !subtree.contains(id));
        }
        if document
            .active_camera
            .as_ref()
            .is_some_and(|id| subtree.contains(id))
        {
            document.active_camera = None;
        }
        // Remaining animation/skin/behavior references must still be valid.
        self.apply_document("Delete subtree", document)
    }

    fn require_idle_edit(&self) -> Result<()> {
        if self.edit_start.is_some() {
            return Err(SceneIoError::Invalid(
                "finish or cancel the current property edit first".into(),
            ));
        }
        Ok(())
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            document: self.document.clone(),
            selected: self.selected.clone(),
        }
    }

    fn restore(&mut self, snapshot: Snapshot) {
        self.document = snapshot.document;
        self.revision = next_revision();
        self.selected = snapshot.selected;
        self.retain_valid_selection();
    }

    fn retain_valid_selection(&mut self) {
        if self
            .selected
            .as_ref()
            .is_some_and(|id| !self.document.nodes.iter().any(|node| &node.id == id))
        {
            self.selected = None;
        }
    }

    fn push_undo(&mut self, label: &str, snapshot: Snapshot) {
        if self.undo.len() == HISTORY_LIMIT {
            self.undo.pop_front();
        }
        self.undo.push_back(HistoryEntry {
            label: label.into(),
            snapshot,
        });
        self.redo.clear();
    }

    fn unique_id(&mut self) -> NodeId {
        loop {
            let id = format!("editor-node-{}", self.next_id);
            self.next_id += 1;
            if !self.document.nodes.iter().any(|node| node.id == id) {
                return id;
            }
        }
    }

    fn subtree(&self, root: &str) -> Result<BTreeSet<NodeId>> {
        let index: BTreeMap<_, _> = self
            .document
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();
        if !index.contains_key(root) {
            return Err(SceneIoError::Invalid(format!(
                "selected node '{root}' no longer exists"
            )));
        }
        let mut result = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if result.insert(id.to_owned()) {
                pending.extend(index[id].children.iter().map(String::as_str));
            }
        }
        Ok(result)
    }

    fn require_static_subtree(&self, subtree: &BTreeSet<NodeId>) -> Result<()> {
        let animation = &self.document.animation;
        let animated = animation
            .skins
            .keys()
            .chain(animation.morph_weights.keys())
            .chain(animation.rest_transforms.keys())
            .chain(animation.players.keys())
            .any(|id| subtree.contains(id))
            || animation
                .skeletons
                .values()
                .any(|skeleton| skeleton.bones.iter().any(|id| subtree.contains(id)))
            || animation.players.values().any(|player| {
                player
                    .actions
                    .values()
                    .any(|action| action.targets.iter().any(|id| subtree.contains(id)))
            });
        let behavior_bound = self.document.behaviors.iter().any(|behavior| {
            !matches!(&behavior.owner, BehaviorOwner::Node(owner) if subtree.contains(owner))
                && behavior.node_refs.values().any(|id| subtree.contains(id))
        });
        if animated || behavior_bound {
            return Err(SceneIoError::Unsupported(
                "duplicating a subtree referenced by animation, skinning, Morph or an external \
                 SceneLogic requires explicit reference remapping"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Editing an animated node edits its authored rest pose as well. Preserve
/// explicitly edited rest data, and never treat rename/visibility changes as TRS.
fn sync_edited_rest_transforms(before: &SceneDocument, after: &mut SceneDocument) {
    let old_nodes: BTreeMap<_, _> = before
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    for node in &after.nodes {
        if old_nodes
            .get(node.id.as_str())
            .is_some_and(|old| old.transform != node.transform)
            && let Some(rest) = after.animation.rest_transforms.get_mut(&node.id)
            && before.animation.rest_transforms.get(&node.id) == Some(rest)
        {
            rest.clone_from(&node.transform);
        }
    }
}

fn unique_name(document: &SceneDocument, preferred: &str) -> String {
    let names: BTreeSet<_> = document
        .nodes
        .iter()
        .filter_map(|node| node.name.as_deref())
        .collect();
    if !names.contains(preferred) {
        return preferred.into();
    }
    (2..=names.len() + 2)
        .map(|suffix| format!("{preferred} {suffix}"))
        .find(|candidate| !names.contains(candidate.as_str()))
        .expect("an unused display name")
}

fn unique_asset_id(document: &SceneDocument, preferred: &str) -> String {
    if !document.assets.contains_key(preferred) {
        return preferred.into();
    }
    (2..=document.assets.len() + 2)
        .map(|suffix| format!("{preferred}-{suffix}"))
        .find(|candidate| !document.assets.contains_key(candidate))
        .expect("an unused asset ID")
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "history must restore the exact authored values, without recomputation"
)]
mod tests {
    use super::*;
    use myth::scene_io::{BehaviorDocument, TextureColorSpace, TextureDocument};

    #[test]
    fn document_revisions_reject_stale_key_selections_across_branches_and_undo() {
        let mut session = empty_session();
        let initial = session.revision();
        assert!(
            !session
                .apply_document("No change", session.document.clone())
                .unwrap()
        );
        assert_eq!(session.revision(), initial);
        let mut first = session.clone();
        let mut second = session.clone();
        first.add(AddKind::Empty).unwrap();
        second.add(AddKind::Empty).unwrap();
        assert_ne!(first.revision(), initial);
        assert_ne!(first.revision(), second.revision());
        let edited = first.revision();
        first.undo();
        assert_ne!(first.revision(), initial);
        assert_ne!(first.revision(), edited);
        let undone = first.revision();
        first.redo();
        assert_ne!(first.revision(), undone);
        first.begin_edit();
        let mut document = first.document.clone();
        document.nodes[0].name = Some("Preview".into());
        first.preview_document(document).unwrap();
        let preview = first.revision();
        first.cancel_edit();
        assert_ne!(first.revision(), preview);
    }

    fn empty_session() -> EditorSession {
        EditorSession::from_document(
            SceneDocument::new(),
            PathBuf::from("."),
            Some(PathBuf::from("scene.myth-scene.json")),
        )
        .unwrap()
    }

    #[test]
    fn add_edit_undo_redo_tracks_saved_content_and_selection() {
        let mut session = empty_session();
        assert!(!session.is_dirty());
        let id = session.add(AddKind::Box).unwrap();
        assert!(session.is_dirty());
        assert_eq!(session.selected.as_ref(), Some(&id));
        assert!(session.begin_edit());
        for position in [1.0, 2.0, 3.0] {
            session.document.nodes[0].transform.translation[0] = position;
        }
        assert!(session.commit_edit("Move").unwrap());
        assert_eq!(session.undo_label(), Some("Move"));
        assert!(session.undo());
        assert_eq!(session.document.nodes[0].transform.translation, [0.0; 3]);
        assert!(session.undo());
        assert!(!session.is_dirty());
        assert_eq!(session.selected, None);
        assert!(session.redo());
        assert_eq!(session.selected, Some(id));
        assert!(session.redo());
        assert_eq!(
            session.document.nodes[0].transform.translation,
            [3.0, 0.0, 0.0]
        );
        assert!(session.undo());
        session.add(AddKind::PointLight).unwrap();
        assert!(!session.can_redo());
    }

    #[test]
    fn invalid_edits_and_cancel_do_not_pollute_history() {
        let mut session = empty_session();
        session.add(AddKind::Box).unwrap();
        let before = session.document.clone();
        let mut invalid = before.clone();
        invalid.nodes[0].children.push("missing".into());
        assert!(session.apply_document("Invalid", invalid).is_err());
        assert_eq!(session.document, before);
        assert!(session.begin_edit());
        session.document.nodes[0].transform.rotation = [0.0; 4];
        assert!(session.commit_edit("Invalid rotation").is_err());
        assert_eq!(session.document, before);
        session.begin_edit();
        session.document.nodes[0].visible = false;
        assert!(session.cancel_edit());
        assert_eq!(session.document, before);
        assert!(session.undo());
        assert!(session.document.nodes.is_empty());
    }

    #[test]
    fn repeated_previews_commit_once_and_invalid_preview_retains_last_valid_value() {
        let mut session = empty_session();
        session.add(AddKind::Box).unwrap();
        let initial = session.document.clone();
        assert!(session.preview_document(initial.clone()).is_err());
        assert!(session.begin_edit());
        let mut first = session.document.clone();
        first.nodes[0].transform.translation = [1.0, 0.0, 0.0];
        assert!(session.preview_document(first).unwrap());
        let mut second = session.document.clone();
        second.nodes[0].transform.translation = [2.0, 0.0, 0.0];
        assert!(session.preview_document(second.clone()).unwrap());
        let mut invalid = second.clone();
        invalid.nodes[0].transform.rotation = [0.0; 4];
        assert!(session.preview_document(invalid).is_err());
        assert_eq!(session.document, second);
        assert_eq!(session.undo_label(), Some("Add Box"));
        assert!(session.commit_edit("Move").unwrap());
        assert!(session.undo());
        assert_eq!(session.document, initial);
        assert!(session.undo());
        assert!(session.document.nodes.is_empty());
        assert!(session.redo());
        assert!(session.redo());
        assert_eq!(session.document, second);
    }

    #[test]
    fn authored_transform_edits_update_rest_pose_but_preserve_explicit_rest_edits() {
        let mut session = empty_session();
        let id = session.add(AddKind::Empty).unwrap();
        let mut document = session.document.clone();
        let mut rest = document.nodes[0].transform.clone();
        rest.translation = [0.0, 2.0, 0.0];
        document
            .animation
            .rest_transforms
            .insert(id.clone(), rest.clone());
        session.apply_document("Set rest pose", document).unwrap();
        let mut document = session.document.clone();
        document.nodes[0].name = Some("Renamed".into());
        session.apply_document("Rename", document).unwrap();
        assert_eq!(session.document.animation.rest_transforms[&id], rest);

        let mut document = session.document.clone();
        document.nodes[0].transform.translation = [3.0, 0.0, 0.0];
        session.apply_document("Move", document).unwrap();
        assert_eq!(
            session.document.animation.rest_transforms[&id],
            session.document.nodes[0].transform
        );
        session.undo();
        assert_eq!(session.document.animation.rest_transforms[&id], rest);

        session.begin_edit();
        session.document.nodes[0].transform.translation = [4.0, 0.0, 0.0];
        session.commit_edit("Drag").unwrap();
        assert_eq!(
            session.document.animation.rest_transforms[&id],
            session.document.nodes[0].transform
        );
        let mut document = session.document.clone();
        document.nodes[0].transform.translation = [5.0, 0.0, 0.0];
        document
            .animation
            .rest_transforms
            .get_mut(&id)
            .unwrap()
            .translation = [0.0, 8.0, 0.0];
        session
            .apply_document("Explicit rest pose", document)
            .unwrap();
        assert_eq!(
            session.document.animation.rest_transforms[&id].translation,
            [0.0, 8.0, 0.0]
        );
    }

    #[test]
    fn duplicate_subtree_uses_fresh_ids_and_shares_resources() {
        let mut session = empty_session();
        let root = session.add(AddKind::Empty).unwrap();
        let child = session.add(AddKind::Box).unwrap();
        session.document.nodes[0].children.push(child.clone());
        session.document.roots.retain(|id| id != &child);
        session.selected = Some(root.clone());
        let assets = session.document.assets.clone();
        let new_root = session.duplicate_selected().unwrap().unwrap();
        assert_ne!(new_root, root);
        let copy = session
            .document
            .nodes
            .iter()
            .find(|node| node.id == new_root)
            .unwrap();
        assert_eq!(copy.children.len(), 1);
        assert_ne!(copy.children[0], child);
        let child_copy = session
            .document
            .nodes
            .iter()
            .find(|node| node.id == copy.children[0])
            .unwrap();
        let child_original = session
            .document
            .nodes
            .iter()
            .find(|node| node.id == child)
            .unwrap();
        assert_eq!(child_copy.mesh, child_original.mesh);
        assert_ne!(child_copy.name, child_original.name);
        assert_eq!(session.document.assets, assets);
        session.document.validate().unwrap();
        assert!(session.undo());
        assert_eq!(session.document.nodes.len(), 2);
        assert_eq!(session.selected, Some(root));
    }

    #[test]
    #[allow(
        clippy::default_trait_access,
        reason = "construct the public JSON payload type without a direct serde_json dependency"
    )]
    fn behavior_references_block_delete_and_duplicate_without_partial_changes() {
        let mut session = empty_session();
        let id = session.add(AddKind::Empty).unwrap();
        session.document.behaviors.push(BehaviorDocument {
            id: uuid::Uuid::new_v4().to_string(),
            owner: BehaviorOwner::Scene,
            enabled: true,
            phase: myth_scene_io::BehaviorPhase::BeforeAnimation,
            type_id: "test.follow".into(),
            version: 1,
            params: Default::default(),
            state: None,
            node_refs: BTreeMap::from([("target".into(), id)]),
            asset_refs: BTreeMap::new(),
        });
        session.document.validate().unwrap();
        let before = session.document.clone();
        assert!(session.delete_selected().is_err());
        assert!(session.duplicate_selected().is_err());
        assert_eq!(session.document, before);
        assert_eq!(session.undo_label(), Some("Add Empty"));
    }

    #[test]
    fn copying_owned_behaviors_remaps_internal_nodes_and_retains_external_assets_and_nodes() {
        let mut session = empty_session();
        let root = session.add(AddKind::Empty).unwrap();
        let child = session.add(AddKind::Empty).unwrap();
        let outside = session.add(AddKind::Box).unwrap();
        session.document.roots.retain(|id| id != &child);
        session
            .document
            .nodes
            .iter_mut()
            .find(|node| node.id == root)
            .unwrap()
            .children
            .push(child.clone());
        let mut behavior =
            BehaviorDocument::new("project.follow", 1, serde_json::json!({"speed": 2.0}));
        behavior.owner = BehaviorOwner::Node(root.clone());
        behavior.phase = myth_scene_io::BehaviorPhase::AfterAnimation;
        let geometry = session
            .document
            .nodes
            .iter()
            .find(|node| node.id == outside)
            .unwrap()
            .mesh
            .as_ref()
            .unwrap()
            .geometry
            .clone();
        behavior.asset_refs.insert(
            "geometry".into(),
            myth_scene_io::BehaviorAssetReference {
                asset: geometry,
                kind: myth_scene_io::BehaviorAssetKind::Geometry,
            },
        );
        behavior.node_refs = [("child".into(), child.clone()), ("outside".into(), outside)].into();
        session.document.behaviors.push(behavior.clone());
        session.selected = Some(root.clone());
        let before = session.document.clone();
        let copied_root = session.duplicate_selected().unwrap().unwrap();
        let copied = session.document.behaviors.last().unwrap();
        let copied_child = &session
            .document
            .nodes
            .iter()
            .find(|node| node.id == copied_root)
            .unwrap()
            .children[0];
        assert_ne!(copied.id, behavior.id);
        assert_eq!(copied.owner, BehaviorOwner::Node(copied_root));
        assert_eq!(&copied.node_refs["child"], copied_child);
        assert_eq!(copied.node_refs["outside"], behavior.node_refs["outside"]);
        assert_eq!(copied.params, behavior.params);
        assert_eq!(copied.asset_refs, behavior.asset_refs);
        assert_eq!(copied.enabled, behavior.enabled);
        assert_eq!(copied.phase, behavior.phase);
        assert!(session.undo());
        assert_eq!(session.document, before);
        assert!(session.redo());
        assert_eq!(session.document.behaviors.len(), 2);
    }

    #[test]
    fn deleting_owned_subtree_removes_only_owned_behaviors_and_undo_restores_ids() {
        let mut session = empty_session();
        let owner = session.add(AddKind::Empty).unwrap();
        let outside = session.add(AddKind::Empty).unwrap();
        let mut component = BehaviorDocument::new("project.owned", 1, serde_json::json!({}));
        component.owner = BehaviorOwner::Node(owner.clone());
        component.node_refs.insert("target".into(), outside.clone());
        let scene_owned = BehaviorDocument::new("project.scene", 1, serde_json::json!({}));
        session
            .document
            .behaviors
            .extend([component, scene_owned.clone()]);
        session.selected = Some(owner);
        let before = session.document.clone();
        assert!(session.delete_selected().unwrap());
        assert_eq!(session.document.behaviors, vec![scene_owned]);
        assert!(session.document.nodes.iter().any(|node| node.id == outside));
        assert!(session.undo());
        assert_eq!(session.document, before);
    }

    #[test]
    fn external_owned_reference_blocks_subtree_delete_without_removing_its_behaviors() {
        let mut session = empty_session();
        let target = session.add(AddKind::Empty).unwrap();
        let outside = session.add(AddKind::Empty).unwrap();
        let mut behavior = BehaviorDocument::new("project.external", 1, serde_json::json!({}));
        behavior.owner = BehaviorOwner::Node(outside);
        behavior.node_refs.insert("target".into(), target.clone());
        session.document.behaviors.push(behavior);
        session.selected = Some(target);
        let before = session.document.clone();
        assert!(session.delete_selected().is_err());
        assert!(session.duplicate_selected().is_err());
        assert_eq!(session.document, before);
    }

    #[test]
    fn deleting_active_camera_clears_only_camera_reference() {
        let mut session = empty_session();
        session.add(AddKind::Camera).unwrap();
        assert!(session.document.active_camera.is_some());
        session.delete_selected().unwrap();
        assert!(session.document.active_camera.is_none());
        assert!(session.undo());
        assert!(session.document.active_camera.is_some());
    }

    #[test]
    fn starter_scene_needs_no_external_assets_and_has_no_creation_history() {
        let session = EditorSession::new(PathBuf::from(".")).unwrap();
        assert_eq!(session.document.nodes.len(), 5);
        assert!(!session.can_undo());
        assert!(session.is_dirty());
        assert!(session.document.active_camera.is_some());
        for asset in session.document.assets.values() {
            assert!(matches!(
                asset,
                AssetDocument::Geometry(
                    GeometryDocument::Box { .. }
                        | GeometryDocument::Sphere { .. }
                        | GeometryDocument::Plane { .. }
                ) | AssetDocument::Material(MaterialDocument::Physical(_))
            ));
        }
    }

    #[test]
    fn history_is_bounded() {
        let mut session = empty_session();
        let id = session.add(AddKind::Empty).unwrap();
        for index in 0..HISTORY_LIMIT + 8 {
            let mut document = session.document.clone();
            document.nodes[0].name = Some(format!("Name {index}"));
            session.apply_document("Rename", document).unwrap();
        }
        let mut count = 0;
        while session.undo() {
            count += 1;
        }
        assert_eq!(count, HISTORY_LIMIT);
        assert_eq!(session.document.nodes[0].id, id);
    }

    struct TempDirectory(PathBuf);

    impl TempDirectory {
        fn new() -> Self {
            let suffix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "myth-editor-session-{}-{suffix}",
                std::process::id()
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn image_uri(document: &SceneDocument) -> &str {
        match &document.assets["image"] {
            AssetDocument::Texture(TextureDocument::Image { uri, .. }) => uri,
            _ => unreachable!(),
        }
    }

    #[test]
    fn save_as_rebases_both_undo_and_redo_without_dirty_path_drift() {
        let directory = TempDirectory::new();
        let old = directory.0.join("old");
        let new = directory.0.join("new");
        std::fs::create_dir(&old).unwrap();
        std::fs::create_dir(&new).unwrap();
        let mut document = SceneDocument::new();
        document.assets.insert(
            "image".into(),
            AssetDocument::Texture(TextureDocument::Image {
                uri: "textures/check.png".into(),
                color_space: TextureColorSpace::Srgb,
                mipmaps: true,
            }),
        );
        let mut session = EditorSession::from_document(
            document,
            old.clone(),
            Some(old.join("a.myth-scene.json")),
        )
        .unwrap();
        session.add(AddKind::Box).unwrap();
        session.add(AddKind::Sphere).unwrap();
        assert!(session.undo());
        let mut saved = session.document.clone();
        saved.rebase_assets(&old, &new).unwrap();
        session
            .mark_saved(new.join("b.myth-scene.json"), saved, new.clone())
            .unwrap();
        assert!(!session.is_dirty());
        assert_eq!(image_uri(&session.document), "../old/textures/check.png");
        assert!(session.redo());
        assert_eq!(image_uri(&session.document), "../old/textures/check.png");
        assert!(session.is_dirty());
        assert!(session.undo());
        assert!(!session.is_dirty());
        assert!(session.undo());
        assert_eq!(image_uri(&session.document), "../old/textures/check.png");
        assert!(session.redo());
        assert!(!session.is_dirty());
        let saved = session.document.clone();
        session
            .mark_saved(new.join("b.myth-scene.json"), saved, new)
            .unwrap();
        assert_eq!(image_uri(&session.document), "../old/textures/check.png");
    }
}
