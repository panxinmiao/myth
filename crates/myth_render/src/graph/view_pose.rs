//! Last-submitted deformation poses, owned by one render view.
//!
//! Current poses come from the published palette. Preparation only
//! packs the attempted frame; successful submission commits exactly the sources
//! that emitted live commands. An abandoned frame cannot advance previous data.
//! Rigid views allocate no pose entries. Vectors and buffers are retained, so
//! a warm animated view neither clones skeleton allocations nor duplicates the
//! legacy Mesh temporal buffers.

use glam::Mat4;
use myth_resources::buffer::{CpuBuffer, CpuBufferStamp};
use myth_resources::uniforms::MorphUniforms;
use myth_resources::{GeometryHandle, MaterialHandle, Mesh};
#[cfg(any(test, feature = "rdg_bench_support"))]
use myth_scene::skeleton::Skeleton;
use myth_scene::{NodeHandle, Scene, SceneFrame, SceneFrameId, SceneMutationCursor, SkeletonKey};
use rustc_hash::FxHashMap;

#[cfg(not(target_arch = "wasm32"))]
use rustc_hash::FxHashSet;
use std::sync::{Arc, Weak};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MorphIdentity {
    mesh: u128,
    geometry: GeometryHandle,
    geometry_version: u32,
    geometry_identity: u64,
    targets: u64,
    vertex_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MorphVersion {
    identity: MorphIdentity,
    material: MaterialHandle,
    weight_stamp: (u64, u64),
}

/// Exact authored weights and source bindings selected for this draw.
#[derive(Debug, Clone)]
pub(crate) struct ExtractedMorph {
    version: MorphVersion,
    writer: Option<Arc<u64>>,
    weights: Option<Arc<[f32]>>,
}

impl ExtractedMorph {
    pub(crate) fn capture(mesh: &Mesh, geometry_version: u32, geometry_identity: u64) -> Self {
        let writer = mesh.morph_weight_writer().cloned();
        Self {
            version: MorphVersion {
                identity: MorphIdentity {
                    mesh: mesh.uuid().as_u128(),
                    geometry: mesh.geometry,
                    geometry_version,
                    geometry_identity,
                    targets: mesh.morph_generation(),
                    vertex_count: mesh.morph_vertex_count(),
                },
                material: mesh.material,
                weight_stamp: (
                    writer.as_deref().copied().unwrap_or(0),
                    mesh.morph_revision(),
                ),
            },
            writer,
            weights: mesh.share_morph_target_influences(),
        }
    }

    pub(crate) fn same_current(&self, other: &Self) -> bool {
        self.version == other.version
    }

    pub(crate) fn matches_geometry(
        &self,
        geometry: GeometryHandle,
        version: u32,
        identity: u64,
    ) -> bool {
        let selected = self.version.identity;
        (
            selected.geometry,
            selected.geometry_version,
            selected.geometry_identity,
        ) == (geometry, version, identity)
    }

    fn weights(&self) -> &[f32] {
        self.weights.as_deref().unwrap_or_default()
    }

    pub(crate) fn fits_target_layout(&self, targets: u32, vertices: u32) -> bool {
        self.weights().is_empty()
            || (self.weights().len() <= targets as usize
                && self.version.identity.vertex_count == vertices)
    }
}

struct MorphPose {
    previous: Vec<f32>,
    submitted: Option<MorphVersion>,
    writer: Weak<u64>,
    last_submission: u64,
    prepared: Option<MorphVersion>,
    packed_reset: bool,
    // Keep the 2 KiB payload out of vacant hash-table buckets. This replaces
    // Mesh's former lazy uniform allocation rather than multiplying it by the
    // table's load-factor slack.
    uniforms: Box<CpuBuffer<MorphUniforms>>,
}

impl MorphPose {
    fn new() -> Self {
        Self {
            previous: Vec::new(),
            submitted: None,
            writer: Weak::new(),
            last_submission: 0,
            prepared: None,
            packed_reset: true,
            uniforms: Box::new(CpuBuffer::new_uniform(Some("ViewMorphPose"))),
        }
    }

    fn prepare(&mut self, current: &ExtractedMorph, reset: bool) {
        let reset = reset
            || self
                .submitted
                .is_none_or(|last| last.identity != current.version.identity);
        if self.prepared != Some(current.version) || self.packed_reset != reset {
            let previous = if reset {
                current.weights()
            } else {
                &self.previous
            };
            Mesh::pack_morph_weights(
                current.version.identity.vertex_count,
                current.weights(),
                previous,
                &mut self.uniforms.write(),
            );
            self.prepared = Some(current.version);
            self.packed_reset = reset;
        }
    }

    fn commit(&mut self, current: &ExtractedMorph, submission: u64) {
        if self.prepared != Some(current.version) {
            return;
        }
        self.last_submission = submission;
        if self.submitted == self.prepared {
            return;
        }
        if self.submitted.map(|v| v.weight_stamp.0) != Some(current.version.weight_stamp.0) {
            self.writer = current
                .writer
                .as_ref()
                .map_or_else(Weak::new, Arc::downgrade);
        }
        self.previous.clear();
        self.previous.extend_from_slice(current.weights());
        self.submitted = self.prepared.take(); // The next pack uses this new previous pose.
    }
}

/// A renderer-owned palette keeps a stable upload buffer between publications.
/// History always compares the identity and revision of the author's pose.
#[derive(Clone, Copy)]
pub(crate) struct CurrentSkin<'a> {
    pub(crate) buffer: &'a CpuBuffer<Vec<Mat4>>,
    source_stamp: CpuBufferStamp,
}

#[cfg(any(test, feature = "rdg_bench_support"))]
impl<'a> From<&'a Skeleton> for CurrentSkin<'a> {
    fn from(skeleton: &'a Skeleton) -> Self {
        Self {
            buffer: &skeleton.joint_matrices,
            source_stamp: skeleton.joint_matrices.stamp(),
        }
    }
}

struct ExtractedSkin {
    buffer: CpuBuffer<Vec<Mat4>>,
    source_stamp: CpuBufferStamp,
    last_seen: SceneFrameId,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct FrozenSkinPose {
    stamp: CpuBufferStamp,
    matrices: Arc<[Mat4]>,
}

/// Immutable palettes selected for one owned snapshot.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Default)]
pub(crate) struct FrozenSkinPoses {
    poses: Option<Arc<FxHashMap<SkeletonKey, FrozenSkinPose>>>,
    membership: Option<(SceneMutationCursor, Arc<FxHashSet<SkeletonKey>>)>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(crate) struct OwnedSkinExtractor {
    selection: Option<(SceneFrameId, u64)>,
    selected: FrozenSkinPoses,
    // Allocates only if another asset selection is captured in the same publication.
    earlier: FxHashMap<SkeletonKey, FrozenSkinPose>,
}

#[cfg(not(target_arch = "wasm32"))]
impl OwnedSkinExtractor {
    pub(crate) fn capture(
        &mut self,
        frame: &SceneFrame<'_>,
        asset_shape: u64,
        keys: impl Iterator<Item = SkeletonKey>,
    ) -> FrozenSkinPoses {
        let selection = (frame.id(), asset_shape);
        if self.selection == Some(selection) {
            return self.selected.clone();
        }
        if self.selection.is_some_and(|(id, _)| id == frame.id()) {
            if let Some(previous) = &self.selected.poses {
                self.earlier
                    .extend(previous.iter().map(|(&key, pose)| (key, pose.clone())));
            }
        } else {
            self.earlier.clear();
        }
        let pool = &frame.scene().skeleton_pool;
        let cursor = frame.mutation_cursor();
        if self
            .selected
            .membership
            .as_ref()
            .is_none_or(|(previous, live)| {
                !cursor.same_skeleton_storage_generation(*previous) || live.len() != pool.len()
            })
        {
            self.selected.membership = Some((cursor, Arc::new(pool.keys().collect())));
        }

        let mut poses = FxHashMap::default();
        for key in keys {
            let std::collections::hash_map::Entry::Vacant(entry) = poses.entry(key) else {
                continue;
            };
            if let Some(pose) = self.earlier.get(&key) {
                entry.insert(pose.clone());
                continue;
            }
            let skeleton = &pool[key];
            let (stamp, matrices) = skeleton.joint_matrices.read_stamped();
            let retained = self
                .selected
                .poses
                .as_ref()
                .and_then(|poses| poses.get(&key));
            let matrices = retained.filter(|pose| pose.stamp == stamp).map_or_else(
                || Arc::from(matrices.as_slice()),
                |pose| Arc::clone(&pose.matrices),
            );
            entry.insert(FrozenSkinPose { stamp, matrices });
        }
        self.selected.poses = (!poses.is_empty()).then(|| Arc::new(poses));
        self.selection = Some(selection);
        self.selected.clone()
    }
}

/// Current joint palettes shared by views of one renderer. A view borrowing
/// these values prevents their replacement until its render attempt finishes.
#[derive(Default)]
pub(crate) struct ExtractedSkinPoses {
    publication: Option<SceneFrameId>,
    skins: FxHashMap<SkeletonKey, ExtractedSkin>,
}

impl ExtractedSkinPoses {
    pub(crate) fn capture(&mut self, frame: &SceneFrame<'_>) {
        let id = frame.id();
        if self.publication == Some(id) {
            return;
        }
        let scene = frame.scene();
        for (_, binding) in &scene.skins {
            let key = binding.skeleton;
            if self
                .skins
                .get(&key)
                .is_some_and(|skin| skin.last_seen == id)
            {
                continue;
            }
            // Extract selects a rigid draw when the bound skeleton disappeared.
            let Some(skeleton) = scene.skeleton_pool.get(key) else {
                continue;
            };
            let (stamp, matrices) = skeleton.joint_matrices.read_stamped();
            self.install_palette(id, key, stamp, matrices.as_slice());
        }
        self.skins.retain(|_, skin| skin.last_seen == id);
        self.publication = Some(id);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn install_frozen(
        &mut self,
        id: SceneFrameId,
        frozen: FrozenSkinPoses,
    ) -> Arc<FxHashSet<SkeletonKey>> {
        if let Some(poses) = frozen.poses {
            for (&key, pose) in poses.iter() {
                self.install_palette(id, key, pose.stamp, &pose.matrices);
            }
            self.skins.retain(|key, _| poses.contains_key(key));
        } else {
            self.skins.clear();
        }
        // Owned snapshots may select a subset of the bindings in this scene.
        // A subsequent borrowed capture still needs to visit the full set.
        self.publication = None;
        frozen.membership.expect("captured skeleton membership").1
    }

    fn install_palette(
        &mut self,
        id: SceneFrameId,
        key: SkeletonKey,
        stamp: CpuBufferStamp,
        matrices: &[Mat4],
    ) {
        self.skins
            .entry(key)
            .and_modify(|skin| {
                if skin.source_stamp != stamp {
                    let mut buffer = skin.buffer.write();
                    buffer.clear();
                    buffer.extend_from_slice(matrices);
                    skin.source_stamp = stamp;
                }
                skin.last_seen = id;
            })
            .or_insert_with(|| ExtractedSkin {
                buffer: CpuBuffer::new(matrices.to_vec(), stamp.usage, Some("ExtractedJoints")),
                source_stamp: stamp,
                last_seen: id,
            });
    }

    pub(crate) fn get(&self, key: SkeletonKey) -> Option<CurrentSkin<'_>> {
        let skin = self.skins.get(&key)?;
        Some(CurrentSkin {
            buffer: &skin.buffer,
            source_stamp: skin.source_stamp,
        })
    }
}

struct SkinPose {
    previous: CpuBuffer<Vec<Mat4>>,
    previous_stamp: Option<CpuBufferStamp>,
    prepared_stamp: Option<CpuBufferStamp>,
    reset: bool,
}

impl SkinPose {
    fn new() -> Self {
        Self {
            previous: CpuBuffer::new_storage(Some("ViewPreviousJoints")),
            previous_stamp: None,
            prepared_stamp: None,
            reset: true,
        }
    }

    fn prepare(&mut self, current: CurrentSkin<'_>, reset: bool) {
        let stamp = current.source_stamp;
        self.reset = reset
            || self
                .previous_stamp
                .is_none_or(|previous| previous.id != stamp.id || previous.size != stamp.size);
        self.prepared_stamp = Some(stamp);
    }

    fn commit(&mut self, current: CurrentSkin<'_>) {
        // Many draws can share these joints. Once this attempted pose has
        // been committed, successive draws do not need to lock its buffer.
        if self.prepared_stamp == self.previous_stamp {
            return;
        }
        let stamp = current.source_stamp;
        if self.prepared_stamp == Some(stamp) {
            self.previous.write().clone_from(&current.buffer.read());
            self.previous_stamp = Some(stamp);
        }
    }
}

/// Borrowed GPU-facing current and previous joint buffers for one view.
#[derive(Clone, Copy)]
pub(crate) struct SkinBuffers<'a> {
    pub(crate) current: &'a CpuBuffer<Vec<Mat4>>,
    pub(crate) previous: &'a CpuBuffer<Vec<Mat4>>,
}

/// Pool against which the keys in one view's skin history were last checked.
#[derive(Default)]
enum SkinMembership {
    #[default]
    Unknown,
    Borrowed(SceneMutationCursor),
    #[cfg(not(target_arch = "wasm32"))]
    Owned(Arc<FxHashSet<SkeletonKey>>),
}

/// Persistent deformation history for a single independently submitted view.
#[derive(Default)]
pub(crate) struct ViewPoseHistory {
    scene_id: Option<u32>,
    reset: bool,
    morphs: FxHashMap<NodeHandle, MorphPose>,
    morph_submissions: u64,
    // Reused during periodic retirement; no entries or allocation in rigid views.
    youngest_by_writer: FxHashMap<usize, u64>,
    skins: FxHashMap<SkeletonKey, SkinPose>,
    skin_membership: SkinMembership,
}

impl ViewPoseHistory {
    /// Opens an attempt without changing any committed pose. `reset` is the
    /// view's effective temporal discontinuity, not a consumed Scene flag.
    pub(crate) fn begin_attempt(&mut self, scene_id: u32, reset: bool) {
        if self.scene_id != Some(scene_id) {
            self.morphs.clear();
            self.skins.clear();
            self.skin_membership = SkinMembership::Unknown;
            self.scene_id = Some(scene_id);
        }
        self.reset = reset;
    }

    pub(crate) fn prepare_morph(&mut self, node: NodeHandle, current: &ExtractedMorph) {
        self.morphs
            .entry(node)
            .or_insert_with(MorphPose::new)
            .prepare(current, self.reset);
    }

    pub(crate) fn morph_buffer(&self, node: NodeHandle) -> Option<&CpuBuffer<MorphUniforms>> {
        self.morphs.get(&node).map(|pose| pose.uniforms.as_ref())
    }

    pub(crate) fn prepare_skin<'a>(
        &mut self,
        key: SkeletonKey,
        current: impl Into<CurrentSkin<'a>>,
    ) {
        let pose = self.skins.entry(key).or_insert_with(|| {
            // An abandoned packet can prepare a key outside the last submitted pool.
            #[cfg(not(target_arch = "wasm32"))]
            if let SkinMembership::Owned(live) = &self.skin_membership
                && !live.contains(&key)
            {
                self.skin_membership = SkinMembership::Unknown;
            }
            SkinPose::new()
        });
        pose.prepare(current.into(), self.reset);
    }

    pub(crate) fn skin_buffers<'a>(
        &'a self,
        key: SkeletonKey,
        current: impl Into<CurrentSkin<'a>>,
    ) -> Option<SkinBuffers<'a>> {
        let pose = self.skins.get(&key)?;
        let current = current.into().buffer;
        Some(SkinBuffers {
            current,
            previous: if pose.reset { current } else { &pose.previous },
        })
    }

    /// Call only for a source represented in successfully submitted commands.
    /// Repeated references to one skeleton are version-deduplicated here.
    pub(crate) fn commit_source(
        &mut self,
        node: NodeHandle,
        morph: Option<&ExtractedMorph>,
        skeleton: Option<(SkeletonKey, CurrentSkin<'_>)>,
    ) {
        if let Some(current) = morph
            && let Some(pose) = self.morphs.get_mut(&node)
        {
            pose.commit(current, self.morph_submissions);
        }
        if let Some((key, skeleton)) = skeleton
            && let Some(pose) = self.skins.get_mut(&key)
        {
            pose.commit(skeleton);
        }
    }

    /// Only a successful view submission can retire old history. Authors keep
    /// culled meshes alive; an independent in-flight snapshot pins its writer too.
    pub(crate) fn finish_morph_submission(&mut self) {
        if self.morphs.is_empty() {
            return;
        }
        self.morph_submissions = self.morph_submissions.wrapping_add(1);
        if !self.morph_submissions.is_multiple_of(64) {
            return;
        }
        self.morphs
            .retain(|_, pose| pose.writer.strong_count() != 0);
        if self.morphs.len() <= 1 {
            return;
        }
        // Moving one Mesh between nodes keeps the writer alive. Only sources
        // submitted at its most recent placement can still describe that writer.
        let age = |pose: &MorphPose| self.morph_submissions.wrapping_sub(pose.last_submission);
        for pose in self.morphs.values() {
            let age = age(pose);
            let youngest = self
                .youngest_by_writer
                .entry(pose.writer.as_ptr().addr())
                .or_insert(age);
            *youngest = (*youngest).min(age);
        }
        if self.youngest_by_writer.len() != self.morphs.len() {
            self.morphs.retain(|_, pose| {
                self.youngest_by_writer[&pose.writer.as_ptr().addr()] == age(pose)
            });
        }
        self.youngest_by_writer.clear();
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn begin_owned_attempt(&mut self, scene_id: u32, reset: bool) {
        self.begin_attempt(scene_id, reset);
        // A frozen packet may prepare historical keys after the live pool removed them.
        if matches!(self.skin_membership, SkinMembership::Borrowed(_)) {
            self.skin_membership = SkinMembership::Unknown;
        }
    }

    /// Release retired palettes only on a successful owned submission.
    /// A packet abandoned during preparation leaves the submitted history intact.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn commit_owned_skeleton_membership(
        &mut self,
        membership: Option<&Arc<FxHashSet<SkeletonKey>>>,
    ) {
        let Some(live) = membership else { return };
        if let SkinMembership::Owned(previous) = &self.skin_membership
            && Arc::ptr_eq(previous, live)
        {
            return;
        }
        self.skins.retain(|key, _| live.contains(key));
        self.skin_membership = SkinMembership::Owned(Arc::clone(live));
    }

    /// Typed additions can only add live keys. Deletions and pool replacements
    /// change its storage generation, independently of visible mesh membership.
    pub(crate) fn retain_borrowed_skeletons(&mut self, scene: &Scene, cursor: SceneMutationCursor) {
        if let SkinMembership::Borrowed(previous) = self.skin_membership
            && previous.same_skeleton_storage_generation(cursor)
        {
            return;
        }
        self.skins.retain(|key, _| scene.skeleton_pool.contains_key(*key));
        self.skin_membership = SkinMembership::Borrowed(cursor);
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use glam::{Affine3A, Vec3};
    use myth_resources::MaterialHandle;
    use slotmap::KeyData;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn camera_packets_freeze_each_selected_skin_once_per_publication() {
        let mut scene = Scene::new();
        let keys = [0, 1, 2].map(|_| {
            let joint = scene.create_node();
            scene.add_skeleton(Skeleton::new(
                "pose",
                vec![joint],
                vec![Affine3A::IDENTITY],
                0,
            ))
        });
        let [a, b, hidden] = keys;
        let frame = scene.publish_frame();
        let initial = Mat4::from_translation(Vec3::X);
        let edited = Mat4::from_translation(Vec3::Y);
        let write = |key: SkeletonKey, pose| {
            frame.scene().skeleton_pool[key].joint_matrices.write()[0] = pose;
        };
        write(a, initial);
        let mut producer = OwnedSkinExtractor::default();
        let first = producer.capture(&frame, 1, [a].into_iter()).poses.unwrap();
        write(a, edited);
        let again = producer
            .capture(
                &frame,
                1,
                std::iter::from_fn(|| panic!("an unchanged selection must not scan bindings")),
            )
            .poses
            .unwrap();
        assert!(Arc::ptr_eq(&first, &again));

        write(b, edited);
        let other = producer.capture(&frame, 2, [b].into_iter()).poses.unwrap();
        assert_eq!(other.keys().copied().collect::<Vec<_>>(), [b]);
        write(b, initial);
        let both = producer
            .capture(&frame, 3, [a, b, a].into_iter())
            .poses
            .unwrap();
        assert_eq!(both.len(), 2);
        assert!(!both.contains_key(&hidden) && !producer.earlier.contains_key(&hidden));
        assert!(Arc::ptr_eq(&first[&a].matrices, &both[&a].matrices));
        assert!(Arc::ptr_eq(&other[&b].matrices, &both[&b].matrices));
        assert_eq!(
            (both[&a].matrices[0], both[&b].matrices[0]),
            (initial, edited)
        );
        drop(frame);

        let frame = scene.publish_frame();
        frame.scene().skeleton_pool[a].joint_matrices.write()[0] = edited;
        let next = producer.capture(&frame, 3, [a, b].into_iter()).poses.unwrap();
        assert_eq!(next[&a].matrices[0], edited);
        assert_eq!(first[&a].matrices[0], initial);
        assert!(producer.earlier.is_empty());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn owned_skin_membership_tracks_raw_same_size_changes_without_visible_draws() {
        let mut scene = Scene::new();
        let bone = scene.create_node();
        let old = scene.add_skeleton(Skeleton::new(
            "membership",
            vec![bone],
            vec![Affine3A::IDENTITY],
            0,
        ));
        let mut extractor = OwnedSkinExtractor::default();
        let initial = extractor.capture(&scene.publish_frame(), 1, std::iter::empty());
        let initial = initial.membership.unwrap().1;
        let unchanged = extractor.capture(&scene.publish_frame(), 1, std::iter::empty());
        assert!(Arc::ptr_eq(&initial, &unchanged.membership.unwrap().1));

        let mut history = ViewPoseHistory::default();
        history.skins.insert(old, SkinPose::new());
        history.commit_owned_skeleton_membership(Some(&initial));
        assert!(history.skins.contains_key(&old));

        let mut borrowed = ViewPoseHistory::default();
        borrowed.begin_attempt(scene.id(), false);
        borrowed.retain_borrowed_skeletons(&scene, scene.render_mutations().cursor);
        borrowed.prepare_skin(old, &scene.skeleton_pool[old]);
        let skeleton = scene.skeleton_pool.remove(old).unwrap();
        let replacement = scene.skeleton_pool.insert(skeleton);
        borrowed.retain_borrowed_skeletons(&scene, scene.render_mutations().cursor);
        assert!(!borrowed.skins.contains_key(&old));
        let changed = extractor.capture(&scene.publish_frame(), 2, std::iter::empty());
        let changed = changed.membership.unwrap().1;
        assert!(initial.contains(&old));
        assert!(!changed.contains(&old));
        assert!(changed.contains(&replacement));

        history.commit_owned_skeleton_membership(Some(&changed));
        assert!(!history.skins.contains_key(&old));

        let cursor = scene.render_mutations().cursor;
        history.begin_attempt(scene.id(), false);
        history.prepare_skin(replacement, &scene.skeleton_pool[replacement]);
        history.retain_borrowed_skeletons(&scene, cursor);

        // The older frozen packet prepares its own key, then never submits.
        history.begin_owned_attempt(scene.id(), false);
        history.prepare_skin(old, &scene.skeleton_pool[replacement]);
        history.retain_borrowed_skeletons(&scene, cursor);
        assert!(!history.skins.contains_key(&old));
        assert!(history.skins.contains_key(&replacement));

        history.commit_owned_skeleton_membership(Some(&changed));
        history.begin_owned_attempt(scene.id(), false);
        history.prepare_skin(old, &scene.skeleton_pool[replacement]);
        history.commit_owned_skeleton_membership(Some(&changed));
        assert!(!history.skins.contains_key(&old));
    }

    fn node() -> NodeHandle {
        NodeHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001))
    }
    fn key() -> SkeletonKey {
        SkeletonKey::from(KeyData::from_ffi(0x0000_0001_0000_0001))
    }
    fn mesh() -> Mesh {
        let mut mesh = Mesh::new(
            GeometryHandle::from(KeyData::from_ffi(1)),
            MaterialHandle::from(KeyData::from_ffi(2)),
        );
        mesh.init_morph_targets(2, 17);
        mesh.set_morph_target_influences(&[1.0, 0.0]);
        mesh
    }
    fn published(mesh: &Mesh) -> ExtractedMorph {
        ExtractedMorph::capture(mesh, 1, 42)
    }
    fn skeleton() -> Skeleton {
        Skeleton::new("Test", vec![node()], vec![Affine3A::IDENTITY], 0)
    }
    fn morph_previous(view: &ViewPoseHistory) -> f32 {
        view.morph_buffer(node()).unwrap().read().prev_weights[0].x
    }

    #[test]
    fn extracted_skin_replacement_resets_history_and_releases_missing_bindings() {
        fn attach(scene: &mut Scene, offset: Vec3) -> (NodeHandle, SkeletonKey) {
            let bone = scene.add_node(myth_scene::Node::new());
            scene
                .edit_node(bone)
                .set_position(offset.x, offset.y, offset.z);
            let model = scene.add_node(myth_scene::Node::new());
            let skin = scene.add_skeleton(Skeleton::new(
                "character",
                vec![bone],
                vec![Affine3A::IDENTITY],
                0,
            ));
            scene.bind_skeleton(model, skin, myth_scene::BindMode::Attached);
            (bone, skin)
        }

        let mut cache = ExtractedSkinPoses::default();
        let mut scene = Scene::new();
        let (bone, key) = attach(&mut scene, Vec3::X);
        cache.capture(&scene.publish_frame());
        let mut history = SkinPose::new();
        let initial = cache.get(key).unwrap();
        assert_eq!(initial.buffer.read()[0], Mat4::from_translation(Vec3::X));
        history.prepare(initial, false);
        history.commit(initial);

        // A prefab reload may replace the palette while preserving the component key.
        scene.skeleton_pool[key] = Skeleton::new(
            "reloaded",
            vec![bone],
            vec![Affine3A::from_translation(Vec3::Y)],
            0,
        );
        cache.capture(&scene.publish_frame());
        let replaced = cache.get(key).unwrap();
        assert_eq!(
            replaced.buffer.read()[0],
            Mat4::from_translation(Vec3::X + Vec3::Y)
        );
        history.prepare(replaced, false);
        assert!(
            history.reset,
            "a replacement skeleton must start at its own pose"
        );
        scene.skeleton_pool.remove(key);
        cache.capture(&scene.publish_frame());
        assert!(cache.get(key).is_none());

        let mut other = Scene::new();
        let (_, other_key) = attach(&mut other, Vec3::Z);
        assert_eq!(key, other_key, "the two scene-local slots must collide");
        cache.capture(&other.publish_frame());
        assert_eq!(
            cache.get(other_key).unwrap().buffer.read()[0],
            Mat4::from_translation(Vec3::Z)
        );
    }

    #[test]
    fn slow_morph_view_keeps_its_own_last_submitted_pose() {
        let mut mesh = mesh();
        let mut fast = ViewPoseHistory::default();
        let mut slow = ViewPoseHistory::default();
        for view in [&mut fast, &mut slow] {
            view.begin_attempt(1, false);
            view.prepare_morph(node(), &published(&mesh));
            view.commit_source(node(), Some(&published(&mesh)), None);
        }
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        fast.prepare_morph(node(), &published(&mesh));
        fast.commit_source(node(), Some(&published(&mesh)), None);
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        fast.prepare_morph(node(), &published(&mesh));
        slow.prepare_morph(node(), &published(&mesh));
        assert_eq!(morph_previous(&fast), 0.5);
        assert_eq!(morph_previous(&slow), 1.0);
        assert!(
            !mesh.morph_uniforms.is_initialized(),
            "normal views must not allocate legacy history"
        );
    }

    #[test]
    fn abandoned_morph_attempt_and_reset_do_not_commit() {
        let mut mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &published(&mesh));
        view.commit_source(node(), Some(&published(&mesh)), None);
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        view.prepare_morph(node(), &published(&mesh));
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        view.prepare_morph(node(), &published(&mesh));
        assert_eq!(morph_previous(&view), 1.0);
        view.begin_attempt(1, true);
        view.prepare_morph(node(), &published(&mesh));
        assert_eq!(morph_previous(&view), 0.25);
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &published(&mesh));
        assert_eq!(morph_previous(&view), 1.0);
    }

    #[test]
    fn target_replacement_and_active_set_transitions_use_exact_view_history() {
        let mut mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &published(&mesh));
        view.commit_source(node(), Some(&published(&mesh)), None);
        mesh.set_morph_target_influences(&[0.0, 0.5]);
        view.prepare_morph(node(), &published(&mesh));
        {
            let packed = view.morph_buffer(node()).unwrap().read();
            assert_eq!(packed.count, 1);
            assert_eq!(packed.indices[0].x, 1);
            assert_eq!(packed.prev_count, 1);
            assert_eq!(packed.prev_indices[0].x, 0);
        }
        view.commit_source(node(), Some(&published(&mesh)), None);
        mesh.set_morph_target_influences(&[0.0, 0.0]);
        view.prepare_morph(node(), &published(&mesh));
        {
            let packed = view.morph_buffer(node()).unwrap().read();
            assert_eq!(packed.count, 0);
            assert_eq!(packed.prev_count, 1);
            assert_eq!(packed.prev_indices[0].x, 1);
        }
        mesh.init_morph_targets(2, 23);
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        view.prepare_morph(node(), &published(&mesh));
        let packed = view.morph_buffer(node()).unwrap().read();
        assert_eq!(packed.vertex_count, 23);
        assert_eq!(packed.prev_count, 1);
        assert_eq!(packed.prev_weights[0].x, 0.25);
    }

    #[test]
    fn drifted_morph_source_cannot_commit_unsubmitted_weights() {
        let mut mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &published(&mesh));
        view.commit_source(node(), Some(&published(&mesh)), None);
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        view.prepare_morph(node(), &published(&mesh));
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        view.commit_source(node(), Some(&published(&mesh)), None);
        view.prepare_morph(node(), &published(&mesh));
        assert_eq!(morph_previous(&view), 1.0);
    }

    #[test]
    fn abandoned_geometry_replacement_preserves_the_submitted_morph_pose() {
        let mut mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        let submitted = published(&mesh);
        mesh.set_morph_target_influence(0, 0.5);
        view.prepare_morph(node(), &submitted);
        view.commit_source(node(), Some(&submitted), None);

        // Same handle and storage version, new geometry allocation. Rendering
        // it must start at its own pose, but preparation alone cannot commit it.
        let replacement = ExtractedMorph::capture(&mesh, 1, 43);
        view.prepare_morph(node(), &replacement);
        assert_eq!(morph_previous(&view), 0.5);
        view.prepare_morph(node(), &published(&mesh));
        let packed = view.morph_buffer(node()).unwrap().read();
        assert_eq!(packed.weights[0].x, 0.5);
        assert_eq!(packed.prev_weights[0].x, 1.0);
    }

    #[test]
    fn independently_edited_mesh_clones_with_the_same_revision_pack_their_own_weights() {
        let mut first = mesh();
        let mut second = first.clone();
        first.set_morph_target_influence(0, 0.25);
        second.set_morph_target_influence(0, 0.75);
        assert_eq!(first.uuid(), second.uuid());
        assert_eq!(first.morph_revision(), second.morph_revision());
        let a = published(&first);
        let b = published(&second);
        assert!(!a.same_current(&b));

        let mut view = ViewPoseHistory::default();
        view.prepare_morph(node(), &a);
        view.commit_source(node(), Some(&a), None);
        view.prepare_morph(node(), &b);
        let packed = view.morph_buffer(node()).unwrap().read();
        assert_eq!(packed.weights[0].x, 0.75);
        assert_eq!(packed.prev_weights[0].x, 0.25);
    }

    #[test]
    fn hidden_morph_survives_retirement_until_its_last_snapshot_is_released() {
        let mut scene = Scene::new();
        let owner = scene.add_mesh(mesh());
        let mut view = ViewPoseHistory::default();
        let original = published(scene.mesh(owner).unwrap());
        view.prepare_morph(owner, &original);
        view.commit_source(owner, Some(&original), None);
        drop(original);

        scene.edit_node(owner).set_visible(false);
        for _ in 0..128 {
            view.finish_morph_submission();
        }
        let mesh = scene.meshes.get_mut(owner).unwrap();
        mesh.set_morph_target_influence(0, 0.25);
        let in_flight = published(mesh);
        scene.remove_node(owner);
        // Ordinary extraction can see the deletion in an attempt that never submits.
        view.retain_borrowed_skeletons(&scene, scene.render_mutations().cursor);
        for _ in 0..64 {
            view.finish_morph_submission();
        }
        view.prepare_morph(owner, &in_flight);
        assert_eq!(
            view.morph_buffer(owner).unwrap().read().prev_weights[0].x,
            1.0
        );

        // Abandon the pending packet. The next successful maintenance sweep
        // can now release the old view buffer and history.
        drop(in_flight);
        assert!(view.morph_buffer(owner).is_some());
        for _ in 0..64 {
            view.finish_morph_submission();
        }
        assert!(view.morph_buffer(owner).is_none());
    }

    #[test]
    fn moving_one_morph_writer_between_nodes_retires_its_old_placements() {
        let mesh = mesh();
        let pose = published(&mesh);
        let mut view = ViewPoseHistory::default();
        for i in 1..=512 {
            let node = NodeHandle::from(KeyData::from_ffi(0x1_0000_0000 | i));
            view.prepare_morph(node, &pose);
            view.commit_source(node, Some(&pose), None);
            view.finish_morph_submission();
            if i % 64 == 0 {
                assert_eq!(view.morphs.len(), 1);
                assert!(view.morph_buffer(node).is_some());
            }
        }
    }

    #[test]
    fn submitting_a_mesh_without_weights_interrupts_its_previous_target_set() {
        let mut source = mesh();
        let mut view = ViewPoseHistory::default();
        let first = published(&source);
        view.prepare_morph(node(), &first);
        view.commit_source(node(), Some(&first), None);
        let base = published(&Mesh::new(source.geometry, source.material));
        view.prepare_morph(node(), &base);
        view.commit_source(node(), Some(&base), None);
        source.set_morph_target_influence(0, 0.25);
        view.prepare_morph(node(), &published(&source));
        assert_eq!(morph_previous(&view), 0.25);
    }

    #[test]
    fn skeleton_history_ignores_simulation_ticks_and_other_views() {
        let skeleton = skeleton();
        let mut fast = ViewPoseHistory::default();
        let mut slow = ViewPoseHistory::default();
        for view in [&mut fast, &mut slow] {
            view.begin_attempt(1, false);
            view.prepare_skin(key(), &skeleton);
            assert_eq!(
                view.skin_buffers(key(), &skeleton).unwrap().previous.id(),
                skeleton.joint_matrices.id()
            );
            view.commit_source(node(), None, Some((key(), (&skeleton).into())));
        }
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        fast.prepare_skin(key(), &skeleton);
        fast.commit_source(node(), None, Some((key(), (&skeleton).into())));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::Y);
        fast.prepare_skin(key(), &skeleton);
        slow.prepare_skin(key(), &skeleton);
        assert_eq!(
            fast.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::from_translation(Vec3::X)
        );
        assert_eq!(
            slow.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );
    }

    #[test]
    fn failed_or_drifted_skeleton_attempt_preserves_previous() {
        let skeleton = skeleton();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &skeleton);
        view.commit_source(node(), None, Some((key(), (&skeleton).into())));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.prepare_skin(key(), &skeleton);
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::Y);
        view.commit_source(node(), None, Some((key(), (&skeleton).into())));
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );
    }

    #[test]
    fn skeleton_reset_is_view_local_and_abandonable() {
        let replacement = skeleton();
        let skeleton = skeleton();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &skeleton);
        view.commit_source(node(), None, Some((key(), (&skeleton).into())));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.begin_attempt(1, true);
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.id(),
            skeleton.joint_matrices.id()
        );
        // Abandon a different source buffer in the same slot, then resume the
        // original character. Only a submission can replace its history.
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &replacement);
        assert_eq!(
            view.skin_buffers(key(), &replacement)
                .unwrap()
                .previous
                .id(),
            replacement.joint_matrices.id()
        );
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );
    }

    #[test]
    fn warm_commits_reuse_storage_and_static_pose_does_not_repack() {
        let mut mesh = mesh();
        let skeleton = skeleton();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &published(&mesh));
        view.prepare_skin(key(), &skeleton);
        view.commit_source(
            node(),
            Some(&published(&mesh)),
            Some((key(), (&skeleton).into())),
        );
        let morph_ptr = view.morphs[&node()].previous.as_ptr();
        let skin_ptr = view.skins[&key()].previous.read().as_ptr();
        for index in 1..100 {
            mesh.set_morph_target_influences(&[1.0 / index as f32, 0.0]);
            skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::splat(index as f32));
            view.prepare_morph(node(), &published(&mesh));
            view.prepare_skin(key(), &skeleton);
            view.commit_source(
                node(),
                Some(&published(&mesh)),
                Some((key(), (&skeleton).into())),
            );
        }
        assert_eq!(view.morphs[&node()].previous.as_ptr(), morph_ptr);
        assert_eq!(view.skins[&key()].previous.read().as_ptr(), skin_ptr);
        view.prepare_morph(node(), &published(&mesh));
        let stamp = view.morph_buffer(node()).unwrap().stamp();
        view.prepare_morph(node(), &published(&mesh));
        assert_eq!(view.morph_buffer(node()).unwrap().stamp(), stamp);
    }

    #[test]
    fn rigid_view_and_scene_switch_do_not_retain_foreign_pose_data() {
        let mut view = ViewPoseHistory::default();
        let mut mesh = mesh();
        let skeleton = skeleton();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &published(&mesh));
        view.prepare_skin(key(), &skeleton);
        view.commit_source(
            node(),
            Some(&published(&mesh)),
            Some((key(), (&skeleton).into())),
        );

        // Keep the same handles and source identities so only the scene switch
        // can discard the previous scene's submitted deformation history.
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.prepare_morph(node(), &published(&mesh));
        view.prepare_skin(key(), &skeleton);
        assert_eq!(morph_previous(&view).to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );

        view.begin_attempt(2, false);
        view.prepare_morph(node(), &published(&mesh));
        view.prepare_skin(key(), &skeleton);
        assert_eq!(morph_previous(&view).to_bits(), 0.25_f32.to_bits());
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::from_translation(Vec3::X)
        );
    }
}
