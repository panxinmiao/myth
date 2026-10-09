//! Borrowed publication boundaries shared by independent rendering views.

use std::fmt;

use crate::{Scene, SceneMutationBatch, SceneMutationCursor};

/// Identity of one published scene result, independent of simulation time.
///
/// Repeated rendering of the same [`SceneFrame`] keeps its ID. Publishing
/// again creates a new ID even if no render-relevant mutation was recorded:
/// camera, lighting or application state need not change the mutation cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SceneFrameId {
    scene_id: u32,
    publication: u64,
}

impl SceneFrameId {
    #[inline]
    #[must_use]
    pub const fn scene_id(self) -> u32 {
        self.scene_id
    }

    /// Monotonically increasing publication number within this scene.
    #[inline]
    #[must_use]
    pub const fn publication(self) -> u64 {
        self.publication
    }
}

/// A read-only, borrowed scene result shared by zero or more rendering views.
///
/// Created by [`Scene::publish_frame`]. The exclusive borrow prevents authored
/// scene changes while consumers read the publication. It adds no scene or
/// journal snapshot allocation, and multiple consumers see the same mutation
/// frontier regardless of render order. Borrowed references cannot outlive
/// this guard. There is deliberately no mutable accessor or `DerefMut`.
///
/// Publication finishes pending world transforms, joint poses, Morph weights
/// and environment definitions without advancing simulation. State already
/// prepared by `Scene::update` or `Scene::prepare_render` is reused; additional
/// views never evaluate those scene systems again.
///
/// Dropping the publication acknowledges the CPU mutation frontier, not GPU
/// submission or temporal history. View-local previous state advances only
/// when that view submits successfully. Discarding a publication, including
/// during panic unwinding, is safe: a later consumer whose cursor is no longer
/// covered must rebuild from the current scene using
/// [`SceneMutationBatch::covers_cursor`]. No particular renderer owns this
/// acknowledgement.
///
/// This is a synchronous borrowed publication, not a persistent snapshot across
/// simulation ticks. Consumers that skip publications can need a full rebuild;
/// the guard does not retain an unbounded journal for slow or hidden views.
/// GPU resource interior mutability is not a license to change authored scene
/// data, and resource-server lifetime/version checks remain renderer duties.
///
/// ```
/// use myth_scene::Scene;
/// let mut scene = Scene::new();
/// scene.prepare_render();
/// let frame = scene.publish_frame();
/// let first_view_input = frame.scene();
/// let second_view_input = frame.scene();
/// assert!(std::ptr::eq(first_view_input, second_view_input));
/// drop(frame);
/// ```
///
/// Authoring cannot overlap a live publication:
///
/// ```compile_fail
/// use myth_scene::{Node, Scene};
/// let mut scene = Scene::new();
/// let frame = scene.publish_frame();
/// scene.add_node(Node::new());
/// let _ = frame.scene();
/// ```
///
/// Nor can a scene reference escape the publication's acknowledgement boundary:
///
/// ```compile_fail
/// use myth_scene::Scene;
/// let mut scene = Scene::new();
/// let frame = scene.publish_frame();
/// let borrowed_scene = frame.scene();
/// drop(frame);
/// let _ = borrowed_scene.id();
/// ```
#[must_use = "retain the publication while rendering its views"]
pub struct SceneFrame<'a> {
    scene: &'a mut Scene,
    id: SceneFrameId,
    cursor: SceneMutationCursor,
}

impl<'a> SceneFrame<'a> {
    pub(crate) fn new(scene: &'a mut Scene, publication: u64) -> Self {
        let id = SceneFrameId {
            scene_id: scene.id(),
            publication,
        };
        let cursor = scene.render_mutations().cursor;
        Self { scene, id, cursor }
    }

    #[inline]
    #[must_use]
    pub const fn id(&self) -> SceneFrameId {
        self.id
    }

    /// The already-evaluated scene; reading it never advances simulation.
    #[inline]
    #[must_use]
    pub fn scene(&self) -> &Scene {
        self.scene
    }

    /// The same borrowed mutation batch for every consumer of this frame.
    #[inline]
    #[must_use]
    pub fn mutations(&self) -> SceneMutationBatch<'_> {
        self.scene.render_mutations()
    }

    #[inline]
    #[must_use]
    pub const fn mutation_cursor(&self) -> SceneMutationCursor {
        self.cursor
    }
}

impl fmt::Debug for SceneFrame<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SceneFrame")
            .field("id", &self.id)
            .field("cursor", &self.cursor)
            .finish_non_exhaustive()
    }
}

impl Drop for SceneFrame<'_> {
    fn drop(&mut self) {
        // No consumer can author or acknowledge through the guard; the cursor
        // therefore still identifies precisely the CPU publication released.
        let acknowledged = self.scene.acknowledge_render_mutations(self.cursor);
        debug_assert!(acknowledged, "published scene cursor must remain valid");
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    };

    use glam::Vec3;
    use myth_resources::Input;

    use crate::{Node, Scene, SceneMutationFlags};

    #[test]
    fn publication_flushes_once_and_all_views_borrow_the_same_scene() {
        let mut scene = Scene::new();
        let parent = scene.add_node(Node::new());
        let child = scene.add_to_parent(Node::new(), parent);
        let calls = Arc::new(AtomicU32::new(0));
        let callback_calls = Arc::clone(&calls);
        scene.on_update(move |_, _, _| {
            callback_calls.fetch_add(1, Ordering::Relaxed);
        });
        scene.edit_node(parent).set_position(3.0, 0.0, 0.0);
        scene.edit_node(child).set_position(0.0, 2.0, 0.0);

        let frame = scene.publish_frame();
        let first_view = frame.scene();
        let second_view = frame.scene();
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(first_view.last_transform_update_stats().visited_nodes, 2);
        assert_eq!(
            Vec3::from(second_view.world_transform(child).unwrap().translation),
            Vec3::new(3.0, 2.0, 0.0)
        );
        assert_eq!(frame.mutations().cursor, frame.mutation_cursor());
        drop(frame);

        // Simulation remains an explicit, separate caller action.
        scene.update(&Input::default(), 0.0);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn mutations_remain_visible_to_every_consumer_until_publication_release() {
        let mut scene = Scene::new();
        let node = scene.add_node(Node::new());
        drop(scene.publish_frame());
        scene.edit_node(node).set_position(5.0, 0.0, 0.0);

        let frame = scene.publish_frame();
        let first_batch = frame.mutations();
        let second_batch = frame.mutations();
        assert_eq!(first_batch.entries.len(), 1);
        assert!(
            first_batch.entries[0]
                .flags
                .contains(SceneMutationFlags::TRANSFORM)
        );
        assert_eq!(first_batch.entries[0].node, node);
        assert_eq!(first_batch.cursor, second_batch.cursor);
        assert!(std::ptr::eq(first_batch.entries, second_batch.entries));
        assert_eq!(
            frame
                .scene()
                .render_mutation_journal_stats()
                .pending_entries,
            1
        );
        drop(frame);

        assert_eq!(scene.render_mutation_journal_stats().pending_entries, 0);
        assert!(!scene.render_mutations().requires_full_rebuild);
    }

    #[test]
    fn skipped_publication_fails_closed_for_a_slow_consumer() {
        let mut scene = Scene::new();
        let node = scene.add_node(Node::new());
        let old_cursor = {
            let frame = scene.publish_frame();
            frame.mutation_cursor()
        };
        scene.edit_node(node).set_position(1.0, 0.0, 0.0);
        let advanced_cursor = {
            let frame = scene.publish_frame();
            assert!(frame.mutations().covers_cursor(old_cursor));
            // Deliberately no GPU work and no renderer acknowledgement.
            frame.mutation_cursor()
        };
        scene.edit_node(node).set_position(2.0, 0.0, 0.0);
        let frame = scene.publish_frame();
        assert!(!frame.mutations().covers_cursor(old_cursor));
        assert!(frame.mutations().covers_cursor(advanced_cursor));
    }

    #[test]
    fn publication_identity_is_distinct_from_mutation_and_scene_identity() {
        let mut scene = Scene::new();
        let (first_id, first_cursor) = {
            let frame = scene.publish_frame();
            (frame.id(), frame.mutation_cursor())
        };
        let frame = scene.publish_frame();
        assert_eq!(frame.mutation_cursor(), first_cursor);
        assert_eq!(frame.id().scene_id(), first_id.scene_id());
        assert_eq!(frame.id().publication(), first_id.publication() + 1);
        let mut other_scene = Scene::new();
        let other_frame = other_scene.publish_frame();
        assert_ne!(frame.id().scene_id(), other_frame.id().scene_id());
    }

    #[test]
    fn clean_publication_does_not_traverse_nodes_or_grow_retained_storage() {
        let mut scene = Scene::new();
        for _ in 0..128 {
            scene.add_node(Node::new());
        }
        drop(scene.publish_frame());
        let journal_bytes = scene
            .render_mutation_journal_stats()
            .estimated_retained_bytes;
        let cursor = scene.render_mutations().cursor;
        let retained_transform_bytes = scene.last_transform_update_stats().retained_bytes;
        for _ in 0..120 {
            let frame = scene.publish_frame();
            assert!(frame.mutations().entries.is_empty());
            assert!(!frame.mutations().requires_full_rebuild);
            let stats = frame.scene().last_transform_update_stats();
            assert_eq!(stats.visited_nodes, 0);
            assert_eq!(stats.updated_world_matrices, 0);
            assert_eq!(stats.retained_bytes, retained_transform_bytes);
            let journal = frame.scene().render_mutation_journal_stats();
            assert_eq!(journal.pending_entries, 0);
            assert_eq!(journal.estimated_retained_bytes, journal_bytes);
            assert_eq!(frame.mutation_cursor(), cursor);
        }
    }

    #[test]
    fn consumer_panic_releases_cpu_frontier_without_committing_gpu_history() {
        let mut scene = Scene::new();
        let node = scene.add_node(Node::new());
        drop(scene.publish_frame());
        scene.edit_node(node).set_position(1.0, 0.0, 0.0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let frame = scene.publish_frame();
            assert_eq!(frame.mutations().entries.len(), 1);
            panic!("simulated view preparation failure");
        }));
        assert!(result.is_err());
        assert!(scene.render_mutations().entries.is_empty());
        scene.edit_node(node).set_position(2.0, 0.0, 0.0);
        assert_eq!(scene.publish_frame().mutations().entries.len(), 1);
    }
}
