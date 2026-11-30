use myth_scene::{NodeHandle, Scene, SceneMutationBatch, SceneMutationFlags as Flags};
use rustc_hash::FxHashSet;

/// Paths that can carry a world-transform change to a retained render input.
/// Membership is independent of asset readiness, visibility and the current view.
#[derive(Default)]
pub(super) struct RenderBranches {
    topology: Option<(u32, u64)>,
    consistent: bool,
    nodes: FxHashSet<NodeHandle>,
}

impl RenderBranches {
    pub(super) fn invalidate(&mut self) {
        self.topology = None;
        self.nodes.clear();
    }

    pub(super) fn contains(&self, node: NodeHandle) -> bool {
        self.nodes.contains(&node)
    }

    pub(super) fn prepare(&mut self, scene: &Scene, batch: &SceneMutationBatch<'_>) -> bool {
        // A whole Node can be overwritten through node_mut (TRANSFORM | RENDERABLE).
        // The original traversal reads its actual children, including one-sided links.
        if batch.entries.iter().any(|entry| {
            entry
                .flags
                .intersects(Flags::TOPOLOGY | Flags::ADDED | Flags::REMOVED)
                || entry.flags.contains(Flags::TRANSFORM | Flags::RENDERABLE)
        }) {
            self.invalidate();
            return false;
        }
        let roots = scene.skin_bounds_dependencies();
        if !scene.skins.is_empty() && roots.is_none() {
            // Order-dependent nested skin roots retain the original ordered binding scan.
            self.invalidate();
            return false;
        }

        let topology = (batch.scene_id, batch.topology_epoch);
        if self.topology != Some(topology) {
            self.nodes.clear();
            self.topology = Some(topology);
            self.consistent = scene.nodes.iter().all(|(parent, node)| {
                node.children().iter().all(|&child| {
                    scene
                        .nodes
                        .get(child)
                        .is_some_and(|node| node.parent() == Some(parent))
                })
            });
            if self.consistent {
                for node in scene.meshes.keys() {
                    self.include(scene, node);
                }
                #[cfg(feature = "3dgs")]
                for node in scene.gaussian_instances.keys() {
                    self.include(scene, node);
                }
            }
        } else if self.consistent {
            // set_mesh and set_gaussian_instance can attach to an existing node.
            // Process membership before expanding any ancestor from this same batch.
            for entry in batch.entries {
                if entry.flags.contains(Flags::RENDERABLE) {
                    let node = entry.node;
                    #[cfg(feature = "3dgs")]
                    if scene.gaussian_instances.contains_key(node) {
                        self.include(scene, node);
                        continue;
                    }
                    if scene.meshes.contains_key(node) {
                        self.include(scene, node);
                    }
                }
            }
        }
        if self.consistent
            && let Some(roots) = roots
        {
            // Binding changes can select a new root without changing scene topology.
            for (root, _) in roots {
                self.include(scene, root);
            }
        }
        self.consistent
    }

    fn include(&mut self, scene: &Scene, mut node: NodeHandle) {
        while self.nodes.insert(node) {
            let Some(parent) = scene.nodes.get(node).and_then(|node| node.parent()) else {
                break;
            };
            node = parent;
        }
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.nodes
            .capacity()
            .saturating_mul(size_of::<NodeHandle>())
    }

    pub(super) fn shrink_to_fit(&mut self) {
        self.nodes.shrink_to_fit();
    }
}
