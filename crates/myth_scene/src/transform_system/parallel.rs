//! A validated traversal order for a dense forest of disjoint dirty subtrees.
//! Only indices are cached. Each flush borrows live nodes exclusively through
//! SlotMap's safe mutable iterator, then splits those borrows at root boundaries.

use super::{
    Affine3A, Camera, Node, NodeHandle, SlotMap, SparseSecondaryMap, TransformUpdateStats,
};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use slotmap::SecondaryMap;

const MIN_NODES: usize = 1024;
const NODES_PER_JOB: usize = 256;

#[derive(Debug, Clone, Copy)]
enum Parent {
    Outside(usize),
    InJob(usize),
}

#[derive(Debug)]
struct Forest {
    roots: Vec<NodeHandle>,
    indices: SecondaryMap<NodeHandle, usize>,
    parents: Vec<Parent>,
    job_lengths: Vec<usize>,
}

impl Forest {
    fn retained_bytes(&self) -> usize {
        self.roots.capacity() * size_of::<NodeHandle>()
            + self.indices.capacity() * size_of::<(u32, usize)>()
            + self.parents.capacity() * size_of::<Parent>()
            + self.job_lengths.capacity() * size_of::<usize>()
    }

    fn build(nodes: &SlotMap<NodeHandle, Node>, roots: &[NodeHandle]) -> Option<Self> {
        // A few dirty branches may occupy the very last slots of a huge scene.
        // Size the validation map by the number actually visited. Materialize
        // the dense lookup only after the resulting forest qualifies.
        let mut traversal_indices = FxHashMap::default();
        let mut parents = Vec::new();
        let mut job_lengths = Vec::new();
        let mut stack = Vec::new();
        let mut job_start = 0;
        for (root_idx, &root) in roots.iter().enumerate() {
            let count = parents.len() - job_start;
            if count >= NODES_PER_JOB {
                job_lengths.push(count);
                job_start += count;
            }
            stack.push((root, Parent::Outside(root_idx)));
            while let Some((key, parent)) = stack.pop() {
                let node = nodes.get(key)?;
                let index = parents.len();
                // Raw hierarchy edits can leave duplicates, stale children or
                // contradictory back-links, even following a full traversal.
                // Fall back before mutating anything in such a forest.
                if traversal_indices.insert(key, index).is_some() {
                    return None;
                }
                parents.push(parent);
                for &child in node.children.iter().rev() {
                    if nodes.get(child)?.parent != Some(key) {
                        return None;
                    }
                    stack.push((child, Parent::InJob(index - job_start)));
                }
            }
        }
        let last_len = parents.len() - job_start;
        let substantial_jobs = job_lengths.len() + usize::from(last_len >= NODES_PER_JOB);
        // Gathering disjoint mutable references walks the backing slots once.
        // Keep sparse edits on the regular dirty-subtree traversal.
        if parents.len() < MIN_NODES.max(nodes.capacity().div_ceil(4)) || substantial_jobs < 2 {
            return None;
        }
        job_lengths.push(last_len);
        // Whole subtrees are indivisible. Keep at least one eighth of the
        // work outside the largest job to help offset the serial gather.
        let largest_job = job_lengths.iter().copied().max().unwrap_or(0);
        if parents.len() - largest_job < parents.len().div_ceil(8) {
            return None;
        }
        let mut indices = SecondaryMap::with_capacity(nodes.capacity());
        for (key, index) in traversal_indices {
            indices.insert(key, index);
        }
        Some(Self {
            roots: roots.to_vec(),
            indices,
            parents,
            job_lengths,
        })
    }
}

#[derive(Default, Debug)]
pub(crate) struct ForestCache {
    ready: Option<Forest>,
    candidate: Vec<NodeHandle>,
    rejected: bool,
}

impl ForestCache {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.candidate.capacity() * size_of::<NodeHandle>()
            + self.ready.as_ref().map_or(0, Forest::retained_bytes)
    }

    fn select(
        &mut self,
        nodes: &SlotMap<NodeHandle, Node>,
        roots: &[NodeHandle],
    ) -> Option<&Forest> {
        if self
            .ready
            .as_ref()
            .is_some_and(|forest| forest.roots == roots)
        {
            self.candidate.clear();
            return self.ready.as_ref();
        }
        // A different set every frame would pay for a validation and a gather
        // on every update. Wait for a repeat before walking the candidate.
        if self.candidate != roots {
            // Small batches of independent leaf edits can be flushed between
            // two updates of the same skeleton forest. These leaves cannot
            // reach the threshold and must not replace that candidate.
            if roots.len() < MIN_NODES
                && roots
                    .iter()
                    .all(|&key| nodes.get(key).is_none_or(|node| node.children.is_empty()))
            {
                return None;
            }
            self.candidate.clear();
            self.candidate.extend_from_slice(roots);
            self.rejected = false;
            return None;
        }
        if self.rejected {
            return None;
        }
        // A frequently recurring small edit stays cheap. Keep the previous
        // usable plan until another candidate successfully replaces it.
        self.rejected = true;
        self.ready = Some(Forest::build(nodes, roots)?);
        self.candidate.clear();
        self.ready.as_ref()
    }
}

struct Work<'a> {
    node: Option<&'a mut Node>,
    propagated: bool,
}

/// Called after ordinary dirty-root coalescing and previous-matrix settlement.
pub(crate) fn try_update(
    cache: &mut Option<Box<ForestCache>>,
    nodes: &mut SlotMap<NodeHandle, Node>,
    cameras: &mut SparseSecondaryMap<NodeHandle, Camera>,
    roots: &[NodeHandle],
    on_propagated: Option<impl FnMut(NodeHandle)>,
) -> Option<TransformUpdateStats> {
    if roots.len() < 2 || nodes.len() < MIN_NODES {
        return None;
    }
    let forest = cache
        .get_or_insert_with(Box::default)
        .select(nodes, roots)?;
    if forest.parents.len() < nodes.capacity().div_ceil(4) || rayon::current_num_threads() < 2 {
        return None;
    }
    let root_parents: Vec<_> = roots
        .iter()
        .map(|&key| {
            nodes[key]
                .parent
                .and_then(|p| nodes.get(p))
                .map_or(Affine3A::IDENTITY, |n| n.transform.world_matrix)
        })
        .collect();
    let mut work: Vec<_> = (0..forest.parents.len())
        .map(|_| Work {
            node: None,
            propagated: false,
        })
        .collect();
    for (key, node) in nodes {
        if let Some(&index) = forest.indices.get(key) {
            work[index].node = Some(node);
        }
    }
    let mut remaining = work.as_mut_slice();
    let mut parents = forest.parents.as_slice();
    let mut jobs = Vec::with_capacity(forest.job_lengths.len());
    for &len in &forest.job_lengths {
        let (job, rest) = remaining.split_at_mut(len);
        let (job_parents, rest_parents) = parents.split_at(len);
        jobs.push((job, job_parents));
        remaining = rest;
        parents = rest_parents;
    }
    let stats = jobs
        .into_par_iter()
        .map(|(job, parents)| update_roots(job, parents, &root_parents))
        .reduce(TransformUpdateStats::default, |mut a, b| {
            a.merge(b);
            a
        });
    // Cameras stay visible at the same Scene/behavior boundary. Camera state
    // is sparse, so visit cameras rather than probing its map for every bone.
    for (key, camera) in cameras {
        if let Some(&index) = forest.indices.get(key) {
            let item = &work[index];
            if item.propagated {
                camera.update_view_projection(&item.node.as_ref().unwrap().transform.world_matrix);
            }
        }
    }
    if let Some(mut notify) = on_propagated {
        for (node, &index) in &forest.indices {
            if work[index].propagated {
                notify(node);
            }
        }
    }
    Some(stats)
}

fn update_roots(
    job: &mut [Work<'_>],
    parents: &[Parent],
    outside: &[Affine3A],
) -> TransformUpdateStats {
    let mut stats = TransformUpdateStats {
        visited_nodes: job.len(),
        #[cfg(feature = "scene_bench_support")]
        parallel_subtree_jobs: 1,
        ..Default::default()
    };
    for (index, &parent) in parents.iter().enumerate() {
        let (world, changed) = match parent {
            Parent::Outside(root) => (outside[root], false),
            Parent::InJob(index) => {
                let p = &job[index];
                (
                    p.node.as_ref().unwrap().transform.world_matrix,
                    p.propagated,
                )
            }
        };
        let item = &mut job[index];
        item.propagated = super::update_node(
            item.node.as_deref_mut().unwrap(),
            world,
            changed,
            &mut stats,
        );
    }
    stats
}
