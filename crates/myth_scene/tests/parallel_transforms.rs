#![cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]

use glam::{Affine3A, Quat, Vec3};
use myth_resources::Input;
use myth_scene::{Camera, Node, NodeHandle, Scene, TransformUpdateStats};

const ROOTS: usize = 512;
const NODES_PER_TREE: usize = 32;

struct Forest {
    scene: Scene,
    roots: Vec<NodeHandle>,
    camera: NodeHandle,
    joint: NodeHandle,
}

impl Forest {
    fn new(parallel: bool) -> Self {
        Self::with_tree_sizes(parallel, [NODES_PER_TREE; ROOTS])
    }

    fn with_tree_sizes(parallel: bool, sizes: impl IntoIterator<Item = usize>) -> Self {
        let mut scene = Scene::new();
        scene.parallel_world_transforms = parallel;
        let mut roots = Vec::new();
        let mut tree = Vec::new();
        for (index, size) in sizes.into_iter().enumerate() {
            tree.clear();
            let root = scene.add_node(Node::new());
            roots.push(root);
            tree.push(root);
            scene.edit_node(root).set_position(index as f32, 0.0, 0.0);
            for joint in 1..size {
                let child = scene.add_to_parent(Node::new(), tree[(joint - 1) / 2]);
                scene.edit_node(child).set_position(0.0, 1.0, 0.0);
                tree.push(child);
            }
        }
        let joint = tree[1];
        let camera = scene.add_camera_to_parent(Camera::new_perspective(60.0, 1.0, 0.1), joint);
        Self {
            scene,
            roots,
            camera,
            joint,
        }
    }

    fn move_roots(&mut self, offset: f32) {
        for (index, &root) in self.roots.iter().enumerate() {
            self.scene
                .edit_node(root)
                .set_position(index as f32, offset, 0.0);
        }
    }
}

#[cfg(feature = "scene_bench_support")]
#[test]
fn recurring_dominant_subtree_uses_serial_traversal() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        let sizes = [3840, 256];
        let mut serial = Forest::with_tree_sizes(false, sizes);
        let mut parallel = Forest::with_tree_sizes(true, sizes);
        compare_flush(&mut serial, &mut parallel, Scene::update_matrix_world);

        // The second edit repeats the same roots and can build a cached plan.
        for offset in [1.0, 2.0, 3.0] {
            serial.move_roots(offset);
            parallel.move_roots(offset);
            let stats = compare_flush(&mut serial, &mut parallel, Scene::update_matrix_world);
            assert_eq!(stats.updated_world_matrices, 4097);
            assert_eq!(stats.parallel_subtree_jobs, 0);
        }
    });
}

fn same_pose(a: &Forest, b: &Forest) {
    assert_eq!(a.scene.nodes().len(), b.scene.nodes().len());
    for (key, node) in a.scene.nodes() {
        let x = &node.transform;
        let y = &b.scene.node(key).unwrap().transform;
        assert_eq!(x.local_matrix(), y.local_matrix(), "local {key:?}");
        assert_eq!(x.world_matrix, y.world_matrix, "world {key:?}");
        assert_eq!(
            x.previous_world_matrix, y.previous_world_matrix,
            "previous {key:?}"
        );
    }
    assert_eq!(
        a.scene.camera(a.camera).unwrap().sample().view_matrix(),
        b.scene.camera(b.camera).unwrap().sample().view_matrix(),
    );
}

fn compare_flush(
    a: &mut Forest,
    b: &mut Forest,
    flush: fn(&mut Scene) -> TransformUpdateStats,
) -> TransformUpdateStats {
    let x = flush(&mut a.scene);
    let y = flush(&mut b.scene);
    assert_eq!(x.dirty_roots_examined, y.dirty_roots_examined);
    assert_eq!(
        x.dirty_root_parent_links_examined,
        y.dirty_root_parent_links_examined
    );
    #[cfg(feature = "scene_bench_support")]
    assert_eq!(x.parallel_subtree_jobs, 0);
    assert_eq!(x.visited_nodes, y.visited_nodes);
    assert_eq!(x.updated_world_matrices, y.updated_world_matrices);
    assert_eq!(x.changed_world_matrices, y.changed_world_matrices);
    assert_eq!(x.settled_previous_matrices, y.settled_previous_matrices);
    assert_eq!(
        x.untracked_hierarchy_mutations,
        y.untracked_hierarchy_mutations
    );
    assert_eq!(x.full_traversal, y.full_traversal);
    same_pose(a, b);
    y
}

#[test]
fn disjoint_dirty_trees_keep_camera_pose_and_simulation_history() {
    for workers in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| check_dirty_trees(workers));
    }
}

fn check_dirty_trees(_workers: usize) {
    let (mut a, mut b) = (Forest::new(false), Forest::new(true));
    compare_flush(&mut a, &mut b, Scene::update_matrix_world);
    compare_flush(&mut a, &mut b, Scene::update_matrix_world);
    for forest in [&mut a, &mut b] {
        forest.move_roots(1.0);
    }
    let first = compare_flush(&mut a, &mut b, Scene::update_matrix_world);
    assert_eq!(first.visited_nodes, ROOTS * NODES_PER_TREE + 1);
    #[cfg(feature = "scene_bench_support")]
    assert_eq!(first.parallel_subtree_jobs, 0);
    // Small leaf edits can occur between animation updates of the same forest.
    for forest in [&mut a, &mut b] {
        let leaves: Vec<_> = forest
            .scene
            .nodes()
            .iter()
            .filter(|(_, node)| node.children().is_empty())
            .take(2)
            .map(|(key, _)| key)
            .collect();
        for leaf in leaves {
            forest.scene.edit_node(leaf).set_position(1.0, 3.0, 5.0);
        }
    }
    assert_eq!(
        compare_flush(&mut a, &mut b, Scene::flush_dirty_world_matrices).visited_nodes,
        2
    );
    let old_world = b.scene.world_transform(b.camera).unwrap();
    let old_view = b.scene.camera(b.camera).unwrap().sample().view_matrix();
    let override_pose = Affine3A::from_scale_rotation_translation(
        Vec3::new(1.5, 1.0, 0.5),
        Quat::from_rotation_z(0.4),
        Vec3::Y * 3.0,
    );
    for forest in [&mut a, &mut b] {
        // Mark both a child and its ancestor. Only the containing tree propagates.
        forest
            .scene
            .set_node_local_affine_override(forest.joint, Some(override_pose));
        forest.move_roots(2.0);
    }
    let refresh = compare_flush(&mut a, &mut b, Scene::flush_dirty_world_matrices);
    #[cfg(feature = "scene_bench_support")]
    if _workers == 1 {
        assert_eq!(refresh.parallel_subtree_jobs, 0);
    } else {
        assert!(refresh.parallel_subtree_jobs >= 2);
    }
    assert_eq!(refresh.visited_nodes, ROOTS * NODES_PER_TREE + 1);
    let cam = &b.scene.node(b.camera).unwrap().transform;
    assert_eq!(cam.previous_world_matrix, old_world);
    assert_ne!(cam.world_matrix, old_world);
    assert_eq!(
        cam.world_matrix,
        b.scene.world_transform(*b.roots.last().unwrap()).unwrap() * override_pose
    );
    assert_ne!(
        b.scene.camera(b.camera).unwrap().sample().view_matrix(),
        old_view
    );
    assert_eq!(
        compare_flush(&mut a, &mut b, Scene::flush_dirty_world_matrices).visited_nodes,
        0
    );
    assert_eq!(
        b.scene
            .node(b.camera)
            .unwrap()
            .transform
            .previous_world_matrix,
        old_world
    );
    assert!(
        compare_flush(&mut a, &mut b, Scene::update_matrix_world).settled_previous_matrices > 0
    );
    let cam = &b.scene.node(b.camera).unwrap().transform;
    assert_eq!(cam.previous_world_matrix, cam.world_matrix);

    for forest in [&mut a, &mut b] {
        forest.scene.attach(forest.camera, forest.roots[0]);
        forest
            .scene
            .edit_node(forest.joint)
            .set_position(1.0, 2.0, 3.0);
    }
    compare_flush(&mut a, &mut b, Scene::update_matrix_world);
    assert!(
        b.scene
            .node(b.joint)
            .unwrap()
            .transform
            .local_affine_override()
            .is_none()
    );
    assert_eq!(
        b.scene.world_transform(b.camera),
        b.scene.world_transform(b.roots[0])
    );
    for forest in [&mut a, &mut b] {
        forest
            .scene
            .edit_node(forest.camera)
            .set_position(0.0, 1.0, -5.0);
    }
    assert_eq!(
        compare_flush(&mut a, &mut b, Scene::flush_dirty_world_matrices).visited_nodes,
        1
    );
}

#[test]
fn behavior_sees_a_preceding_bulk_edit_and_raw_hierarchy_remains_compatible() {
    let (mut a, mut b) = (Forest::new(false), Forest::new(true));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for forest in [&mut a, &mut b] {
        let roots = forest.roots.clone();
        let mut x = 0;
        forest.scene.on_update(move |scene, _, _| {
            x += 1;
            for &root in &roots {
                scene.edit_node(root).set_position(x as f32, 7.0, -3.0);
            }
        });
        let camera = forest.camera;
        let marker = forest.roots[0];
        let mut observation = 0;
        forest.scene.on_update(move |scene, _, _| {
            observation += 1;
            let observed = scene.world_transform(camera).unwrap().translation;
            assert_eq!(
                Vec3::from(observed),
                Vec3::new(observation as f32, 8.0, -3.0)
            );
            #[cfg(feature = "scene_bench_support")]
            if observation >= 2 {
                let jobs = scene.last_transform_update_stats().parallel_subtree_jobs;
                assert_eq!(jobs >= 2, scene.parallel_world_transforms);
            }
            scene
                .edit_node(marker)
                .set_position(observed.x, observed.y, observed.z);
        });
    }
    for _ in 0..3 {
        for forest in [&mut a, &mut b] {
            pool.install(|| forest.scene.update(&Input::new(), 1.0 / 60.0));
        }
        same_pose(&a, &b);
    }
    for forest in [&mut a, &mut b] {
        // The raw API can leave an invalid child and can name a live child a
        // second time. Serial order determines its last world and previous pose.
        let stale = forest.scene.add_node(Node::new());
        forest.scene.remove_node(stale);
        let parent = forest.scene.node_mut(forest.roots[0]).unwrap();
        parent.push_child(stale);
        parent.push_child(forest.joint);
    }
    assert!(compare_flush(&mut a, &mut b, Scene::update_matrix_world).full_traversal);
    for offset in [11.0, 12.0] {
        for forest in [&mut a, &mut b] {
            forest.move_roots(offset);
        }
        let fallback = compare_flush(&mut a, &mut b, Scene::update_matrix_world);
        assert!(fallback.updated_world_matrices >= ROOTS * NODES_PER_TREE);
        #[cfg(feature = "scene_bench_support")]
        assert_eq!(fallback.parallel_subtree_jobs, 0);
    }
}
