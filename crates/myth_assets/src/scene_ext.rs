//! Extension methods for [`Scene`] that require [`AssetServer`] access.
//!
//! These methods live in `myth_assets` (rather than `myth_scene`) because they
//! bridge the scene graph with the asset system.

use std::sync::Arc;

use myth_animation::mixer::AnimationMixer;
use myth_animation::{AnimationAction, Binder, ClipBinding, TrackBinding};
use myth_core::{NodeHandle, SkeletonKey};
use myth_resources::geometry::Geometry;
use myth_resources::mesh::Mesh;
use myth_scene::skeleton::{BindMode, Skeleton};
use myth_scene::{Node, Scene};
use rustc_hash::FxHashMap;

use crate::AssetServer;
use crate::prefab::Prefab;
use crate::resolve::{ResolveGeometry, ResolveMaterial};

/// Extension trait that adds asset-aware helper methods to [`Scene`].
pub trait SceneExt {
    /// Instantiates a [`Prefab`] into the scene, returning the root node handle.
    fn instantiate(&mut self, prefab: &Prefab) -> NodeHandle;

    /// Instantiate with the original `Prefab.nodes` index to scene handle map.
    /// Orphan source nodes removed during instantiation retain stale handles in
    /// the map; callers must check scene membership before using an entry.
    /// The virtual instance root is returned separately and is not in this map.
    fn instantiate_with_node_map(&mut self, prefab: &Prefab) -> (NodeHandle, Vec<NodeHandle>)
    where
        Self: std::borrow::BorrowMut<Scene>,
    {
        SceneExt::instantiate_with_node_map(self.borrow_mut(), prefab)
    }

    /// Spawns a mesh node from any geometry/material combination.
    ///
    /// Accepts either pre-registered handles or raw resource structs.
    fn spawn(
        &mut self,
        geometry: impl ResolveGeometry,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle;

    /// Spawns a box mesh node.
    fn spawn_box(
        &mut self,
        w: f32,
        h: f32,
        d: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle;

    /// Spawns a sphere mesh node.
    fn spawn_sphere(
        &mut self,
        radius: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle;

    /// Spawns a plane mesh node.
    fn spawn_plane(
        &mut self,
        width: f32,
        height: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle;

    /// Spawns a cylinder mesh node.
    fn spawn_cylinder(
        &mut self,
        radius: f32,
        height: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle;

    /// Spawns a cone mesh node.
    fn spawn_cone(
        &mut self,
        radius: f32,
        height: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle;

    /// Spawns a torus mesh node.
    fn spawn_torus(
        &mut self,
        radius: f32,
        tube: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle;
}

impl SceneExt for Scene {
    fn instantiate(&mut self, prefab: &Prefab) -> NodeHandle {
        self.instantiate_with_node_map(prefab).0
    }

    fn instantiate_with_node_map(&mut self, prefab: &Prefab) -> (NodeHandle, Vec<NodeHandle>) {
        let node_count = prefab.nodes.len();
        let mut node_map: Vec<NodeHandle> = Vec::with_capacity(node_count);

        // Pass 1: Create all nodes and map indices
        for p_node in &prefab.nodes {
            let handle = self.create_node();

            if let Some(name) = &p_node.name {
                self.set_name(handle, name);
            }

            if let Some(node) = self.node_mut(handle) {
                node.transform = p_node.transform;
            }

            if let Some(mesh) = &p_node.mesh {
                self.set_mesh(handle, mesh.clone());
            }

            if let Some(weights) = &p_node.morph_weights {
                self.set_morph_weights(handle, weights.clone());
            }

            if p_node.is_split_primitive {
                self.mark_as_split_primitive(handle);
            }

            node_map.push(handle);
        }

        // Pass 2: Establish hierarchy relationships
        for (i, p_node) in prefab.nodes.iter().enumerate() {
            let parent_handle = node_map[i];
            for &child_idx in &p_node.children_indices {
                if child_idx < node_map.len() {
                    let child_handle = node_map[child_idx];
                    self.attach(child_handle, parent_handle);
                }
            }
        }

        // Pass 3: Rebuild skeletons
        let mut skeleton_keys: Vec<SkeletonKey> = Vec::with_capacity(prefab.skeletons.len());
        for p_skel in &prefab.skeletons {
            let bones: Vec<NodeHandle> = p_skel
                .bone_indices
                .iter()
                .filter_map(|&idx| node_map.get(idx).copied())
                .collect();

            let skeleton = Skeleton::new(
                &p_skel.name,
                bones,
                p_skel.inverse_bind_matrices.clone(),
                p_skel.root_bone_index,
            );
            let skel_key = self.add_skeleton(skeleton);
            skeleton_keys.push(skel_key);
        }

        // Pass 4: Bind skeletons to nodes
        for (i, p_node) in prefab.nodes.iter().enumerate() {
            if let Some(skin_idx) = p_node.skin_index
                && let Some(&skel_key) = skeleton_keys.get(skin_idx)
            {
                let node_handle = node_map[i];
                self.bind_skeleton(node_handle, skel_key, BindMode::Attached);
            }
        }

        // Pass 5: Create virtual root node and mount all top-level nodes
        let root_handle = self.create_node_with_name("gltf_root");
        self.push_root_node(root_handle);

        for &root_idx in &prefab.root_indices {
            if let Some(&node_handle) = node_map.get(root_idx) {
                self.attach(node_handle, root_handle);
            }
        }

        // Pass 6: Create animation mixer and bind animations
        if !prefab.animations.is_empty() {
            let mut mixer = AnimationMixer::new();

            let mut rig = Binder::build_rig(self, root_handle);
            // A prepared row names source nodes directly. Resolve this one
            // instance's handles to rig slots once, instead of comparing every
            // clip track against all hierarchical string paths. Keep legacy
            // programmatic/late-appended clips on the existing Binder path.
            let mut prepared_rig_indices: Option<Vec<Option<usize>>> = None;

            for (clip_index, clip) in prefab.animations.iter().enumerate() {
                let clip_binding = if let Some(targets) = prefab
                    .animation_target_nodes
                    .get(clip_index)
                    .filter(|targets| targets.len() == clip.tracks.len())
                {
                    let mut bindings = Vec::with_capacity(clip.tracks.len());
                    if !targets.is_empty() {
                        let indices = prepared_rig_indices.get_or_insert_with(|| {
                            let slots: FxHashMap<_, _> = rig
                                .bones
                                .iter()
                                .copied()
                                .enumerate()
                                .map(|(index, node)| (node, index))
                                .collect();
                            node_map
                                .iter()
                                .map(|node| slots.get(node).copied())
                                .collect()
                        });
                        for (track_index, (&target, track)) in
                            targets.iter().zip(&clip.tracks).enumerate()
                        {
                            // A complete prepared row is authoritative. An
                            // unavailable explicit target is unbound, never a
                            // request to guess a different node by its name.
                            let Some(slot) = indices.get_mut(target) else {
                                continue;
                            };
                            let node = node_map[target];
                            let bone_index = if let Some(index) = *slot {
                                index
                            } else {
                                // The name binder skips anonymous subtrees. Exact source
                                // indices still address their descendants in this instance.
                                let mut ancestors = std::iter::successors(Some(node), |handle| {
                                    self.node(*handle).and_then(Node::parent)
                                });
                                if !ancestors.any(|handle| handle == root_handle) {
                                    continue;
                                }
                                let index = rig.bones.len();
                                rig.bones.push(node);
                                *slot = Some(index);
                                index
                            };
                            if !self.rest_transforms.contains_key(node)
                                && let Some(transform) = self.node(node).map(|node| node.transform)
                            {
                                self.rest_transforms.insert(node, transform);
                            }
                            bindings.push(TrackBinding {
                                track_index,
                                bone_index,
                                target: track.meta.target,
                            });
                        }
                    }
                    ClipBinding { bindings }
                } else {
                    Binder::build_clip_binding(self, &rig, clip)
                };

                let mut action = AnimationAction::new(Arc::clone(clip));
                action.clip_binding = clip_binding;
                action.enabled = false;
                action.weight = 0.0;

                mixer.add_action(action);
            }

            mixer.set_rig(rig);
            self.animation_mixers.insert(root_handle, mixer);
        }

        // Pass 7: Garbage collection of orphan nodes
        {
            let mut visited = vec![false; node_count];
            let mut stack = prefab.root_indices.clone();

            while let Some(idx) = stack.pop() {
                if visited[idx] {
                    continue;
                }
                visited[idx] = true;
                for &child_idx in &prefab.nodes[idx].children_indices {
                    stack.push(child_idx);
                }
            }

            for (i, &handle) in node_map.iter().enumerate() {
                if !visited[i] {
                    self.remove_node(handle);
                }
            }
        }

        (root_handle, node_map)
    }

    fn spawn(
        &mut self,
        geometry: impl ResolveGeometry,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle {
        let geo_handle = geometry.resolve(assets);
        let mat_handle = material.resolve(assets);
        let mesh = Mesh::new(geo_handle, mat_handle);
        self.add_mesh(mesh)
    }

    fn spawn_box(
        &mut self,
        w: f32,
        h: f32,
        d: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle {
        self.spawn(Geometry::new_box(w, h, d), material, assets)
    }

    fn spawn_sphere(
        &mut self,
        radius: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle {
        self.spawn(Geometry::new_sphere(radius), material, assets)
    }

    fn spawn_plane(
        &mut self,
        width: f32,
        height: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle {
        self.spawn(Geometry::new_plane(width, height), material, assets)
    }

    fn spawn_cylinder(
        &mut self,
        radius: f32,
        height: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle {
        self.spawn(Geometry::new_cylinder(radius, height), material, assets)
    }

    fn spawn_cone(
        &mut self,
        radius: f32,
        height: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle {
        self.spawn(Geometry::new_cone(radius, height), material, assets)
    }

    fn spawn_torus(
        &mut self,
        radius: f32,
        tube: f32,
        material: impl ResolveMaterial,
        assets: &AssetServer,
    ) -> NodeHandle {
        self.spawn(Geometry::new_torus(radius, tube), material, assets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use myth_animation::{
        AnimationClip, AnimationEvent, InterpolationMode, KeyframeTrack, MorphWeightData,
        TargetPath, Track, TrackData, TrackMeta,
    };

    fn node(name: &str, position: Vec3) -> crate::prefab::PrefabNode {
        let mut node = crate::prefab::PrefabNode::new();
        node.name = Some(name.into());
        node.transform.position = position;
        node
    }

    fn movement(name: &str, end: f32) -> AnimationClip {
        AnimationClip::new(
            name.into(),
            vec![Track {
                meta: TrackMeta {
                    path: vec!["joint".into()],
                    target: TargetPath::Translation,
                },
                data: TrackData::Vector3(KeyframeTrack::new(
                    vec![0., 1.],
                    vec![Vec3::X, Vec3::new(end, 0., 0.)],
                    InterpolationMode::Linear,
                )),
            }],
        )
    }

    fn tick(scene: &mut Scene, root: NodeHandle, name: &str, seconds: f32) {
        let mut mixer = scene.animation_mixers.remove(root).unwrap();
        mixer.play(name);
        mixer.update(seconds, scene);
        scene.animation_mixers.insert(root, mixer);
    }

    #[test]
    fn prepared_animation_identity_drives_the_source_node_through_duplicate_and_renamed_paths() {
        for renamed in [false, true] {
            let mut prefab = Prefab::new();
            prefab.nodes = vec![
                node(if renamed { "renamed" } else { "joint" }, Vec3::X),
                node("joint", Vec3::new(3., 0., 0.)),
                node("socket", Vec3::new(0., 2., 0.)),
            ];
            prefab.nodes[0].children_indices.push(2);
            prefab.root_indices = vec![0, 1];
            let mut clip = movement("pose", 9.);
            let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
            for (target, data) in [
                (
                    TargetPath::Rotation,
                    TrackData::Quaternion(KeyframeTrack::new(
                        vec![0., 1.],
                        vec![Quat::IDENTITY, rotation],
                        InterpolationMode::Linear,
                    )),
                ),
                (
                    TargetPath::Scale,
                    TrackData::Vector3(KeyframeTrack::new(
                        vec![0., 1.],
                        vec![Vec3::ONE, Vec3::splat(3.)],
                        InterpolationMode::Linear,
                    )),
                ),
                (
                    TargetPath::Weights,
                    TrackData::MorphWeights(KeyframeTrack::new(
                        vec![0., 1.],
                        vec![
                            MorphWeightData {
                                weights: smallvec::smallvec![0., 1.],
                            },
                            MorphWeightData {
                                weights: smallvec::smallvec![1., 0.],
                            },
                        ],
                        InterpolationMode::Linear,
                    )),
                ),
            ] {
                clip.tracks.push(Track {
                    meta: TrackMeta {
                        path: vec!["joint".into()],
                        target,
                    },
                    data,
                });
            }
            clip.events.push(AnimationEvent::new(0.25, "socket-marker"));
            prefab.nodes[0].morph_weights = Some(vec![0.1, 0.2]);
            prefab.animations.push(Arc::new(clip));
            // Zero is a real source node index, including for morph tracks.
            prefab.animation_target_nodes.push(vec![0; 4]);
            let mut scene = Scene::new();
            let root = scene.instantiate(&prefab);
            let children = scene.node(root).unwrap().children().to_vec();
            let source = children[0];
            let decoy = children[1];
            let socket = scene.node(source).unwrap().children()[0];
            tick(&mut scene, root, "pose", 0.5);
            assert!(
                scene
                    .node(source)
                    .unwrap()
                    .transform
                    .position
                    .abs_diff_eq(Vec3::new(5., 0., 0.), 1e-5)
            );
            assert_eq!(
                scene.node(decoy).unwrap().transform.position,
                Vec3::new(3., 0., 0.)
            );
            let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
            assert!(
                scene
                    .node(source)
                    .unwrap()
                    .transform
                    .rotation
                    .abs_diff_eq(rotation, 1e-5)
            );
            assert_eq!(scene.node(source).unwrap().transform.scale, Vec3::splat(2.));
            let weights = scene.morph_weights.get(source).unwrap();
            assert!((weights[0] - 0.5).abs() < 1e-5 && (weights[1] - 0.5).abs() < 1e-5);
            assert_eq!(scene.animation_mixers[root].drain_events().len(), 1);
            scene.update_matrix_world();
            let socket_position = Vec3::from(scene.world_transform(socket).unwrap().translation);
            assert!(socket_position.abs_diff_eq(
                Vec3::new(5., 0., 0.) + rotation * Vec3::new(0., 4., 0.),
                1e-5
            ));
            // Stopping restores the actual source's authored rest transform,
            // rather than the rest pose of its same-named neighbor.
            let mut mixer = scene.animation_mixers.remove(root).unwrap();
            mixer.stop("pose");
            mixer.update(0., &mut scene);
            assert_eq!(scene.node(source).unwrap().transform.position, Vec3::X);
            assert_eq!(
                scene.node(source).unwrap().transform.rotation,
                Quat::IDENTITY
            );
            assert_eq!(scene.node(source).unwrap().transform.scale, Vec3::ONE);
        }
    }

    #[test]
    fn absent_or_partial_prepared_rows_keep_late_programmatic_clips_on_legacy_binding() {
        for targets in [vec![], vec![vec![0]], vec![vec![0], vec![]]] {
            let mut prefab = Prefab::new();
            prefab.nodes.push(node("joint", Vec3::X));
            prefab.root_indices.push(0);
            prefab.animations = vec![
                Arc::new(movement("prepared", 9.)),
                Arc::new(movement("late", 21.)),
            ];
            prefab.animation_target_nodes = targets;
            let mut scene = Scene::new();
            let root = scene.instantiate(&prefab);
            let source = scene.node(root).unwrap().children()[0];
            tick(&mut scene, root, "late", 0.5);
            assert!(
                scene
                    .node(source)
                    .unwrap()
                    .transform
                    .position
                    .abs_diff_eq(Vec3::new(11., 0., 0.), 1e-5)
            );
        }
    }

    #[test]
    fn exact_targets_under_anonymous_nodes_animate_without_becoming_name_targets() {
        for (parent, child) in [(Some("parent"), None), (None, Some("joint"))] {
            let mut prefab = Prefab::new();
            prefab.nodes = vec![node("parent", Vec3::ZERO), node("joint", Vec3::X)];
            prefab.nodes[0].name = parent.map(str::to_owned);
            prefab.nodes[0].children_indices.push(1);
            prefab.nodes[1].name = child.map(str::to_owned);
            prefab.root_indices.push(0);
            prefab.animations.push(Arc::new(movement("source", 9.)));
            prefab.animation_target_nodes.push(vec![1]);
            prefab.animations.push(Arc::new(movement("named", 9.)));
            let mut empty_path = movement("empty", 9.);
            empty_path.tracks[0].meta.path.clear();
            prefab.animations.push(Arc::new(empty_path));
            let mut scene = Scene::new();
            let (root, nodes) = scene.instantiate_with_node_map(&prefab);
            tick(&mut scene, root, "source", 0.5);
            assert_eq!(
                scene.node(nodes[1]).unwrap().transform.position,
                Vec3::X * 5.
            );
            let mixer = &scene.animation_mixers[root];
            for action in ["named", "empty"] {
                assert!(
                    mixer
                        .get_action(action)
                        .unwrap()
                        .clip_binding
                        .bindings
                        .is_empty()
                );
            }
        }
    }

    #[test]
    fn an_unavailable_explicit_target_never_falls_back_to_a_same_named_live_node() {
        for target in [usize::MAX, 1] {
            let mut prefab = Prefab::new();
            prefab.nodes = vec![node("joint", Vec3::X), node("joint", Vec3::new(3., 0., 0.))];
            // Node 1 exists in the prefab but is outside this instantiated
            // scene's roots and is removed by instantiate's orphan pass.
            prefab.root_indices.push(0);
            prefab.animations.push(Arc::new(movement("pose", 9.)));
            prefab.animation_target_nodes.push(vec![target]);
            let mut scene = Scene::new();
            let root = scene.instantiate(&prefab);
            let live = scene.node(root).unwrap().children()[0];
            tick(&mut scene, root, "pose", 0.5);
            assert_eq!(scene.node(live).unwrap().transform.position, Vec3::X);
            let action = scene.animation_mixers[root].get_action("pose").unwrap();
            assert_eq!(action.time.to_bits(), 0.5_f32.to_bits());
        }
    }

    #[test]
    fn a_complete_empty_target_row_keeps_a_clock_only_clip_running() {
        let mut prefab = Prefab::new();
        prefab.nodes.push(node("clock", Vec3::X));
        prefab.root_indices.push(0);
        let mut clip = AnimationClip::new("clock-only".into(), vec![]);
        clip.duration = 1.;
        prefab.animations.push(Arc::new(clip));
        prefab.animation_target_nodes.push(vec![]);
        let mut scene = Scene::new();
        let root = scene.instantiate(&prefab);
        tick(&mut scene, root, "clock-only", 0.5);
        let action = scene.animation_mixers[root]
            .get_action("clock-only")
            .unwrap();
        assert_eq!(action.time.to_bits(), 0.5_f32.to_bits());
        let source = scene.node(root).unwrap().children()[0];
        assert_eq!(scene.node(source).unwrap().transform.position, Vec3::X);
    }

    fn sharing_prefab() -> Prefab {
        let mut prefab = Prefab::new();
        prefab.nodes.push(node("joint", Vec3::X));
        prefab.nodes[0].morph_weights = Some(vec![0., 1.]);
        prefab.root_indices.push(0);
        let mut clip = movement("pose", 9.);
        clip.tracks.push(Track {
            meta: TrackMeta {
                path: vec!["joint".into()],
                target: TargetPath::Weights,
            },
            data: TrackData::MorphWeights(KeyframeTrack::new(
                vec![0., 1.],
                vec![
                    MorphWeightData {
                        weights: smallvec::smallvec![0., 1.],
                    },
                    MorphWeightData {
                        weights: smallvec::smallvec![1., 0.],
                    },
                ],
                InterpolationMode::Linear,
            )),
        });
        clip.events = vec![
            AnimationEvent::new(0.2, "early"),
            AnimationEvent::new(0.6, "late"),
        ];
        prefab.animations.push(Arc::new(clip));
        prefab.animation_target_nodes.push(vec![0, 0]);
        prefab
    }

    #[test]
    fn shared_prefab_clip_keeps_instance_clocks_events_morphs_and_rest_independent() {
        let prefab = sharing_prefab();
        let mut scene = Scene::new();
        let left_root = scene.instantiate(&prefab);
        let right_root = scene.instantiate(&prefab);
        let left_node = scene.node(left_root).unwrap().children()[0];
        let right_node = scene.node(right_root).unwrap().children()[0];
        let mut left = scene.animation_mixers.remove(left_root).unwrap();
        let mut right = scene.animation_mixers.remove(right_root).unwrap();
        // The ownership contract matters: curve data are shared, while the
        // actions below must retain their independent clocks, events and cursors.
        assert!(Arc::ptr_eq(
            left.get_action("pose").unwrap().clip(),
            &prefab.animations[0]
        ));
        assert!(Arc::ptr_eq(
            right.get_action("pose").unwrap().clip(),
            &prefab.animations[0]
        ));
        let lease = Arc::downgrade(&prefab.animations[0]);
        drop(prefab);
        left.play("pose");
        right.play("pose");
        left.update(0.25, &mut scene);
        right.update(0.75, &mut scene);
        assert_eq!(
            left.get_action("pose").unwrap().time.to_bits(),
            0.25_f32.to_bits()
        );
        assert_eq!(
            right.get_action("pose").unwrap().time.to_bits(),
            0.75_f32.to_bits()
        );
        assert_eq!(
            scene.node(left_node).unwrap().transform.position,
            Vec3::new(3., 0., 0.)
        );
        assert_eq!(
            scene.node(right_node).unwrap().transform.position,
            Vec3::new(7., 0., 0.)
        );
        assert_eq!(
            scene.morph_weights.get(left_node).unwrap().as_slice(),
            &[0.25, 0.75]
        );
        assert_eq!(
            scene.morph_weights.get(right_node).unwrap().as_slice(),
            &[0.75, 0.25]
        );
        assert_eq!(
            left.drain_events()
                .iter()
                .map(|event| event.name.as_str())
                .collect::<Vec<_>>(),
            ["early"]
        );
        assert_eq!(
            right
                .drain_events()
                .iter()
                .map(|event| event.name.as_str())
                .collect::<Vec<_>>(),
            ["early", "late"]
        );

        left.stop("pose");
        left.update(0., &mut scene);
        assert_eq!(scene.node(left_node).unwrap().transform.position, Vec3::X);
        assert_eq!(
            scene.node(right_node).unwrap().transform.position,
            Vec3::new(7., 0., 0.)
        );
        assert_eq!(
            scene.morph_weights.get(right_node).unwrap().as_slice(),
            &[0.75, 0.25]
        );
        drop(left);
        assert!(
            lease.upgrade().is_some(),
            "the other instance retains its immutable clip"
        );
        right.update(0.125, &mut scene);
        assert_eq!(
            right.get_action("pose").unwrap().time.to_bits(),
            0.875_f32.to_bits()
        );
        assert_eq!(
            scene.node(right_node).unwrap().transform.position,
            Vec3::new(8., 0., 0.)
        );
        assert_eq!(
            scene.morph_weights.get(right_node).unwrap().as_slice(),
            &[0.875, 0.125]
        );
        assert!(
            right.drain_events().is_empty(),
            "the first instance cannot rewind the other's marker cursor"
        );
        drop(right);
        assert!(
            lease.upgrade().is_none(),
            "dropping all instances releases the clip"
        );
    }

    #[test]
    fn editing_a_prefab_clip_detaches_data_without_changing_existing_instances() {
        let original = sharing_prefab();
        let mut edited = original.clone();
        assert!(Arc::ptr_eq(&original.animations[0], &edited.animations[0]));
        let mut scene = Scene::new();
        let original_root = scene.instantiate(&original);
        let original_node = scene.node(original_root).unwrap().children()[0];
        // Match the real publication rename: explicit private edit before the
        // new prefab is used. Existing instances must keep their original data.
        let clip = Arc::make_mut(&mut edited.animations[0]);
        clip.name = "private".into();
        let TrackData::Vector3(translation) = &mut clip.tracks[0].data else {
            panic!("translation fixture");
        };
        translation.values[1] = Vec3::new(17., 0., 0.);
        let TrackData::MorphWeights(weights) = &mut clip.tracks[1].data else {
            panic!("morph fixture");
        };
        weights.values[1].weights = smallvec::smallvec![0.25, 0.75];
        clip.events[0].name = "private-marker".into();
        assert!(!Arc::ptr_eq(&original.animations[0], &edited.animations[0]));
        let edited_root = scene.instantiate(&edited);
        let edited_node = scene.node(edited_root).unwrap().children()[0];
        let mut old = scene.animation_mixers.remove(original_root).unwrap();
        let mut new = scene.animation_mixers.remove(edited_root).unwrap();
        assert!(Arc::ptr_eq(
            old.get_action("pose").unwrap().clip(),
            &original.animations[0]
        ));
        assert!(Arc::ptr_eq(
            new.get_action("private").unwrap().clip(),
            &edited.animations[0]
        ));
        assert!(old.get_action("private").is_none());
        assert!(new.get_action("pose").is_none());
        drop(original);
        drop(edited);
        old.play("pose");
        new.play("private");
        old.update(0.5, &mut scene);
        new.update(0.5, &mut scene);
        assert_eq!(
            scene.node(original_node).unwrap().transform.position,
            Vec3::new(5., 0., 0.)
        );
        assert_eq!(
            scene.node(edited_node).unwrap().transform.position,
            Vec3::new(9., 0., 0.)
        );
        assert_eq!(
            scene.morph_weights.get(original_node).unwrap().as_slice(),
            &[0.5, 0.5]
        );
        assert_eq!(
            scene.morph_weights.get(edited_node).unwrap().as_slice(),
            &[0.125, 0.875]
        );
        assert_eq!(old.drain_events()[0].name, "early");
        assert_eq!(new.drain_events()[0].name, "private-marker");
        old.stop("pose");
        old.update(0., &mut scene);
        assert_eq!(
            scene.node(original_node).unwrap().transform.position,
            Vec3::X
        );
        assert_eq!(
            scene.node(edited_node).unwrap().transform.position,
            Vec3::new(9., 0., 0.)
        );
    }
}
