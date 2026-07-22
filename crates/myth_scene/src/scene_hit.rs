//! Scene-authoritative visual hit queries.
//!
//! This module deliberately describes visual surface selection. Navigation
//! and character collision remain separate contracts: a visual hit does not
//! imply that a character can stand at or travel to the returned position.

use bitflags::bitflags;
use glam::{Affine3A, Vec3};
use myth_core::NodeHandle;
use myth_resources::{
    BoundingBox, GaussianCloudHandle, Geometry, GeometryHandle, IndexFormat, Ray3, VertexFormat,
};
use wgpu::{PrimitiveTopology, VertexStepMode};

use crate::{GeometryQuery, GeometrySnapshot, Scene};

/// The scene representation that produced a hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SceneHitDomain {
    Mesh,
    Gaussian,
    External,
}

/// Versioned identity of the data that produced a hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SceneHitSource {
    Mesh {
        geometry: GeometryHandle,
        /// `None` is reserved for bounds-only providers that cannot retain the
        /// exact geometry allocation they observed.
        version: Option<u32>,
        /// `None` is reserved for bounds-only providers that cannot retain the
        /// exact geometry allocation they observed.
        identity: Option<u64>,
        primitive: Option<u32>,
    },
    /// Reserved for the on-demand Gaussian visual picker.
    Gaussian {
        cloud: GaussianCloudHandle,
        version: u32,
        identity: u64,
        source_identity: u64,
    },
    /// Reserved for application or integration-owned visual providers.
    External { identity: u64 },
}

/// Accuracy contract of a scene hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SceneHitQuality {
    /// Exact intersection with the queried geometry, independent of material
    /// alpha, render layers, and later screen-space composition.
    ExactSurface,
    BoundsOnly,
    /// Reconstructed from a submitted frame's rendered depth.
    RenderedDepthApproximation,
    ExternalApproximation,
}

/// One visual hit expressed in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneHit {
    pub node: NodeHandle,
    pub world_position: Vec3,
    pub world_normal: Option<Vec3>,
    pub distance: f32,
    pub domain: SceneHitDomain,
    pub source: SceneHitSource,
    pub quality: SceneHitQuality,
}

bitflags! {
    /// Capability boundaries encountered while evaluating one scene raycast.
    ///
    /// Flags are retained even when another object produces a valid hit, so a
    /// caller can distinguish an authoritative miss from a partially answered
    /// query.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub struct SceneRaycastLimitations: u32 {
        const INVALID_RAY = 1 << 0;
        const CPU_DATA_UNAVAILABLE = 1 << 1;
        const SKINNED_UNSUPPORTED = 1 << 2;
        const MORPHED_UNSUPPORTED = 1 << 3;
        const TOPOLOGY_UNSUPPORTED = 1 << 4;
        const SINGULAR_TRANSFORM = 1 << 5;
    }
}

/// Policy for a CPU scene raycast.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SceneRaycastOptions {
    /// Furthest accepted world-space distance. Positive infinity is allowed.
    pub max_distance: f32,
    /// Includes nodes or mesh components whose own visibility flag is false.
    pub include_invisible: bool,
    /// Rejects triangles whose world-space winding faces away from the ray.
    pub backface_culling: bool,
    /// Allows a bounds hit when an intersected mesh cannot be queried exactly.
    pub allow_bounds: bool,
}

impl Default for SceneRaycastOptions {
    fn default() -> Self {
        Self {
            max_distance: f32::INFINITY,
            include_invisible: false,
            backface_culling: false,
            allow_bounds: false,
        }
    }
}

/// Result and capability report for one scene raycast.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SceneRaycastOutcome {
    pub hit: Option<SceneHit>,
    pub limitations: SceneRaycastLimitations,
}

#[derive(Debug, Clone, Copy)]
struct TriangleHit {
    distance: f32,
    normal: Vec3,
    primitive: u32,
}

impl Scene {
    /// Intersects a ray with scene-authoritative mesh instances.
    ///
    /// The query uses cached world transforms, matching other read-only Scene
    /// queries. Call [`Scene::update_matrix_world`] after transform edits before
    /// asking for a hit.
    #[must_use]
    pub fn raycast<Q: GeometryQuery + ?Sized>(
        &self,
        ray: Ray3,
        geometry_query: &Q,
        options: SceneRaycastOptions,
    ) -> SceneRaycastOutcome {
        let mut outcome = SceneRaycastOutcome::default();
        let Some(ray) = Ray3::new(ray.origin, ray.direction) else {
            outcome.limitations |= SceneRaycastLimitations::INVALID_RAY;
            return outcome;
        };
        if options.max_distance.is_nan() || options.max_distance < 0.0 {
            outcome.limitations |= SceneRaycastLimitations::INVALID_RAY;
            return outcome;
        }

        // SlotMap node order is the Scene authority's deterministic order;
        // sparse component iteration is not an ordering contract.
        for (node_handle, node) in self.nodes() {
            let Some(mesh) = self.meshes.get(node_handle) else {
                continue;
            };
            if !options.include_invisible && (!node.visible || !mesh.visible) {
                continue;
            }

            let snapshot = geometry_query.get_geometry_snapshot(mesh.geometry);
            let local_bounds = snapshot
                .as_ref()
                .map(|snapshot| snapshot.geometry.bounding_box)
                .or_else(|| geometry_query.get_geometry_bbox(mesh.geometry));
            let Some(local_bounds) = local_bounds else {
                outcome.limitations |= SceneRaycastLimitations::CPU_DATA_UNAVAILABLE;
                continue;
            };
            if !local_bounds.is_finite() || !local_bounds.min.cmple(local_bounds.max).all() {
                outcome.limitations |= SceneRaycastLimitations::CPU_DATA_UNAVAILABLE;
                continue;
            }

            let world_transform = node.transform.world_matrix;
            let world_bounds = local_bounds.transform(&world_transform);
            if !world_bounds.is_finite() {
                outcome.limitations |= SceneRaycastLimitations::SINGULAR_TRANSFORM;
                continue;
            }
            let Some(bounds_distance) = intersect_aabb(
                ray.origin,
                ray.direction,
                world_bounds,
                options.max_distance,
            ) else {
                continue;
            };

            let source = snapshot.as_ref().map_or_else(
                || mesh_source(mesh.geometry, None, None, None),
                |snapshot| source_from_snapshot(mesh.geometry, snapshot, None),
            );

            if self.skins.contains_key(node_handle) {
                outcome.limitations |= SceneRaycastLimitations::SKINNED_UNSUPPORTED;
                consider_bounds(
                    &mut outcome.hit,
                    options,
                    node_handle,
                    ray,
                    bounds_distance,
                    source,
                );
                continue;
            }

            let scene_has_morph_state = self.morph_weights.contains_key(node_handle)
                || !mesh.morph_target_influences().is_empty();
            if scene_has_morph_state
                || snapshot
                    .as_ref()
                    .is_some_and(|snapshot| snapshot.geometry.has_morph_targets())
            {
                outcome.limitations |= SceneRaycastLimitations::MORPHED_UNSUPPORTED;
                consider_bounds(
                    &mut outcome.hit,
                    options,
                    node_handle,
                    ray,
                    bounds_distance,
                    source,
                );
                continue;
            }

            let linear = world_transform.matrix3;
            let determinant = linear.determinant();
            let basis_product =
                linear.x_axis.length() * linear.y_axis.length() * linear.z_axis.length();
            if !determinant.is_finite()
                || !basis_product.is_finite()
                || basis_product == 0.0
                || determinant.abs() <= f32::EPSILON * basis_product
            {
                outcome.limitations |= SceneRaycastLimitations::SINGULAR_TRANSFORM;
                consider_bounds(
                    &mut outcome.hit,
                    options,
                    node_handle,
                    ray,
                    bounds_distance,
                    source,
                );
                continue;
            }

            let Some(snapshot) = snapshot else {
                outcome.limitations |= SceneRaycastLimitations::CPU_DATA_UNAVAILABLE;
                consider_bounds(
                    &mut outcome.hit,
                    options,
                    node_handle,
                    ray,
                    bounds_distance,
                    source,
                );
                continue;
            };
            let geometry = &snapshot.geometry;

            if geometry.topology != PrimitiveTopology::TriangleList {
                outcome.limitations |= SceneRaycastLimitations::TOPOLOGY_UNSUPPORTED;
                consider_bounds(
                    &mut outcome.hit,
                    options,
                    node_handle,
                    ray,
                    bounds_distance,
                    source,
                );
                continue;
            }

            let inverse = world_transform.inverse();
            let local_origin = inverse.transform_point3(ray.origin);
            let local_direction = inverse.transform_vector3(ray.direction);
            if !local_origin.is_finite() || !local_direction.is_finite() {
                outcome.limitations |= SceneRaycastLimitations::SINGULAR_TRANSFORM;
                consider_bounds(
                    &mut outcome.hit,
                    options,
                    node_handle,
                    ray,
                    bounds_distance,
                    source,
                );
                continue;
            }
            if intersect_aabb(
                local_origin,
                local_direction,
                local_bounds,
                options.max_distance,
            )
            .is_none()
            {
                continue;
            }

            match intersect_geometry(
                ray,
                geometry,
                world_transform,
                options.max_distance,
                options.backface_culling,
            ) {
                Ok(Some(triangle_hit)) => {
                    let hit = SceneHit {
                        node: node_handle,
                        world_position: ray.at(triangle_hit.distance),
                        world_normal: Some(triangle_hit.normal),
                        distance: triangle_hit.distance,
                        domain: SceneHitDomain::Mesh,
                        source: source_from_snapshot(
                            mesh.geometry,
                            &snapshot,
                            Some(triangle_hit.primitive),
                        ),
                        quality: SceneHitQuality::ExactSurface,
                    };
                    consider_nearest(&mut outcome.hit, hit);
                }
                Ok(None) => {}
                Err(()) => {
                    outcome.limitations |= SceneRaycastLimitations::CPU_DATA_UNAVAILABLE;
                    consider_bounds(
                        &mut outcome.hit,
                        options,
                        node_handle,
                        ray,
                        bounds_distance,
                        source,
                    );
                }
            }
        }

        outcome
    }
}

fn source_from_snapshot(
    geometry: GeometryHandle,
    snapshot: &GeometrySnapshot,
    primitive: Option<u32>,
) -> SceneHitSource {
    mesh_source(
        geometry,
        Some(snapshot.version),
        Some(snapshot.identity),
        primitive,
    )
}

const fn mesh_source(
    geometry: GeometryHandle,
    version: Option<u32>,
    identity: Option<u64>,
    primitive: Option<u32>,
) -> SceneHitSource {
    SceneHitSource::Mesh {
        geometry,
        version,
        identity,
        primitive,
    }
}

fn consider_bounds(
    nearest: &mut Option<SceneHit>,
    options: SceneRaycastOptions,
    node: NodeHandle,
    ray: Ray3,
    distance: f32,
    source: SceneHitSource,
) {
    if !options.allow_bounds {
        return;
    }
    consider_nearest(
        nearest,
        SceneHit {
            node,
            world_position: ray.at(distance),
            world_normal: None,
            distance,
            domain: SceneHitDomain::Mesh,
            source,
            quality: SceneHitQuality::BoundsOnly,
        },
    );
}

fn consider_nearest(nearest: &mut Option<SceneHit>, candidate: SceneHit) {
    // Strict comparison intentionally preserves Scene iteration order for ties.
    if nearest
        .as_ref()
        .is_none_or(|current| candidate.distance < current.distance)
    {
        *nearest = Some(candidate);
    }
}

fn intersect_aabb(
    origin: Vec3,
    direction: Vec3,
    bounds: BoundingBox,
    max_distance: f32,
) -> Option<f32> {
    if !origin.is_finite()
        || !direction.is_finite()
        || !bounds.is_finite()
        || !bounds.min.cmple(bounds.max).all()
    {
        return None;
    }

    let mut entry = 0.0_f32;
    let mut exit = max_distance;
    for axis in 0..3 {
        let origin_axis = origin[axis];
        let direction_axis = direction[axis];
        let min_axis = bounds.min[axis];
        let max_axis = bounds.max[axis];
        if direction_axis == 0.0 {
            if origin_axis < min_axis || origin_axis > max_axis {
                return None;
            }
            continue;
        }

        let inverse = direction_axis.recip();
        let mut near = (min_axis - origin_axis) * inverse;
        let mut far = (max_axis - origin_axis) * inverse;
        if near > far {
            std::mem::swap(&mut near, &mut far);
        }
        entry = entry.max(near);
        exit = exit.min(far);
        if exit < entry {
            return None;
        }
    }
    Some(entry)
}

fn intersect_geometry(
    ray: Ray3,
    geometry: &Geometry,
    world_transform: Affine3A,
    max_distance: f32,
    backface_culling: bool,
) -> Result<Option<TriangleHit>, ()> {
    let positions = geometry.get_attribute("position").ok_or(())?;
    if positions.format != VertexFormat::Float32x3
        || positions.step_mode != VertexStepMode::Vertex
        || positions.stride < 12
        || positions.data.is_none()
    {
        return Err(());
    }

    let element_count = geometry
        .index_attribute()
        .map_or(positions.count, |indices| indices.count);
    let start = geometry.draw_range.start.min(element_count);
    let end = geometry.draw_range.end.min(element_count);
    if end <= start {
        return Ok(None);
    }

    let triangle_count = (end - start) / 3;
    let mut nearest = None;
    for primitive in 0..triangle_count {
        let first = start + primitive * 3;
        let indices = if let Some(index_attribute) = geometry.index_attribute() {
            [
                read_index(index_attribute, first)?,
                read_index(index_attribute, first + 1)?,
                read_index(index_attribute, first + 2)?,
            ]
        } else {
            [first, first + 1, first + 2]
        };
        if indices.iter().any(|&index| index >= positions.count) {
            return Err(());
        }

        let a = world_transform.transform_point3(read_position(positions, indices[0])?);
        let b = world_transform.transform_point3(read_position(positions, indices[1])?);
        let c = world_transform.transform_point3(read_position(positions, indices[2])?);
        let Some((distance, normal)) =
            intersect_triangle(ray, a, b, c, max_distance, backface_culling)
        else {
            continue;
        };
        let candidate = TriangleHit {
            distance,
            normal,
            primitive,
        };
        if nearest
            .as_ref()
            .is_none_or(|current: &TriangleHit| distance < current.distance)
        {
            nearest = Some(candidate);
        }
    }
    Ok(nearest)
}

fn read_position(attribute: &myth_resources::Attribute, index: u32) -> Result<Vec3, ()> {
    let data = attribute.data.as_ref().ok_or(())?;
    let index_offset = u64::from(index).checked_mul(attribute.stride).ok_or(())?;
    let offset =
        usize::try_from(attribute.offset.checked_add(index_offset).ok_or(())?).map_err(|_| ())?;
    let bytes = data
        .get(offset..offset.checked_add(12).ok_or(())?)
        .ok_or(())?;
    let x = f32::from_ne_bytes(bytes[0..4].try_into().map_err(|_| ())?);
    let y = f32::from_ne_bytes(bytes[4..8].try_into().map_err(|_| ())?);
    let z = f32::from_ne_bytes(bytes[8..12].try_into().map_err(|_| ())?);
    let position = Vec3::new(x, y, z);
    position.is_finite().then_some(position).ok_or(())
}

fn read_index(attribute: &myth_resources::IndexAttribute, index: u32) -> Result<u32, ()> {
    let data = attribute.data.as_ref().ok_or(())?;
    match attribute.format {
        IndexFormat::Uint16 => {
            let offset = (index as usize).checked_mul(2).ok_or(())?;
            let bytes = data
                .get(offset..offset.checked_add(2).ok_or(())?)
                .ok_or(())?;
            Ok(u32::from(u16::from_ne_bytes(
                bytes.try_into().map_err(|_| ())?,
            )))
        }
        IndexFormat::Uint32 => {
            let offset = (index as usize).checked_mul(4).ok_or(())?;
            let bytes = data
                .get(offset..offset.checked_add(4).ok_or(())?)
                .ok_or(())?;
            Ok(u32::from_ne_bytes(bytes.try_into().map_err(|_| ())?))
        }
    }
}

fn intersect_triangle(
    ray: Ray3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    max_distance: f32,
    backface_culling: bool,
) -> Option<(f32, Vec3)> {
    let side_b = b - a;
    let side_c = c - a;
    let cross = ray.direction.cross(side_c);
    let determinant = side_b.dot(cross);
    let determinant_tolerance = f32::EPSILON * side_b.length() * side_c.length();
    if !determinant_tolerance.is_finite()
        || (backface_culling && determinant <= determinant_tolerance)
        || (!backface_culling && determinant.abs() <= determinant_tolerance)
    {
        return None;
    }

    let inverse_determinant = determinant.recip();
    let from_a = ray.origin - a;
    let barycentric_b = from_a.dot(cross) * inverse_determinant;
    if !(0.0..=1.0).contains(&barycentric_b) {
        return None;
    }
    let barycentric_cross = from_a.cross(side_b);
    let barycentric_c = ray.direction.dot(barycentric_cross) * inverse_determinant;
    if barycentric_c < 0.0 || barycentric_b + barycentric_c > 1.0 {
        return None;
    }

    let distance = side_c.dot(barycentric_cross) * inverse_determinant;
    if distance < 0.0 || distance > max_distance {
        return None;
    }
    let normal = side_b.cross(side_c).try_normalize()?;
    Some((distance, normal))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::{Quat, Vec3};
    use myth_resources::{Attribute, MaterialHandle, Mesh};
    use rustc_hash::FxHashMap;
    use slotmap::SlotMap;

    use super::*;

    #[derive(Clone, Copy)]
    enum Indices {
        None,
        U16,
        U32,
    }

    #[derive(Default)]
    struct TestGeometryQuery {
        handles: SlotMap<GeometryHandle, ()>,
        entries: FxHashMap<GeometryHandle, GeometrySnapshot>,
    }

    impl TestGeometryQuery {
        fn insert(&mut self, geometry: Geometry, version: u32, identity: u64) -> GeometryHandle {
            let handle = self.handles.insert(());
            self.entries.insert(
                handle,
                GeometrySnapshot {
                    geometry: Arc::new(geometry),
                    version,
                    identity,
                },
            );
            handle
        }
    }

    impl GeometryQuery for TestGeometryQuery {
        fn get_geometry_bbox(&self, handle: GeometryHandle) -> Option<BoundingBox> {
            self.entries
                .get(&handle)
                .map(|entry| entry.geometry.bounding_box)
        }

        fn get_geometry_snapshot(&self, handle: GeometryHandle) -> Option<GeometrySnapshot> {
            self.entries.get(&handle).cloned()
        }
    }

    fn triangle_geometry(indices: Indices) -> Geometry {
        let positions = [
            [9.0_f32, -1.0, 0.0],
            [11.0, -1.0, 0.0],
            [10.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut geometry = Geometry::new();
        geometry.set_attribute(
            "position",
            Attribute::new_planar(&positions, VertexFormat::Float32x3),
        );
        match indices {
            Indices::None => {}
            Indices::U16 => geometry.set_indices(&[0, 1, 2, 3, 4, 5]),
            Indices::U32 => geometry.set_indices_u32(&[0, 1, 2, 3, 4, 5]),
        }
        geometry.draw_range = 3..6;
        geometry
    }

    fn add_mesh(scene: &mut Scene, geometry: GeometryHandle, z: f32) -> NodeHandle {
        let node = scene.add_mesh(Mesh::new(geometry, MaterialHandle::default()));
        scene
            .edit_node(node)
            .set_position(1.0, 2.0, z)
            .set_scale_xyz(2.0, 0.5, 1.5)
            .set_rotation(Quat::from_rotation_z(0.35));
        node
    }

    #[test]
    fn cpu_scene_raycast_conformance() {
        for (case, indices) in [Indices::None, Indices::U16, Indices::U32]
            .into_iter()
            .enumerate()
        {
            let mut query = TestGeometryQuery::default();
            let geometry = query.insert(triangle_geometry(indices), 7, 100 + case as u64);
            let mut scene = Scene::new();
            let node = add_mesh(&mut scene, geometry, 4.0);
            scene.update_matrix_world();

            let hit = scene
                .raycast(
                    Ray3::new(Vec3::new(1.0, 2.0, 0.0), Vec3::Z).unwrap(),
                    &query,
                    SceneRaycastOptions::default(),
                )
                .hit
                .expect("transformed triangle must be hit");
            assert_eq!(hit.node, node);
            assert_eq!(hit.quality, SceneHitQuality::ExactSurface);
            assert!((hit.distance - 4.0).abs() < 1.0e-5);
            assert!(
                hit.world_position
                    .abs_diff_eq(Vec3::new(1.0, 2.0, 4.0), 1.0e-5)
            );
            assert!(hit.world_normal.unwrap().abs_diff_eq(Vec3::Z, 1.0e-5));
            assert_eq!(
                hit.source,
                SceneHitSource::Mesh {
                    geometry,
                    version: Some(7),
                    identity: Some(100 + case as u64),
                    primitive: Some(0),
                }
            );
        }

        let mut query = TestGeometryQuery::default();
        let exact_geometry = query.insert(triangle_geometry(Indices::U16), 3, 301);
        let mut unavailable_geometry = triangle_geometry(Indices::U16);
        unavailable_geometry
            .get_attribute_mut("position")
            .unwrap()
            .data = None;
        let unavailable_geometry = query.insert(unavailable_geometry, 4, 401);

        let mut scene = Scene::new();
        let far = add_mesh(&mut scene, exact_geometry, 5.0);
        let near_first = add_mesh(&mut scene, exact_geometry, 2.0);
        let near_tie = add_mesh(&mut scene, exact_geometry, 2.0);
        let hidden = add_mesh(&mut scene, exact_geometry, 1.0);
        scene.edit_node(hidden).set_visible(false);
        let unavailable = add_mesh(&mut scene, unavailable_geometry, 0.5);
        scene.update_matrix_world();

        let ray = Ray3::new(Vec3::new(1.0, 2.0, 0.0), Vec3::Z).unwrap();
        let exact = scene.raycast(ray, &query, SceneRaycastOptions::default());
        assert_eq!(exact.hit.unwrap().node, near_first);
        assert_ne!(exact.hit.unwrap().node, near_tie);
        assert_ne!(exact.hit.unwrap().node, far);
        assert!(
            exact
                .limitations
                .contains(SceneRaycastLimitations::CPU_DATA_UNAVAILABLE)
        );

        let invisible = scene.raycast(
            ray,
            &query,
            SceneRaycastOptions {
                include_invisible: true,
                ..Default::default()
            },
        );
        assert_eq!(invisible.hit.unwrap().node, hidden);

        let bounds = scene.raycast(
            ray,
            &query,
            SceneRaycastOptions {
                allow_bounds: true,
                ..Default::default()
            },
        );
        let bounds_hit = bounds.hit.unwrap();
        assert_eq!(bounds_hit.node, unavailable);
        assert_eq!(bounds_hit.quality, SceneHitQuality::BoundsOnly);
        assert!(bounds_hit.world_normal.is_none());
        assert_eq!(
            bounds_hit.source,
            SceneHitSource::Mesh {
                geometry: unavailable_geometry,
                version: Some(4),
                identity: Some(401),
                primitive: None,
            }
        );
    }
}
