//! Explicit Cedar Crossing character colliders. Rendering never grants collision
//! coverage: height pages, P8 bridge regions and P6 obstacle cells load separately.
//! Rocks and explicitly named live tree trunks use source triangles. Legacy
//! tree-0 prototypes retain their small trunk proxy; foliage stays nonblocking.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
    time::Instant,
};

use myth::{
    app::{StreamedWalkAdvance, TerrainWalkSession, WalkCommand, WalkControls, WalkControlsError},
    assets::{AssetServer, terrain::*},
    math::{Affine3A, DVec3, Quat, Vec3},
    prelude::{Engine, Geometry, GeometryHandle, NodeHandle, Scene},
    resources::{
        BoundingBox, CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds,
        CharacterCollisionQuery, CharacterCollisionQueryError, CompositeCollision, OrientedCapsule,
        TriangleMeshCollider, VerticalCapsule,
    },
    scene::{OriginToken, TerrainInstance},
    terrain::content::{ContentKind, ContentPrototype},
};
use serde_json::{Value, json};

const MAX_TRIANGLES: usize = 8192;
const MAX_CACHED_TRIANGLES: usize = 200_000;
const BIN_M: f32 = 4.0;
// Also covers the controller's conservative ten-substep recovery envelope on
// long display frames, plus Cedar's largest registered obstacle reach.
const SURFACE_RADIUS: f64 = 64.0;

fn error(message: impl std::fmt::Display) -> myth::Error {
    myth::Error::General(format!("showcase character collision: {message}"))
}
fn overlaps(a: BoundingBox, b: BoundingBox) -> bool {
    a.min.cmple(b.max).all() && a.max.cmpge(b.min).all()
}
fn blocking_prototype(prototype: &ContentPrototype) -> bool {
    prototype.kind != ContentKind::Tree
        || prototype.binding_slot == "tree-0"
        || prototype.binding_slot.ends_with("-trunk")
}
fn collision_shape(prototype: &ContentPrototype) -> &'static str {
    if prototype.kind == ContentKind::Tree {
        if prototype.binding_slot == "tree-0" {
            "trunk_box"
        } else {
            "source_trunk_triangles"
        }
    } else {
        "source_triangles"
    }
}
fn triangle_bounds(points: [Vec3; 3]) -> BoundingBox {
    BoundingBox {
        min: points[0].min(points[1]).min(points[2]),
        max: points[0].max(points[1]).max(points[2]),
    }
}

/// Spatial indexing happens once per static mesh / local prototype. Narrow
/// phase sees only triangles touched by each actual capsule query. The complete
/// transaction envelope separately authorizes coverage for all of its queries.
#[derive(Default)]
struct TriangleIndex {
    triangles: Vec<[Vec3; 3]>,
    bounds: Vec<BoundingBox>,
    bins: BTreeMap<(i32, i32), Vec<usize>>,
    overall_bounds: Option<BoundingBox>,
}
impl TriangleIndex {
    fn insert(&mut self, points: [Vec3; 3]) -> myth::Result<()> {
        if points.iter().any(|p| !p.is_finite()) {
            return Err(error("non-finite collider vertex"));
        }
        if (points[1] - points[0])
            .cross(points[2] - points[0])
            .length_squared()
            == 0.0
        {
            return Ok(());
        }
        if self.triangles.len() >= MAX_CACHED_TRIANGLES {
            return Err(error("cached triangle budget exceeded"));
        }
        let bounds = triangle_bounds(points);
        let (x0, x1, z0, z1) = bin_range(bounds)?;
        self.overall_bounds = Some(self.overall_bounds.map_or(bounds, |old| BoundingBox {
            min: old.min.min(bounds.min),
            max: old.max.max(bounds.max),
        }));
        let index = self.triangles.len();
        self.triangles.push(points);
        self.bounds.push(bounds);
        for z in z0..=z1 {
            for x in x0..=x1 {
                self.bins.entry((x, z)).or_default().push(index);
            }
        }
        Ok(())
    }
    fn append_near(
        &self,
        world: Affine3A,
        envelope: BoundingBox,
        output: &mut Vec<[Vec3; 3]>,
        candidates: &mut usize,
    ) -> myth::Result<()> {
        let local = envelope.transform(&world.inverse());
        let (x0, x1, z0, z1) = bin_range(local)?;
        let mut selected = BTreeSet::new();
        for z in z0..=z1 {
            for x in x0..=x1 {
                if let Some(indices) = self.bins.get(&(x, z)) {
                    selected.extend(indices.iter().copied());
                }
            }
        }
        *candidates += selected.len();
        for index in selected {
            if !overlaps(local, self.bounds[index]) {
                continue;
            }
            let points = self.triangles[index].map(|p| world.transform_point3(p));
            if !overlaps(envelope, triangle_bounds(points)) {
                continue;
            }
            if output.len() >= MAX_TRIANGLES {
                return Err(error("capsule query triangle budget exceeded"));
            }
            output.push(points);
        }
        Ok(())
    }
}
fn bin_range(bounds: BoundingBox) -> myth::Result<(i32, i32, i32, i32)> {
    if !bounds.is_finite() || bounds.min.abs().max(bounds.max.abs()).max_element() > 1_000_000.0 {
        return Err(error(
            "collider index exceeds this local-map coordinate budget",
        ));
    }
    let (x0, x1, z0, z1) = (
        (bounds.min.x / BIN_M).floor() as i32,
        (bounds.max.x / BIN_M).floor() as i32,
        (bounds.min.z / BIN_M).floor() as i32,
        (bounds.max.z / BIN_M).floor() as i32,
    );
    if i64::from(x1 - x0 + 1) * i64::from(z1 - z0 + 1) > 4096 {
        return Err(error("collider spatial-query budget exceeded"));
    }
    Ok((x0, x1, z0, z1))
}
fn index_geometry(
    geometry: &Geometry,
    world: Affine3A,
    index: &mut TriangleIndex,
) -> myth::Result<()> {
    if geometry.topology != wgpu::PrimitiveTopology::TriangleList || geometry.has_morph_targets() {
        return Err(error("obstacles require static triangle geometry"));
    }
    let positions = geometry
        .get_attribute("position")
        .ok_or_else(|| error("missing CPU positions"))?;
    if positions.format != wgpu::VertexFormat::Float32x3
        || positions.step_mode != wgpu::VertexStepMode::Vertex
    {
        return Err(error("obstacle positions must be Float32x3 vertices"));
    }
    let indices = geometry.index_attribute();
    let count = indices.map_or(positions.count, |i| i.count);
    let start = geometry.draw_range.start.min(count);
    let end = geometry.draw_range.end.min(count);
    if (end - start) % 3 != 0 {
        return Err(error("incomplete triangle draw range"));
    }
    let read = |element: u32| -> myth::Result<Vec3> {
        let vertex = if let Some(indices) = indices {
            let bytes = indices
                .data
                .as_ref()
                .ok_or_else(|| error("missing CPU indices"))?;
            let width = match indices.format {
                wgpu::IndexFormat::Uint16 => 2,
                wgpu::IndexFormat::Uint32 => 4,
            };
            let offset = element as usize * width;
            let slice = bytes
                .get(offset..offset + width)
                .ok_or_else(|| error("invalid index range"))?;
            if width == 2 {
                u32::from(u16::from_ne_bytes(slice.try_into().unwrap()))
            } else {
                u32::from_ne_bytes(slice.try_into().unwrap())
            }
        } else {
            element
        };
        if vertex >= positions.count {
            return Err(error("invalid position index"));
        }
        let point = positions
            .read_vec3(vertex)
            .ok_or_else(|| error("unavailable CPU position data"))?;
        Ok(world.transform_point3(point))
    };
    for first in (start..end).step_by(3) {
        index.insert([read(first)?, read(first + 1)?, read(first + 2)?])?;
    }
    Ok(())
}

struct GeometryStamp {
    handle: GeometryHandle,
    version: u32,
    identity: u64,
}
impl GeometryStamp {
    fn current(&self, assets: &AssetServer) -> bool {
        assets
            .geometries
            .get_entry_with_identity(self.handle)
            .is_some_and(|(_, version, identity)| {
                version == self.version && identity == self.identity
            })
    }
}
struct NodeStamp {
    node: NodeHandle,
    parent: Option<NodeHandle>,
    position: Vec3,
    rotation: Quat,
    scale: Vec3,
}
fn node_stamps(scene: &Scene, node: NodeHandle) -> myth::Result<Vec<NodeStamp>> {
    let mut stamps = vec![];
    let mut next = Some(node);
    while let Some(handle) = next {
        let node = scene
            .node(handle)
            .ok_or_else(|| error("missing collider node"))?;
        stamps.push(NodeStamp {
            node: handle,
            parent: node.parent(),
            position: node.transform.position,
            rotation: node.transform.rotation,
            scale: node.transform.scale,
        });
        next = node.parent();
    }
    Ok(stamps)
}
fn stamps_current(scene: &Scene, stamps: &[NodeStamp]) -> bool {
    stamps.iter().all(|s| {
        scene.node(s.node).is_some_and(|n| {
            n.parent() == s.parent
                && n.transform.position == s.position
                && n.transform.rotation == s.rotation
                && n.transform.scale == s.scale
        })
    })
}
struct StaticMesh {
    node: NodeHandle,
    geometry: GeometryStamp,
    ancestors: Vec<NodeStamp>,
}
struct Prototype {
    stamp: GeometryStamp,
    bounds: BoundingBox,
    triangles: Arc<TriangleIndex>,
}
struct SurfaceStream {
    request: Option<TerrainContentSourceRequest>,
    stream: Option<TerrainContentStreamer>,
    ignored: bool,
}
struct Prepared {
    obstacles: BoundedCollider,
    linear: TerrainLinearCollisionSnapshot,
    surfaces: Vec<Arc<TerrainContentSnapshot>>,
}
struct BoundedCollider {
    bounds: BoundingBox,
    shapes: Vec<ColliderShape>,
    query_count: Cell<usize>,
    max_query_triangles: Cell<usize>,
    query_triangles: Cell<usize>,
    query_triangle_candidates: Cell<usize>,
    coverage_rejection: RefCell<Option<Value>>,
    failure: RefCell<Option<myth::Error>>,
}
struct ColliderShape {
    index: Arc<TriangleIndex>,
    world: Affine3A,
    bounds: BoundingBox,
}

/// A complete, guarded camera boom query. Distance includes the caller's
/// stand-off margin; it never imposes a minimum which could push through a wall.
pub struct CameraBoom {
    pub distance: f32,
    pub hit: Option<CapsuleCastHit>,
    pub anchor_clear: bool,
}

/// Placement rejection is a completed clean-candidate search, independently of
/// asynchronous residency and provider failures. It never moves the controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpawnOutcome {
    Pending,
    Spawned,
    Rejected,
}

impl BoundedCollider {
    fn query_mesh(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        movement: Vec3,
    ) -> Result<TriangleMeshCollider, CharacterCollisionQueryError> {
        self.query_count.set(self.query_count.get() + 1);
        let bounds =
            CharacterCollisionBounds::closed_oriented_capsule_sweep(center, capsule, movement)?;
        if !self.bounds.min.cmple(bounds.min()).all() || !self.bounds.max.cmpge(bounds.max()).all()
        {
            *self.coverage_rejection.borrow_mut() = Some(json!({
                "center":center.to_array(), "movement":movement.to_array(),
                "capsule_radius":capsule.radius, "capsule_half_axis":capsule.half_axis.to_array(),
                "query_min":bounds.min().to_array(), "query_max":bounds.max().to_array(),
                "prepared_min":self.bounds.min.to_array(), "prepared_max":self.bounds.max.to_array(),
                "beyond_min_m":(self.bounds.min-bounds.min()).max(Vec3::ZERO).to_array(),
                "beyond_max_m":(bounds.max()-self.bounds.max).max(Vec3::ZERO).to_array()
            }));
            return Err(self.fail(error(format!(
                "capsule query exceeds prepared collision coverage: center={center:?}, movement={movement:?}, query={:?}..{:?}, prepared={:?}..{:?}",
                bounds.min(), bounds.max(), self.bounds.min, self.bounds.max
            ))));
        }
        let bounds = BoundingBox {
            min: bounds.min(),
            max: bounds.max(),
        };
        let mut triangles = Vec::new();
        let mut candidates = 0;
        let result = self
            .shapes
            .iter()
            .filter(|shape| overlaps(bounds, shape.bounds))
            .try_for_each(|shape| {
                shape
                    .index
                    .append_near(shape.world, bounds, &mut triangles, &mut candidates)
            });
        self.query_triangle_candidates
            .set(self.query_triangle_candidates.get() + candidates);
        self.query_triangles
            .set(self.query_triangles.get() + triangles.len());
        self.max_query_triangles
            .set(self.max_query_triangles.get().max(triangles.len()));
        result.map_err(|e| self.fail(e))?;
        TriangleMeshCollider::new(triangles).map_err(|e| self.fail(error(e)))
    }
    fn fail(&self, failure: myth::Error) -> CharacterCollisionQueryError {
        *self.failure.borrow_mut() = Some(failure);
        // StreamedWalkSession must roll the controller back before the wrapper
        // reports an adapter error. A failed query is never empty space.
        CharacterCollisionQueryError::Unavailable
    }
}
impl CharacterCollisionQuery for BoundedCollider {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.oriented_capsule_overlap(center, capsule.into())
    }
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.oriented_capsule_cast(center, capsule.into(), movement)
    }
    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.query_mesh(center, capsule, Vec3::ZERO)?
            .oriented_capsule_overlap(center, capsule)
    }
    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.query_mesh(center, capsule, movement)?
            .oriented_capsule_cast(center, capsule, movement)
    }
}

/// This example registers one immutable Cedar Crossing terrain, four authored
/// masonry batches, nearby rock/trunk source triangles and legacy trunk proxies.
/// Recreate it after editing/reloading/rebasing the map. Grass and water do not
/// block characters. It is intentionally not an automatic visual-mesh physics world.
pub struct CollisionWorld {
    owner: NodeHandle,
    origin: OriginToken,
    instance: TerrainInstance,
    source: Arc<TerrainSource>,
    terrain_ancestors: Vec<NodeStamp>,
    translation: DVec3,
    walk: TerrainWalkSession,
    linear_request: Option<TerrainLinearSourceRequest>,
    linear_stream: Option<TerrainLinearStreamer>,
    surfaces: Vec<SurfaceStream>,
    prototypes: HashMap<GeometryHandle, Prototype>,
    static_meshes: Vec<StaticMesh>,
    static_triangles: Arc<TriangleIndex>,
    triangles_this_frame: usize,
    query_count: usize,
    query_triangles: usize,
    query_triangle_candidates: usize,
    query_high_water_triangles: usize,
    coverage_rejection: Option<Value>,
    prepare_count: u64,
    prepare_ms: f64,
    simulation_ms: f64,
    obstacle_instances: usize,
    pending_frames: u64,
    ready_frames: u64,
    spawn_rejected: bool,
    rejected_spawns: u64,
    last_error: Option<String>,
}
impl CollisionWorld {
    pub fn new(engine: &Engine) -> myth::Result<Self> {
        let scene = engine
            .scene_manager
            .active_scene()
            .ok_or_else(|| error("no active map"))?;
        let (owner, instance) = scene
            .terrain_instances
            .iter()
            .next()
            .ok_or_else(|| error("map has no terrain"))?;
        let source = engine
            .assets
            .terrain_source(instance.asset)
            .ok_or_else(|| error("terrain source unavailable"))?;
        let terrain_ancestors = node_stamps(scene, owner)?;
        let mut translation = DVec3::ZERO;
        for stamp in &terrain_ancestors {
            if stamp.scale != Vec3::ONE
                || stamp.rotation.x != 0.0
                || stamp.rotation.y != 0.0
                || stamp.rotation.z != 0.0
                || stamp.rotation.w.abs() != 1.0
                || !stamp.position.is_finite()
            {
                return Err(error(
                    "terrain collision requires translation-only ancestors",
                ));
            }
            translation += stamp.position.as_dvec3();
        }
        let linear: Vec<_> = source
            .root
            .content_refs
            .iter()
            .filter(|r| r.kind == "myth.linear-content")
            .collect();
        if linear.len() != 1 {
            return Err(error("Cedar Crossing requires one P8 content source"));
        }
        let linear_request = Some(TerrainLinearSourceRequest::start(
            source.clone(),
            linear[0].clone(),
            TerrainLinearSourceLimits::default(),
        )?);
        let mut surfaces = vec![];
        for reference in &source.root.content_refs {
            if reference.kind == "myth.surface-content" {
                surfaces.push(SurfaceStream {
                    request: Some(TerrainContentSourceRequest::start(
                        source.clone(),
                        reference.clone(),
                        TerrainContentSourceLimits::default(),
                    )?),
                    stream: None,
                    ignored: false,
                });
            }
        }
        if surfaces.len() > 4 || surfaces.is_empty() {
            return Err(error("unexpected surface content source count"));
        }
        let mut static_meshes = vec![];
        let mut static_triangles = TriangleIndex::default();
        for (node, mesh) in scene.meshes.iter() {
            if scene.is_terrain_generated_node(node) || !mesh.cast_shadows {
                continue;
            }
            let (geometry, version, identity) = engine
                .assets
                .geometries
                .get_entry_with_identity(mesh.geometry)
                .ok_or_else(|| error("bridge geometry unavailable"))?;
            let world = scene
                .world_transform(node)
                .ok_or_else(|| error("bridge transform unavailable"))?;
            index_geometry(&geometry, world, &mut static_triangles)?;
            static_meshes.push(StaticMesh {
                node,
                geometry: GeometryStamp {
                    handle: mesh.geometry,
                    version,
                    identity,
                },
                ancestors: node_stamps(scene, node)?,
            });
        }
        if static_meshes.len() != 4 {
            return Err(error(
                "register Cedar's four authored masonry batches before adding the character",
            ));
        }
        let origin = scene.world_origin();
        Ok(Self {
            owner,
            origin: scene.origin_token(),
            instance: instance.clone(),
            source,
            terrain_ancestors,
            translation,
            walk: TerrainWalkSession::new(
                &engine.assets,
                owner,
                origin.base_cells,
                origin.height_m,
            ),
            linear_request,
            linear_stream: None,
            surfaces,
            prototypes: HashMap::new(),
            static_meshes,
            static_triangles: Arc::new(static_triangles),
            triangles_this_frame: 0,
            query_count: 0,
            query_triangles: 0,
            query_triangle_candidates: 0,
            query_high_water_triangles: 0,
            coverage_rejection: None,
            prepare_count: 0,
            prepare_ms: 0.0,
            simulation_ms: 0.0,
            obstacle_instances: 0,
            pending_frames: 0,
            ready_frames: 0,
            spawn_rejected: false,
            rejected_spawns: 0,
            last_error: None,
        })
    }
    fn validate(&self, engine: &Engine) -> myth::Result<()> {
        let scene = engine
            .scene_manager
            .active_scene()
            .ok_or_else(|| error("map removed"))?;
        if !self.origin.is_current(scene)
            || scene.terrain_instance(self.owner) != Some(&self.instance)
            || !stamps_current(scene, &self.terrain_ancestors)
            || !engine
                .assets
                .terrain_source(self.instance.asset)
                .is_some_and(|s| Arc::ptr_eq(&s, &self.source))
        {
            return Err(error(
                "map source, owner or coordinate frame changed; re-enter character mode",
            ));
        }
        for mesh in &self.static_meshes {
            if !stamps_current(scene, &mesh.ancestors)
                || !mesh.geometry.current(&engine.assets)
                || !scene.node(mesh.node).is_some_and(|n| n.visible)
                || !scene.meshes.get(mesh.node).is_some_and(|m| {
                    m.geometry == mesh.geometry.handle && m.visible && m.cast_shadows
                })
            {
                return Err(error("registered masonry changed; re-enter character mode"));
            }
        }
        if self
            .prototypes
            .values()
            .any(|p| !p.stamp.current(&engine.assets))
        {
            return Err(error(
                "registered obstacle prototype changed; re-enter character mode",
            ));
        }
        Ok(())
    }
    fn focus(&self, scene: &Scene, local: Vec3) -> myth::Result<TerrainContentFocus> {
        let local =
            local.as_dvec3() - self.translation - DVec3::from_array(self.instance.anchor_offset_m);
        let mut base_cells = [0; 2];
        let mut offset_m = [0.0; 2];
        for axis in 0..2 {
            let metric = self.source.root.grid.cell_size_m[axis];
            let cell = (local[axis * 2] / metric).floor();
            if !cell.is_finite() || cell.abs() > myth::terrain::MAX_ADDRESS as f64 {
                return Err(error("focus address outside supported grid"));
            }
            let base = i128::from(scene.world_origin().base_cells[axis])
                - i128::from(self.instance.anchor_tile[axis])
                    * i128::from(self.source.root.grid.tile_cells)
                + cell as i128;
            base_cells[axis] = i64::try_from(base).map_err(error)?;
            offset_m[axis] = local[axis * 2] - cell * metric;
        }
        Ok(TerrainContentFocus {
            base_cells,
            offset_m,
        })
    }
    fn prototype(&mut self, engine: &Engine, prototype: &ContentPrototype) -> myth::Result<()> {
        let binding = self
            .instance
            .content_bindings
            .get(&prototype.binding_slot)
            .ok_or_else(|| error("unbound obstacle prototype"))?;
        if self.prototypes.contains_key(&binding.geometry) {
            return Ok(());
        }
        let (geometry, version, identity) = engine
            .assets
            .geometries
            .get_entry_with_identity(binding.geometry)
            .ok_or_else(|| error("obstacle geometry unavailable"))?;
        let mut triangles = TriangleIndex::default();
        let bounds = if prototype.kind == ContentKind::Rock
            || (prototype.kind == ContentKind::Tree && prototype.binding_slot.ends_with("-trunk"))
        {
            // New authoring exports one actual live bark mesh per variant.
            // Persisted binding-slot semantics survive native map loading, so
            // collision needs neither the runtime manifest nor canopy bounds.
            index_geometry(&geometry, Affine3A::IDENTITY, &mut triangles)?;
            geometry.bounding_box
        } else {
            // Explicit gameplay proxy: bark origin only, up to three metres of
            // trunk. Branches, foliage and the tree's large visual AABB are not solid.
            let height = (geometry.bounding_box.max.y - geometry.bounding_box.min.y).min(3.0);
            let radius = ((geometry.bounding_box.max.y - geometry.bounding_box.min.y) * 0.02)
                .clamp(0.08, 0.22);
            if height <= 0.0 {
                return Err(error("invalid trunk prototype bounds"));
            }
            let bounds = BoundingBox {
                min: Vec3::new(-radius, geometry.bounding_box.min.y, -radius),
                max: Vec3::new(radius, geometry.bounding_box.min.y + height, radius),
            };
            let box_geometry = Geometry::new_box(radius * 2.0, height, radius * 2.0);
            index_geometry(
                &box_geometry,
                Affine3A::from_translation(Vec3::new(0.0, bounds.min.y + height * 0.5, 0.0)),
                &mut triangles,
            )?;
            bounds
        };
        self.prototypes.insert(
            binding.geometry,
            Prototype {
                stamp: GeometryStamp {
                    handle: binding.geometry,
                    version,
                    identity,
                },
                bounds,
                triangles: Arc::new(triangles),
            },
        );
        Ok(())
    }
    fn object_world(
        &self,
        scene: &Scene,
        object: &myth::terrain::content::ContentInstance,
    ) -> myth::Result<Affine3A> {
        let mut position = [0.0; 3];
        for axis in 0..2 {
            let delta = i128::from(object.position_base_cell[axis])
                + i128::from(self.instance.anchor_tile[axis])
                    * i128::from(self.source.root.grid.tile_cells)
                - i128::from(scene.world_origin().base_cells[axis]);
            position[axis * 2] = delta as f64 * self.source.root.grid.cell_size_m[axis]
                + object.offset_m[axis * 2]
                + self.instance.anchor_offset_m[axis * 2]
                + self.translation[axis * 2];
        }
        position[1] = object.offset_m[1] + self.instance.anchor_offset_m[1] + self.translation.y
            - scene.world_origin().height_m;
        let precise = DVec3::from_array(position);
        let local = precise.as_vec3();
        if !local.is_finite() || (precise - local.as_dvec3()).abs().max_element() > 0.001 {
            return Err(error("obstacle placement precision exceeded"));
        }
        Ok(Affine3A::from_scale_rotation_translation(
            Vec3::splat(object.scale),
            Quat::from_rotation_arc(Vec3::Y, Vec3::from_array(object.normal))
                * Quat::from_rotation_y(object.yaw_radians),
            local,
        ))
    }
    fn prepare(
        &mut self,
        engine: &Engine,
        bounds: CharacterCollisionBounds,
    ) -> myth::Result<Option<Prepared>> {
        self.triangles_this_frame = 0;
        self.query_count = 0;
        self.query_triangles = 0;
        self.query_triangle_candidates = 0;
        self.coverage_rejection = None;
        self.spawn_rejected = false;
        self.obstacle_instances = 0;
        self.simulation_ms = 0.0;
        self.last_error = None;
        self.prepare_count += 1;
        let start = Instant::now();
        let result = self.prepare_inner(engine, bounds);
        self.prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
        if let Err(e) = &result {
            self.last_error = Some(e.to_string());
        }
        result
    }
    fn prepare_inner(
        &mut self,
        engine: &Engine,
        bounds: CharacterCollisionBounds,
    ) -> myth::Result<Option<Prepared>> {
        self.validate(engine)?;
        let scene = engine.scene_manager.active_scene().unwrap();
        let envelope = BoundingBox {
            min: bounds.min() - Vec3::splat(0.002),
            max: bounds.max() + Vec3::splat(0.002),
        };
        let span = envelope.max - envelope.min;
        if span.x > 32.0 || span.z > 32.0 {
            return Err(error(
                "character query envelope exceeds nearby-obstacle coverage",
            ));
        }
        let focus = self.focus(scene, (bounds.min() + bounds.max()) * 0.5)?;
        if let Some(result) = self
            .linear_request
            .as_mut()
            .and_then(TerrainLinearSourceRequest::poll)
        {
            self.linear_request = None;
            self.linear_stream = Some(TerrainLinearStreamer::new(
                result?,
                self.instance.instance_id.to_string(),
                TerrainLinearConfig {
                    load_distance_m: 64.0,
                    unload_distance_m: 80.0,
                    ..Default::default()
                },
            )?);
        }
        let mut linear_snapshot = None;
        if let Some(stream) = &mut self.linear_stream {
            match stream.update(&[TerrainLinearFocus {
                base_cells: focus.base_cells,
                offset_m: focus.offset_m,
            }])? {
                TerrainLinearState::Ready => linear_snapshot = stream.snapshot(),
                TerrainLinearState::Pending => {}
                _ => {
                    return Err(error(format!(
                        "bridge collision unavailable: {:?}",
                        stream.stats()
                    )));
                }
            }
        }
        let mut pending = linear_snapshot.is_none();
        let mut snapshots = vec![];
        for entry in &mut self.surfaces {
            if let Some(result) = entry
                .request
                .as_mut()
                .and_then(TerrainContentSourceRequest::poll)
            {
                entry.request = None;
                let source = result?;
                if source.manifest.kind == ContentKind::Grass {
                    entry.ignored = true;
                } else {
                    entry.stream = Some(TerrainContentStreamer::new(
                        source,
                        self.instance.instance_id.to_string(),
                        TerrainContentConfig {
                            load_distance_m: Some(SURFACE_RADIUS),
                            unload_distance_m: Some(80.0),
                            ..Default::default()
                        },
                    )?);
                }
            }
            if entry.ignored {
                continue;
            }
            if let Some(stream) = &mut entry.stream {
                match stream.update(&[focus])? {
                    TerrainContentState::Ready => snapshots.push(
                        stream
                            .snapshot()
                            .ok_or_else(|| error("ready obstacle stream has no snapshot"))?,
                    ),
                    TerrainContentState::Pending => pending = true,
                    _ => {
                        return Err(error(format!(
                            "obstacle collision unavailable: {:?}",
                            stream.stats()
                        )));
                    }
                }
            } else {
                pending = true;
            }
        }
        if pending {
            return Ok(None);
        }
        if snapshots
            .iter()
            .filter(|s| s.source.manifest.kind == ContentKind::Rock)
            .count()
            != 1
            || snapshots
                .iter()
                .filter(|s| s.source.manifest.kind == ContentKind::Tree)
                .count()
                != 1
        {
            return Err(error(
                "Cedar Crossing requires one rock and one tree dataset",
            ));
        }
        let mut shapes = Vec::new();
        if let Some(bounds) = self
            .static_triangles
            .overall_bounds
            .filter(|b| overlaps(envelope, *b))
        {
            shapes.push(ColliderShape {
                index: Arc::clone(&self.static_triangles),
                world: Affine3A::IDENTITY,
                bounds,
            });
        }
        for snapshot in &snapshots {
            if !snapshot.is_current() {
                return Ok(None);
            }
            let manifest = &snapshot.source.manifest;
            for prototype in &manifest.prototypes {
                if !blocking_prototype(prototype) {
                    continue;
                }
                self.prototype(engine, prototype)?;
            }
            for page in snapshot.pages.values() {
                for object in &page.instances {
                    let prototype = manifest
                        .prototypes
                        .iter()
                        .find(|p| p.id == object.prototype_id)
                        .ok_or_else(|| error("missing obstacle prototype"))?;
                    if !blocking_prototype(prototype) {
                        continue;
                    }
                    let world = self.object_world(scene, object)?;
                    let binding = &self.instance.content_bindings[&prototype.binding_slot];
                    let cache = &self.prototypes[&binding.geometry];
                    let world_bounds = cache.bounds.transform(&world);
                    // The fixed local collision radius is deliberately larger
                    // than this example's maximum obstacle reach + envelope.
                    let origin = Vec3::from(world.translation);
                    let reach = (world_bounds.max - origin)
                        .abs()
                        .max((world_bounds.min - origin).abs());
                    if reach.x.hypot(reach.z) > 24.0 {
                        return Err(error(
                            "obstacle exceeds this example's nearby-cell coverage profile",
                        ));
                    }
                    if overlaps(envelope, world_bounds) {
                        shapes.push(ColliderShape {
                            index: Arc::clone(&cache.triangles),
                            world,
                            bounds: world_bounds,
                        });
                        self.obstacle_instances += 1;
                    }
                }
            }
        }
        let linear = TerrainLinearCollisionSnapshot::new(
            linear_snapshot.unwrap(),
            &engine.assets,
            scene,
            self.owner,
            MAX_TRIANGLES,
        )
        .map_err(error)?;
        linear.validate_scene(scene).map_err(error)?;
        Ok(Some(Prepared {
            obstacles: BoundedCollider {
                bounds: envelope,
                shapes,
                query_count: Cell::new(0),
                max_query_triangles: Cell::new(0),
                query_triangles: Cell::new(0),
                query_triangle_candidates: Cell::new(0),
                coverage_rejection: RefCell::new(None),
                failure: RefCell::new(None),
            },
            linear,
            surfaces: snapshots,
        }))
    }
    fn prepared_current(&self, engine: &Engine, prepared: &Prepared) -> bool {
        self.validate(engine).is_ok()
            && prepared.surfaces.iter().all(|s| s.is_current())
            && engine
                .scene_manager
                .active_scene()
                .is_some_and(|scene| prepared.linear.validate_scene(scene).is_ok())
    }
    fn capture_queries(&mut self, obstacles: &BoundedCollider) -> Option<myth::Error> {
        self.triangles_this_frame = obstacles.max_query_triangles.get();
        self.query_count = obstacles.query_count.get();
        self.query_triangles = obstacles.query_triangles.get();
        self.query_triangle_candidates = obstacles.query_triangle_candidates.get();
        self.coverage_rejection = obstacles.coverage_rejection.borrow_mut().take();
        self.query_high_water_triangles = self
            .query_high_water_triangles
            .max(self.triangles_this_frame);
        obstacles.failure.borrow_mut().take()
    }
    pub fn spawn(
        &mut self,
        engine: &Engine,
        controls: &mut WalkControls,
        candidates: &[Vec3],
    ) -> myth::Result<SpawnOutcome> {
        self.spawn_rejected = false;
        let bounds = match controls.streamed_spawn_bounds(candidates, 25.0, 8) {
            Ok(bounds) => bounds,
            Err(WalkControlsError::NoValidSpawn) => return Ok(self.reject_spawn()),
            Err(failure) => {
                let failure = error(failure);
                self.last_error = Some(failure.to_string());
                return Err(failure);
            }
        };
        let Some(prepared) = self.prepare(engine, bounds)? else {
            self.pending_frames += 1;
            return Ok(SpawnOutcome::Pending);
        };
        let before = controls.clone();
        let start = Instant::now();
        // Retain the controller's typed result until domain rejection has been
        // distinguished from unavailable/invalid collision and other errors.
        let result = self.walk.spawn(
            engine.scene_manager.active_scene().unwrap(),
            controls,
            &[&prepared.linear, &prepared.obstacles],
            candidates,
            25.0,
            8,
        );
        self.simulation_ms = start.elapsed().as_secs_f64() * 1000.0;
        if let Some(e) = self.capture_queries(&prepared.obstacles) {
            *controls = before;
            self.last_error = Some(e.to_string());
            return Err(e);
        }
        if !self.prepared_current(engine, &prepared) {
            *controls = before;
            self.pending_frames += 1;
            return Ok(SpawnOutcome::Pending);
        }
        match result {
            Ok(Some(_)) => {
                self.ready_frames += 1;
                Ok(SpawnOutcome::Spawned)
            }
            Ok(None) => {
                self.pending_frames += 1;
                Ok(SpawnOutcome::Pending)
            }
            Err(WalkControlsError::NoValidSpawn) => {
                *controls = before;
                Ok(self.reject_spawn())
            }
            Err(failure) => {
                *controls = before;
                let failure = error(failure);
                self.last_error = Some(failure.to_string());
                Err(failure)
            }
        }
    }

    fn reject_spawn(&mut self) -> SpawnOutcome {
        self.spawn_rejected = true;
        self.rejected_spawns = self.rejected_spawns.saturating_add(1);
        self.last_error = None;
        SpawnOutcome::Rejected
    }

    pub fn advance(
        &mut self,
        engine: &Engine,
        controls: &mut WalkControls,
        command: WalkCommand,
        dt: f32,
    ) -> myth::Result<StreamedWalkAdvance> {
        let bounds = controls.streamed_frame_bounds(command, dt).map_err(|e| {
            let e = error(e);
            self.last_error = Some(e.to_string());
            e
        })?;
        let Some(prepared) = self.prepare(engine, bounds)? else {
            self.pending_frames += 1;
            return Ok(StreamedWalkAdvance::Pending);
        };
        let before = controls.clone();
        let start = Instant::now();
        let result = self
            .walk
            .advance(
                engine.scene_manager.active_scene().unwrap(),
                controls,
                &[&prepared.linear, &prepared.obstacles],
                command,
                dt,
            )
            .map_err(error);
        self.simulation_ms = start.elapsed().as_secs_f64() * 1000.0;
        if let Some(e) = self.capture_queries(&prepared.obstacles) {
            *controls = before;
            self.last_error = Some(e.to_string());
            return Err(e);
        }
        if !self.prepared_current(engine, &prepared) {
            *controls = before;
            self.pending_frames += 1;
            return Ok(StreamedWalkAdvance::Pending);
        }
        match &result {
            Ok(StreamedWalkAdvance::Ready(_)) => self.ready_frames += 1,
            Ok(StreamedWalkAdvance::Pending) => self.pending_frames += 1,
            Err(e) => {
                *controls = before;
                self.last_error = Some(e.to_string());
            }
        }
        result
    }
    pub fn clear_terrain(&mut self) {
        self.walk.collision_mut().clear();
    }
    /// Query an entire camera boom with a spherical near-plane guard. Call this
    /// on a dedicated CollisionWorld: camera residency must never replace the
    /// controller's demand, and shortening a view must not move the controller.
    /// `None` holds the view while any required terrain / P8 / P6 coverage loads.
    /// Every source, geometry, scene and origin guard is checked again before
    /// publishing a result, including when another provider found an early hit.
    pub fn camera_boom(
        &mut self,
        engine: &Engine,
        anchor: Vec3,
        desired_eye: Vec3,
        radius: f32,
        margin: f32,
    ) -> myth::Result<Option<CameraBoom>> {
        let result = self.camera_boom_inner(engine, anchor, desired_eye, radius, margin);
        if let Err(failure) = &result {
            self.last_error = Some(failure.to_string());
        }
        result
    }

    fn camera_boom_inner(
        &mut self,
        engine: &Engine,
        anchor: Vec3,
        desired_eye: Vec3,
        radius: f32,
        margin: f32,
    ) -> myth::Result<Option<CameraBoom>> {
        let displacement = desired_eye - anchor;
        if !margin.is_finite() || margin < 0.0 || displacement.length() > 8.0 {
            return Err(error(
                "camera boom exceeds the finite nearby coverage profile",
            ));
        }
        let sphere = VerticalCapsule {
            radius,
            half_height: 0.0,
        };
        let bounds =
            CharacterCollisionBounds::closed_vertical_capsule_sweep(anchor, sphere, displacement)
                .map_err(error)?
                .expanded(0.005)
                .map_err(error)?;
        self.validate(engine)?;
        let scene = engine.scene_manager.active_scene().unwrap();
        // Begin LOD0 reads even while independent obstacle sources are pending.
        let terrain_state = self
            .walk
            .collision_mut()
            .update(scene, bounds)
            .map_err(error)?;
        if terrain_state == TerrainCollisionState::Failed {
            return Err(error("camera terrain collision coverage failed"));
        }
        let prepared = self.prepare(engine, bounds)?;
        let Some(prepared) = prepared.filter(|_| terrain_state == TerrainCollisionState::Ready)
        else {
            self.pending_frames += 1;
            return Ok(None);
        };
        let terrain = self.walk.collision().snapshot(scene).map_err(error)?;
        let query = CompositeCollision::new(vec![
            terrain.as_ref(),
            &prepared.linear,
            &prepared.obstacles,
        ]);
        let start = Instant::now();
        let result = (|| {
            let hit = match query.vertical_capsule_cast(anchor, sphere, displacement) {
                Ok(hit) => hit,
                Err(CharacterCollisionQueryError::InitialOverlap) => {
                    return Ok(CameraBoom {
                        distance: 0.0,
                        hit: None,
                        anchor_clear: false,
                    });
                }
                Err(failure) => return Err(error(failure)),
            };
            let distance = hit.map_or(displacement.length(), |hit| {
                (hit.distance - margin).max(0.0)
            });
            let endpoint = anchor + displacement.normalize_or_zero() * distance;
            // The cast and stand-off should leave this sphere clear. Explicitly
            // check it rather than assuming floating-point contact was clean.
            if query
                .vertical_capsule_overlap(endpoint, sphere)
                .map_err(error)?
                .is_some()
            {
                return Err(error("camera boom endpoint remains in collision"));
            }
            Ok(CameraBoom {
                distance,
                hit,
                anchor_clear: true,
            })
        })();
        self.simulation_ms = start.elapsed().as_secs_f64() * 1000.0;
        if let Some(failure) = self.capture_queries(&prepared.obstacles) {
            return Err(failure);
        }
        if !terrain.is_current() || !self.prepared_current(engine, &prepared) {
            self.pending_frames += 1;
            return Ok(None);
        }
        if result.is_ok() {
            self.ready_frames += 1;
        }
        result.map(Some)
    }
    /// Read-only test targets from current independently loaded obstacle cells.
    /// Bounds describe registered collision shapes, not guaranteed clean spawn
    /// points. The harness must still use the normal finite spawn transaction.
    pub fn obstacle_targets(&self, engine: &Engine) -> myth::Result<Vec<Value>> {
        self.validate(engine)?;
        let scene = engine.scene_manager.active_scene().unwrap();
        let eye = scene
            .active_camera
            .and_then(|camera| scene.world_transform(camera))
            .map_or(Vec3::ZERO, |world| Vec3::from(world.translation));
        let mut targets = Vec::new();
        for entry in &self.surfaces {
            let Some(stream) = &entry.stream else {
                continue;
            };
            let Some(snapshot) = stream.snapshot().filter(|snapshot| snapshot.is_current()) else {
                continue;
            };
            let manifest = &snapshot.source.manifest;
            for page in snapshot.pages.values() {
                for object in &page.instances {
                    let Some(prototype) = manifest
                        .prototypes
                        .iter()
                        .find(|prototype| prototype.id == object.prototype_id)
                    else {
                        continue;
                    };
                    if !blocking_prototype(prototype) {
                        continue;
                    }
                    let Some(binding) = self.instance.content_bindings.get(&prototype.binding_slot)
                    else {
                        continue;
                    };
                    let Some(cached) = self.prototypes.get(&binding.geometry) else {
                        continue;
                    };
                    let world = self.object_world(scene, object)?;
                    let bounds = cached.bounds.transform(&world);
                    let center = (bounds.min + bounds.max) * 0.5;
                    let distance = center.distance(eye);
                    targets.push((
                        distance,
                        json!({
                            "kind":prototype.kind,
                            "namespace":manifest.recipe.namespace,
                            "object_id":object.object_id,
                            "prototype_slot":prototype.binding_slot,
                            "position":Vec3::from(world.translation).to_array(),
                            "center":center.to_array(),
                            "min":bounds.min.to_array(),
                            "max":bounds.max.to_array(),
                            "local_min":cached.bounds.min.to_array(),
                            "local_max":cached.bounds.max.to_array(),
                            "world_matrix":myth::math::Mat4::from(world).to_cols_array(),
                            "distance_to_camera_m":distance,
                            "collision_shape":collision_shape(prototype),
                            "ready":stream.stats().is_settled,
                            "current":true,
                            "source_revision":snapshot.source.revision,
                        }),
                    ));
                }
            }
        }
        targets.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(targets
            .into_iter()
            .take(128)
            .map(|(_, value)| value)
            .collect())
    }
    pub fn stats(&self) -> Value {
        json!({"terrain":self.walk.collision().stats(), "linear":self.linear_stream.as_ref().map(TerrainLinearStreamer::stats),
            "surfaces":self.surfaces.iter().filter_map(|entry|entry.stream.as_ref()).map(|stream| json!({"kind":stream.source().manifest.kind,"residency":stream.stats()})).collect::<Vec<_>>(),
            "pending_sources":self.surfaces.iter().filter(|entry|entry.request.is_some()).count()+usize::from(self.linear_request.is_some()),
            "registered_masonry_meshes":self.static_meshes.len(),"cached_masonry_triangles":self.static_triangles.triangles.len(),
            "transaction_triangles":self.triangles_this_frame,"nearby_obstacle_instances":self.obstacle_instances,
            "max_query_triangles":self.triangles_this_frame,"query_count":self.query_count,
            "query_triangles":self.query_triangles,"query_triangle_candidates":self.query_triangle_candidates,
            "query_high_water_triangles":self.query_high_water_triangles,
            "coverage_rejection":self.coverage_rejection,
            "prepare_count":self.prepare_count,"prepare_ms":self.prepare_ms,"simulation_ms":self.simulation_ms,
            "triangle_budget_per_query":MAX_TRIANGLES,
            "ready_frames":self.ready_frames,"pending_frames":self.pending_frames,
            "spawn_rejected":self.spawn_rejected,"rejected_spawns":self.rejected_spawns,"last_error":self.last_error,
            "scope":"LOD0 terrain + independent P8 bridge surface + four explicitly registered masonry batches + P6 source rock/trunk triangles (legacy tree-0 trunk boxes); grass, foliage cards and water are nonblocking"})
    }
}
