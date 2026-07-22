//! Compressed voxel collision assets and allocation-free spatial queries.
//!
//! The storage layout is the PlayCanvas/SplatTransform voxel format 1.1:
//! a breadth-first sparse octree whose mixed 4³ leaves reference two `u32`
//! occupancy words. The runtime deliberately keeps that compact layout rather
//! than expanding it into a dense voxel grid.

use std::error::Error;
use std::fmt;

use glam::{Affine3A, Vec3};

use crate::BoundingBox;

/// The only PlayCanvas voxel format version accepted by this runtime.
pub const PLAYCANVAS_VOXEL_VERSION: &str = "1.1";
/// Edge length, in voxels, of one mixed leaf.
pub const VOXEL_LEAF_SIZE: u32 = 4;
/// Maximum node or mixed-leaf count addressable by a 24-bit tree field.
pub const MAX_VOXEL_TREE_ITEMS: u32 = 1 << 24;

/// Converts PlayCanvas voxel 1.1 coordinates into Myth Gaussian render-local space.
///
/// Voxel 1.1 stores bounds in PlayCanvas render space, which is the source PLY
/// frame rotated 180 degrees around Z. Myth's canonical Gaussian render-local
/// frame is the same source rotated 180 degrees around X, so the companion
/// adapter is a 180-degree Y rotation. It intentionally targets render-local
/// space rather than an asset's decoded source frame: source bases can differ,
/// while a scene node and its collision companion must share one local frame.
pub const PLAYCANVAS_VOXEL_TO_GAUSSIAN_RENDER_LOCAL_SCALE: Vec3 = Vec3::new(-1.0, 1.0, -1.0);

const SOLID_LEAF: u32 = 0xff00_0000;
const FIELD_MASK: u32 = 0x00ff_ffff;
const MAX_VOXEL_TREE_DEPTH: u32 = 63;
const SVO_FRAME_CAPACITY: usize = MAX_VOXEL_TREE_DEPTH as usize + 1;

/// Returns the PlayCanvas voxel-local to Myth Gaussian render-local transform.
#[inline]
#[must_use]
pub fn playcanvas_voxel_to_gaussian_render_local_transform() -> Affine3A {
    Affine3A::from_scale(PLAYCANVAS_VOXEL_TO_GAUSSIAN_RENDER_LOCAL_SCALE)
}

/// Validated metadata associated with a compressed voxel collision asset.
#[derive(Debug, Clone)]
pub struct VoxelCollisionDescriptor {
    /// Optional producer string from `asset.generator`.
    pub generator: Option<String>,
    /// Exact extent represented by the stored voxel grid.
    pub grid_bounds: BoundingBox,
    /// Bounds of the source scene before grid alignment/padding.
    pub scene_bounds: BoundingBox,
    /// Edge length of one cubic voxel, in local-space units.
    pub voxel_resolution: f32,
    /// Mixed-leaf edge length. Format 1.1 requires this to be four.
    pub leaf_size: u32,
    /// Number of block-octree subdivisions below the root.
    pub tree_depth: u32,
    /// Number of interior nodes declared by the metadata.
    pub num_interior_nodes: u32,
    /// Number of mixed leaves declared by the metadata.
    pub num_mixed_leaves: u32,
    /// Number of `u32` entries in the tree section.
    pub node_count: u32,
    /// Number of `u32` entries in the mixed-leaf bitmask section.
    pub leaf_data_count: u32,
}

impl VoxelCollisionDescriptor {
    /// Validates metadata that can be checked before the binary companion is read.
    pub fn validate(&self) -> Result<(), VoxelCollisionError> {
        validate_descriptor(
            self,
            self.node_count as usize,
            self.leaf_data_count as usize,
        )
        .map(|_| ())
    }

    /// Returns the exact required `.voxel.bin` byte length.
    pub fn binary_byte_len(&self) -> Result<u64, VoxelCollisionError> {
        self.validate()?;
        u64::from(self.node_count)
            .checked_add(u64::from(self.leaf_data_count))
            .and_then(|words| words.checked_mul(4))
            .ok_or_else(|| VoxelCollisionError::new("voxel binary byte length overflowed"))
    }
}

/// A malformed voxel asset or unsupported collision transform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxelCollisionError {
    message: String,
}

impl VoxelCollisionError {
    #[inline]
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for VoxelCollisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for VoxelCollisionError {}

/// Result of a collision ray query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionRayHit {
    /// Hit point in the same coordinate frame as the query.
    pub position: Vec3,
    /// Euclidean distance from the ray origin.
    pub distance: f32,
}

/// A vertical capsule used by character-collision queries.
///
/// `half_height` is the half-length of the centre segment and does not include
/// the hemispherical `radius`. Query methods validate both fields, so callers
/// may construct this value without a separate fallible builder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerticalCapsule {
    /// Radius of the two hemispheres and cylindrical body.
    pub radius: f32,
    /// Half-length of the vertical centre segment.
    pub half_height: f32,
}

/// A resolvable vertical-capsule overlap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleOverlap {
    /// Translation that separates the capsule from one deepest contact.
    pub translation: Vec3,
    /// Unit direction of `translation`, in the query coordinate frame.
    pub normal: Vec3,
}

/// First contact produced by a vertical-capsule displacement cast.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleCastHit {
    /// Fraction of the requested displacement in the inclusive range `0..=1`.
    pub fraction: f32,
    /// Euclidean distance travelled by the capsule centre.
    pub distance: f32,
    /// Capsule centre at contact, in the query coordinate frame.
    pub center: Vec3,
    /// Unit contact normal pointing from solid space toward the capsule.
    pub normal: Vec3,
}

/// Failure modes which must not be confused with a clean character shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharacterCollisionQueryError {
    /// A query argument was non-finite or described an invalid shape/motion.
    InvalidInput,
    /// A cast began strictly penetrating solid space; recover it before casting.
    InitialOverlap,
    /// The capsule overlaps solid space but no finite in-grid separation exists.
    Unresolvable,
}

impl fmt::Display for CharacterCollisionQueryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidInput => "invalid character collision query input",
            Self::InitialOverlap => "character collision cast begins in solid space",
            Self::Unresolvable => "character collision overlap cannot be resolved inside the grid",
        })
    }
}

impl Error for CharacterCollisionQueryError {}

/// Collision operations required by an input-independent character controller.
///
/// Unlike the compatibility [`CollisionQuery`] penetration methods, overlap
/// queries distinguish a clean shape from invalid or unresolvable input. A cast
/// begins from a clean or merely touching capsule. Resolvable strict initial
/// penetration returns [`CharacterCollisionQueryError::InitialOverlap`] while
/// an overlap with no finite separation remains `Unresolvable`; touching while
/// moving into solid space produces a deterministic hit at fraction zero.
pub trait CharacterCollisionQuery {
    /// Returns one deepest resolvable overlap for a vertical capsule.
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError>;

    /// Casts a vertical capsule through an exact displacement.
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError>;
}

/// Allocation-free collision queries used by navigation and picking systems.
///
/// Penetration methods return the deepest single separating vector. A motion
/// controller can apply the vector and repeat a small, bounded number of times
/// to resolve corners without coupling controller policy to the asset. They
/// return `None` both when there is no penetration and when a query is invalid
/// or cannot be resolved inside the finite grid (for example, when the shape is
/// larger than the grid).
pub trait CollisionQuery {
    /// Returns whether `point` lies in occupied space.
    fn is_solid_at(&self, point: Vec3) -> bool;

    /// Finds the first occupied region along a ray.
    ///
    /// Space outside the finite grid is solid: a ray beginning outside hits at
    /// distance zero, and a ray leaving an otherwise empty grid hits its exit
    /// boundary.
    fn raycast(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<CollisionRayHit>;

    /// Returns the deepest separating vector for a sphere, if resolvable and penetrating.
    fn sphere_penetration(&self, center: Vec3, radius: f32) -> Option<Vec3>;

    /// Returns the deepest separating vector for a Y-axis capsule.
    ///
    /// `half_height` is the half-length of the capsule's centre segment and
    /// does not include the hemispherical radius.
    fn vertical_capsule_penetration(
        &self,
        center: Vec3,
        half_height: f32,
        radius: f32,
    ) -> Option<Vec3>;
}

/// Compact, validated PlayCanvas voxel collision data.
#[derive(Debug, Clone)]
pub struct VoxelCollisionAsset {
    descriptor: VoxelCollisionDescriptor,
    voxel_counts: [u64; 3],
    nodes: Box<[u32]>,
    leaf_data: Box<[u32]>,
}

#[derive(Debug, Clone, Copy)]
struct SvoFrame {
    node_index: usize,
    depth: u32,
    block_min: [u64; 3],
    next_octant: u8,
    entered: bool,
}

impl SvoFrame {
    const EMPTY: Self = Self {
        node_index: 0,
        depth: 0,
        block_min: [0; 3],
        next_octant: 0,
        entered: false,
    };
}

#[derive(Debug, Clone, Copy)]
struct RayBranchFrame {
    node_index: usize,
    depth: u32,
    block_min: [u64; 3],
    remaining_mask: u8,
}

impl RayBranchFrame {
    const EMPTY: Self = Self {
        node_index: 0,
        depth: 0,
        block_min: [0; 3],
        remaining_mask: 0,
    };
}

impl VoxelCollisionAsset {
    /// Validates and constructs an asset from decoded little-endian words.
    pub fn from_raw_parts(
        descriptor: VoxelCollisionDescriptor,
        nodes: Box<[u32]>,
        leaf_data: Box<[u32]>,
    ) -> Result<Self, VoxelCollisionError> {
        let voxel_counts = validate_descriptor(&descriptor, nodes.len(), leaf_data.len())?;
        validate_tree(&descriptor, &nodes, &leaf_data)?;
        Ok(Self {
            descriptor,
            voxel_counts,
            nodes,
            leaf_data,
        })
    }

    /// Returns the validated format metadata.
    #[inline]
    #[must_use]
    pub const fn descriptor(&self) -> &VoxelCollisionDescriptor {
        &self.descriptor
    }

    /// Returns the number of voxels on each grid axis.
    #[inline]
    #[must_use]
    pub const fn voxel_counts(&self) -> [u64; 3] {
        self.voxel_counts
    }

    /// Returns the compressed breadth-first octree words.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[u32] {
        &self.nodes
    }

    /// Returns the packed mixed-leaf occupancy words.
    #[inline]
    #[must_use]
    pub fn leaf_data(&self) -> &[u32] {
        &self.leaf_data
    }

    /// Finds the first occupied voxel region along a ray without treating the
    /// finite grid boundary as geometry.
    ///
    /// Character queries deliberately make space outside `grid_bounds` solid,
    /// while spawn support needs to distinguish an actual floor from a ray
    /// merely leaving the collision grid. This query provides that narrower
    /// occupied-data semantic and accepts origins both inside and outside the
    /// grid.
    #[must_use]
    pub fn raycast_occupied(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Option<CollisionRayHit> {
        if !origin.is_finite()
            || !direction.is_finite()
            || !max_distance.is_finite()
            || max_distance < 0.0
        {
            return None;
        }
        let direction = stable_normalize(direction)?;
        self.raycast_occupied_region(origin, direction, max_distance)
    }

    fn voxel_is_solid(&self, voxel: [u64; 3]) -> bool {
        if self.nodes.is_empty() {
            return false;
        }

        let block = [
            voxel[0] / u64::from(VOXEL_LEAF_SIZE),
            voxel[1] / u64::from(VOXEL_LEAF_SIZE),
            voxel[2] / u64::from(VOXEL_LEAF_SIZE),
        ];
        let mut node_index = 0usize;

        for depth in 0..=self.descriptor.tree_depth {
            let word = self.nodes[node_index];
            if word == SOLID_LEAF {
                return true;
            }

            let child_mask = (word >> 24) as u8;
            if child_mask == 0 {
                let pair = (word & FIELD_MASK) as usize;
                let bit = (voxel[0] & 3) | ((voxel[1] & 3) << 2) | ((voxel[2] & 3) << 4);
                let mask_word = self.leaf_data[pair * 2 + usize::from(bit >= 32)];
                return mask_word & (1 << (bit & 31)) != 0;
            }

            debug_assert!(depth < self.descriptor.tree_depth);
            let shift = self.descriptor.tree_depth - depth - 1;
            let octant = ((block[0] >> shift) & 1)
                | (((block[1] >> shift) & 1) << 1)
                | (((block[2] >> shift) & 1) << 2);
            let octant_bit = 1u8 << octant;
            if child_mask & octant_bit == 0 {
                return false;
            }

            let earlier_children = child_mask & octant_bit.wrapping_sub(1);
            node_index = (word & FIELD_MASK) as usize + earlier_children.count_ones() as usize;
        }

        false
    }

    fn point_to_voxel(&self, point: Vec3) -> Option<[u64; 3]> {
        if !point.is_finite() {
            return None;
        }
        let bounds = self.descriptor.grid_bounds;
        if point.cmplt(bounds.min).any() || point.cmpge(bounds.max).any() {
            return None;
        }

        let local = (point - bounds.min) / self.descriptor.voxel_resolution;
        let voxel = [
            local.x.floor() as u64,
            local.y.floor() as u64,
            local.z.floor() as u64,
        ];
        voxel
            .iter()
            .zip(self.voxel_counts)
            .all(|(&index, count)| index < count)
            .then_some(voxel)
    }

    fn block_region_bounds(&self, block_min: [u64; 3], depth: u32) -> Option<BoundingBox> {
        let span = 1u64 << (self.descriptor.tree_depth - depth);
        let grid_blocks = self
            .voxel_counts
            .map(|count| count / u64::from(VOXEL_LEAF_SIZE));
        if block_min
            .iter()
            .zip(grid_blocks)
            .any(|(&start, count)| start >= count)
        {
            return None;
        }

        let block_max =
            std::array::from_fn(|axis| block_min[axis].saturating_add(span).min(grid_blocks[axis]));
        let voxel_min = block_min.map(|block| block * u64::from(VOXEL_LEAF_SIZE));
        let voxel_max = block_max.map(|block| block * u64::from(VOXEL_LEAF_SIZE));
        Some(self.voxel_region_bounds(voxel_min, voxel_max))
    }

    fn voxel_region_bounds(&self, voxel_min: [u64; 3], voxel_max: [u64; 3]) -> BoundingBox {
        let grid = self.descriptor.grid_bounds;
        let resolution = self.descriptor.voxel_resolution;
        let mut min = Vec3::ZERO;
        let mut max = Vec3::ZERO;
        for axis in 0..3 {
            min[axis] = if voxel_min[axis] == 0 {
                grid.min[axis]
            } else {
                (grid.min[axis] + voxel_min[axis] as f32 * resolution)
                    .clamp(grid.min[axis], grid.max[axis])
            };
            max[axis] = if voxel_max[axis] == self.voxel_counts[axis] {
                grid.max[axis]
            } else {
                (grid.min[axis] + voxel_max[axis] as f32 * resolution)
                    .clamp(grid.min[axis], grid.max[axis])
            };
        }
        BoundingBox { min, max }
    }

    fn for_each_occupied_region(
        &self,
        mut intersects: impl FnMut(BoundingBox) -> bool,
        mut visit: impl FnMut(BoundingBox),
    ) {
        if self.nodes.is_empty() {
            return;
        }

        let mut frames = [SvoFrame::EMPTY; SVO_FRAME_CAPACITY];
        frames[0] = SvoFrame::EMPTY;
        let mut frame_count = 1usize;

        while frame_count != 0 {
            let frame_index = frame_count - 1;
            let frame = frames[frame_index];
            let word = self.nodes[frame.node_index];

            if !frame.entered {
                let Some(region) = self.block_region_bounds(frame.block_min, frame.depth) else {
                    frame_count -= 1;
                    continue;
                };
                if !intersects(region) {
                    frame_count -= 1;
                    continue;
                }

                if word == SOLID_LEAF {
                    visit(region);
                    frame_count -= 1;
                    continue;
                }

                let child_mask = (word >> 24) as u8;
                if child_mask == 0 {
                    let pair = (word & FIELD_MASK) as usize;
                    let mut occupancy = u64::from(self.leaf_data[pair * 2])
                        | (u64::from(self.leaf_data[pair * 2 + 1]) << 32);
                    while occupancy != 0 {
                        let bit = u64::from(occupancy.trailing_zeros());
                        occupancy &= occupancy - 1;
                        let voxel_min = [
                            frame.block_min[0] * u64::from(VOXEL_LEAF_SIZE) + (bit & 3),
                            frame.block_min[1] * u64::from(VOXEL_LEAF_SIZE) + ((bit >> 2) & 3),
                            frame.block_min[2] * u64::from(VOXEL_LEAF_SIZE) + ((bit >> 4) & 3),
                        ];
                        let voxel_max = voxel_min.map(|coordinate| coordinate + 1);
                        let voxel_region = self.voxel_region_bounds(voxel_min, voxel_max);
                        if intersects(voxel_region) {
                            visit(voxel_region);
                        }
                    }
                    frame_count -= 1;
                    continue;
                }

                frames[frame_index].entered = true;
                continue;
            }

            let child_mask = (word >> 24) as u8;
            let mut next_octant = frame.next_octant;
            while next_octant < 8 && child_mask & (1 << next_octant) == 0 {
                next_octant += 1;
            }
            if next_octant == 8 {
                frame_count -= 1;
                continue;
            }
            frames[frame_index].next_octant = next_octant + 1;

            let octant_bit = 1u8 << next_octant;
            let child_index = (word & FIELD_MASK) as usize
                + (child_mask & octant_bit.wrapping_sub(1)).count_ones() as usize;
            let child_span = 1u64 << (self.descriptor.tree_depth - frame.depth - 1);
            let child_min = [
                frame.block_min[0] + u64::from(next_octant & 1) * child_span,
                frame.block_min[1] + u64::from((next_octant >> 1) & 1) * child_span,
                frame.block_min[2] + u64::from((next_octant >> 2) & 1) * child_span,
            ];
            debug_assert!(frame_count < frames.len());
            frames[frame_count] = SvoFrame {
                node_index: child_index,
                depth: frame.depth + 1,
                block_min: child_min,
                next_octant: 0,
                entered: false,
            };
            frame_count += 1;
        }
    }

    fn take_nearest_ray_child(
        &self,
        frame: &mut RayBranchFrame,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Option<SvoFrame> {
        let word = self.nodes[frame.node_index];
        let child_mask = (word >> 24) as u8;
        let candidates = frame.remaining_mask & child_mask;
        let child_span = 1u64 << (self.descriptor.tree_depth - frame.depth - 1);
        let mut intersecting_mask = 0u8;
        let mut nearest = None;

        for octant in 0..8u8 {
            let octant_bit = 1u8 << octant;
            if candidates & octant_bit == 0 {
                continue;
            }

            let child_min = [
                frame.block_min[0] + u64::from(octant & 1) * child_span,
                frame.block_min[1] + u64::from((octant >> 1) & 1) * child_span,
                frame.block_min[2] + u64::from((octant >> 2) & 1) * child_span,
            ];
            let Some(region) = self.block_region_bounds(child_min, frame.depth + 1) else {
                continue;
            };
            let Some((near, _)) = ray_box_interval(origin, direction, region, max_distance) else {
                continue;
            };

            intersecting_mask |= octant_bit;
            if nearest
                .as_ref()
                .is_none_or(|(best_near, _, _)| near < *best_near)
            {
                let child_index = (word & FIELD_MASK) as usize
                    + (child_mask & octant_bit.wrapping_sub(1)).count_ones() as usize;
                nearest = Some((
                    near,
                    octant_bit,
                    SvoFrame {
                        node_index: child_index,
                        depth: frame.depth + 1,
                        block_min: child_min,
                        next_octant: 0,
                        entered: false,
                    },
                ));
            }
        }

        let Some((_, selected_bit, selected)) = nearest else {
            frame.remaining_mask = 0;
            return None;
        };
        frame.remaining_mask = intersecting_mask & !selected_bit;
        Some(selected)
    }

    fn raycast_occupied_region(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Option<CollisionRayHit> {
        if self.nodes.is_empty() {
            return None;
        }

        let mut branches = [RayBranchFrame::EMPTY; SVO_FRAME_CAPACITY];
        let mut branch_count = 0usize;
        let mut current = Some(SvoFrame::EMPTY);

        loop {
            if let Some(frame) = current.take() {
                let Some(region) = self.block_region_bounds(frame.block_min, frame.depth) else {
                    continue;
                };
                let Some((near, _)) = ray_box_interval(origin, direction, region, max_distance)
                else {
                    continue;
                };
                let word = self.nodes[frame.node_index];

                if word == SOLID_LEAF {
                    return Some(CollisionRayHit {
                        position: origin + direction * near,
                        distance: near,
                    });
                }

                let child_mask = (word >> 24) as u8;
                if child_mask == 0 {
                    let pair = (word & FIELD_MASK) as usize;
                    let mut occupancy = u64::from(self.leaf_data[pair * 2])
                        | (u64::from(self.leaf_data[pair * 2 + 1]) << 32);
                    let mut nearest_voxel = None;
                    while occupancy != 0 {
                        let bit = u64::from(occupancy.trailing_zeros());
                        occupancy &= occupancy - 1;
                        let voxel_min = [
                            frame.block_min[0] * u64::from(VOXEL_LEAF_SIZE) + (bit & 3),
                            frame.block_min[1] * u64::from(VOXEL_LEAF_SIZE) + ((bit >> 2) & 3),
                            frame.block_min[2] * u64::from(VOXEL_LEAF_SIZE) + ((bit >> 4) & 3),
                        ];
                        let voxel_max = voxel_min.map(|coordinate| coordinate + 1);
                        let voxel_region = self.voxel_region_bounds(voxel_min, voxel_max);
                        let Some((voxel_near, _)) =
                            ray_box_interval(origin, direction, voxel_region, max_distance)
                        else {
                            continue;
                        };
                        if nearest_voxel.is_none_or(|best| voxel_near < best) {
                            nearest_voxel = Some(voxel_near);
                        }
                    }

                    if let Some(distance) = nearest_voxel {
                        return Some(CollisionRayHit {
                            position: origin + direction * distance,
                            distance,
                        });
                    }
                } else {
                    let mut branch = RayBranchFrame {
                        node_index: frame.node_index,
                        depth: frame.depth,
                        block_min: frame.block_min,
                        remaining_mask: child_mask,
                    };
                    if let Some(child) =
                        self.take_nearest_ray_child(&mut branch, origin, direction, max_distance)
                    {
                        debug_assert!(branch_count < branches.len());
                        branches[branch_count] = branch;
                        branch_count += 1;
                        current = Some(child);
                        continue;
                    }
                }
            }

            loop {
                if branch_count == 0 {
                    return None;
                }
                let branch = &mut branches[branch_count - 1];
                if let Some(child) =
                    self.take_nearest_ray_child(branch, origin, direction, max_distance)
                {
                    current = Some(child);
                    break;
                }
                branch_count -= 1;
            }
        }
    }

    fn scan_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        let extent = validate_capsule_query(center, capsule, None)?;

        let bounds = self.descriptor.grid_bounds;
        let grid_extent = bounds.size();
        if (0..3).any(|axis| 2.0 * f64::from(extent[axis]) > f64::from(grid_extent[axis])) {
            return Err(CharacterCollisionQueryError::Unresolvable);
        }
        let separation_slop =
            capsule_separation_slop(center, extent, self.descriptor.voxel_resolution);

        let query_min = center - extent;
        let query_max = center + extent;
        if let Some(boundary) = boundary_penetration(center, extent, bounds) {
            // Restore the finite-grid invariant before considering occupied
            // regions. This prevents an obstacle MTV from pushing farther out
            // and oscillating against the out-of-grid solid boundary.
            let boundary = add_separation_slop(center, extent, boundary, bounds, separation_slop);
            let normal =
                stable_normalize(boundary).ok_or(CharacterCollisionQueryError::Unresolvable)?;
            return Ok(Some(CapsuleOverlap {
                translation: boundary,
                normal,
            }));
        }

        let query_bounds = BoundingBox {
            min: query_min,
            max: query_max,
        };
        let mut deepest = None;
        let mut intersects_solid = false;
        let mut has_unresolvable_contact = false;
        self.for_each_occupied_region(
            |region| boxes_overlap(query_bounds, region),
            |region| {
                if !vertical_capsule_aabb_overlaps(center, capsule, region) {
                    return;
                }
                intersects_solid = true;
                let penetration = vertical_capsule_aabb_penetration(
                    center,
                    capsule.half_height,
                    capsule.radius,
                    region,
                    bounds,
                );
                if let Some(penetration) = penetration {
                    keep_deepest(&mut deepest, penetration);
                } else {
                    has_unresolvable_contact = true;
                }
            },
        );
        if has_unresolvable_contact {
            return Err(CharacterCollisionQueryError::Unresolvable);
        }
        match deepest {
            Some(translation) => {
                // An exact analytic MTD can round toward the obstacle when it
                // is added to an f32 centre. Keep a tiny, coordinate-scale
                // clearance so applying this result satisfies the public
                // overlap -> cast contract instead of producing a spurious
                // InitialOverlap on the following query.
                let translation =
                    add_separation_slop(center, extent, translation, bounds, separation_slop);
                let normal = stable_normalize(translation)
                    .ok_or(CharacterCollisionQueryError::Unresolvable)?;
                Ok(Some(CapsuleOverlap {
                    translation,
                    normal,
                }))
            }
            None if intersects_solid => Err(CharacterCollisionQueryError::Unresolvable),
            None => Ok(None),
        }
    }

    fn cast_capsule(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        let extent = validate_capsule_query(center, capsule, Some(displacement))?;
        if self.scan_capsule_overlap(center, capsule)?.is_some() {
            return Err(CharacterCollisionQueryError::InitialOverlap);
        }

        let distance = displacement_length(displacement)?;
        if distance == 0.0 {
            return Ok(None);
        }

        let mut best = cast_against_grid_boundary(
            center,
            extent,
            displacement,
            self.descriptor.grid_bounds,
            distance,
        );
        let end = center + displacement;
        let swept_bounds = BoundingBox {
            min: center.min(end) - extent,
            max: center.max(end) + extent,
        };
        self.for_each_occupied_region(
            |region| boxes_touch_or_overlap(swept_bounds, region),
            |region| {
                let Some((fraction, normal)) =
                    sweep_vertical_capsule_aabb(center, capsule, displacement, region)
                else {
                    return;
                };
                let candidate = CapsuleCastHit {
                    fraction,
                    distance: distance * fraction,
                    center: center + displacement * fraction,
                    normal,
                };
                keep_first_cast_hit(&mut best, candidate, displacement);
            },
        );
        Ok(best)
    }

    fn scan_penetration(
        &self,
        center: Vec3,
        segment_half_height: f32,
        radius: f32,
    ) -> Option<Vec3> {
        self.scan_capsule_overlap(
            center,
            VerticalCapsule {
                radius,
                half_height: segment_half_height,
            },
        )
        .ok()
        .flatten()
        .map(|overlap| overlap.translation)
    }
}

impl CharacterCollisionQuery for VoxelCollisionAsset {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.scan_capsule_overlap(center, capsule)
    }

    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.cast_capsule(center, capsule, displacement)
    }
}

impl CollisionQuery for VoxelCollisionAsset {
    fn is_solid_at(&self, point: Vec3) -> bool {
        // Myth deliberately treats space outside the finite grid as solid so
        // navigation cannot escape through aligned grid padding.
        self.point_to_voxel(point)
            .is_none_or(|voxel| self.voxel_is_solid(voxel))
    }

    fn raycast(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<CollisionRayHit> {
        if !origin.is_finite()
            || !direction.is_finite()
            || !max_distance.is_finite()
            || max_distance < 0.0
        {
            return None;
        }
        let ray_direction = stable_normalize(direction)?;
        if self.point_to_voxel(origin).is_none() {
            return Some(CollisionRayHit {
                position: origin,
                distance: 0.0,
            });
        }

        let (_, grid_exit) =
            ray_box_interval(origin, ray_direction, self.descriptor.grid_bounds, f32::MAX)?;
        let search_limit = grid_exit.min(max_distance);
        if let Some(hit) = self.raycast_occupied_region(origin, ray_direction, search_limit) {
            return Some(hit);
        }

        (grid_exit <= max_distance).then_some(CollisionRayHit {
            position: origin + ray_direction * grid_exit,
            distance: grid_exit,
        })
    }

    fn sphere_penetration(&self, center: Vec3, radius: f32) -> Option<Vec3> {
        self.scan_penetration(center, 0.0, radius)
    }

    fn vertical_capsule_penetration(
        &self,
        center: Vec3,
        half_height: f32,
        radius: f32,
    ) -> Option<Vec3> {
        self.scan_penetration(center, half_height, radius)
    }
}

/// A collision query explicitly mapped into a scene/world coordinate frame.
///
/// Uniform scale and transforms that keep local Y parallel to world Y are
/// accepted. Non-uniform scale, shear, or tilt are rejected because they turn
/// spheres/vertical capsules into shapes this query interface does not model.
#[derive(Debug, Clone, Copy)]
pub struct TransformedCollision<'a, Q: CollisionQuery + ?Sized> {
    query: &'a Q,
    local_to_world: Affine3A,
    world_to_local: Affine3A,
    uniform_scale: f32,
}

impl<'a, Q: CollisionQuery + ?Sized> TransformedCollision<'a, Q> {
    /// Creates a transformed view while preserving sphere/capsule semantics.
    pub fn new(query: &'a Q, local_to_world: Affine3A) -> Result<Self, VoxelCollisionError> {
        let origin = local_to_world.transform_point3(Vec3::ZERO);
        let basis = [
            local_to_world.transform_point3(Vec3::X) - origin,
            local_to_world.transform_point3(Vec3::Y) - origin,
            local_to_world.transform_point3(Vec3::Z) - origin,
        ];
        if !origin.is_finite() || basis.iter().any(|axis| !axis.is_finite()) {
            return Err(VoxelCollisionError::new(
                "collision transform contains non-finite values",
            ));
        }

        let scales = [basis[0].length(), basis[1].length(), basis[2].length()];
        let scale = scales[0];
        let tolerance = scale * 1.0e-4;
        if !scale.is_finite()
            || scale <= f32::EPSILON
            || scales
                .iter()
                .any(|axis_scale| !axis_scale.is_finite() || (axis_scale - scale).abs() > tolerance)
        {
            return Err(VoxelCollisionError::new(
                "collision transform must use a finite, non-zero uniform scale",
            ));
        }

        let orthogonality_tolerance = scale * scale * 1.0e-4;
        if basis[0].dot(basis[1]).abs() > orthogonality_tolerance
            || basis[0].dot(basis[2]).abs() > orthogonality_tolerance
            || basis[1].dot(basis[2]).abs() > orthogonality_tolerance
        {
            return Err(VoxelCollisionError::new(
                "collision transform must not contain shear",
            ));
        }

        if basis[1].normalize().dot(Vec3::Y).abs() < 1.0 - 1.0e-4 {
            return Err(VoxelCollisionError::new(
                "collision transform must keep local Y parallel to world Y",
            ));
        }

        Ok(Self {
            query,
            local_to_world,
            world_to_local: local_to_world.inverse(),
            uniform_scale: scale,
        })
    }

    /// Returns the underlying local-space query.
    #[inline]
    #[must_use]
    pub const fn local_query(&self) -> &'a Q {
        self.query
    }

    /// Returns the local-to-world transform used by this view.
    #[inline]
    #[must_use]
    pub const fn local_to_world(&self) -> Affine3A {
        self.local_to_world
    }
}

impl TransformedCollision<'_, VoxelCollisionAsset> {
    /// Finds occupied voxel data in world space without turning the finite
    /// collision-grid boundary into a hit.
    ///
    /// This is the picking/navigation counterpart to [`CollisionQuery::raycast`]:
    /// the latter deliberately preserves the character-containment rule that
    /// space outside the collision grid is solid.
    #[must_use]
    pub fn raycast_occupied(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Option<CollisionRayHit> {
        let local_origin = self.world_to_local.transform_point3(origin);
        let local_direction = self.world_to_local.transform_vector3(direction);
        self.query
            .raycast_occupied(
                local_origin,
                local_direction,
                max_distance / self.uniform_scale,
            )
            .map(|hit| CollisionRayHit {
                position: self.local_to_world.transform_point3(hit.position),
                distance: hit.distance * self.uniform_scale,
            })
    }
}

impl<Q> CharacterCollisionQuery for TransformedCollision<'_, Q>
where
    Q: CharacterCollisionQuery + CollisionQuery + ?Sized,
{
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        validate_capsule_query(center, capsule, None)?;
        let local_capsule = VerticalCapsule {
            radius: capsule.radius / self.uniform_scale,
            half_height: capsule.half_height / self.uniform_scale,
        };
        self.query
            .vertical_capsule_overlap(self.world_to_local.transform_point3(center), local_capsule)
            .and_then(|overlap| {
                overlap
                    .map(|overlap| {
                        let translation =
                            self.local_to_world.transform_vector3(overlap.translation);
                        let normal =
                            stable_normalize(self.local_to_world.transform_vector3(overlap.normal))
                                .ok_or(CharacterCollisionQueryError::Unresolvable)?;
                        Ok(CapsuleOverlap {
                            translation,
                            normal,
                        })
                    })
                    .transpose()
            })
    }

    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        validate_capsule_query(center, capsule, Some(displacement))?;
        let local_capsule = VerticalCapsule {
            radius: capsule.radius / self.uniform_scale,
            half_height: capsule.half_height / self.uniform_scale,
        };
        let local_center = self.world_to_local.transform_point3(center);
        let local_displacement = self.world_to_local.transform_vector3(displacement);
        self.query
            .vertical_capsule_cast(local_center, local_capsule, local_displacement)
            .and_then(|hit| {
                hit.map(|hit| {
                    let normal =
                        stable_normalize(self.local_to_world.transform_vector3(hit.normal))
                            .ok_or(CharacterCollisionQueryError::Unresolvable)?;
                    let world_center = center + displacement * hit.fraction;
                    let world_distance = displacement_length(displacement)? * hit.fraction;
                    Ok(CapsuleCastHit {
                        fraction: hit.fraction,
                        distance: world_distance,
                        center: world_center,
                        normal,
                    })
                })
                .transpose()
            })
    }
}

impl<Q: CollisionQuery + ?Sized> CollisionQuery for TransformedCollision<'_, Q> {
    fn is_solid_at(&self, point: Vec3) -> bool {
        self.query
            .is_solid_at(self.world_to_local.transform_point3(point))
    }

    fn raycast(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<CollisionRayHit> {
        let local_origin = self.world_to_local.transform_point3(origin);
        let local_direction = self.world_to_local.transform_vector3(direction);
        self.query
            .raycast(
                local_origin,
                local_direction,
                max_distance / self.uniform_scale,
            )
            .map(|hit| CollisionRayHit {
                position: self.local_to_world.transform_point3(hit.position),
                distance: hit.distance * self.uniform_scale,
            })
    }

    fn sphere_penetration(&self, center: Vec3, radius: f32) -> Option<Vec3> {
        self.query
            .sphere_penetration(
                self.world_to_local.transform_point3(center),
                radius / self.uniform_scale,
            )
            .map(|penetration| self.local_to_world.transform_vector3(penetration))
    }

    fn vertical_capsule_penetration(
        &self,
        center: Vec3,
        half_height: f32,
        radius: f32,
    ) -> Option<Vec3> {
        self.query
            .vertical_capsule_penetration(
                self.world_to_local.transform_point3(center),
                half_height / self.uniform_scale,
                radius / self.uniform_scale,
            )
            .map(|penetration| self.local_to_world.transform_vector3(penetration))
    }
}

fn f32_ulp(value: f32) -> f32 {
    if !value.is_finite() {
        return f32::INFINITY;
    }
    let magnitude = value.abs();
    if magnitude.to_bits() == f32::MAX.to_bits() {
        magnitude - f32::from_bits(magnitude.to_bits() - 1)
    } else {
        f32::from_bits(magnitude.to_bits() + 1) - magnitude
    }
}

fn validate_descriptor(
    descriptor: &VoxelCollisionDescriptor,
    node_len: usize,
    leaf_data_len: usize,
) -> Result<[u64; 3], VoxelCollisionError> {
    if descriptor.leaf_size != VOXEL_LEAF_SIZE {
        return Err(VoxelCollisionError::new(format!(
            "voxel leafSize must be {VOXEL_LEAF_SIZE}, got {}",
            descriptor.leaf_size
        )));
    }
    if descriptor.tree_depth == 0 || descriptor.tree_depth > MAX_VOXEL_TREE_DEPTH {
        return Err(VoxelCollisionError::new(format!(
            "voxel treeDepth must be in 1..={MAX_VOXEL_TREE_DEPTH}, got {}",
            descriptor.tree_depth
        )));
    }
    if !descriptor.voxel_resolution.is_finite() || descriptor.voxel_resolution <= 0.0 {
        return Err(VoxelCollisionError::new(
            "voxelResolution must be finite and greater than zero",
        ));
    }
    validate_bounds(descriptor.grid_bounds, false, "gridBounds")?;
    validate_bounds(descriptor.scene_bounds, true, "sceneBounds")?;

    for (name, count) in [
        ("nodeCount", descriptor.node_count),
        ("numInteriorNodes", descriptor.num_interior_nodes),
        ("numMixedLeaves", descriptor.num_mixed_leaves),
    ] {
        if count > MAX_VOXEL_TREE_ITEMS {
            return Err(VoxelCollisionError::new(format!(
                "voxel {name} {count} exceeds the 24-bit format limit {MAX_VOXEL_TREE_ITEMS}"
            )));
        }
    }

    let expected_leaf_words = descriptor
        .num_mixed_leaves
        .checked_mul(2)
        .ok_or_else(|| VoxelCollisionError::new("voxel leafDataCount overflowed"))?;
    if descriptor.leaf_data_count != expected_leaf_words {
        return Err(VoxelCollisionError::new(format!(
            "voxel leafDataCount {} does not equal 2 * numMixedLeaves ({expected_leaf_words})",
            descriptor.leaf_data_count
        )));
    }
    if node_len != descriptor.node_count as usize
        || leaf_data_len != descriptor.leaf_data_count as usize
    {
        return Err(VoxelCollisionError::new(format!(
            "voxel word counts do not match metadata (nodes {node_len}/{}, leaf data {leaf_data_len}/{})",
            descriptor.node_count, descriptor.leaf_data_count
        )));
    }

    let root_blocks = 1u64 << descriptor.tree_depth;
    let grid_size = descriptor.grid_bounds.size();
    let sizes = grid_size.to_array();
    let mut voxel_counts = [0u64; 3];
    for axis in 0..3 {
        let count = f64::from(sizes[axis]) / f64::from(descriptor.voxel_resolution);
        let rounded = count.round();
        if !count.is_finite() || rounded < 1.0 {
            return Err(VoxelCollisionError::new(format!(
                "voxel grid axis {axis} is not an integral, representable voxel count"
            )));
        }
        let count = rounded as u64;
        if i64::try_from(count).is_err() {
            return Err(VoxelCollisionError::new(format!(
                "voxel grid axis {axis} exceeds the i64 query-coordinate limit"
            )));
        }
        let reconstructed = count as f32 * descriptor.voxel_resolution;
        let reconstruction_tolerance = 4.0 * f32_ulp(sizes[axis]).max(f32_ulp(reconstructed));
        if !reconstructed.is_finite()
            || (reconstructed - sizes[axis]).abs() > reconstruction_tolerance
        {
            return Err(VoxelCollisionError::new(format!(
                "voxel grid axis {axis} extent cannot be reconstructed from an integral voxel count"
            )));
        }
        if !count.is_multiple_of(u64::from(VOXEL_LEAF_SIZE))
            || count / u64::from(VOXEL_LEAF_SIZE) > root_blocks
        {
            return Err(VoxelCollisionError::new(format!(
                "voxel grid axis {axis} is not aligned to leafSize/treeDepth"
            )));
        }
        voxel_counts[axis] = count;
    }

    Ok(voxel_counts)
}

fn validate_bounds(
    bounds: BoundingBox,
    allow_zero_extent: bool,
    name: &str,
) -> Result<(), VoxelCollisionError> {
    if !bounds.min.is_finite() || !bounds.max.is_finite() {
        return Err(VoxelCollisionError::new(format!(
            "voxel {name} contains non-finite values"
        )));
    }
    let valid = if allow_zero_extent {
        bounds.min.cmple(bounds.max).all()
    } else {
        bounds.min.cmplt(bounds.max).all()
    };
    if !valid {
        return Err(VoxelCollisionError::new(format!(
            "voxel {name}.min must not exceed {name}.max"
        )));
    }
    Ok(())
}

fn validate_tree(
    descriptor: &VoxelCollisionDescriptor,
    nodes: &[u32],
    leaf_data: &[u32],
) -> Result<(), VoxelCollisionError> {
    if nodes.is_empty() {
        if descriptor.num_interior_nodes == 0
            && descriptor.num_mixed_leaves == 0
            && leaf_data.is_empty()
        {
            return Ok(());
        }
        return Err(VoxelCollisionError::new(
            "an empty voxel tree cannot declare interior or mixed leaves",
        ));
    }

    let mut level_start = 0usize;
    let mut level_end = 1usize;
    let mut next_child = 1usize;
    let mut interior_count = 0u32;
    let mut mixed_count = 0u32;

    for depth in 0..=descriptor.tree_depth {
        for &word in &nodes[level_start..level_end] {
            if word == SOLID_LEAF {
                continue;
            }

            let child_mask = (word >> 24) as u8;
            if child_mask == 0 {
                if depth != descriptor.tree_depth {
                    return Err(VoxelCollisionError::new(
                        "mixed voxel leaves may only appear at treeDepth",
                    ));
                }
                let pair = word & FIELD_MASK;
                if pair >= descriptor.num_mixed_leaves {
                    return Err(VoxelCollisionError::new(format!(
                        "mixed voxel leaf references out-of-range pair {pair}"
                    )));
                }
                let mask = u64::from(leaf_data[pair as usize * 2])
                    | (u64::from(leaf_data[pair as usize * 2 + 1]) << 32);
                if mask == 0 || mask == u64::MAX {
                    return Err(VoxelCollisionError::new(
                        "mixed voxel leaf mask must be neither empty nor fully solid",
                    ));
                }
                mixed_count += 1;
                continue;
            }

            if depth == descriptor.tree_depth {
                return Err(VoxelCollisionError::new(
                    "interior voxel node appears below treeDepth",
                ));
            }
            let first_child = (word & FIELD_MASK) as usize;
            if first_child != next_child {
                return Err(VoxelCollisionError::new(format!(
                    "voxel nodes are not in canonical breadth-first order at child {first_child}"
                )));
            }
            next_child = next_child
                .checked_add(child_mask.count_ones() as usize)
                .ok_or_else(|| VoxelCollisionError::new("voxel child range overflowed"))?;
            if next_child > nodes.len() {
                return Err(VoxelCollisionError::new(
                    "voxel interior node child range exceeds nodeCount",
                ));
            }
            interior_count += 1;
        }

        level_start = level_end;
        level_end = next_child;
        if level_start == level_end {
            break;
        }
    }

    if level_end != nodes.len() {
        return Err(VoxelCollisionError::new(
            "voxel tree contains unreachable nodes or exceeds treeDepth",
        ));
    }
    if interior_count != descriptor.num_interior_nodes || mixed_count != descriptor.num_mixed_leaves
    {
        return Err(VoxelCollisionError::new(format!(
            "voxel tree counts do not match metadata (interior {interior_count}/{}, mixed {mixed_count}/{})",
            descriptor.num_interior_nodes, descriptor.num_mixed_leaves
        )));
    }

    Ok(())
}

fn keep_deepest(deepest: &mut Option<Vec3>, candidate: Vec3) {
    let candidate_length_squared = vec3_length_squared_f64(candidate);
    if !candidate.is_finite() || candidate_length_squared <= 0.0 {
        return;
    }
    if deepest.is_none_or(|current| candidate_length_squared > vec3_length_squared_f64(current)) {
        *deepest = Some(candidate);
    }
}

fn boundary_penetration(center: Vec3, extent: Vec3, bounds: BoundingBox) -> Option<Vec3> {
    let mut deepest = None;
    for (distance, direction) in [
        (bounds.min.x - (center.x - extent.x), Vec3::X),
        ((center.x + extent.x) - bounds.max.x, Vec3::NEG_X),
        (bounds.min.y - (center.y - extent.y), Vec3::Y),
        ((center.y + extent.y) - bounds.max.y, Vec3::NEG_Y),
        (bounds.min.z - (center.z - extent.z), Vec3::Z),
        ((center.z + extent.z) - bounds.max.z, Vec3::NEG_Z),
    ] {
        if distance > 0.0 {
            keep_deepest(&mut deepest, direction * distance);
        }
    }
    deepest
}

fn capsule_separation_slop(center: Vec3, extent: Vec3, voxel_resolution: f32) -> f32 {
    // Position addition, region clamping and the radial square root each round
    // independently. Four ULPs at the queried coordinate scale cover that
    // accumulated f32 error without introducing a visible, fixed world-space
    // hover distance. The relative term protects shapes close to the origin.
    let coordinate_scale = (center - extent)
        .abs()
        .max((center + extent).abs())
        .max_element();
    let local_scale = extent.max_element().max(voxel_resolution);
    (4.0 * f32_ulp(coordinate_scale)).max(8.0 * f32::EPSILON * local_scale)
}

fn add_separation_slop(
    center: Vec3,
    extent: Vec3,
    translation: Vec3,
    grid: BoundingBox,
    slop: f32,
) -> Vec3 {
    let Some(normal) = stable_normalize(translation) else {
        return translation;
    };
    let padded = translation + normal * slop;
    if translation_keeps_shape_in_grid(center, extent, padded, grid) {
        padded
    } else {
        // A shape that exactly fills an axis has no room for clearance. Keep
        // the exact resolvable MTD rather than turning it into Unresolvable or
        // pushing through the opposite finite-grid boundary.
        translation
    }
}

fn boxes_overlap(left: BoundingBox, right: BoundingBox) -> bool {
    left.min.cmplt(right.max).all() && right.min.cmplt(left.max).all()
}

fn boxes_touch_or_overlap(left: BoundingBox, right: BoundingBox) -> bool {
    left.min.cmple(right.max).all() && right.min.cmple(left.max).all()
}

fn validate_capsule_query(
    center: Vec3,
    capsule: VerticalCapsule,
    displacement: Option<Vec3>,
) -> Result<Vec3, CharacterCollisionQueryError> {
    if !center.is_finite()
        || !capsule.radius.is_finite()
        || capsule.radius <= 0.0
        || !capsule.half_height.is_finite()
        || capsule.half_height < 0.0
    {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let vertical_extent = capsule.radius + capsule.half_height;
    if !vertical_extent.is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let extent = Vec3::new(capsule.radius, vertical_extent, capsule.radius);
    if !(center - extent).is_finite() || !(center + extent).is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    if let Some(displacement) = displacement
        && (!displacement.is_finite()
            || !(center + displacement).is_finite()
            || displacement_length(displacement).is_err())
    {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    Ok(extent)
}

fn displacement_length(displacement: Vec3) -> Result<f32, CharacterCollisionQueryError> {
    if !displacement.is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let length = vec3_length_squared_f64(displacement).sqrt();
    if !length.is_finite() || length > f64::from(f32::MAX) {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    Ok(length as f32)
}

fn vertical_capsule_aabb_overlaps(
    center: Vec3,
    capsule: VerticalCapsule,
    obstacle: BoundingBox,
) -> bool {
    let expanded = BoundingBox {
        min: Vec3::new(
            obstacle.min.x,
            obstacle.min.y - capsule.half_height,
            obstacle.min.z,
        ),
        max: Vec3::new(
            obstacle.max.x,
            obstacle.max.y + capsule.half_height,
            obstacle.max.z,
        ),
    };
    let closest = center.clamp(expanded.min, expanded.max);
    vec3_length_squared_f64(center - closest)
        < f64::from(capsule.radius) * f64::from(capsule.radius)
}

fn cast_against_grid_boundary(
    center: Vec3,
    extent: Vec3,
    displacement: Vec3,
    grid: BoundingBox,
    distance: f32,
) -> Option<CapsuleCastHit> {
    let allowed_min = grid.min + extent;
    let allowed_max = grid.max - extent;
    let mut best = None;
    for axis in 0..3 {
        let component = displacement[axis];
        let (fraction, normal) = if component > 0.0 && center[axis] + component >= allowed_max[axis]
        {
            (
                (allowed_max[axis] - center[axis]) / component,
                -Vec3::AXES[axis],
            )
        } else if component < 0.0 && center[axis] + component <= allowed_min[axis] {
            (
                (allowed_min[axis] - center[axis]) / component,
                Vec3::AXES[axis],
            )
        } else {
            continue;
        };
        let fraction = fraction.clamp(0.0, 1.0);
        let candidate = CapsuleCastHit {
            fraction,
            distance: distance * fraction,
            center: center + displacement * fraction,
            normal,
        };
        keep_first_cast_hit(&mut best, candidate, displacement);
    }
    best
}

fn keep_first_cast_hit(
    best: &mut Option<CapsuleCastHit>,
    candidate: CapsuleCastHit,
    displacement: Vec3,
) {
    if !candidate.fraction.is_finite()
        || !(0.0..=1.0).contains(&candidate.fraction)
        || !candidate.distance.is_finite()
        || !candidate.center.is_finite()
        || !candidate.normal.is_finite()
    {
        return;
    }
    let replace = best.is_none_or(|current| {
        const FRACTION_EPSILON: f32 = 8.0 * f32::EPSILON;
        if candidate.fraction < current.fraction - FRACTION_EPSILON {
            return true;
        }
        if (candidate.fraction - current.fraction).abs() > FRACTION_EPSILON {
            return false;
        }

        let candidate_opposition = -vec3_dot_f64(displacement, candidate.normal);
        let current_opposition = -vec3_dot_f64(displacement, current.normal);
        if (candidate_opposition - current_opposition).abs() > f64::from(f32::EPSILON) {
            return candidate_opposition > current_opposition;
        }
        for axis in [1, 0, 2] {
            match candidate.normal[axis].total_cmp(&current.normal[axis]) {
                std::cmp::Ordering::Greater => return true,
                std::cmp::Ordering::Less => return false,
                std::cmp::Ordering::Equal => {}
            }
        }
        false
    });
    if replace {
        *best = Some(candidate);
    }
}

fn sweep_vertical_capsule_aabb(
    center: Vec3,
    capsule: VerticalCapsule,
    displacement: Vec3,
    obstacle: BoundingBox,
) -> Option<(f32, Vec3)> {
    let expanded = BoundingBox {
        min: Vec3::new(
            obstacle.min.x,
            obstacle.min.y - capsule.half_height,
            obstacle.min.z,
        ),
        max: Vec3::new(
            obstacle.max.x,
            obstacle.max.y + capsule.half_height,
            obstacle.max.z,
        ),
    };
    if !expanded.min.is_finite() || !expanded.max.is_finite() {
        return None;
    }

    // The squared distance from a moving point to an AABB is piecewise
    // quadratic. Splitting at the six slab crossings gives at most seven exact
    // intervals and avoids iterative sampling or conservative corner boxes.
    let mut times = [0.0f64; 8];
    times[1] = 1.0;
    let mut time_count = 2usize;
    for axis in 0..3 {
        let velocity = f64::from(displacement[axis]);
        if velocity == 0.0 {
            continue;
        }
        for plane in [expanded.min[axis], expanded.max[axis]] {
            let time = (f64::from(plane) - f64::from(center[axis])) / velocity;
            if time > 0.0 && time < 1.0 {
                times[time_count] = time;
                time_count += 1;
            }
        }
    }
    times[..time_count].sort_by(f64::total_cmp);
    let mut unique_count = 1usize;
    for index in 1..time_count {
        if times[index] - times[unique_count - 1] > f64::EPSILON {
            times[unique_count] = times[index];
            unique_count += 1;
        }
    }

    let radius_squared = f64::from(capsule.radius) * f64::from(capsule.radius);
    for interval in 0..unique_count - 1 {
        let start = times[interval];
        let end = times[interval + 1];
        let middle = 0.5 * (start + end);
        let mut quadratic = 0.0f64;
        let mut linear = 0.0f64;
        let mut constant = -radius_squared;
        for axis in 0..3 {
            let point = f64::from(center[axis]);
            let velocity = f64::from(displacement[axis]);
            let at_middle = point + velocity * middle;
            let boundary = if at_middle < f64::from(expanded.min[axis]) {
                Some(f64::from(expanded.min[axis]))
            } else if at_middle > f64::from(expanded.max[axis]) {
                Some(f64::from(expanded.max[axis]))
            } else {
                None
            };
            if let Some(boundary) = boundary {
                let offset = point - boundary;
                quadratic += velocity * velocity;
                linear += 2.0 * offset * velocity;
                constant += offset * offset;
            }
        }

        if quadratic == 0.0 {
            continue;
        }
        let discriminant = linear.mul_add(linear, -4.0 * quadratic * constant);
        if discriminant < 0.0 {
            continue;
        }
        let root = discriminant.max(0.0).sqrt();
        for candidate in [
            (-linear - root) / (2.0 * quadratic),
            (-linear + root) / (2.0 * quadratic),
        ] {
            let interval_epsilon = 32.0 * f64::EPSILON;
            if candidate < start - interval_epsilon || candidate > end + interval_epsilon {
                continue;
            }
            let exact_fraction = candidate.clamp(start, end);
            let mut exact_delta = [0.0f64; 3];
            for axis in 0..3 {
                let coordinate =
                    f64::from(center[axis]) + f64::from(displacement[axis]) * exact_fraction;
                exact_delta[axis] = coordinate
                    - coordinate
                        .clamp(f64::from(expanded.min[axis]), f64::from(expanded.max[axis]));
            }
            let exact_length = (exact_delta[0] * exact_delta[0]
                + exact_delta[1] * exact_delta[1]
                + exact_delta[2] * exact_delta[2])
                .sqrt();
            if !exact_length.is_finite() || exact_length <= 0.0 {
                continue;
            }
            let normal = Vec3::new(
                (exact_delta[0] / exact_length) as f32,
                (exact_delta[1] / exact_length) as f32,
                (exact_delta[2] / exact_length) as f32,
            );
            // A separating or exactly tangent contact must not pin a controller
            // which already rests on the surface.
            if vec3_dot_f64(displacement, normal) >= 0.0 {
                continue;
            }
            let fraction = exact_fraction as f32;
            return Some((fraction, normal));
        }
    }
    None
}

fn vertical_capsule_aabb_penetration(
    center: Vec3,
    half_height: f32,
    radius: f32,
    obstacle: BoundingBox,
    grid: BoundingBox,
) -> Option<Vec3> {
    let segment_bottom = center.y - half_height;
    let segment_top = center.y + half_height;
    let closest_x = center.x.clamp(obstacle.min.x, obstacle.max.x);
    let closest_z = center.z.clamp(obstacle.min.z, obstacle.max.z);
    let delta_y = if segment_top < obstacle.min.y {
        segment_top - obstacle.min.y
    } else if segment_bottom > obstacle.max.y {
        segment_bottom - obstacle.max.y
    } else {
        0.0
    };
    let delta = Vec3::new(center.x - closest_x, delta_y, center.z - closest_z);
    let distance_squared = vec3_length_squared_f64(delta);
    let radius_f64 = f64::from(radius);
    if distance_squared >= radius_f64 * radius_f64 {
        return None;
    }

    let shape_extent = Vec3::new(radius, radius + half_height, radius);
    let mut shortest = None;
    if distance_squared > 0.0
        && let Some(radial_direction) = stable_normalize(delta)
    {
        let penetration_depth = (radius_f64 - distance_squared.sqrt()) as f32;
        keep_shortest_feasible(
            &mut shortest,
            radial_direction * penetration_depth,
            center,
            shape_extent,
            grid,
        );
    }

    // These six translations separate the capsule's complete bounding extent
    // from the obstacle. They are exact MTD candidates when the capsule axis
    // intersects the box, and safe fallbacks when the radial MTD would violate
    // the finite-grid constraint.
    let candidates = [
        Vec3::NEG_X * (center.x + radius - obstacle.min.x),
        Vec3::X * (obstacle.max.x - (center.x - radius)),
        Vec3::NEG_Y * (segment_top + radius - obstacle.min.y),
        Vec3::Y * (obstacle.max.y - (segment_bottom - radius)),
        Vec3::NEG_Z * (center.z + radius - obstacle.min.z),
        Vec3::Z * (obstacle.max.z - (center.z - radius)),
    ];
    for candidate in candidates {
        keep_shortest_feasible(&mut shortest, candidate, center, shape_extent, grid);
    }
    shortest
}

fn keep_shortest_feasible(
    shortest: &mut Option<Vec3>,
    candidate: Vec3,
    center: Vec3,
    extent: Vec3,
    grid: BoundingBox,
) {
    let length_squared = vec3_length_squared_f64(candidate);
    if !candidate.is_finite()
        || length_squared <= 0.0
        || !translation_keeps_shape_in_grid(center, extent, candidate, grid)
    {
        return;
    }
    if shortest.is_none_or(|current| length_squared < vec3_length_squared_f64(current)) {
        *shortest = Some(candidate);
    }
}

fn translation_keeps_shape_in_grid(
    center: Vec3,
    extent: Vec3,
    translation: Vec3,
    grid: BoundingBox,
) -> bool {
    let moved_center = center + translation;
    (moved_center - extent).cmpge(grid.min).all() && (moved_center + extent).cmple(grid.max).all()
}

fn vec3_length_squared_f64(value: Vec3) -> f64 {
    let value = value.as_dvec3();
    value.x * value.x + value.y * value.y + value.z * value.z
}

fn vec3_dot_f64(left: Vec3, right: Vec3) -> f64 {
    let left = left.as_dvec3();
    let right = right.as_dvec3();
    left.x * right.x + left.y * right.y + left.z * right.z
}

fn stable_normalize(direction: Vec3) -> Option<Vec3> {
    let scale = direction.abs().max_element();
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let scaled = direction / scale;
    let length = scaled.length();
    (length.is_finite() && length > 0.0).then(|| scaled / length)
}

fn ray_box_interval(
    origin: Vec3,
    direction: Vec3,
    bounds: BoundingBox,
    max_distance: f32,
) -> Option<(f32, f32)> {
    let mut near = 0.0f32;
    let mut far = f32::INFINITY;
    for axis in 0..3 {
        let component = direction[axis];
        if component == 0.0 {
            if origin[axis] < bounds.min[axis] || origin[axis] >= bounds.max[axis] {
                return None;
            }
            continue;
        }
        let inverse = component.recip();
        let mut axis_near = (bounds.min[axis] - origin[axis]) * inverse;
        let mut axis_far = (bounds.max[axis] - origin[axis]) * inverse;
        if axis_near > axis_far {
            std::mem::swap(&mut axis_near, &mut axis_far);
        }
        near = near.max(axis_near);
        far = far.min(axis_far);
        if near >= far {
            return None;
        }
    }
    (near <= max_distance).then_some((near, far))
}

#[cfg(test)]
mod tests {
    use glam::{Affine3A, Quat};

    use super::*;

    fn compact_fixture() -> VoxelCollisionAsset {
        let descriptor = VoxelCollisionDescriptor {
            generator: Some("Myth fixture".to_string()),
            grid_bounds: BoundingBox {
                min: Vec3::ZERO,
                max: Vec3::splat(8.0),
            },
            scene_bounds: BoundingBox {
                min: Vec3::ZERO,
                max: Vec3::splat(8.0),
            },
            voxel_resolution: 1.0,
            leaf_size: 4,
            tree_depth: 1,
            num_interior_nodes: 1,
            num_mixed_leaves: 2,
            node_count: 5,
            leaf_data_count: 4,
        };
        // Octant 0 has boundary voxel (0, 0, 0) and voxel (1, 2, 3).
        // Octants 1 and 3 are coarse solid blocks. Octant 7 has max-boundary
        // voxel (7, 6, 6); the other root octants are absent/empty.
        VoxelCollisionAsset::from_raw_parts(
            descriptor,
            vec![(0b1000_1011 << 24) | 1, 0, SOLID_LEAF, SOLID_LEAF, 1].into_boxed_slice(),
            vec![1, 1 << 25, 0, 1 << 11].into_boxed_slice(),
        )
        .unwrap()
    }

    #[test]
    fn compressed_queries_and_transformed_view_preserve_the_contract() {
        let source_point = Vec3::new(2.0, 3.0, 5.0);
        let playcanvas_render_point = source_point * Vec3::new(-1.0, -1.0, 1.0);
        assert_eq!(
            playcanvas_voxel_to_gaussian_render_local_transform()
                .transform_point3(playcanvas_render_point),
            crate::GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL.transform_point3(source_point)
        );

        let collision = compact_fixture();
        assert!(collision.is_solid_at(Vec3::new(1.5, 2.5, 3.5)));
        assert!(!collision.is_solid_at(Vec3::new(0.5, 1.5, 0.5)));
        assert!(collision.is_solid_at(Vec3::new(4.5, 0.5, 0.5)));
        assert!(collision.is_solid_at(Vec3::new(7.5, 6.5, 6.5)));
        assert!(collision.is_solid_at(Vec3::new(-0.1, 0.5, 0.5)));
        assert!(
            collision
                .raycast(Vec3::new(-0.1, 0.5, 0.5), Vec3::X, 3.0)
                .unwrap()
                .distance
                .abs()
                <= f32::EPSILON
        );
        let grid_exit = collision
            .raycast(Vec3::new(0.5, 4.5, 4.5), Vec3::NEG_X, 3.0)
            .unwrap();
        assert!((grid_exit.distance - 0.5).abs() < 1.0e-5);
        assert!(
            collision
                .raycast_occupied(Vec3::new(0.5, 4.5, 4.5), Vec3::NEG_X, 3.0)
                .is_none()
        );

        let hit = collision
            .raycast(Vec3::new(3.5, 0.5, 0.5), Vec3::X, 3.0)
            .unwrap();
        assert!((hit.distance - 0.5).abs() < 1.0e-5);
        assert!((hit.position.x - 4.0).abs() < 1.0e-5);
        let huge_direction_hit = collision
            .raycast(Vec3::new(3.5, 0.5, 0.5), Vec3::new(f32::MAX, 0.0, 0.0), 3.0)
            .unwrap();
        assert!((huge_direction_hit.distance - 0.5).abs() < 1.0e-5);

        // The -Y ray begins inside octant 3. Lower-numbered octant 1 is also
        // solid farther down the ray, so near-first traversal must select the
        // current coarse region first.
        let near_ground = collision
            .raycast(Vec3::new(4.5, 7.5, 0.5), Vec3::NEG_Y, 8.0)
            .unwrap();
        assert!(near_ground.distance.abs() <= f32::EPSILON);

        let sphere = collision
            .sphere_penetration(Vec3::new(3.9, 0.5, 0.5), 0.2)
            .unwrap();
        assert!((sphere.x + 0.1).abs() < 1.0e-5);
        let capsule = collision
            .vertical_capsule_penetration(Vec3::new(3.9, 1.0, 0.5), 0.5, 0.2)
            .unwrap();
        assert!((capsule.x + 0.1).abs() < 1.0e-5);
        let character_capsule = VerticalCapsule {
            radius: 0.25,
            half_height: 0.25,
        };
        assert!(
            collision
                .vertical_capsule_overlap(Vec3::new(3.5, 1.0, 0.5), character_capsule,)
                .unwrap()
                .is_none()
        );
        let wall_cast = collision
            .vertical_capsule_cast(Vec3::new(3.5, 1.0, 0.5), character_capsule, Vec3::X * 2.0)
            .unwrap()
            .unwrap();
        assert!((wall_cast.fraction - 0.125).abs() < 1.0e-5);
        assert!((wall_cast.distance - 0.25).abs() < 1.0e-5);
        assert_eq!(wall_cast.normal, Vec3::NEG_X);
        assert_eq!(wall_cast.center, Vec3::new(3.75, 1.0, 0.5));
        assert!(
            collision
                .vertical_capsule_cast(wall_cast.center, character_capsule, Vec3::NEG_X,)
                .unwrap()
                .is_none()
        );
        let touching_inward = collision
            .vertical_capsule_cast(wall_cast.center, character_capsule, Vec3::X)
            .unwrap()
            .unwrap();
        assert!(touching_inward.fraction.abs() <= f32::EPSILON);
        assert_eq!(touching_inward.normal, Vec3::NEG_X);

        // Applying a reported corner separation must leave a numerically clean
        // (or exactly touching) capsule so the following cast is not rejected
        // as an initial overlap.
        let corner_overlap_center = Vec3::new(3.91, 1.0, 4.07);
        let corner_overlap = collision
            .vertical_capsule_overlap(corner_overlap_center, character_capsule)
            .unwrap()
            .unwrap();
        let recovered_corner = corner_overlap_center + corner_overlap.translation;
        assert!(
            collision
                .vertical_capsule_overlap(recovered_corner, character_capsule)
                .unwrap()
                .is_none()
        );
        assert!(
            collision
                .vertical_capsule_cast(recovered_corner, character_capsule, Vec3::NEG_X)
                .unwrap()
                .is_none()
        );

        let corner_cast = collision
            .vertical_capsule_cast(
                Vec3::new(3.5, 1.0, 4.5),
                character_capsule,
                Vec3::new(1.0, 0.0, -1.0),
            )
            .unwrap()
            .unwrap();
        let expected_corner_fraction = 0.5 - 0.25 / 2.0_f32.sqrt();
        assert!((corner_cast.fraction - expected_corner_fraction).abs() < 1.0e-5);
        assert!((corner_cast.normal - Vec3::new(-1.0, 0.0, 1.0).normalize()).length() < 1.0e-5);

        let ground_cast = collision
            .vertical_capsule_cast(
                Vec3::new(1.5, 4.0, 3.5),
                character_capsule,
                Vec3::NEG_Y * 2.0,
            )
            .unwrap()
            .unwrap();
        assert!((ground_cast.fraction - 0.25).abs() < 1.0e-5);
        assert_eq!(ground_cast.normal, Vec3::Y);

        let boundary_cast = collision
            .vertical_capsule_cast(Vec3::new(0.5, 4.5, 4.5), character_capsule, Vec3::NEG_X)
            .unwrap()
            .unwrap();
        assert!((boundary_cast.fraction - 0.25).abs() < 1.0e-5);
        assert_eq!(boundary_cast.normal, Vec3::X);

        assert_eq!(
            collision.vertical_capsule_cast(Vec3::new(4.1, 1.0, 0.5), character_capsule, Vec3::X,),
            Err(CharacterCollisionQueryError::InitialOverlap)
        );
        assert_eq!(
            collision.vertical_capsule_overlap(
                Vec3::splat(4.0),
                VerticalCapsule {
                    radius: 4.1,
                    half_height: 0.0,
                },
            ),
            Err(CharacterCollisionQueryError::Unresolvable)
        );
        assert_eq!(
            collision.vertical_capsule_cast(
                Vec3::new(f32::NAN, 1.0, 1.0),
                character_capsule,
                Vec3::ZERO,
            ),
            Err(CharacterCollisionQueryError::InvalidInput)
        );
        assert!(
            collision
                .sphere_penetration(Vec3::splat(4.0), 4.1)
                .is_none()
        );
        assert!(
            collision
                .vertical_capsule_penetration(Vec3::splat(4.0), f32::MAX, f32::MAX)
                .is_none()
        );

        // Out-of-grid solid takes priority, then the occupied boundary voxel
        // must choose a feasible MTD rather than push the sphere back out.
        let radius = 0.1;
        let min_center = Vec3::new(0.05, 0.5, 0.5);
        let into_grid = collision.sphere_penetration(min_center, radius).unwrap();
        assert!(into_grid.x > 0.0);
        let min_corrected = min_center + into_grid;
        let away_from_min_voxel = collision.sphere_penetration(min_corrected, radius).unwrap();
        assert!(away_from_min_voxel.x >= 0.0);
        assert!(translation_keeps_shape_in_grid(
            min_corrected,
            Vec3::splat(radius),
            away_from_min_voxel,
            collision.descriptor().grid_bounds,
        ));
        assert!(
            collision
                .sphere_penetration(min_corrected + away_from_min_voxel, radius)
                .is_none()
        );

        let max_center = Vec3::new(7.95, 6.5, 6.5);
        let into_grid = collision.sphere_penetration(max_center, radius).unwrap();
        assert!(into_grid.x < 0.0);
        let max_corrected = max_center + into_grid;
        let away_from_max_voxel = collision.sphere_penetration(max_corrected, radius).unwrap();
        assert!(away_from_max_voxel.x <= 0.0);
        assert!(translation_keeps_shape_in_grid(
            max_corrected,
            Vec3::splat(radius),
            away_from_max_voxel,
            collision.descriptor().grid_bounds,
        ));
        assert!(
            collision
                .sphere_penetration(max_corrected + away_from_max_voxel, radius)
                .is_none()
        );

        let local_to_world = Affine3A::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::from_rotation_x(std::f32::consts::PI),
            Vec3::new(10.0, 20.0, 30.0),
        );
        let transformed = TransformedCollision::new(&collision, local_to_world).unwrap();
        let world_solid = local_to_world.transform_point3(Vec3::new(4.5, 0.5, 0.5));
        assert!(transformed.is_solid_at(world_solid));
        let world_origin = local_to_world.transform_point3(Vec3::new(3.5, 0.5, 0.5));
        let world_hit = transformed.raycast(world_origin, Vec3::X, 6.0).unwrap();
        assert!((world_hit.distance - 1.0).abs() < 1.0e-4);
        let world_occupied_hit = transformed
            .raycast_occupied(world_origin, Vec3::X, 6.0)
            .unwrap();
        assert!((world_occupied_hit.distance - 1.0).abs() < 1.0e-4);
        assert!((world_occupied_hit.position - world_hit.position).length() < 1.0e-4);
        let world_overlap_center = local_to_world.transform_point3(corner_overlap_center);
        let world_capsule = VerticalCapsule {
            radius: character_capsule.radius * 2.0,
            half_height: character_capsule.half_height * 2.0,
        };
        let world_overlap = transformed
            .vertical_capsule_overlap(world_overlap_center, world_capsule)
            .unwrap()
            .unwrap();
        assert!(
            transformed
                .vertical_capsule_overlap(
                    world_overlap_center + world_overlap.translation,
                    world_capsule,
                )
                .unwrap()
                .is_none()
        );
        let transformed_cast = transformed
            .vertical_capsule_cast(
                local_to_world.transform_point3(Vec3::new(3.5, 1.0, 0.5)),
                VerticalCapsule {
                    radius: 0.5,
                    half_height: 0.5,
                },
                Vec3::X * 4.0,
            )
            .unwrap()
            .unwrap();
        assert!((transformed_cast.fraction - 0.125).abs() < 1.0e-5);
        assert!((transformed_cast.distance - 0.5).abs() < 1.0e-5);
        assert_eq!(transformed_cast.normal, Vec3::NEG_X);

        // A huge grid has only its upper XYZ root octant marked solid. Queries
        // in the lower empty region must reject that subtree from its node AABB
        // rather than iterate over hundreds of millions of implicit voxels.
        let large_extent = 2.0_f32.powi(28);
        let large_sparse = VoxelCollisionAsset::from_raw_parts(
            VoxelCollisionDescriptor {
                generator: None,
                grid_bounds: BoundingBox {
                    min: Vec3::ZERO,
                    max: Vec3::splat(large_extent),
                },
                scene_bounds: BoundingBox {
                    min: Vec3::ZERO,
                    max: Vec3::splat(large_extent),
                },
                voxel_resolution: 1.0,
                leaf_size: 4,
                tree_depth: 26,
                num_interior_nodes: 1,
                num_mixed_leaves: 0,
                node_count: 2,
                leaf_data_count: 0,
            },
            vec![(0b1000_0000 << 24) | 1, SOLID_LEAF].into_boxed_slice(),
            Vec::new().into_boxed_slice(),
        )
        .unwrap();
        let large_center = Vec3::splat(large_extent * 0.25);
        assert!(
            large_sparse
                .sphere_penetration(large_center, large_extent * 0.0625)
                .is_none()
        );
        assert!(large_sparse.is_solid_at(Vec3::splat(large_extent * 0.75)));
        let empty_exit = large_sparse
            .raycast(
                Vec3::new(0.5, large_center.y, large_center.z),
                Vec3::X,
                large_extent,
            )
            .unwrap();
        assert!((empty_exit.position.x - large_extent).abs() <= f32_ulp(large_extent));

        // A 12-voxel axis occupies only three of the root's four leaf blocks.
        // With this f32 resolution, the last representable point below max can
        // divide back to index 12; the authoritative count check must classify
        // it outside instead of aliasing root padding.
        let padded_extent = 0.07_f32 * 12.0;
        let padded_tree = VoxelCollisionAsset::from_raw_parts(
            VoxelCollisionDescriptor {
                generator: None,
                grid_bounds: BoundingBox {
                    min: Vec3::ZERO,
                    max: Vec3::splat(padded_extent),
                },
                scene_bounds: BoundingBox {
                    min: Vec3::ZERO,
                    max: Vec3::splat(padded_extent),
                },
                voxel_resolution: 0.07,
                leaf_size: 4,
                tree_depth: 2,
                num_interior_nodes: 2,
                num_mixed_leaves: 0,
                node_count: 3,
                leaf_data_count: 0,
            },
            vec![(0b0000_0010 << 24) | 1, (0b0000_0010 << 24) | 2, SOLID_LEAF].into_boxed_slice(),
            Vec::new().into_boxed_slice(),
        )
        .unwrap();
        assert!(!padded_tree.is_solid_at(Vec3::new(0.07 * 8.5, 0.1, 0.1)));
        let padding_ray = padded_tree
            .raycast(Vec3::new(0.07 * 8.5, 0.1, 0.1), Vec3::X, 1.0)
            .unwrap();
        assert!((padding_ray.position.x - padded_extent).abs() <= f32_ulp(padded_extent));

        let grid_max = padded_tree.descriptor().grid_bounds.max.x;
        let rounded_inside = f32::from_bits(grid_max.to_bits() - 1);
        assert!(rounded_inside < grid_max);
        assert!(
            padded_tree
                .point_to_voxel(Vec3::splat(rounded_inside))
                .is_none()
        );

        let mut fractional_grid = collision.descriptor().clone();
        fractional_grid.grid_bounds.max.x = 4.000_03;
        assert!(fractional_grid.validate().is_err());

        // `i64::MAX as f64` rounds to 2^63. Validate the authoritative integer
        // conversion rather than admitting that unqueryable boundary value.
        let mut oversized = collision.descriptor().clone();
        oversized.grid_bounds.max.x = 2.0_f32.powi(63);
        oversized.tree_depth = 63;
        assert!(oversized.validate().is_err());
    }
}
