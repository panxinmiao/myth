//! Immutable LOD0 surface queries in the same fixed, translated frame as the
//! P2 mesh adapter. This module owns neither residency nor validity epochs:
//! callers must reject stale instances before exposing a captured snapshot.
use std::{collections::BTreeMap, sync::Arc};

use crate::{Coverage, CoveragePage, Grid, HeightPage, MAX_ADDRESS, PageCoord, Root};

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TerrainQueryError {
    #[error("invalid terrain query input or surface data")]
    InvalidInput,
    #[error("the complete authoritative surface is not available")]
    Unavailable,
    #[error("terrain query exceeds its cell or triangle budget")]
    BudgetExceeded,
}
type QueryResult<T> = Result<T, TerrainQueryError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainQueryQuality {
    AuthoritativeLod0,
    VisualLod(u32),
}

/// All query positions and returned triangles use this frame. Rotation and
/// scale are intentionally unsupported. `translation_m` is the ordinary scene
/// ancestor/owner translation; it is separate from the persistent tile anchor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TerrainQueryFrame {
    pub origin_base_cells: [i64; 2],
    pub origin_height_m: f64,
    pub anchor_tile: [i64; 2],
    pub anchor_offset_m: [f64; 3],
    pub translation_m: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainQueryLimits {
    pub max_cells: usize,
    pub max_triangles: usize,
}
impl Default for TerrainQueryLimits {
    fn default() -> Self {
        Self {
            max_cells: 65_536,
            max_triangles: 131_072,
        }
    }
}

/// An already decoded authoritative page. Construction of a snapshot validates
/// dimensions and values. Residency must load both payloads from the same root
/// revision; neither a coarse page nor a weight page can substitute for them.
#[derive(Clone, Debug)]
pub struct TerrainSurfacePage {
    pub coord: PageCoord,
    pub height: Arc<HeightPage>,
    pub coverage: Arc<CoveragePage>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainTriangle {
    pub vertices: [[f64; 3]; 3],
    pub normal: [f64; 3],
    pub cell: [i64; 2],
    /// Zero is v00-v01-v11; one is v00-v11-v10.
    pub triangle: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainSurfaceHit {
    pub height_m: f64,
    pub position: [f64; 3],
    pub normal: [f64; 3],
    pub cell: [i64; 2],
    pub triangle: u8,
    pub quality: TerrainQueryQuality,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerrainSurfaceSample {
    Solid(TerrainSurfaceHit),
    Hole,
    Outside,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainRayHit {
    pub distance: f64,
    pub position: [f64; 3],
    pub normal: [f64; 3],
    pub cell: [i64; 2],
    pub triangle: u8,
    pub quality: TerrainQueryQuality,
}

/// Captures the root and page allocations, not a view into a mutable cache.
/// Replacing or evicting the cache's pages cannot change this snapshot. A
/// partially populated snapshot is useful: a query touching any absent LOD0
/// page fails before returning triangles or a hit.
#[derive(Clone, Debug)]
pub struct TerrainQuerySnapshot {
    root: Arc<Root>,
    frame: TerrainQueryFrame,
    pages: BTreeMap<PageCoord, Arc<TerrainSurfacePage>>,
    limits: TerrainQueryLimits,
}

impl TerrainQuerySnapshot {
    pub fn new(
        root: Arc<Root>,
        frame: TerrainQueryFrame,
        pages: impl IntoIterator<Item = Arc<TerrainSurfacePage>>,
        limits: TerrainQueryLimits,
    ) -> QueryResult<Self> {
        root.validate()
            .map_err(|_| TerrainQueryError::InvalidInput)?;
        validate_frame(&root.grid, frame)?;
        validate_limits(limits)?;
        let mut captured = BTreeMap::new();
        for page in pages {
            if page.coord.lod != 0
                || !root.base_tile_bounds.contains(page.coord.x, page.coord.z)
                || page.height.ticks.len() != root.grid.height_sample_count()
                || page.coverage.cells.len() != root.grid.cell_count()
                || page
                    .height
                    .ticks
                    .iter()
                    .any(|v| !(-MAX_ADDRESS..=MAX_ADDRESS).contains(v))
                || page.coverage.cells.contains(&Coverage::Mixed)
                || captured.insert(page.coord, page).is_some()
            {
                return Err(TerrainQueryError::InvalidInput);
            }
        }
        Ok(Self {
            root,
            frame,
            pages: captured,
            limits,
        })
    }

    #[must_use]
    pub fn root(&self) -> &Arc<Root> {
        &self.root
    }
    #[must_use]
    pub fn revision_id(&self) -> &str {
        &self.root.revision_id
    }
    #[must_use]
    pub fn frame(&self) -> TerrainQueryFrame {
        self.frame
    }
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }
    #[must_use]
    pub fn pinned_bytes(&self) -> usize {
        self.pages
            .values()
            .map(|p| p.height.ticks.len() * 8 + p.coverage.cells.len())
            .sum()
    }

    /// Uses half-open cell ownership, including at tile boundaries. The far
    /// maximum dataset boundary is Outside. Geometric collision/ray queries
    /// instead use closed triangles and inspect both sides of an exact edge.
    pub fn sample_height(&self, xz: [f64; 2]) -> QueryResult<TerrainSurfaceSample> {
        if self.limits.max_cells == 0 || self.limits.max_triangles == 0 {
            return Err(TerrainQueryError::BudgetExceeded);
        }
        let (x, fx) = coordinate_cell(&self.root.grid, self.frame, xz[0], 0)?;
        let (z, fz) = coordinate_cell(&self.root.grid, self.frame, xz[1], 1)?;
        if !self.contains_cell([x, z]) {
            return Ok(TerrainSurfaceSample::Outside);
        }
        let (page, local) = self.cell_page([x, z])?;
        match page.coverage.cells[local[1] * self.root.grid.tile_cells as usize + local[0]] {
            Coverage::Hole => Ok(TerrainSurfaceSample::Hole),
            Coverage::Outside => Ok(TerrainSurfaceSample::Outside),
            Coverage::Mixed => Err(TerrainQueryError::Unavailable),
            Coverage::Solid => {
                let triangles = self.cell_triangles([x, z], page, local)?;
                let triangle = triangles[usize::from(fx >= fz)];
                let a = triangle.vertices[0];
                // Intersect the vertical line with this exact plane, not a
                // bilinear height field. The normal's Y is strictly positive.
                let y = a[1]
                    - (triangle.normal[0] * (xz[0] - a[0]) + triangle.normal[2] * (xz[1] - a[2]))
                        / triangle.normal[1];
                if !y.is_finite() {
                    return Err(TerrainQueryError::InvalidInput);
                }
                Ok(TerrainSurfaceSample::Solid(TerrainSurfaceHit {
                    height_m: y,
                    position: [xz[0], y, xz[1]],
                    normal: triangle.normal,
                    cell: [x, z],
                    triangle: triangle.triangle,
                    quality: TerrainQueryQuality::AuthoritativeLod0,
                }))
            }
        }
    }

    /// Requires every in-domain cell touching the closed XZ bounds, regardless
    /// of Y. This conservative broad phase also covers the full path of a sweep.
    /// Validation and budget checks finish before any triangles are returned.
    /// Holes and Outside cells contribute no triangles; absence is an error.
    pub fn triangles_in_aabb(
        &self,
        min: [f64; 3],
        max: [f64; 3],
    ) -> QueryResult<Vec<TerrainTriangle>> {
        let Some(range) = cell_range(&self.root, self.frame, min, max, self.limits)? else {
            return Ok(Vec::new());
        };
        let mut solid_count = 0usize;
        for z in range.min[1]..=range.max[1] {
            for x in range.min[0]..=range.max[0] {
                let (page, local) = self.cell_page([x, z])?;
                match page.coverage.cells[local[1] * self.root.grid.tile_cells as usize + local[0]]
                {
                    Coverage::Solid => solid_count += 1,
                    Coverage::Mixed => return Err(TerrainQueryError::Unavailable),
                    Coverage::Hole | Coverage::Outside => {}
                }
            }
        }
        let count = solid_count
            .checked_mul(2)
            .ok_or(TerrainQueryError::BudgetExceeded)?;
        if count > self.limits.max_triangles {
            return Err(TerrainQueryError::BudgetExceeded);
        }
        let mut triangles = Vec::with_capacity(count);
        for z in range.min[1]..=range.max[1] {
            for x in range.min[0]..=range.max[0] {
                let (page, local) = self.cell_page([x, z])?;
                if page.coverage.cells[local[1] * self.root.grid.tile_cells as usize + local[0]]
                    == Coverage::Solid
                {
                    triangles.extend(self.cell_triangles([x, z], page, local)?);
                }
            }
        }
        Ok(triangles)
    }

    /// Two-sided ray against the authoritative triangles. Direction need not
    /// be unit length; distance is in metres. The whole segment is checked for
    /// missing data before accepting even an earlier known hit.
    pub fn raycast(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
    ) -> QueryResult<Option<TerrainRayHit>> {
        if !origin.into_iter().all(f64::is_finite) || !max_distance.is_finite() || max_distance < 0.
        {
            return Err(TerrainQueryError::InvalidInput);
        }
        let direction = normalized(direction)?;
        let end = add(origin, mul(direction, max_distance));
        let min = std::array::from_fn(|i| origin[i].min(end[i]));
        let max = std::array::from_fn(|i| origin[i].max(end[i]));
        let triangles = self.triangles_in_aabb(min, max)?;
        let mut best: Option<TerrainRayHit> = None;
        for triangle in triangles {
            if let Some(distance) = ray_triangle(origin, direction, triangle.vertices)?
                && distance <= max_distance
                && best.is_none_or(|hit| distance < hit.distance)
            {
                best = Some(TerrainRayHit {
                    distance,
                    position: add(origin, mul(direction, distance)),
                    normal: triangle.normal,
                    cell: triangle.cell,
                    triangle: triangle.triangle,
                    quality: TerrainQueryQuality::AuthoritativeLod0,
                });
            }
        }
        Ok(best)
    }

    fn contains_cell(&self, cell: [i64; 2]) -> bool {
        let n = i64::from(self.root.grid.tile_cells);
        self.root
            .base_tile_bounds
            .contains(cell[0].div_euclid(n), cell[1].div_euclid(n))
    }
    fn cell_page(&self, cell: [i64; 2]) -> QueryResult<(&TerrainSurfacePage, [usize; 2])> {
        let n = i64::from(self.root.grid.tile_cells);
        let coord = PageCoord {
            lod: 0,
            x: cell[0].div_euclid(n),
            z: cell[1].div_euclid(n),
        };
        let page = self
            .pages
            .get(&coord)
            .ok_or(TerrainQueryError::Unavailable)?;
        Ok((
            page,
            [
                cell[0].rem_euclid(n) as usize,
                cell[1].rem_euclid(n) as usize,
            ],
        ))
    }
    fn cell_triangles(
        &self,
        cell: [i64; 2],
        page: &TerrainSurfacePage,
        local: [usize; 2],
    ) -> QueryResult<[TerrainTriangle; 2]> {
        let n = self.root.grid.tile_cells as usize;
        let vertex = |dx: usize, dz: usize| -> QueryResult<[f64; 3]> {
            let tick = page.height.ticks[(local[1] + dz) * (n + 1) + local[0] + dx];
            let mut point = [0.; 3];
            for (axis, delta) in [dx, dz].into_iter().enumerate() {
                // Integer subtraction precedes conversion: a distant tile
                // does not erase its sub-cell shape when the origin is nearby.
                let relative = i128::from(cell[axis])
                    + delta as i128
                    + i128::from(self.frame.anchor_tile[axis]) * n as i128
                    - i128::from(self.frame.origin_base_cells[axis]);
                let dim = axis * 2;
                point[dim] = relative as f64 * self.root.grid.cell_size_m[axis]
                    + self.frame.anchor_offset_m[dim]
                    + self.frame.translation_m[dim];
            }
            point[1] = tick as f64 * self.root.grid.height_quantum_m - self.frame.origin_height_m
                + self.frame.anchor_offset_m[1]
                + self.frame.translation_m[1];
            if point.into_iter().all(f64::is_finite) {
                Ok(point)
            } else {
                Err(TerrainQueryError::InvalidInput)
            }
        };
        let v00 = vertex(0, 0)?;
        let v10 = vertex(1, 0)?;
        let v01 = vertex(0, 1)?;
        let v11 = vertex(1, 1)?;
        let make = |vertices: [[f64; 3]; 3], triangle: u8| -> QueryResult<TerrainTriangle> {
            let normal = normalized(cross(
                sub(vertices[1], vertices[0]),
                sub(vertices[2], vertices[0]),
            ))?;
            if normal[1] <= 0. {
                return Err(TerrainQueryError::InvalidInput);
            }
            Ok(TerrainTriangle {
                vertices,
                normal,
                cell,
                triangle,
            })
        };
        Ok([make([v00, v01, v11], 0)?, make([v00, v11, v10], 1)?])
    }
}

/// Enumerates only LOD0 pages required by a closed query bound. Domain exterior
/// is known empty terrain, while absent in-domain pages must remain unavailable.
pub fn required_pages(
    root: &Root,
    frame: TerrainQueryFrame,
    min: [f64; 3],
    max: [f64; 3],
    limits: TerrainQueryLimits,
) -> QueryResult<Vec<PageCoord>> {
    let Some(range) = cell_range(root, frame, min, max, limits)? else {
        return Ok(Vec::new());
    };
    let n = i64::from(root.grid.tile_cells);
    let mut pages = Vec::new();
    for z in range.min[1].div_euclid(n)..=range.max[1].div_euclid(n) {
        for x in range.min[0].div_euclid(n)..=range.max[0].div_euclid(n) {
            pages.push(PageCoord { lod: 0, x, z });
        }
    }
    Ok(pages)
}

struct CellRange {
    min: [i64; 2],
    max: [i64; 2],
}
fn cell_range(
    root: &Root,
    frame: TerrainQueryFrame,
    min: [f64; 3],
    max: [f64; 3],
    limits: TerrainQueryLimits,
) -> QueryResult<Option<CellRange>> {
    root.grid
        .validate()
        .map_err(|_| TerrainQueryError::InvalidInput)?;
    root.base_tile_bounds
        .validate()
        .map_err(|_| TerrainQueryError::InvalidInput)?;
    validate_frame(&root.grid, frame)?;
    validate_limits(limits)?;
    if (0..3).any(|i| !min[i].is_finite() || !max[i].is_finite() || min[i] > max[i]) {
        return Err(TerrainQueryError::InvalidInput);
    }
    let n = i128::from(root.grid.tile_cells);
    let domain_min = [
        i128::from(root.base_tile_bounds.min_x) * n,
        i128::from(root.base_tile_bounds.min_z) * n,
    ];
    let domain_max = [
        i128::from(root.base_tile_bounds.max_x_exclusive) * n - 1,
        i128::from(root.base_tile_bounds.max_z_exclusive) * n - 1,
    ];
    let mut low = [0; 2];
    let mut high = [0; 2];
    for axis in 0..2 {
        let origin =
            i128::from(frame.origin_base_cells[axis]) - i128::from(frame.anchor_tile[axis]) * n;
        // Rounding outward also includes both touching cells on exact seams.
        let lo = scaled_coordinate(&root.grid, frame, min[axis * 2], axis)?
            .next_down()
            .floor();
        let hi = scaled_coordinate(&root.grid, frame, max[axis * 2], axis)?
            .next_up()
            .floor();
        let lo = origin + lo as i128;
        let hi = origin + hi as i128;
        if hi < domain_min[axis] || lo > domain_max[axis] {
            return Ok(None);
        }
        low[axis] =
            i64::try_from(lo.max(domain_min[axis])).map_err(|_| TerrainQueryError::InvalidInput)?;
        high[axis] =
            i64::try_from(hi.min(domain_max[axis])).map_err(|_| TerrainQueryError::InvalidInput)?;
    }
    let count = (i128::from(high[0]) - i128::from(low[0]) + 1)
        * (i128::from(high[1]) - i128::from(low[1]) + 1);
    if count > limits.max_cells as i128 {
        return Err(TerrainQueryError::BudgetExceeded);
    }
    Ok(Some(CellRange {
        min: low,
        max: high,
    }))
}
fn validate_limits(limits: TerrainQueryLimits) -> QueryResult<()> {
    if limits.max_cells == 0 || limits.max_triangles == 0 {
        Err(TerrainQueryError::InvalidInput)
    } else {
        Ok(())
    }
}
fn validate_frame(grid: &Grid, frame: TerrainQueryFrame) -> QueryResult<()> {
    if !frame.origin_height_m.is_finite()
        || !frame
            .anchor_offset_m
            .into_iter()
            .chain(frame.translation_m)
            .all(f64::is_finite)
        || frame
            .origin_base_cells
            .into_iter()
            .any(|v| !(-MAX_ADDRESS..=MAX_ADDRESS).contains(&v))
        || frame
            .anchor_tile
            .into_iter()
            .any(|v| (i128::from(v) * i128::from(grid.tile_cells)).abs() > i128::from(MAX_ADDRESS))
    {
        Err(TerrainQueryError::InvalidInput)
    } else {
        Ok(())
    }
}
fn scaled_coordinate(
    grid: &Grid,
    frame: TerrainQueryFrame,
    value: f64,
    axis: usize,
) -> QueryResult<f64> {
    let dim = axis * 2;
    let scaled =
        (value - frame.anchor_offset_m[dim] - frame.translation_m[dim]) / grid.cell_size_m[axis];
    if !scaled.is_finite() || scaled.abs() > (MAX_ADDRESS as f64) * 4. {
        Err(TerrainQueryError::InvalidInput)
    } else {
        Ok(scaled)
    }
}
fn coordinate_cell(
    grid: &Grid,
    frame: TerrainQueryFrame,
    value: f64,
    axis: usize,
) -> QueryResult<(i64, f64)> {
    let scaled = scaled_coordinate(grid, frame, value, axis)?;
    let floor = scaled.floor();
    let cell = i128::from(frame.origin_base_cells[axis])
        - i128::from(frame.anchor_tile[axis]) * i128::from(grid.tile_cells)
        + floor as i128;
    Ok((
        i64::try_from(cell).map_err(|_| TerrainQueryError::InvalidInput)?,
        scaled - floor,
    ))
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: [f64; 3], s: f64) -> [f64; 3] {
    a.map(|v| v * s)
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalized(a: [f64; 3]) -> QueryResult<[f64; 3]> {
    let scale = a.into_iter().map(f64::abs).fold(0., f64::max);
    if !a.into_iter().all(f64::is_finite) || scale == 0. {
        return Err(TerrainQueryError::InvalidInput);
    }
    // Component-wise division also normalizes finite subnormal directions.
    let relative = a.map(|value| value / scale);
    let norm = dot(relative, relative).sqrt();
    Ok(mul(relative, 1. / norm))
}
fn ray_triangle(
    origin: [f64; 3],
    direction: [f64; 3],
    vertices: [[f64; 3]; 3],
) -> QueryResult<Option<f64>> {
    const EDGE_TOLERANCE: f64 = 1e-10;
    let e1 = sub(vertices[1], vertices[0]);
    let e2 = sub(vertices[2], vertices[0]);
    let direction_cross = cross(direction, e2);
    let det = dot(e1, direction_cross);
    if !det.is_finite() {
        return Err(TerrainQueryError::InvalidInput);
    }
    let offset = sub(origin, vertices[0]);
    if !offset.into_iter().all(f64::is_finite) {
        return Err(TerrainQueryError::InvalidInput);
    }
    if det == 0. {
        let normal = cross(e1, e2);
        let plane_distance = dot(offset, normal);
        if !plane_distance.is_finite() {
            return Err(TerrainQueryError::InvalidInput);
        }
        if plane_distance != 0. {
            return Ok(None);
        }
        // A coplanar ray still contacts a closed triangle. Clip its interval
        // against the three inward half planes after dropping the dominant axis.
        let drop_axis = (0..3)
            .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
            .expect("three axes");
        let axes = match drop_axis {
            0 => [1, 2],
            1 => [2, 0],
            _ => [0, 1],
        };
        let orient = normal[drop_axis].signum();
        let mut enter: f64 = 0.;
        let mut leave = f64::INFINITY;
        for edge in 0..3 {
            let start = vertices[edge];
            let delta = sub(vertices[(edge + 1) % 3], start);
            let relative = sub(origin, start);
            let intercept =
                orient * (delta[axes[0]] * relative[axes[1]] - delta[axes[1]] * relative[axes[0]]);
            let slope = orient
                * (delta[axes[0]] * direction[axes[1]] - delta[axes[1]] * direction[axes[0]]);
            if !intercept.is_finite() || !slope.is_finite() {
                return Err(TerrainQueryError::InvalidInput);
            }
            if slope == 0. {
                if intercept < 0. {
                    return Ok(None);
                }
            } else {
                let crossing = -intercept / slope;
                if !crossing.is_finite() {
                    return Err(TerrainQueryError::InvalidInput);
                }
                if slope > 0. {
                    enter = enter.max(crossing);
                } else {
                    leave = leave.min(crossing);
                }
            }
        }
        return Ok((enter <= leave && enter.is_finite()).then_some(enter));
    }
    let u = dot(offset, direction_cross) / det;
    let offset_cross = cross(offset, e1);
    let v = dot(direction, offset_cross) / det;
    let distance = dot(e2, offset_cross) / det;
    if !u.is_finite() || !v.is_finite() || !distance.is_finite() {
        return Err(TerrainQueryError::InvalidInput);
    }
    if u >= -EDGE_TOLERANCE
        && v >= -EDGE_TOLERANCE
        && u + v <= 1. + EDGE_TOLERANCE
        && distance >= 0.
        && distance.is_finite()
    {
        Ok(Some(distance))
    } else {
        Ok(None)
    }
}
