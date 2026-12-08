//! Crack-free mixed-LOD triangles. Fine boundary samples are projected onto
//! their coarse neighbour, and that coarse edge is explicitly split at the
//! same sample. Both triangles therefore share vertices rather than a T edge.
use super::{TerrainPage, terrain_error};
use myth_core::Result;
use myth_resources::geometry::{Attribute, Geometry};
use myth_terrain::{Coverage, PageCoord, Root, SurfaceSample, sample_page_height};
use std::{collections::BTreeMap, sync::Arc};

// Position, normal and UV. Morph pages add the previous position and normal.
const VERTEX_BYTES: usize = 32;
pub(super) const MORPH_ENDPOINT_BYTES: usize = 24;
pub(super) const MORPH_VERTEX_BYTES: usize = VERTEX_BYTES + MORPH_ENDPOINT_BYTES;

pub(crate) struct MeshData {
    pub coord: PageCoord,
    pub page: Arc<TerrainPage>,
    pub base_cells: [i64; 2],
    pub base_height_m: f64,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub keys: Vec<[i64; 2]>,
}

impl MeshData {
    pub fn bytes(&self) -> usize {
        self.positions.len() * VERTEX_BYTES + self.indices.len() * 4
    }
    pub fn geometry(&self, positions: Option<&[[f32; 3]]>) -> Geometry {
        let mut geometry = Geometry::new();
        geometry.set_attribute(
            "position",
            Attribute::new_planar(
                positions.unwrap_or(&self.positions),
                wgpu::VertexFormat::Float32x3,
            ),
        );
        geometry.set_attribute(
            "normal",
            Attribute::new_planar(&self.normals, wgpu::VertexFormat::Float32x3),
        );
        geometry.set_attribute(
            "uv",
            Attribute::new_planar(&self.uvs, wgpu::VertexFormat::Float32x2),
        );
        geometry.set_indices_u32(&self.indices);
        geometry.compute_bounding_volume();
        geometry
    }
}

fn mesh_capacities(n: usize) -> Result<(usize, usize)> {
    let vertices = (n + 1)
        .checked_mul(n + 1)
        .and_then(|count| count.checked_add(4 * n))
        .ok_or_else(|| terrain_error("terrain vertex capacity overflow"))?;
    let indices = (6 * n)
        .checked_mul(n)
        .and_then(|count| count.checked_add(12 * n))
        .ok_or_else(|| terrain_error("terrain index capacity overflow"))?;
    Ok((vertices, indices))
}

/// The same seam-aware bound is used by selection admission and allocation.
pub(crate) fn mesh_geometry_bytes(n: usize, pages: usize, morph: bool) -> Result<usize> {
    let (vertices, indices) = mesh_capacities(n)?;
    vertices
        .checked_mul(if morph {
            MORPH_VERTEX_BYTES
        } else {
            VERTEX_BYTES
        })
        .and_then(|bytes| bytes.checked_add(indices * 4))
        .and_then(|bytes| bytes.checked_mul(pages))
        .ok_or_else(|| terrain_error("terrain geometry reservation overflow"))
}

pub(crate) fn mesh_vertex_capacity(n: usize, pages: usize) -> Result<usize> {
    mesh_capacities(n)?
        .0
        .checked_mul(pages)
        .ok_or_else(|| terrain_error("terrain vertex reservation overflow"))
}

pub(crate) fn mesh_index_capacity(n: usize, pages: usize) -> Result<usize> {
    mesh_capacities(n)?
        .1
        .checked_mul(pages)
        .ok_or_else(|| terrain_error("terrain index reservation overflow"))
}

/// Peak bulk-buffer reservation, excluding decoded pages and previously
/// published cuts. Every mesh vector is reserved to its seam-aware bound, so
/// geometric Vec growth does not invalidate this calculation.
pub(crate) fn mesh_workspace_bytes(n: usize, pages: usize, morph: bool) -> Result<usize> {
    let (page_vertices, page_indices) = mesh_capacities(n)?;
    let vertices = page_vertices
        .checked_mul(pages)
        .ok_or_else(|| terrain_error("terrain workspace vertex overflow"))?;
    let indices = page_indices
        .checked_mul(pages)
        .ok_or_else(|| terrain_error("terrain workspace index overflow"))?;
    let index_bytes = indices
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| terrain_error("terrain workspace index bytes overflow"))?;
    let copied_index_bytes = index_bytes
        .checked_mul(2)
        .ok_or_else(|| terrain_error("terrain workspace index copy overflow"))?;
    // Mesh buffers: positions 12 + normals 12 + UVs 8 + integer keys 16.
    // While normals are completed, the sorted accumulator is also alive.
    let mesh_vertex_bytes =
        2 * size_of::<[f32; 3]>() + size_of::<[f32; 2]>() + size_of::<[i64; 2]>();
    let normal_vertex_bytes = mesh_vertex_bytes + size_of::<([i64; 2], Option<glam::DVec3>)>();
    let normal_phase = vertices
        .checked_mul(normal_vertex_bytes)
        .and_then(|bytes| bytes.checked_add(index_bytes))
        .ok_or_else(|| terrain_error("terrain normal workspace overflow"))?;
    // Geometry copies position/normal/UV (32). Morphing additionally retains
    // endpoint position/normal vectors (24) and their Geometry copies (24).
    // Charge all mesh and Geometry buffers simultaneously, although consumed
    // mesh keys/UVs/indices actually leave scope one patch at a time.
    let geometry_vertex_bytes = mesh_vertex_bytes + 32 + if morph { 48 } else { 0 };
    let geometry_phase = vertices
        .checked_mul(geometry_vertex_bytes)
        .and_then(|bytes| bytes.checked_add(copied_index_bytes))
        .ok_or_else(|| terrain_error("terrain geometry workspace overflow"))?;
    // Endpoint sampling's one-byte referenced-vertex mask fits inside the
    // 32-byte Geometry copy reservation before Geometry construction starts.
    // Boundary midpoint lookup exists for only one mesh and is released
    // before the normal accumulator. A per-mesh vertex-to-normal index table
    // and Geometry::compute_bounding_volume's cloned position bytes also
    // have single-page lifetimes. Reserve all of them independently as well.
    let scratch = (4 * n)
        .checked_mul(size_of::<([i64; 2], u32)>())
        .and_then(|bytes| bytes.checked_add(pages * size_of::<(&PageCoord, &Arc<TerrainPage>)>()))
        .and_then(|bytes| bytes.checked_add(5 * size_of::<u32>()))
        .and_then(|bytes| bytes.checked_add(pages * size_of::<MeshData>()))
        .and_then(|bytes| bytes.checked_add(page_vertices * size_of::<usize>()))
        .and_then(|bytes| bytes.checked_add(page_vertices * size_of::<[f32; 3]>()))
        .ok_or_else(|| terrain_error("terrain mesh scratch overflow"))?;
    normal_phase
        .max(geometry_phase)
        .checked_add(scratch)
        .ok_or_else(|| terrain_error("terrain workspace overflow"))
}

pub(crate) fn adjacent(a: PageCoord, b: PageCoord, n: i64) -> bool {
    let sa = n << a.lod;
    let sb = n << b.lod;
    let ax = a.x * sa;
    let az = a.z * sa;
    let bx = b.x * sb;
    let bz = b.z * sb;
    ((ax + sa == bx || bx + sb == ax) && az < bz + sb && bz < az + sa)
        || ((az + sa == bz || bz + sb == az) && ax < bx + sb && bx < ax + sa)
}

fn within_edge(key: [i64; 2], coord: PageCoord, n: i64) -> bool {
    let size = n << coord.lod;
    let x = coord.x * size;
    let z = coord.z * size;
    key[0] >= x
        && key[0] <= x + size
        && key[1] >= z
        && key[1] <= z + size
        && (key[0] == x || key[0] == x + size || key[1] == z || key[1] == z + size)
}

pub(crate) fn build_meshes(
    root: &Root,
    pages: &BTreeMap<PageCoord, Arc<TerrainPage>>,
    max_bytes: usize,
) -> Result<Vec<MeshData>> {
    let tile_cells = root.grid.tile_cells;
    let cells_per_side = tile_cells as usize;
    let cell_span = i64::from(tile_cells);
    let stride = cells_per_side + 1;
    let mut meshes = Vec::with_capacity(pages.len());
    let mut allocated = 0usize;
    // Include worst-case edge vertices and triangle splits before allocating.
    let (vertex_capacity, index_capacity) = mesh_capacities(cells_per_side)?;
    if mesh_geometry_bytes(cells_per_side, pages.len(), false)? > max_bytes {
        return Err(terrain_error(
            "terrain tessellation exceeds geometry budget",
        ));
    }
    for (&coord, page) in pages {
        let step = 1i64 << coord.lod;
        let base_cells = [coord.x * cell_span * step, coord.z * cell_span * step];
        let base_tick = *page
            .heights
            .ticks
            .iter()
            .min()
            .ok_or_else(|| terrain_error("empty terrain heights"))?;
        let base_height_m = base_tick as f64 * root.grid.height_quantum_m;
        let mut neighbours = Vec::with_capacity(pages.len());
        neighbours.extend(
            pages
                .iter()
                .filter(|(other, _)| adjacent(coord, **other, cell_span)),
        );
        let mut mesh = MeshData {
            coord,
            page: page.clone(),
            base_cells,
            base_height_m,
            positions: Vec::with_capacity(vertex_capacity),
            normals: Vec::new(),
            uvs: Vec::with_capacity(vertex_capacity),
            indices: Vec::with_capacity(index_capacity),
            keys: Vec::with_capacity(vertex_capacity),
        };
        for z in 0..=tile_cells {
            for x in 0..=tile_cells {
                let key = [
                    base_cells[0] + i64::from(x) * step,
                    base_cells[1] + i64::from(z) * step,
                ];
                let vertex = z as usize * stride + x as usize;
                let mut height = (i128::from(page.heights.ticks[vertex]) - i128::from(base_tick))
                    as f64
                    * root.grid.height_quantum_m;
                if x == 0 || z == 0 || x == tile_cells || z == tile_cells {
                    for &(other, other_page) in &neighbours {
                        let other = *other;
                        if other.lod != coord.lod + 1 || !within_edge(key, other, cell_span) {
                            continue;
                        }
                        let other_step = 1i64 << other.lod;
                        let u = (i128::from(key[0])
                            - i128::from(other.x) * i128::from(cell_span * other_step))
                            as f64
                            / other_step as f64;
                        let v = (i128::from(key[1])
                            - i128::from(other.z) * i128::from(cell_span * other_step))
                            as f64
                            / other_step as f64;
                        if let SurfaceSample::Height(value) = sample_page_height(
                            &root.grid,
                            &other_page.heights,
                            &other_page.coverage,
                            u,
                            v,
                        )
                        .map_err(terrain_error)?
                        {
                            height = value - base_height_m;
                        }
                    }
                }
                let position = [
                    f64::from(x) * step as f64 * root.grid.cell_size_m[0],
                    height,
                    f64::from(z) * step as f64 * root.grid.cell_size_m[1],
                ]
                .map(|v| v as f32);
                if !position.into_iter().all(f32::is_finite) {
                    return Err(terrain_error("terrain mesh exceeds local precision domain"));
                }
                mesh.positions.push(position);
                mesh.uvs
                    .push([x as f32 / tile_cells as f32, z as f32 / tile_cells as f32]);
                mesh.keys.push(key);
            }
        }
        let mut midpoints = Vec::<([i64; 2], u32)>::with_capacity(4 * cells_per_side);
        for z in 0..cells_per_side {
            for x in 0..cells_per_side {
                if page.coverage.cells[z * cells_per_side + x] != Coverage::Solid {
                    continue;
                }
                let upper_left = (z * stride + x) as u32;
                let upper_right = upper_left + 1;
                let lower_left = upper_left + stride as u32;
                let lower_right = lower_left + 1;
                for triangle in [
                    [upper_left, lower_left, lower_right],
                    [upper_left, lower_right, upper_right],
                ] {
                    let mut polygon = Vec::with_capacity(5);
                    for edge in 0..3 {
                        let start = triangle[edge];
                        let end = triangle[(edge + 1) % 3];
                        polygon.push(start);
                        let k0 = mesh.keys[start as usize];
                        let k1 = mesh.keys[end as usize];
                        let boundary = (k0[0] == k1[0]
                            && (k0[0] == base_cells[0]
                                || k0[0] == base_cells[0] + cell_span * step))
                            || (k0[1] == k1[1]
                                && (k0[1] == base_cells[1]
                                    || k0[1] == base_cells[1] + cell_span * step));
                        if !boundary || coord.lod == 0 {
                            continue;
                        }
                        let key = [i64::midpoint(k0[0], k1[0]), i64::midpoint(k0[1], k1[1])];
                        if !neighbours.iter().any(|(other, _)| {
                            other.lod + 1 == coord.lod && within_edge(key, **other, cell_span)
                        }) {
                            continue;
                        }
                        let mid = match midpoints.binary_search_by_key(&key, |(key, _)| *key) {
                            Ok(index) => midpoints[index].1,
                            Err(insertion) => {
                                let p0 = mesh.positions[start as usize];
                                let p1 = mesh.positions[end as usize];
                                let uv0 = mesh.uvs[start as usize];
                                let uv1 = mesh.uvs[end as usize];
                                let index = mesh.positions.len() as u32;
                                mesh.positions
                                    .push(std::array::from_fn(|axis| (p0[axis] + p1[axis]) * 0.5));
                                mesh.uvs.push(std::array::from_fn(|axis| {
                                    (uv0[axis] + uv1[axis]) * 0.5
                                }));
                                mesh.keys.push(key);
                                midpoints.insert(insertion, (key, index));
                                index
                            }
                        };
                        polygon.push(mid);
                    }
                    // Clip non-collinear ears. A fan rooted at an edge's
                    // endpoint would retain an unsplit edge after emitting
                    // a degenerate triangle, recreating the T junction.
                    while polygon.len() > 3 {
                        let ear = (0..polygon.len())
                            .find(|&i| {
                                let previous = (i + polygon.len() - 1) % polygon.len();
                                let next = (i + 1) % polygon.len();
                                let previous_key = mesh.keys[polygon[previous] as usize];
                                let corner_key = mesh.keys[polygon[i] as usize];
                                let next_key = mesh.keys[polygon[next] as usize];
                                orientation(previous_key, corner_key, next_key) != 0
                                    && !polygon.iter().enumerate().any(|(j, &vertex)| {
                                        if j == previous || j == i || j == next {
                                            return false;
                                        }
                                        let key = mesh.keys[vertex as usize];
                                        let sides = [
                                            orientation(previous_key, corner_key, key),
                                            orientation(corner_key, next_key, key),
                                            orientation(next_key, previous_key, key),
                                        ];
                                        sides.iter().all(|v| *v >= 0)
                                            || sides.iter().all(|v| *v <= 0)
                                    })
                            })
                            .ok_or_else(|| terrain_error("degenerate terrain edge polygon"))?;
                        mesh.indices.extend_from_slice(&[
                            polygon[(ear + polygon.len() - 1) % polygon.len()],
                            polygon[ear],
                            polygon[(ear + 1) % polygon.len()],
                        ]);
                        polygon.remove(ear);
                    }
                    mesh.indices.extend_from_slice(&polygon);
                }
            }
        }
        allocated += mesh.bytes();
        if allocated > max_bytes {
            return Err(terrain_error("terrain geometry budget exhausted"));
        }
        meshes.push(mesh);
    }
    // Area-weighted normals are shared by global integer sample address, using
    // all incident triangles across both sides of each page and LOD seam.
    // A sorted contiguous accumulator has a known capacity, independent of
    // BTreeMap node occupancy. Keep the same global integer keys and triangle
    // visitation order, so shared seam normals retain their exact summation.
    // None distinguishes an unreferenced vertex (up) from a degenerate face
    // whose accumulated normal is zero.
    let mut normals = Vec::with_capacity(meshes.iter().map(|mesh| mesh.keys.len()).sum());
    for mesh in &meshes {
        normals.extend(mesh.keys.iter().map(|&key| (key, None::<glam::DVec3>)));
    }
    normals.sort_unstable_by_key(|(key, _)| *key);
    normals.dedup_by_key(|(key, _)| *key);
    for mesh in &meshes {
        // Resolve each vertex once per mesh instead of repeating a global
        // key lookup for every incident triangle corner.
        let normal_indices: Vec<_> = mesh
            .keys
            .iter()
            .map(|key| normals.binary_search_by_key(key, |(key, _)| *key).unwrap())
            .collect();
        for triangle in mesh.indices.chunks_exact(3) {
            let p = std::array::from_fn::<_, 3, _>(|j| {
                glam::Vec3::from_array(mesh.positions[triangle[j] as usize]).as_dvec3()
            });
            let normal = (p[1] - p[0]).cross(p[2] - p[0]);
            for &i in triangle {
                let index = normal_indices[i as usize];
                *normals[index].1.get_or_insert(glam::DVec3::ZERO) += normal;
            }
        }
    }
    for mesh in &mut meshes {
        mesh.normals = mesh
            .keys
            .iter()
            .map(|key| {
                let index = normals.binary_search_by_key(key, |(key, _)| *key).unwrap();
                normals[index]
                    .1
                    .unwrap_or(glam::DVec3::Y)
                    .normalize_or_zero()
                    .as_vec3()
                    .to_array()
            })
            .collect();
    }
    Ok(meshes)
}

fn orientation(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i128 {
    (i128::from(b[0]) - i128::from(a[0])) * (i128::from(c[1]) - i128::from(a[1]))
        - (i128::from(b[1]) - i128::from(a[1])) * (i128::from(c[0]) - i128::from(a[0]))
}
