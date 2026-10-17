//! Crack-free mixed-LOD triangles. Fine boundary samples are projected onto
//! their coarse neighbour, and that coarse edge is explicitly split at the
//! same sample. Both triangles therefore share vertices rather than a T edge.
use super::{TerrainPage, terrain_error};
use myth_core::Result;
use myth_resources::geometry::{Attribute, Geometry};
use myth_terrain::{Coverage, PageCoord, Root, SurfaceSample, sample_page_height};
use std::{collections::BTreeMap, sync::Arc};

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
        self.positions.len() * 32 + self.indices.len() * 4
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
    let n = i64::from(root.grid.tile_cells);
    let stride = n as usize + 1;
    let mut meshes = Vec::with_capacity(pages.len());
    let mut allocated = 0usize;
    // Include worst-case edge vertices and triangle splits before allocating.
    let per_page = ((stride * stride + 4 * n as usize) * 32)
        .checked_add((6 * n as usize * n as usize + 12 * n as usize) * 4)
        .ok_or_else(|| terrain_error("terrain mesh size overflow"))?;
    if per_page
        .checked_mul(pages.len())
        .is_none_or(|bytes| bytes > max_bytes)
    {
        return Err(terrain_error(
            "terrain tessellation exceeds geometry budget",
        ));
    }
    for (&coord, page) in pages {
        let step = 1i64 << coord.lod;
        let base_cells = [coord.x * n * step, coord.z * n * step];
        let base_tick = *page
            .heights
            .ticks
            .iter()
            .min()
            .ok_or_else(|| terrain_error("empty terrain heights"))?;
        let base_height_m = base_tick as f64 * root.grid.height_quantum_m;
        let neighbours: Vec<_> = pages
            .iter()
            .filter(|(other, _)| adjacent(coord, **other, n))
            .collect();
        let mut mesh = MeshData {
            coord,
            page: page.clone(),
            base_cells,
            base_height_m,
            positions: Vec::with_capacity(stride * stride),
            normals: Vec::new(),
            uvs: Vec::with_capacity(stride * stride),
            indices: Vec::new(),
            keys: Vec::with_capacity(stride * stride),
        };
        for z in 0..stride {
            for x in 0..stride {
                let key = [
                    base_cells[0] + x as i64 * step,
                    base_cells[1] + z as i64 * step,
                ];
                let mut height = (i128::from(page.heights.ticks[z * stride + x])
                    - i128::from(base_tick)) as f64
                    * root.grid.height_quantum_m;
                if x == 0 || z == 0 || x + 1 == stride || z + 1 == stride {
                    for &(other, other_page) in &neighbours {
                        let other = *other;
                        if other.lod != coord.lod + 1 || !within_edge(key, other, n) {
                            continue;
                        }
                        let other_step = 1i64 << other.lod;
                        let u = (i128::from(key[0])
                            - i128::from(other.x) * i128::from(n * other_step))
                            as f64
                            / other_step as f64;
                        let v = (i128::from(key[1])
                            - i128::from(other.z) * i128::from(n * other_step))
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
                    x as f64 * step as f64 * root.grid.cell_size_m[0],
                    height,
                    z as f64 * step as f64 * root.grid.cell_size_m[1],
                ]
                .map(|v| v as f32);
                if !position.into_iter().all(f32::is_finite) {
                    return Err(terrain_error("terrain mesh exceeds local precision domain"));
                }
                mesh.positions.push(position);
                mesh.uvs.push([x as f32 / n as f32, z as f32 / n as f32]);
                mesh.keys.push(key);
            }
        }
        let mut midpoints = BTreeMap::new();
        for z in 0..n as usize {
            for x in 0..n as usize {
                if page.coverage.cells[z * n as usize + x] != Coverage::Solid {
                    continue;
                }
                let a = (z * stride + x) as u32;
                let b = a + 1;
                let c = a + stride as u32;
                let d = c + 1;
                for triangle in [[a, c, d], [a, d, b]] {
                    let mut polygon = Vec::with_capacity(5);
                    for edge in 0..3 {
                        let start = triangle[edge];
                        let end = triangle[(edge + 1) % 3];
                        polygon.push(start);
                        let k0 = mesh.keys[start as usize];
                        let k1 = mesh.keys[end as usize];
                        let boundary = (k0[0] == k1[0]
                            && (k0[0] == base_cells[0] || k0[0] == base_cells[0] + n * step))
                            || (k0[1] == k1[1]
                                && (k0[1] == base_cells[1] || k0[1] == base_cells[1] + n * step));
                        if !boundary || coord.lod == 0 {
                            continue;
                        }
                        let key = [(k0[0] + k1[0]) / 2, (k0[1] + k1[1]) / 2];
                        if !neighbours.iter().any(|(other, _)| {
                            other.lod + 1 == coord.lod && within_edge(key, **other, n)
                        }) {
                            continue;
                        }
                        let mid = *midpoints.entry(key).or_insert_with(|| {
                            let p0 = mesh.positions[start as usize];
                            let p1 = mesh.positions[end as usize];
                            let uv0 = mesh.uvs[start as usize];
                            let uv1 = mesh.uvs[end as usize];
                            let index = mesh.positions.len() as u32;
                            mesh.positions
                                .push(std::array::from_fn(|axis| (p0[axis] + p1[axis]) * 0.5));
                            mesh.uvs
                                .push(std::array::from_fn(|axis| (uv0[axis] + uv1[axis]) * 0.5));
                            mesh.keys.push(key);
                            index
                        });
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
                                let a = mesh.keys[polygon[previous] as usize];
                                let b = mesh.keys[polygon[i] as usize];
                                let c = mesh.keys[polygon[next] as usize];
                                orientation(a, b, c) != 0
                                    && !polygon.iter().enumerate().any(|(j, &vertex)| {
                                        if j == previous || j == i || j == next {
                                            return false;
                                        }
                                        let p = mesh.keys[vertex as usize];
                                        let sides = [
                                            orientation(a, b, p),
                                            orientation(b, c, p),
                                            orientation(c, a, p),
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
    let mut normals = BTreeMap::<[i64; 2], glam::DVec3>::new();
    for mesh in &meshes {
        for triangle in mesh.indices.chunks_exact(3) {
            let p = std::array::from_fn::<_, 3, _>(|j| {
                glam::Vec3::from_array(mesh.positions[triangle[j] as usize]).as_dvec3()
            });
            let normal = (p[1] - p[0]).cross(p[2] - p[0]);
            for &i in triangle {
                *normals.entry(mesh.keys[i as usize]).or_default() += normal;
            }
        }
    }
    for mesh in &mut meshes {
        mesh.normals = mesh
            .keys
            .iter()
            .map(|key| {
                normals
                    .get(key)
                    .copied()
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
