use std::{collections::BTreeSet, sync::Arc};

use myth_core::{NodeHandle, Result};
use myth_resources::{
    GeometryHandle, MaterialHandle, Mesh,
    geometry::{Attribute, Geometry},
};
use myth_scene::{Scene, TerrainInstance};
use myth_terrain::{Coverage, PageCoord, Root};
use serde::Serialize;

use super::{TerrainIoStats, TerrainPage, TerrainSource, safe_terrain_error, terrain_error};
use crate::{AssetReadCancellation, AssetServer};

/// A visual Mesh hit identifies the actually displayed approximation, not the
/// immutable LOD0 collision/query surface. Callers can request an authoritative
/// TerrainQuerySnapshot separately when gameplay requires it.
#[derive(Clone, Debug)]
pub struct TerrainVisualPickInfo {
    pub owner: NodeHandle,
    pub page: PageCoord,
    pub revision_id: String,
    pub quality: myth_terrain::TerrainQueryQuality,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainStreamStats {
    pub update: u64,
    pub active_pages: usize,
    pub cpu_page_bytes: usize,
    pub geometry_bytes: usize,
    pub pending_pages: usize,
    pub loaded_pages: u64,
    pub unloaded_pages: u64,
    pub cancelled_cuts: u64,
    pub index_bytes: u64,
    pub io: TerrainIoStats,
    pub last_error: Option<String>,
}

struct Resident {
    page: TerrainPage,
    node: NodeHandle,
    geometry: GeometryHandle,
    geometry_bytes: usize,
}

struct Pending {
    desired: BTreeSet<PageCoord>,
    receive: flume::Receiver<Result<Vec<TerrainPage>>>,
    cancellation: AssetReadCancellation,
}

/// P2 streaming prototype for one Scene terrain instance.
///
/// Call `update` each frame (including after instance deletion). Focus is in the
/// instance's local, rebased XZ metre frame. The fixed origin is runtime-only;
/// immutable source addresses and the author's anchor never change.
///
/// The first cut is coarse. Subsequent complete cuts replace it atomically;
/// only new pages are read. `clear` releases CPU pages, Geometry assets and
/// generated nodes. Call `clear(scene)` before dropping a live adapter; Drop
/// can release Geometry assets but cannot borrow the caller's Scene to remove
/// runtime-only nodes. Removing the terrain owner removes those nodes as well.
pub struct TerrainStreamManager {
    assets: AssetServer,
    owner: NodeHandle,
    scene_id: Option<u32>,
    origin_base_cells: [i64; 2],
    origin_height_m: f64,
    identity: Option<u64>,
    instance: Option<TerrainInstance>,
    source: Option<Arc<TerrainSource>>,
    resident: Vec<Resident>,
    pending: Option<Pending>,
    bootstrapped: bool,
    stats: TerrainStreamStats,
    max_pages: usize,
    debug_materials: Vec<MaterialHandle>,
}

impl TerrainStreamManager {
    #[must_use]
    pub fn new(
        assets: &AssetServer,
        owner: NodeHandle,
        origin_base_cells: [i64; 2],
        origin_height_m: f64,
    ) -> Self {
        Self {
            assets: assets.clone(),
            owner,
            scene_id: None,
            origin_base_cells,
            origin_height_m,
            identity: None,
            instance: None,
            source: None,
            resident: Vec::new(),
            pending: None,
            bootstrapped: false,
            stats: TerrainStreamStats::default(),
            max_pages: 256,
            debug_materials: Vec::new(),
        }
    }

    /// Optional explicit diagnostic materials indexed by LOD. Does not change
    /// saved author bindings. Missing/invalid author bindings still fail.
    pub fn set_debug_materials(&mut self, materials: Vec<MaterialHandle>) {
        self.debug_materials = materials;
        self.identity = None;
    }

    #[must_use]
    pub fn stats(&self) -> TerrainStreamStats {
        let mut stats = self.stats.clone();
        stats.active_pages = self.resident.len();
        stats.cpu_page_bytes = self
            .resident
            .iter()
            .map(|page| page.page.decoded_bytes())
            .sum();
        stats.geometry_bytes = self.resident.iter().map(|page| page.geometry_bytes).sum();
        stats.pending_pages = self
            .pending
            .as_ref()
            .map_or(0, |pending| pending.desired.len());
        if let Some(source) = &self.source {
            stats.io = source.stats();
            stats.index_bytes = source.cached_index_bytes();
        }
        stats
    }

    #[must_use]
    pub fn active_pages(&self) -> Vec<PageCoord> {
        self.resident.iter().map(|page| page.page.coord).collect()
    }

    #[must_use]
    pub fn geometry_handles(&self) -> Vec<GeometryHandle> {
        self.resident.iter().map(|page| page.geometry).collect()
    }

    #[must_use]
    pub fn visual_pick_info(&self, node: NodeHandle) -> Option<TerrainVisualPickInfo> {
        let page = self
            .resident
            .iter()
            .find(|page| page.node == node)?
            .page
            .coord;
        Some(TerrainVisualPickInfo {
            owner: self.owner,
            page,
            revision_id: self.source.as_ref()?.root.revision_id.clone(),
            quality: myth_terrain::TerrainQueryQuality::VisualLod(page.lod),
        })
    }

    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.bootstrapped && self.pending.is_none() && self.stats.last_error.is_none()
    }

    fn cancel_pending(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.cancellation.cancel();
            self.stats.cancelled_cuts += 1;
        }
    }

    pub fn clear(&mut self, scene: &mut Scene) {
        self.cancel_pending();
        for resident in self.resident.drain(..) {
            if self.scene_id == Some(scene.id()) {
                scene.remove_node(resident.node);
            }
            self.assets.geometries.remove(resident.geometry);
            self.stats.unloaded_pages += 1;
        }
        self.bootstrapped = false;
    }

    pub fn update(
        &mut self,
        scene: &mut Scene,
        focus_offset_m: [f64; 2],
        fine_radius_m: f64,
    ) -> Result<()> {
        self.stats.update += 1;
        if self.scene_id.is_some_and(|id| id != scene.id()) {
            return Err(terrain_error(
                "a TerrainStreamManager cannot be reused for another Scene",
            ));
        }
        if self.scene_id.is_none() {
            // A replacement adapter reclaims the previous adapter's runtime
            // subtree. There must be one live adapter per (Scene, owner).
            scene.remove_terrain_generated_nodes(self.owner);
        }
        self.scene_id = Some(scene.id());
        if !focus_offset_m.into_iter().all(f64::is_finite)
            || !fine_radius_m.is_finite()
            || !self.origin_height_m.is_finite()
            || self
                .origin_base_cells
                .iter()
                .any(|v| v.unsigned_abs() > (1u64 << 50))
        {
            return Err(terrain_error("invalid terrain focus/origin"));
        }
        let Some(instance) = scene
            .node(self.owner)
            .and_then(|_| scene.terrain_instance(self.owner))
            .cloned()
        else {
            self.clear(scene);
            self.instance = None;
            self.identity = None;
            return Ok(());
        };
        if instance
            .anchor_tile
            .iter()
            .any(|v| v.unsigned_abs() > (1u64 << 50))
            || !instance.anchor_offset_m.into_iter().all(f64::is_finite)
        {
            self.clear(scene);
            return Err(terrain_error("invalid terrain anchor"));
        }
        let mut ancestor = Some(self.owner);
        while let Some(handle) = ancestor {
            let node = scene
                .node(handle)
                .ok_or_else(|| terrain_error("invalid terrain ancestor"))?;
            let rotation = node.transform.rotation;
            if (rotation != glam::Quat::IDENTITY && rotation != -glam::Quat::IDENTITY)
                || node.transform.scale != glam::Vec3::ONE
            {
                self.clear(scene);
                return Err(terrain_error(
                    "P2 terrain supports translation-only ancestors",
                ));
            }
            ancestor = node.parent();
        }
        if self.resident.iter().any(|page| {
            scene.node(page.node).is_none()
                || scene.terrain_generated_owner(page.node) != Some(self.owner)
                || scene
                    .mesh(page.node)
                    .is_none_or(|mesh| mesh.geometry != page.geometry)
                || self.assets.geometries.get(page.geometry).is_none()
        }) {
            self.clear(scene);
        }
        let Some((asset, _, identity)) =
            self.assets.terrains.get_entry_with_identity(instance.asset)
        else {
            self.clear(scene);
            self.identity = None;
            return Err(terrain_error("terrain asset unavailable"));
        };
        if self.identity != Some(identity) || self.instance.as_ref() != Some(&instance) {
            self.clear(scene);
            self.source = self.assets.terrain_source(instance.asset);
            self.identity = Some(identity);
            self.instance = Some(instance.clone());
            self.stats.last_error = None;
        }
        let source = self
            .source
            .clone()
            .ok_or_else(|| terrain_error("terrain has no configured source reader"))?;
        if !Arc::ptr_eq(&asset.root, &source.root) {
            self.clear(scene);
            return Err(terrain_error("terrain source allocation is stale"));
        }
        let desired = select_cut(
            &source.root,
            &instance,
            self.origin_base_cells,
            focus_offset_m,
            if self.bootstrapped {
                fine_radius_m
            } else {
                -1.0
            },
            self.max_pages,
        )?;

        if self
            .pending
            .as_ref()
            .is_some_and(|pending| pending.desired != desired)
        {
            self.cancel_pending();
        }
        let completed =
            self.pending
                .as_ref()
                .and_then(|pending| match pending.receive.try_recv() {
                    Ok(result) => Some(result),
                    Err(flume::TryRecvError::Empty) => None,
                    Err(flume::TryRecvError::Disconnected) => Some(Err(terrain_error(
                        "terrain loader stopped before completing the cut",
                    ))),
                });
        if let Some(result) = completed {
            self.pending.take();
            match result {
                Ok(pages) => {
                    // Single-threaded publication after allocation/instance checks above.
                    if let Err(error) = self.commit(scene, &source.root, &instance, &desired, pages)
                    {
                        self.stats.last_error = Some(safe_terrain_error(&error, &source));
                        return Err(error);
                    }
                    self.bootstrapped = true;
                    self.stats.last_error = None;
                    return Ok(());
                }
                Err(error) => {
                    self.stats.last_error = Some(safe_terrain_error(&error, &source));
                    return Err(error);
                }
            }
        }
        let current: BTreeSet<_> = self.resident.iter().map(|page| page.page.coord).collect();
        if current == desired {
            self.bootstrapped = true;
            return Ok(());
        }
        if self.pending.is_some() || self.stats.last_error.is_some() {
            return Ok(());
        }
        let missing: Vec<_> = desired.difference(&current).copied().collect();
        if missing.is_empty() {
            self.commit(scene, &source.root, &instance, &desired, Vec::new())?;
            return Ok(());
        }
        let cancellation = AssetReadCancellation::new();
        let task_cancellation = cancellation.clone();
        let (send, receive) = flume::bounded(1);
        crate::server::spawn_asset_task(async move {
            let result = async {
                let mut pages = Vec::with_capacity(missing.len());
                for coord in missing {
                    pages.push(source.read_page(coord, task_cancellation.clone()).await?);
                }
                Ok(pages)
            }
            .await;
            let _ = send.send(result);
        });
        self.pending = Some(Pending {
            desired,
            receive,
            cancellation,
        });
        Ok(())
    }

    /// Explicit retry after an I/O or validation failure. Keeps the currently
    /// valid coarse cut until the retry succeeds.
    pub fn retry(&mut self) {
        self.stats.last_error = None;
    }

    fn commit(
        &mut self,
        scene: &mut Scene,
        root: &Root,
        instance: &TerrainInstance,
        desired: &BTreeSet<PageCoord>,
        pages: Vec<TerrainPage>,
    ) -> Result<()> {
        let mut prepared = Vec::with_capacity(pages.len());
        for page in pages {
            let material = page_material(root, instance, &page, &self.assets)?;
            let material = self
                .debug_materials
                .get(page.coord.lod as usize)
                .copied()
                .unwrap_or(material);
            let (geometry, translation, bytes) = page_geometry(
                root,
                &page,
                instance,
                self.origin_base_cells,
                self.origin_height_m,
            )?;
            prepared.push((page, geometry, translation, bytes, material));
        }
        for (page, geometry, translation, bytes, material) in prepared {
            let geometry = self.assets.geometries.add(geometry);
            let node = scene.add_mesh_to_parent(Mesh::new(geometry, material), self.owner);
            scene
                .edit_node(node)
                .set_position(translation[0], translation[1], translation[2])
                .set_shadows(instance.cast_shadows, instance.receive_shadows);
            assert!(scene.mark_terrain_generated_node(node, self.owner));
            self.resident.push(Resident {
                page,
                node,
                geometry,
                geometry_bytes: bytes,
            });
            self.stats.loaded_pages += 1;
        }
        let mut retained = Vec::new();
        for resident in self.resident.drain(..) {
            if desired.contains(&resident.page.coord) {
                retained.push(resident);
            } else {
                scene.remove_node(resident.node);
                self.assets.geometries.remove(resident.geometry);
                self.stats.unloaded_pages += 1;
            }
        }
        self.resident = retained;
        Ok(())
    }
}

impl Drop for TerrainStreamManager {
    fn drop(&mut self) {
        self.cancel_pending();
        for page in &self.resident {
            self.assets.geometries.remove(page.geometry);
        }
    }
}

fn select_cut(
    root: &Root,
    instance: &TerrainInstance,
    origin: [i64; 2],
    focus: [f64; 2],
    radius: f64,
    max_pages: usize,
) -> Result<BTreeSet<PageCoord>> {
    let mut result = BTreeSet::new();
    let bounds = root
        .base_tile_bounds
        .at_lod(root.grid.max_lod)
        .map_err(terrain_error)?;
    let mut pending = Vec::new();
    if bounds.count().map_err(terrain_error)? > max_pages as u64 {
        return Err(terrain_error("P2 coarse cut exceeds page limit"));
    }
    for z in bounds.min_z..bounds.max_z_exclusive {
        for x in bounds.min_x..bounds.max_x_exclusive {
            pending.push(PageCoord {
                lod: root.grid.max_lod,
                x,
                z,
            });
        }
    }
    while let Some(coord) = pending.pop() {
        let bounds = coord.base_cell_bounds(&root.grid).map_err(terrain_error)?;
        let mut distance_squared = 0.0;
        for axis in 0..2 {
            let lo = if axis == 0 {
                bounds.min_x
            } else {
                bounds.min_z
            };
            let hi = if axis == 0 {
                bounds.max_x_exclusive
            } else {
                bounds.max_z_exclusive
            };
            let anchor = i128::from(instance.anchor_tile[axis]) * i128::from(root.grid.tile_cells)
                - i128::from(origin[axis]);
            let offset = instance.anchor_offset_m[if axis == 0 { 0 } else { 2 }];
            let min = (i128::from(lo) + anchor) as f64 * root.grid.cell_size_m[axis] + offset;
            let max = (i128::from(hi) + anchor) as f64 * root.grid.cell_size_m[axis] + offset;
            let distance = (min - focus[axis]).max(focus[axis] - max).max(0.0);
            distance_squared += distance * distance;
        }
        if coord.lod > 0 && radius >= 0.0 && distance_squared <= radius * radius {
            for dz in 0..2 {
                for dx in 0..2 {
                    let child = PageCoord {
                        lod: coord.lod - 1,
                        x: coord.x * 2 + dx,
                        z: coord.z * 2 + dz,
                    };
                    if root.contains_page(child).map_err(terrain_error)? {
                        pending.push(child);
                    }
                }
            }
        } else {
            result.insert(coord);
        }
        if result.len() + pending.len() > max_pages {
            return Err(terrain_error(
                "P2 requested cut exceeds 256 pages; reduce radius",
            ));
        }
    }
    Ok(result)
}

fn page_material(
    root: &Root,
    instance: &TerrainInstance,
    page: &TerrainPage,
    assets: &AssetServer,
) -> Result<MaterialHandle> {
    let mut selected = None;
    for id in &page.weights.palette {
        let layer = root
            .layers
            .iter()
            .find(|layer| layer.id == *id)
            .ok_or_else(|| terrain_error("undefined layer"))?;
        let material = *instance
            .material_bindings
            .get(&layer.material_slot)
            .ok_or_else(|| {
                terrain_error(format!(
                    "unbound terrain material slot {}",
                    layer.material_slot
                ))
            })?;
        if assets.materials.get(material).is_none() {
            return Err(terrain_error("terrain material unavailable"));
        }
        if selected.is_some_and(|previous| previous != material) {
            return Err(terrain_error(
                "P2 Mesh adapter requires one material; blending belongs to P5",
            ));
        }
        selected = Some(material);
    }
    selected.ok_or_else(|| terrain_error("empty terrain palette"))
}

fn page_geometry(
    root: &Root,
    page: &TerrainPage,
    instance: &TerrainInstance,
    origin: [i64; 2],
    origin_height: f64,
) -> Result<(Geometry, [f32; 3], usize)> {
    let n = root.grid.tile_cells as usize;
    let stride = n + 1;
    let scale = f64::from(1u32 << page.coord.lod);
    let bounds = page
        .coord
        .base_cell_bounds(&root.grid)
        .map_err(terrain_error)?;
    let base_tick = *page
        .heights
        .ticks
        .iter()
        .min()
        .ok_or_else(|| terrain_error("empty heights"))?;
    let mut translation = [0.0; 3];
    for (axis, origin_cell) in origin.into_iter().enumerate() {
        let start = if axis == 0 {
            bounds.min_x
        } else {
            bounds.min_z
        };
        let difference = i128::from(start) + i128::from(instance.anchor_tile[axis]) * n as i128
            - i128::from(origin_cell);
        let component = if axis == 0 { 0 } else { 2 };
        translation[component] = (difference as f64 * root.grid.cell_size_m[axis]
            + instance.anchor_offset_m[component]) as f32;
    }
    translation[1] = (base_tick as f64 * root.grid.height_quantum_m + instance.anchor_offset_m[1]
        - origin_height) as f32;
    if !translation.into_iter().all(f32::is_finite) {
        return Err(terrain_error("terrain placement exceeds local f32 range"));
    }
    let mut positions = Vec::<[f32; 3]>::with_capacity(stride * stride);
    let mut uvs = Vec::<[f32; 2]>::with_capacity(stride * stride);
    for z in 0..=n {
        for x in 0..=n {
            let position = [
                (x as f64 * scale * root.grid.cell_size_m[0]) as f32,
                ((page.heights.ticks[z * stride + x] - base_tick) as f64
                    * root.grid.height_quantum_m) as f32,
                (z as f64 * scale * root.grid.cell_size_m[1]) as f32,
            ];
            if !position.into_iter().all(f32::is_finite) {
                return Err(terrain_error("terrain page exceeds local f32 range"));
            }
            positions.push(position);
            uvs.push([x as f32 / n as f32, z as f32 / n as f32]);
        }
    }
    let mut indices = Vec::new();
    for z in 0..n {
        for x in 0..n {
            if page.coverage.cells[z * n + x] != Coverage::Solid {
                continue;
            }
            let upper_left = (z * stride + x) as u32;
            let upper_right = upper_left + 1;
            let lower_left = upper_left + stride as u32;
            let lower_right = lower_left + 1;
            indices.extend_from_slice(&[
                upper_left,
                lower_left,
                lower_right,
                upper_left,
                lower_right,
                upper_right,
            ]);
        }
    }
    let bytes = positions.len() * 24 + uvs.len() * 8 + indices.len() * 4;
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(&positions, wgpu::VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "uv",
        Attribute::new_planar(&uvs, wgpu::VertexFormat::Float32x2),
    );
    geometry.set_indices_u32(&indices);
    geometry.compute_vertex_normals();
    geometry.compute_bounding_volume();
    Ok((geometry, translation, bytes))
}
