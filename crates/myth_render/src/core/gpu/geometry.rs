//! Geometry operations

use std::ops::Range;
use std::sync::Arc;

use crate::pipeline::vertex::GeneratedVertexLayout;
use myth_assets::GeometryHandle;
use myth_resources::buffer::BufferRef;
use myth_resources::geometry::Geometry;
use myth_resources::shader_defines::ShaderDefines;

use super::ResourceManager;
use super::index_pages::IndexPageRegion;
use super::vertex_pages::VertexPageRegion;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeometryStorage {
    /// Author-provided streams can also be addressed by their public IDs.
    Live,
    /// A replayable copy isolated from author-provided streams.
    Extracted,
    /// The owner budgets exact-size immutable allocations and publishes them to both view types.
    Immutable,
}

/// GPU-side geometry resource
///
/// Vertex Buffer IDs are used for Pipeline cache validation and do not affect `BindGroup`
pub struct GpuGeometry {
    pub asset_version: u32,
    pub asset_identity: u64,
    storage: GeometryStorage,
    pub layout_info: Arc<GeneratedVertexLayout>,
    pub layout_id: u64,
    /// Immutable shader interface derived for this exact layout generation.
    /// Frame-local geometry records share it instead of cloning the define
    /// vector for every DPE-live graph attempt.
    pub(crate) shader_defines: Arc<ShaderDefines>,
    pub vertex_buffers: Vec<wgpu::Buffer>,
    pub vertex_buffer_ids: Vec<u64>,
    /// Exact byte ranges, in the same order as `vertex_buffers`.
    /// Shared streams retain local vertex IDs by binding their own slice.
    pub vertex_buffer_ranges: Vec<Range<u64>>,
    vertex_pages: Vec<Arc<VertexPageRegion>>,
    /// Independent views can replay earlier generations. The author may reuse
    /// a buffer ID for a newer revision, so these immutable streams get their
    /// own IDs for the lifetime of this selected GPU geometry.
    extracted_morph_buffers: Option<Arc<[Option<BufferRef>; 3]>>,
    pub index_buffer: Option<(wgpu::Buffer, wgpu::IndexFormat, u32, u64)>,
    /// First index within `index_buffer`; index values retain local vertex IDs.
    /// Consumers binding the complete buffer must use this draw offset.
    pub index_first: u32,
    index_page: Option<Arc<IndexPageRegion>>,
    pub draw_range: Range<u32>,
    pub instance_range: Range<u32>,
    pub version: u64,
    pub last_data_version: u64,
    pub last_used_frame: u64,
}

impl GpuGeometry {
    pub(super) fn owns_morph_storage(&self) -> bool {
        self.storage != GeometryStorage::Live
    }

    pub(super) fn extracted_morph_buffers(
        &mut self,
        geometry: &Geometry,
    ) -> Arc<[Option<BufferRef>; 3]> {
        let buffers = self.extracted_morph_buffers.get_or_insert_with(|| {
            let storage = |data: &[u8]| {
                BufferRef::from_bytes(
                    data,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    Some("Extracted morph storage"),
                )
            };
            Arc::new([
                geometry.morph_position_bytes().map(storage),
                geometry.morph_normal_bytes().map(storage),
                geometry.morph_tangent_bytes().map(storage),
            ])
        });
        Arc::clone(buffers)
    }

    #[cfg(feature = "terrain")]
    pub(crate) fn vertex_allocation_bytes(&self) -> u64 {
        self.vertex_buffer_ranges
            .iter()
            .map(|r| r.end - r.start)
            .sum()
    }
    /// Logical region residency for per-geometry budgets. Cache-wide stats
    /// count each physical page only once instead.
    #[cfg(feature = "terrain")]
    pub(crate) fn index_allocation_bytes(&self) -> u64 {
        self.index_page.as_ref().map_or_else(
            || {
                self.index_buffer
                    .as_ref()
                    .map_or(0, |(buffer, _, _, _)| buffer.size())
            },
            |region| region.allocation_bytes,
        )
    }
}

impl ResourceManager {
    /// Cached geometry count and unique vertex/index buffer allocation bytes.
    /// In-flight command buffers and unrelated renderer allocations are excluded.
    #[must_use]
    pub fn geometry_cache_stats(&self) -> (usize, u64) {
        self.resources.geometry_cache_stats()
    }

    #[cfg(feature = "terrain")]
    pub(crate) fn retire_removed_geometries(&mut self, assets: &myth_assets::AssetServer) {
        self.resources.retire_removed_geometries(assets);
    }

    /// Prepare one exact, already-retained Geometry asset revision.
    ///
    /// Post-DPE draw preparation uses the same retained asset for validation,
    /// GPU materialization, and object-binding construction. Keeping the
    /// borrowed asset and its stamps together avoids reopening `AssetStorage`
    /// for every live instance while preserving the handle-addressed GPU cache.
    pub(crate) fn prepare_geometry_exact(
        &mut self,
        handle: GeometryHandle,
        geometry: &Geometry,
        asset_version: u32,
        asset_identity: u64,
        extracted: bool,
    ) -> bool {
        let storage = if extracted {
            GeometryStorage::Extracted
        } else {
            GeometryStorage::Live
        };
        self.prepare_geometry_storage(handle, geometry, asset_version, asset_identity, storage)
    }

    /// Upload CPU-owned draw streams once under their owner's residency budget.
    /// Both live and extracted views may bind this immutable asset generation.
    /// The owner must publish edits as a new revision and must not rely on GPU
    /// writes through the original vertex, index or morph buffer IDs.
    #[cfg(any(feature = "terrain", test))]
    pub(crate) fn prepare_immutable_geometry(
        &mut self,
        handle: GeometryHandle,
        geometry: &Geometry,
        asset_version: u32,
        asset_identity: u64,
    ) -> bool {
        self.prepare_geometry_storage(
            handle,
            geometry,
            asset_version,
            asset_identity,
            GeometryStorage::Immutable,
        )
    }

    /// A captured view can submit this exact owner-published revision without uploading it.
    #[cfg(any(feature = "terrain", test))]
    pub(crate) fn has_immutable_geometry(
        &self,
        handle: GeometryHandle,
        asset_version: u32,
        asset_identity: u64,
    ) -> bool {
        self.resources.geometry(handle).is_some_and(|gpu| {
            gpu.storage == GeometryStorage::Immutable
                && gpu.asset_version == asset_version
                && gpu.asset_identity == asset_identity
        })
    }

    fn prepare_geometry_storage(
        &mut self,
        handle: GeometryHandle,
        geometry: &Geometry,
        asset_version: u32,
        asset_identity: u64,
        storage: GeometryStorage,
    ) -> bool {
        // Fast path: check if any update is needed
        if let Some(gpu_geo) = self.resources.geometry_mut(handle)
            && gpu_geo.asset_version == asset_version
            && gpu_geo.asset_identity == asset_identity
            && (gpu_geo.storage == storage || gpu_geo.storage == GeometryStorage::Immutable)
            && geometry.structure_version() == gpu_geo.version
            && geometry.data_version() == gpu_geo.last_data_version
        {
            gpu_geo.last_used_frame = self.frame_index;
            return true;
        }

        // Ensure all attribute buffers
        let mut any_buffer_recreated = false;
        let mut new_vertex_ids = Vec::new();
        let mut vertex_pages: Vec<Arc<VertexPageRegion>> = Vec::new();
        let owned_streams = storage != GeometryStorage::Live;

        for attr in geometry.attributes().values() {
            if let Some(region) = vertex_pages
                .iter()
                .find(|region| region.cpu_id() == attr.buffer.id())
            {
                if owned_streams && !region.matches_interleaved_stream(attr) {
                    return false;
                }
                continue;
            }
            if owned_streams || geometry.static_vertex_streams() {
                let region = self
                    .resources
                    .geometry(handle)
                    .filter(|gpu| {
                        gpu.asset_version == asset_version
                            && gpu.asset_identity == asset_identity
                            && gpu.storage == storage
                    })
                    .and_then(|gpu| gpu.vertex_pages.iter().find(|r| r.matches(attr)))
                    .cloned()
                    .or_else(|| match storage {
                        GeometryStorage::Immutable => {
                            VertexPageRegion::dedicated(&self.device, attr)
                        }
                        _ => self.vertex_pages.allocate(
                            &self.device,
                            &self.queue,
                            attr,
                            owned_streams,
                        ),
                    });
                if let Some(region) = region {
                    new_vertex_ids.push(region.physical_id());
                    vertex_pages.push(region);
                    continue;
                }
                if owned_streams {
                    return false;
                }
            }
            let result = self.prepare_attribute(attr);
            new_vertex_ids.push(result.resource_id);
            if result.was_recreated {
                any_buffer_recreated = true;
            }
        }

        let indices = geometry
            .index_attribute()
            .filter(|indices| indices.count > 0);
        let index_page = indices.and_then(|indices| {
            // Vertex-only edits keep the exact index payload's lease. Owner,
            // asset, format/count or BufferRef generation changes must publish
            // a fresh immutable region rather than overwrite the old one.
            self.resources
                .geometry(handle)
                .filter(|gpu| {
                    gpu.asset_version == asset_version
                        && gpu.asset_identity == asset_identity
                        && gpu.storage == storage
                })
                .and_then(|gpu| gpu.index_page.as_ref())
                .filter(|region| region.matches(indices))
                .cloned()
                .or_else(|| match storage {
                    GeometryStorage::Immutable => IndexPageRegion::dedicated(&self.device, indices),
                    _ => {
                        self.index_pages
                            .allocate(&self.device, &self.queue, indices, owned_streams)
                    }
                })
        });
        if index_page.is_none()
            && let Some(indices) = indices
        {
            if owned_streams {
                return false;
            }
            let result = self.prepare_index(indices);
            any_buffer_recreated |= result.was_recreated;
        }

        // Check if GpuGeometry needs to be rebuilt
        let needs_rebuild = if let Some(gpu_geo) = self.resources.geometry(handle) {
            gpu_geo.asset_version != asset_version
                || gpu_geo.asset_identity != asset_identity
                || gpu_geo.storage != storage
                || geometry.structure_version() != gpu_geo.version
                || any_buffer_recreated
                || gpu_geo.vertex_buffer_ids != new_vertex_ids
                || gpu_geo.vertex_pages.len() != vertex_pages.len()
                || gpu_geo
                    .vertex_pages
                    .iter()
                    .zip(&vertex_pages)
                    .any(|(old, new)| !old.same_allocation(new))
                || match (&gpu_geo.index_page, &index_page) {
                    (Some(old), Some(new)) => !old.same_allocation(new),
                    (None, None) => false,
                    _ => true,
                }
        } else {
            true
        };

        if needs_rebuild {
            self.create_gpu_geometry(
                geometry,
                handle,
                (asset_version, asset_identity),
                storage,
                index_page,
                vertex_pages,
            );
        } else {
            // Only update the data version
            if let Some(gpu_geo) = self.resources.geometry_mut(handle) {
                gpu_geo.last_data_version = geometry.data_version();
                gpu_geo.asset_version = asset_version;
                gpu_geo.asset_identity = asset_identity;
            }
        }

        if let Some(gpu_geo) = self.resources.geometry_mut(handle) {
            gpu_geo.last_used_frame = self.frame_index;
            true
        } else {
            false
        }
    }

    fn create_gpu_geometry(
        &mut self,
        geometry: &Geometry,
        handle: GeometryHandle,
        (asset_version, asset_identity): (u32, u64),
        storage: GeometryStorage,
        index_page: Option<Arc<IndexPageRegion>>,
        vertex_pages: Vec<Arc<VertexPageRegion>>,
    ) {
        let layout_info = crate::pipeline::vertex::generate_vertex_layout(geometry);

        let layout_id = self.get_or_create_vertex_layout_id(&layout_info);

        let mut vertex_buffers = Vec::new();
        let mut vertex_buffer_ids = Vec::new();
        let mut vertex_buffer_ranges = Vec::new();

        for layout_desc in &layout_info.buffers {
            if let Some(region) = vertex_pages
                .iter()
                .find(|r| r.cpu_id() == layout_desc.buffer.id())
            {
                vertex_buffers.push(region.buffer().clone());
                vertex_buffer_ids.push(region.physical_id());
                vertex_buffer_ranges.push(region.offset..region.offset + region.size);
                continue;
            }
            let gpu_buf = self
                .get_gpu_buffer_by_cpu_id(layout_desc.buffer.id())
                .expect("Vertex buffer should be prepared");
            vertex_buffers.push(gpu_buf.buffer.clone());
            vertex_buffer_ids.push(gpu_buf.id);
            vertex_buffer_ranges.push(0..gpu_buf.buffer.size());
        }

        let index_buffer = if let Some(indices) = geometry.index_attribute().filter(|i| i.count > 0)
        {
            if let Some(region) = &index_page {
                Some((
                    region.buffer().clone(),
                    indices.format,
                    indices.count,
                    region.physical_id(),
                ))
            } else {
                let gpu_buf = self
                    .get_gpu_buffer_by_cpu_id(indices.buffer.id())
                    .expect("Index buffer should be prepared");
                Some((
                    gpu_buf.buffer.clone(),
                    indices.format,
                    indices.count,
                    gpu_buf.id,
                ))
            }
        } else {
            None
        };

        let mut draw_range = geometry.draw_range.clone();
        // An empty indexed mesh draws nothing. A zero-size index buffer cannot
        // be bound, and falling back to the full vertex range would draw faces.
        if geometry
            .index_attribute()
            .is_some_and(|indices| indices.count == 0)
        {
            draw_range = 0..0;
        } else if draw_range.end == u32::MAX
            && (storage != GeometryStorage::Live || draw_range.start == 0)
        {
            if let Some(attr) = geometry.attributes().get("position") {
                draw_range = draw_range.start..std::cmp::min(attr.count, draw_range.end);
            } else if let Some(attr) = geometry.attributes().values().next() {
                draw_range = draw_range.start..std::cmp::min(attr.count, draw_range.end);
            } else {
                draw_range = 0..0;
            }
        }

        let gpu_geo = GpuGeometry {
            asset_version,
            asset_identity,
            storage,
            layout_info: Arc::new(layout_info),
            layout_id,
            shader_defines: Arc::new(geometry.shader_defines().clone()),
            vertex_buffers,
            vertex_buffer_ids,
            vertex_buffer_ranges,
            vertex_pages,
            extracted_morph_buffers: None,
            index_buffer,
            index_first: index_page.as_ref().map_or(0, |region| region.first_index),
            index_page,
            draw_range,
            instance_range: 0..1,
            version: geometry.structure_version(),
            last_data_version: geometry.data_version(),
            last_used_frame: self.frame_index,
        };

        self.resources.insert_geometry(handle, gpu_geo);
    }

    pub fn get_geometry(&self, handle: GeometryHandle) -> Option<&GpuGeometry> {
        self.resources.geometry(handle)
    }

    pub fn get_or_create_vertex_layout_id(&mut self, layout: &GeneratedVertexLayout) -> u64 {
        let signature = layout.to_signature();
        self.bind_groups.get_or_create_vertex_layout_id(signature)
    }
}

#[cfg(test)]
#[path = "geometry_index_page_tests.rs"]
mod index_page_tests;

#[cfg(test)]
#[path = "geometry_vertex_page_tests.rs"]
mod vertex_page_tests;
