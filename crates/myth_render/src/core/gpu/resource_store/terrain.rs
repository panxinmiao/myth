//! Keep budgeted page allocations resident until the terrain owner releases them.

use super::ResourceManager;
use myth_assets::{GeometryHandle, MaterialHandle, terrain::PreparedTerrainMaterial};

impl ResourceManager {
    pub(crate) fn retain_terrain_geometry(&mut self, identity: u64) {
        self.resources.retained_asset_ids.insert(identity);
    }

    pub(crate) fn retire_terrain_geometry(&mut self, handle: GeometryHandle, identity: u64) {
        self.resources.retained_asset_ids.remove(&identity);
        if self
            .resources
            .geometry(handle)
            .is_some_and(|gpu| gpu.asset_identity == identity)
        {
            self.resources.gpu_geometries.remove(handle);
        }
    }

    pub(crate) fn retain_terrain_page(
        &mut self,
        geometry_identity: u64,
        page: &PreparedTerrainMaterial,
    ) {
        self.retain_terrain_geometry(geometry_identity);
        self.resources
            .retained_asset_ids
            .extend(page.texture_identities());
    }

    pub(crate) fn retire_terrain_page(
        &mut self,
        geometry: GeometryHandle,
        geometry_identity: u64,
        page: &PreparedTerrainMaterial,
        release_shared_layers: bool,
    ) {
        self.retire_terrain_geometry(geometry, geometry_identity);
        if self
            .resources
            .material(page.material)
            .is_some_and(|gpu| gpu.asset_identity == page.material_identity())
        {
            self.resources.gpu_materials.remove(page.material);
        }
        let textures = if release_shared_layers {
            &page.textures[..]
        } else {
            &page.textures[..1]
        };
        for (&handle, identity) in textures.iter().zip(page.texture_identities()) {
            self.resources.retained_asset_ids.remove(&identity);
            if self
                .resources
                .texture_image_leases
                .get(handle)
                .is_some_and(|lease| lease.texture_identity == identity)
            {
                self.resources.remove_texture_image(handle);
            }
        }
    }

    pub(crate) fn retain_terrain_uniform(&mut self, id: u64) {
        self.resources.retained_buffer_ids.insert(id);
    }

    pub(crate) fn retire_terrain_buffer(&mut self, material: MaterialHandle, id: u64) {
        self.resources.retained_buffer_ids.remove(&id);
        if let Some(handle) = self.resources.buffer_index.remove(&id)
            && let Some(buffer) = self.resources.gpu_buffers.remove(handle)
        {
            // An older replay may be this material's latest bound phase.
            // Leave any newer group on the same handle in the cache.
            if self
                .resources
                .material(material)
                .is_some_and(|gpu| gpu.resource_ids.as_slice().first() == Some(&buffer.id))
            {
                self.resources.gpu_materials.remove(material);
            }
        }
    }
}
