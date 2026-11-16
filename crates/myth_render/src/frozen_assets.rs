//! Asset generations reachable from one frozen opaque projection. The consumer uses
//! its own storage handles so ordinary material and geometry preparation can run
//! unchanged after the source world has modified, removed or reused a slot.
use crate::core::gpu::FrozenMaterialRecipe;
use myth_assets::{
    AssetServer, GeometryHandle, ImageHandle, MaterialHandle, TextureHandle, storage::AssetStorage,
};
use myth_resources::{Geometry, Image, Texture};
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::Key;
use std::{hash::Hash, sync::Arc};

struct Generation<T> {
    identity: u64,
    version: u32,
    value: Arc<T>,
}
impl<T> Clone for Generation<T> {
    fn clone(&self) -> Self {
        Self {
            identity: self.identity,
            version: self.version,
            value: self.value.clone(),
        }
    }
}

#[derive(Default)]
pub(crate) struct FrozenAssets {
    geometry: FxHashMap<GeometryHandle, Arc<Geometry>>,
    materials: FxHashMap<MaterialHandle, Generation<FrozenMaterialRecipe>>,
    textures: FxHashMap<TextureHandle, Arc<Texture>>,
    images: FxHashMap<ImageHandle, Arc<Image>>,
    copied: usize,
    held: usize,
    recaptured_materials: usize,
}
impl FrozenAssets {
    pub(crate) fn recaptured_materials(&self) -> usize {
        self.recaptured_materials
    }

    /// Packet entry bytes plus material recipes and dynamic pixels newly copied by this publication.
    /// Static image and geometry payloads are retained by reference.
    pub(crate) fn copied_bytes(&self) -> usize {
        self.copied
    }
    /// Logical packet entries, unique backing payloads, and material recipe arenas.
    /// Excludes GPU allocations, allocator overhead, and source simulation state.
    pub(crate) fn held_bytes(&self) -> usize {
        self.held
    }
}

#[derive(Default)]
pub(crate) struct FrozenAssetCache {
    materials: FxHashMap<MaterialHandle, Generation<FrozenMaterialRecipe>>,
}

impl FrozenAssetCache {
    pub(crate) fn capture(
        &mut self,
        source: &AssetServer,
        meshes: &[(GeometryHandle, MaterialHandle)],
    ) -> Result<FrozenAssets, String> {
        let mut packet = FrozenAssets::default();
        let epochs = || {
            [
                source.geometries.global_version(),
                source.materials.global_version(),
                source.textures.global_version(),
                source.images.global_version(),
            ]
        };
        let before = epochs();
        let mut vertex_owners = FxHashSet::default();
        let mut shared_owners = FxHashMap::default();
        for &(geometry, material) in meshes {
            if let std::collections::hash_map::Entry::Vacant(slot) = packet.geometry.entry(geometry)
            {
                let value = source
                    .geometries
                    .get(geometry)
                    .ok_or("geometry is unavailable")?;
                if value.has_morph_targets() {
                    return Err("morph geometry is outside the rigid opaque slice".into());
                }
                let mut add = |bytes: &Option<Arc<Vec<u8>>>| -> Result<(), String> {
                    let bytes = bytes
                        .as_ref()
                        .ok_or("geometry depends on an external GPU buffer")?;
                    if vertex_owners.insert(Arc::as_ptr(bytes)) {
                        packet.held += bytes.len();
                    }
                    Ok(())
                };
                for attr in value.attributes().values() {
                    add(&attr.data)?;
                }
                if let Some(index) = value.index_attribute() {
                    add(&index.data)?;
                }
                slot.insert(value);
            }
            if packet.materials.contains_key(&material) {
                continue;
            }
            let (value, version, identity) = source
                .materials
                .get_entry_with_identity(material)
                .ok_or("material is unavailable")?;
            let cached = self.materials.get(&material).filter(|r| {
                r.identity == identity && r.version == version && r.value.current(&value)
            });
            let recipe = if let Some(existing) = cached {
                existing.value.clone()
            } else {
                let recipe = Arc::new(FrozenMaterialRecipe::capture(&value)?);
                packet.copied += recipe.copied_bytes();
                packet.recaptured_materials += 1;
                recipe
            };
            for buffer in recipe.shared_buffers() {
                match shared_owners.entry(buffer.buffer().id) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        packet.held += buffer.bytes().len();
                        slot.insert(buffer.clone());
                    }
                    std::collections::hash_map::Entry::Occupied(slot)
                        if !slot.get().same_snapshot(buffer) =>
                    {
                        return Err("shared material buffer changed during capture".into());
                    }
                    _ => {}
                }
            }
            for handle in recipe.textures() {
                if packet.textures.contains_key(&handle) {
                    continue;
                }
                let texture = source
                    .textures
                    .get(handle)
                    .ok_or("material texture is unavailable")?;
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    packet.images.entry(texture.image)
                {
                    // Hold the image storage guard across its dynamic byte snapshot so
                    // update_dynamic_data cannot publish a different generation midway.
                    let store = source.images.read_lock();
                    let image = &store
                        .get_loaded(texture.image)
                        .ok_or("texture image is unavailable")?
                        .asset;
                    let pixels = image.data().ok_or("texture pixels are unavailable")?;
                    packet.held += pixels.len();
                    let owner = if image.is_dynamic() {
                        packet.copied += pixels.len();
                        let mut value = Image::new(
                            image.width,
                            image.height,
                            image.depth,
                            image.dimension,
                            image.format,
                            Some(pixels.to_vec()),
                        );
                        value.mip_level_count = image.mip_level_count;
                        Arc::new(value)
                    } else {
                        image.clone()
                    };
                    slot.insert(owner);
                }
                packet.textures.insert(handle, texture);
            }
            packet.held += recipe.held_bytes();
            packet.materials.insert(
                material,
                Generation {
                    identity,
                    version,
                    value: recipe,
                },
            );
        }
        if epochs() != before {
            // Streaming loaders can publish unrelated slots during capture.
            // Only retry if a dependency of this projection actually changed.
            for (h, old) in &packet.geometry {
                if !source
                    .geometries
                    .get(*h)
                    .is_some_and(|new| Arc::ptr_eq(&new, old))
                {
                    return Err("geometry changed during capture".into());
                }
            }
            for (h, old) in &packet.materials {
                if !source
                    .materials
                    .get_entry_with_identity(*h)
                    .is_some_and(|(_, v, id)| (v, id) == (old.version, old.identity))
                {
                    return Err("material storage changed during capture".into());
                }
            }
            for (h, old) in &packet.textures {
                if !source
                    .textures
                    .get(*h)
                    .is_some_and(|new| Arc::ptr_eq(&new, old))
                {
                    return Err("texture changed during capture".into());
                }
            }
            // Dynamic image snapshots own their bytes but have different pointers
            // from their source. Re-capture if the image store changed concurrently.
            if epochs()[3] != before[3] {
                for (h, old) in &packet.images {
                    if !source
                        .images
                        .get(*h)
                        .is_some_and(|new| Arc::ptr_eq(&new, old))
                    {
                        return Err("image changed during capture".into());
                    }
                }
            }
        }
        fn entries<K, V>(map: &FxHashMap<K, V>) -> usize {
            map.len() * size_of::<(K, V)>()
        }
        let entry_bytes = entries(&packet.geometry)
            + entries(&packet.materials)
            + entries(&packet.textures)
            + entries(&packet.images);
        packet.held += entry_bytes;
        packet.copied += entry_bytes;
        self.materials.clone_from(&packet.materials);
        Ok(packet)
    }
}

/// Local handles are stable across adjacent publications of a source. Assets that
/// leave the projection are retired, so source handle reuse cannot alias history.
struct Mirror<H: Key, T> {
    handles: FxHashMap<H, H>,
    owners: FxHashMap<H, Arc<T>>,
}
impl<H: Key, T> Default for Mirror<H, T> {
    fn default() -> Self {
        Self {
            handles: Default::default(),
            owners: Default::default(),
        }
    }
}
impl<H: Key + Hash, T> Mirror<H, T> {
    fn retire<U, V>(&mut self, current: &FxHashMap<H, U>, assets: &AssetStorage<H, V>) {
        self.handles.retain(|source, local| {
            let keep = current.contains_key(source);
            if !keep {
                assets.remove(*local);
                self.owners.remove(source);
            }
            keep
        });
    }
    fn install<V>(
        &mut self,
        source: H,
        owner: &Arc<T>,
        assets: &AssetStorage<H, V>,
        remap: impl FnOnce() -> Arc<V>,
    ) {
        if self
            .owners
            .get(&source)
            .is_some_and(|old| Arc::ptr_eq(old, owner))
        {
            return;
        }
        let handle = *self
            .handles
            .entry(source)
            .or_insert_with(|| assets.reserve());
        assets
            .publish_retained(handle, remap())
            .expect("mirror owns its storage slot");
        self.owners.insert(source, owner.clone());
    }
}

#[derive(Default)]
pub(crate) struct FrozenAssetWorld {
    assets: AssetServer,
    geometry: Mirror<GeometryHandle, Geometry>,
    materials: Mirror<MaterialHandle, FrozenMaterialRecipe>,
    textures: Mirror<TextureHandle, Texture>,
    images: Mirror<ImageHandle, Image>,
}
impl FrozenAssetWorld {
    pub(crate) fn assets(&self) -> &AssetServer {
        &self.assets
    }
    pub(crate) fn mesh_handles(
        &self,
        geometry: GeometryHandle,
        material: MaterialHandle,
    ) -> Option<(GeometryHandle, MaterialHandle)> {
        Some((
            *self.geometry.handles.get(&geometry)?,
            *self.materials.handles.get(&material)?,
        ))
    }
    pub(crate) fn apply(&mut self, packet: &FrozenAssets) {
        self.materials
            .retire(&packet.materials, &self.assets.materials);
        self.textures
            .retire(&packet.textures, &self.assets.textures);
        self.images.retire(&packet.images, &self.assets.images);
        self.geometry
            .retire(&packet.geometry, &self.assets.geometries);
        for (&id, asset) in &packet.geometry {
            self.geometry
                .install(id, asset, &self.assets.geometries, || asset.clone());
        }
        for (&id, asset) in &packet.images {
            self.images
                .install(id, asset, &self.assets.images, || asset.clone());
        }
        for (&id, tex) in &packet.textures {
            self.textures.install(id, tex, &self.assets.textures, || {
                Arc::new(Texture {
                    uuid: tex.uuid,
                    name: tex.name.clone(),
                    image: self.images.handles[&tex.image],
                    view_dimension: tex.view_dimension,
                    sampler: tex.sampler,
                    generate_mipmaps: tex.generate_mipmaps,
                    copy_source: tex.copy_source,
                    color_space: tex.color_space,
                })
            });
        }
        for (&id, asset) in &packet.materials {
            self.materials
                .install(id, &asset.value, &self.assets.materials, || {
                    Arc::new(asset.value.instantiate(&self.textures.handles))
                });
        }
    }
}
