//! Asset generations consumed by the ordinary graph after extracting a view.

#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
mod ready;

use myth_assets::{
    AssetServer, AssetSnapshot, GeometryHandle, ImageHandle, MaterialHandle, TextureHandle,
    storage::AssetStorage,
};
use myth_resources::{
    Geometry, Image, Material, SharedBufferSnapshot, Texture,
    buffer::BufferRef,
    material::{MaterialType, RenderableMaterialTrait},
    texture::TextureSource,
};
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::Key;
use std::sync::Arc;

use super::ExtractedRenderItem;
use crate::core::gpu::PlannedMaterialRecipe;

type Selection<H, T> = FxHashMap<H, AssetSnapshot<H, T>>;
type ExtractedImages = Selection<ImageHandle, Image>;

#[derive(Default)]
pub(crate) struct ExtractedAssetBatch {
    images: ExtractedImages,
    buffers: ExtractedBufferGenerations,
}

#[derive(Default)]
struct ExtractedBufferGenerations {
    uniforms: FxHashMap<u64, BufferRef>,
    shared: FxHashMap<u64, SharedBufferSnapshot>,
}

impl ExtractedBufferGenerations {
    fn retain(&mut self, recipe: &PlannedMaterialRecipe) -> Result<(), String> {
        // A batch permits reordered submission. A shared GPU buffer must not
        // be overwritten by an earlier submission at a different generation.
        let uniform = recipe.extracted_primary_uniform()?;
        let previous = self
            .uniforms
            .entry(uniform.id)
            .or_insert_with(|| uniform.clone());
        if previous != uniform {
            return Err("conflicting material uniform generations in extracted views".into());
        }
        for snapshot in recipe.shared_buffers() {
            let previous = self
                .shared
                .entry(snapshot.buffer().id)
                .or_insert_with(|| snapshot.clone());
            if !previous.same_snapshot(snapshot) {
                return Err("conflicting shared storage generations in extracted views".into());
            }
        }
        Ok(())
    }
}

fn select<H: Key, T>(
    storage: &AssetStorage<H, T>,
    handles: impl Iterator<Item = H>,
) -> Selection<H, T> {
    let mut seen = FxHashSet::default();
    let handles: Vec<_> = handles.filter(|handle| seen.insert(*handle)).collect();
    let mut snapshots = Vec::new();
    storage.snapshot_batched(&handles, &mut snapshots);
    snapshots.into_iter().map(|s| (s.handle(), s)).collect()
}

fn stamp<H: Key, T>(snapshot: &AssetSnapshot<H, T>) -> Option<(u32, u64)> {
    snapshot
        .loaded()
        .map(|entry| (entry.version(), entry.identity()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MaterialGeneration {
    storage_version: u32,
    // Loaded identities are process-wide, including across asset namespaces.
    storage_identity: u64,
    pipeline_version: u64,
    // Uniform edits can leave the pipeline version untouched.
    publication_revision: u64,
}

impl MaterialGeneration {
    fn same_pipeline(self, other: Self) -> bool {
        self.storage_identity == other.storage_identity
            && self.storage_version == other.storage_version
            && self.pipeline_version == other.pipeline_version
    }
}

struct ExtractedMaterial {
    generation: MaterialGeneration,
    recipe: PlannedMaterialRecipe,
}

type MaterialRecipes = Arc<FxHashMap<MaterialHandle, Arc<ExtractedMaterial>>>;

/// Views sharing a selection retain one table. Replacing a generation while a
/// view is pending shares the unchanged recipes with the previous table.
#[derive(Default)]
pub(crate) struct ExtractedMaterialRecipes {
    entries: MaterialRecipes,
    topology_revision: u64,
    shared_refreshes: u32,
    rebuilt_recipes: u32,
    #[cfg(test)]
    captures: usize,
}

impl ExtractedMaterialRecipes {
    #[cfg(test)]
    pub(crate) fn captures(&self) -> usize {
        self.captures
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn work(&self) -> (u32, u32) {
        (self.shared_refreshes, self.rebuilt_recipes)
    }

    fn textures(&self) -> impl Iterator<Item = TextureHandle> + '_ {
        self.entries
            .values()
            .flat_map(|entry| entry.recipe.topology_sources())
            .filter_map(|source| match source {
                TextureSource::Asset(handle) => Some(*handle),
                TextureSource::Attachment(..) => None,
            })
    }

    fn select(&mut self, materials: &Selection<MaterialHandle, Material>) -> Result<(), String> {
        self.shared_refreshes = 0;
        self.rebuilt_recipes = 0;
        if self.entries.keys().any(|h| !materials.contains_key(h)) {
            self.topology_revision += 1;
            Arc::make_mut(&mut self.entries).retain(|h, _| materials.contains_key(h));
        }
        let mut topology = Vec::new();
        for (&handle, snapshot) in materials {
            let loaded = snapshot
                .loaded()
                .ok_or("material is unavailable during extraction")?;
            let material = loaded.asset();
            let custom = matches!(&material.data, MaterialType::Custom(_));
            let revision = material
                .publication_gate()
                .idle_revision()
                .ok_or("material is being edited during extraction")?;
            let generation = MaterialGeneration {
                storage_version: loaded.version(),
                storage_identity: loaded.identity(),
                pipeline_version: material.data.version(),
                publication_revision: revision,
            };
            let cached = self
                .entries
                .get(&handle)
                .filter(|entry| entry.generation == generation);
            if !custom && cached.is_some() {
                continue;
            }
            let publication = material
                .try_read_publication()
                .ok_or("material is being edited during extraction")?;
            if publication.revision() != revision {
                return Err("material content changed during extraction".into());
            }
            if custom && !material.data.supports_extracted_rendering() {
                return Err(format!(
                    "custom material '{}' ({handle:?}) requires an explicit extraction publication contract",
                    material.shader_name()
                ));
            }
            let storage = if custom {
                material.data.shared_storage_binding_snapshot()
            } else {
                None
            };
            if cached.is_some_and(|entry| entry.recipe.matches_extracted_storage(storage.as_ref()))
            {
                continue;
            }
            if let Some(storage) = storage.as_ref()
                && let Some(cached) = Arc::get_mut(&mut self.entries)
                    .and_then(|entries| entries.get_mut(&handle))
                    .and_then(Arc::get_mut)
                && cached.generation == generation
                && cached.recipe.refresh_extracted_storage(storage)
            {
                self.shared_refreshes += 1;
                continue;
            }
            topology.clear();
            material
                .data
                .visit_textures(&mut |source| topology.push(*source));
            if topology
                .iter()
                .any(|source| matches!(source, TextureSource::Attachment(_, _)))
            {
                return Err("material reads an attachment owned by another view".into());
            }
            drop(publication);
            // A content-only edit needs fresh binding bytes but keeps the shader and raster state.
            let pipeline = self
                .entries
                .get(&handle)
                .filter(|entry| entry.generation.same_pipeline(generation))
                .map(|entry| Arc::clone(entry.recipe.pipeline_snapshot()));
            let mut recipe = PlannedMaterialRecipe::new();
            recipe
                .capture(
                    material,
                    generation.pipeline_version,
                    &topology,
                    pipeline,
                    None,
                    None,
                )
                .map_err(|err| format!("material changed during extraction: {err:?}"))?;
            if custom && !recipe.matches_extracted_storage(storage.as_ref()) {
                return Err(
                    "custom material shared storage changed or disagrees with its bindings".into(),
                );
            }
            // capture takes its own read guard. A uniform-only edit between
            // the two reads must not associate these bytes with the old key.
            if material.publication_gate().idle_revision() != Some(generation.publication_revision)
            {
                return Err("material content changed during extraction".into());
            }
            if self.entries.get(&handle).is_none_or(|previous| {
                previous.recipe.topology_sources() != recipe.topology_sources()
            }) {
                self.topology_revision += 1;
            }
            Arc::make_mut(&mut self.entries)
                .insert(handle, Arc::new(ExtractedMaterial { generation, recipe }));
            self.rebuilt_recipes += 1;
            #[cfg(test)]
            {
                self.captures += 1;
            }
        }
        Ok(())
    }
}

/// The original storage stamps identify GPU cache entries. Immutable CPU
/// allocations are retained, while mutable pixels and uniform data are read
/// during extraction. No asset handles are allocated by the renderer.
pub(crate) struct ExtractedAssets {
    geometries: Arc<Selection<GeometryHandle, Geometry>>,
    materials: Arc<Selection<MaterialHandle, Material>>,
    textures: Arc<Selection<TextureHandle, Texture>>,
    images: Arc<ExtractedImages>,
    recipes: MaterialRecipes,
}

#[derive(Default)]
struct SceneAssetRequirements {
    geometries: FxHashMap<GeometryHandle, (u32, u64)>,
    materials: FxHashMap<MaterialHandle, (u32, u64, u64)>,
    morph_rows: Vec<usize>,
}

impl SceneAssetRequirements {
    fn collect<'a>(items: impl Iterator<Item = &'a ExtractedRenderItem>) -> Result<Self, String> {
        let mut result = Self::default();
        for (index, item) in items.enumerate() {
            let geometry = (item.geometry_asset_version, item.geometry_asset_identity);
            let material = (
                item.material_asset_version,
                item.material_asset_identity,
                item.material_version,
            );
            let seen_geometry = result.geometries.entry(item.geometry).or_insert(geometry);
            let seen_material = result.materials.entry(item.material).or_insert(material);
            if *seen_geometry != geometry || *seen_material != material {
                return Err("conflicting mesh asset generations during extraction".into());
            }
            if item.geometry_has_morph_targets {
                result.morph_rows.push(index);
            }
        }
        Ok(result)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(crate) struct RetainedSceneAssets {
    required: Option<(u64, SceneAssetRequirements)>,
    registrations: Option<MeshRegistrations>,
    textures: RetainedTextureSelection,
}

/// Ordinary mesh handles are fixed for one retained scene asset shape. A
/// view can also request independent draws, including depth companions.
/// The material Arcs pin registrations; their mutable contents are sealed
/// separately on every capture.
struct MeshRegistrations {
    namespace: AssetServer,
    epochs: [u64; 2],
    extra: Vec<(GeometryHandle, MaterialHandle)>,
    geometries: Arc<Selection<GeometryHandle, Geometry>>,
    materials: Arc<Selection<MaterialHandle, Material>>,
}

#[derive(Default)]
pub(crate) struct RetainedTextureSelection {
    namespace: Option<AssetServer>,
    selected: Option<TextureSelection>,
}

enum MaterialTextureTopology {
    Recipes(u64),
    Authored(Arc<[TextureHandle]>),
}

impl MaterialTextureTopology {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Recipes(a), Self::Recipes(b)) => a == b,
            (Self::Authored(a), Self::Authored(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }
}

struct TextureSelection {
    topology: MaterialTextureTopology,
    view_textures: smallvec::SmallVec<[TextureHandle; 2]>,
    epochs: [u64; 2],
    textures: Arc<Selection<TextureHandle, Texture>>,
    images: Arc<ExtractedImages>,
}

impl RetainedTextureSelection {
    fn select_recipes(
        &mut self,
        source: &AssetServer,
        recipes: &ExtractedMaterialRecipes,
        view_textures: impl IntoIterator<Item = TextureHandle>,
        epochs: [u64; 2],
    ) -> (Arc<Selection<TextureHandle, Texture>>, Arc<ExtractedImages>) {
        self.select(
            source,
            MaterialTextureTopology::Recipes(recipes.topology_revision),
            recipes.textures(),
            view_textures,
            epochs,
        )
    }

    fn select(
        &mut self,
        source: &AssetServer,
        topology: MaterialTextureTopology,
        material_textures: impl Iterator<Item = TextureHandle>,
        view_textures: impl IntoIterator<Item = TextureHandle>,
        epochs: [u64; 2],
    ) -> (Arc<Selection<TextureHandle, Texture>>, Arc<ExtractedImages>) {
        if self
            .namespace
            .as_ref()
            .is_none_or(|previous| !source.same_namespace(previous))
        {
            self.selected = None;
            self.namespace = Some(source.clone());
        }
        let view_textures: smallvec::SmallVec<[_; 2]> = view_textures.into_iter().collect();
        let prior = self.selected.as_ref();
        let same_textures = prior.filter(|previous| {
            previous.topology.same(&topology)
                && previous.view_textures == view_textures
                && previous.epochs[0] == epochs[0]
        });
        let textures = same_textures.map_or_else(
            || Arc::new(select(
                &source.textures,
                material_textures.chain(view_textures.iter().copied()),
            )),
            |previous| Arc::clone(&previous.textures),
        );
        let images = same_textures
            .filter(|previous| previous.epochs[1] == epochs[1])
            .map_or_else(
                || {
                    Arc::new(select_texture_images(&textures, |handle| {
                        source.images.snapshot_image_reusing(
                            handle,
                            prior.and_then(|previous| previous.images.get(&handle)),
                        )
                    }))
                },
                |previous| Arc::clone(&previous.images),
            );

        self.selected = Some(TextureSelection {
            topology,
            view_textures,
            epochs,
            textures: Arc::clone(&textures),
            images: Arc::clone(&images),
        });
        (textures, images)
    }
}

impl ExtractedAssets {
    /// Resolve indirect submission facts from the generations retained by the packet.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn set_row_gpu_facts(&self, item: &mut ExtractedRenderItem) {
        let geometry = self.geometries[&item.geometry]
            .loaded()
            .expect("selected mesh geometry");
        let material = self.materials[&item.material]
            .loaded()
            .expect("selected mesh material");
        item.set_gpu_facts(
            geometry.asset(),
            !matches!(&material.asset().data, MaterialType::Custom(_)),
        );
    }

    #[cfg(feature = "terrain")]
    pub(crate) fn require_resident_surfaces(
        &self,
        rows: &[ExtractedRenderItem],
        resources: &crate::core::ResourceManager,
    ) -> Result<(), String> {
        if rows.iter().all(|row| {
            resources.has_immutable_geometry(
                row.geometry,
                row.geometry_asset_version,
                row.geometry_asset_identity,
            ) && self.material_is_resident(row.material, resources)
        }) {
            Ok(())
        } else {
            Err("published terrain surface bindings are no longer resident at the selected generation".into())
        }
    }

    #[cfg(feature = "terrain")]
    fn material_is_resident(
        &self,
        handle: MaterialHandle,
        resources: &crate::core::ResourceManager,
    ) -> bool {
        let Some(entry) = self.recipes.get(&handle) else {
            return false;
        };
        let recipe = &entry.recipe;
        let Ok(uniform) = recipe.extracted_primary_uniform() else {
            return false;
        };
        resources
            .get_gpu_buffer_by_cpu_id(uniform.id())
            .is_some_and(|gpu| gpu.last_uploaded_version == uniform.version)
            && recipe.topology_sources().iter().all(|source| {
                let TextureSource::Asset(handle) = source else {
                    return false;
                };
                let Some(texture) = self.textures.get(handle).and_then(|t| t.loaded()) else {
                    return false;
                };
                let Some(image) = self
                    .images
                    .get(&texture.asset().image)
                    .and_then(|i| i.loaded())
                else {
                    return false;
                };
                crate::core::gpu::AssetTextureSnapshot::from_loaded(
                    *handle,
                    texture.asset(),
                    texture.version(),
                    texture.identity(),
                    image.asset(),
                    image.version(),
                    image.identity(),
                )
                .is_some_and(|snapshot| resources.exact_asset_texture_residency(snapshot).is_some())
            })
    }

    pub(crate) fn capture(
        source: &AssetServer,
        items: &[ExtractedRenderItem],
        additional_draws: &[&[ExtractedRenderItem]],
        view_textures: impl IntoIterator<Item = TextureHandle>,
        recipes: &mut ExtractedMaterialRecipes,
        batch: Option<&mut ExtractedAssetBatch>,
    ) -> Result<Self, String> {
        let required = SceneAssetRequirements::collect(items.iter())?;
        Self::capture_required(
            source,
            (&required, items),
            additional_draws,
            recipes,
            view_textures,
            batch,
            None,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn capture_retained(
        source: &AssetServer,
        items: &[ExtractedRenderItem],
        additional_draws: &[&[ExtractedRenderItem]],
        view_textures: impl IntoIterator<Item = TextureHandle>,
        recipes: &mut ExtractedMaterialRecipes,
        cached: &mut RetainedSceneAssets,
        asset_shape: u64,
    ) -> Result<Self, String> {
        if cached
            .required
            .as_ref()
            .is_none_or(|(previous, _)| *previous != asset_shape)
        {
            cached.required = Some((asset_shape, SceneAssetRequirements::collect(items.iter())?));
            cached.registrations = None;
        }
        let ordinary = &cached
            .required
            .as_ref()
            .expect("mesh dependencies captured")
            .1;
        Self::capture_required(
            source,
            (ordinary, items),
            additional_draws,
            recipes,
            view_textures,
            None,
            Some((&mut cached.registrations, &mut cached.textures)),
        )
    }

    fn capture_required(
        source: &AssetServer,
        ordinary: (&SceneAssetRequirements, &[ExtractedRenderItem]),
        additional_draws: &[&[ExtractedRenderItem]],
        recipes: &mut ExtractedMaterialRecipes,
        view_textures: impl IntoIterator<Item = TextureHandle>,
        mut batch: Option<&mut ExtractedAssetBatch>,
        retained: Option<(&mut Option<MeshRegistrations>, &mut RetainedTextureSelection)>,
    ) -> Result<Self, String> {
        let additional = additional_draws
            .iter()
            .copied()
            .filter(|items| !items.is_empty())
            .map(|items| Ok((SceneAssetRequirements::collect(items.iter())?, items)))
            .collect::<Result<smallvec::SmallVec<[_; 2]>, String>>()?;
        let required =
            || std::iter::once(ordinary).chain(additional.iter().map(|(set, items)| (set, *items)));
        let epochs = || {
            [
                source.geometries.global_version(),
                source.materials.global_version(),
                source.textures.global_version(),
                source.images.global_version(),
            ]
        };
        let before = epochs();
        let (registration_cache, retained_textures) = retained.unzip();
        let mesh_epochs = [before[0], before[1]];
        let extra = || {
            additional_draws.iter().flat_map(|rows| {
                rows.iter().map(|row| (row.geometry, row.material))
            })
        };
        let previous = registration_cache
            .as_deref()
            .and_then(Option::as_ref)
            .filter(|cached| {
                cached.epochs == mesh_epochs
                    && source.same_namespace(&cached.namespace)
                    && cached.extra.iter().copied().eq(extra())
            });
        let (geometries, materials) = if let Some(cached) = previous {
            (Arc::clone(&cached.geometries), Arc::clone(&cached.materials))
        } else {
            let geometries = Arc::new(select(
                &source.geometries,
                required().flat_map(|(set, _)| set.geometries.keys().copied()),
            ));
            for geometry in geometries.values() {
                let geometry = geometry
                    .loaded()
                    .ok_or("geometry is unavailable during extraction")?
                    .asset();
                if !cpu_backed_geometry_streams(geometry) {
                    return Err("extracted meshes require CPU-backed vertex and index data covering their draw layout".into());
                }
                if geometry.morph_target_count() != 0 && !cpu_backed_morph_targets(geometry) {
                    return Err("extracted morph targets require complete CPU storage data".into());
                }
            }
            let materials = Arc::new(select(
                &source.materials,
                required().flat_map(|(set, _)| set.materials.keys().copied()),
            ));
            if let Some(cache) = registration_cache {
                *cache = Some(MeshRegistrations {
                    namespace: source.clone(),
                    epochs: mesh_epochs,
                    extra: extra().collect(),
                    geometries: Arc::clone(&geometries),
                    materials: Arc::clone(&materials),
                });
            }
            (geometries, materials)
        };

        recipes.select(&materials)?;
        for (set, items) in required() {
            for (&handle, &expected) in &set.geometries {
                if stamp(&geometries[&handle]) != Some(expected) {
                    return Err("mesh geometry changed since scene extraction".into());
                }
            }
            for &index in &set.morph_rows {
                let item = &items[index];
                let geometry = geometries[&item.geometry].loaded().unwrap().asset();
                if !item.morph.as_ref().is_some_and(|pose| {
                    pose.fits_target_layout(
                        geometry.morph_target_count(),
                        geometry.morph_vertex_count(),
                    )
                }) {
                    return Err(
                        "mesh morph weights do not fit the selected geometry targets".into(),
                    );
                }
            }
            for (&handle, &(version, identity, pipeline)) in &set.materials {
                if stamp(&materials[&handle]) != Some((version, identity))
                    || recipes.entries[&handle].generation.pipeline_version != pipeline
                {
                    return Err("mesh material changed since scene extraction".into());
                }
            }
        }

        let (textures, images) = if let Some(retained) = retained_textures {
            retained.select_recipes(source, recipes, view_textures, [before[2], before[3]])
        } else {
            let textures = select(&source.textures, recipes.textures().chain(view_textures));
            let images = select_texture_images(&textures, |handle| {
                if let Some(batch) = batch.as_deref_mut() {
                    let snapshot = source
                        .images
                        .snapshot_image_reusing(handle, batch.images.get(&handle));
                    batch.images.insert(handle, snapshot.clone());
                    snapshot
                } else {
                    source.images.snapshot_image(handle)
                }
            });
            (Arc::new(textures), Arc::new(images))
        };
        let mut view_buffers = ExtractedBufferGenerations::default();
        let buffers = batch.map_or(&mut view_buffers, |batch| &mut batch.buffers);
        for (handle, entry) in recipes.entries.iter() {
            let material = materials[handle].loaded().unwrap().asset();
            if material.publication_gate().idle_revision()
                != Some(entry.generation.publication_revision)
            {
                return Err("material content changed during extraction".into());
            }
            if matches!(&material.data, MaterialType::Custom(_)) {
                buffers.retain(&entry.recipe)?;
            }
        }
        let after = epochs();
        if (before[0] != after[0] && !still_selected(&source.geometries, &geometries))
            || (before[1] != after[1] && !still_selected(&source.materials, &materials))
            || (before[2] != after[2] && !still_selected(&source.textures, &textures))
            || (before[3] != after[3] && !still_selected(&source.images, &images))
        {
            return Err("mesh asset storage changed during extraction".into());
        }
        Ok(Self {
            geometries,
            materials,
            textures,
            images,
            recipes: Arc::clone(&recipes.entries),
        })
    }
}

fn cpu_backed_geometry_streams(geometry: &Geometry) -> bool {
    let attributes = geometry.attributes();
    let indices = geometry.index_attribute();
    let count = if let Some(indices) = indices {
        let required = u64::from(indices.count) * indices.format.byte_size() as u64;
        if !indices.buffer.usage.contains(wgpu::BufferUsages::INDEX)
            || required > indices.buffer.size as u64
            || indices
                .data
                .as_ref()
                .is_none_or(|data| required > data.len() as u64)
        {
            return false;
        }
        Some(indices.count)
    } else {
        attributes
            .get("position")
            .or_else(|| attributes.values().next())
            .map(|attr| attr.count)
    };
    let range = &geometry.draw_range;
    let end = if range.end == u32::MAX {
        count.unwrap_or(0)
    } else {
        range.end
    };
    if range.start > end || indices.is_some_and(|indices| end > indices.count) {
        return false;
    }
    let draws_vertices = indices.map_or(range.start < end, |indices| indices.count != 0);
    attributes.values().all(|attr| {
        let Some(data) = attr.data.as_ref() else {
            return false;
        };
        let width = attr.format.size();
        let Some(first_end) = attr.offset.checked_add(width) else {
            return false;
        };
        if (draws_vertices && attr.count == 0)
            || !attr.buffer.usage.contains(wgpu::BufferUsages::VERTEX)
            || !attr.offset.is_multiple_of(width.min(4))
            || !attr.stride.is_multiple_of(4)
            || (attr.stride != 0 && first_end > attr.stride)
        {
            return false;
        }
        // Zero stride broadcasts one value. Instance streams advance only per instance.
        if indices.is_none()
            && attr.step_mode == wgpu::VertexStepMode::Vertex
            && attr.stride != 0
            && end > attr.count
        {
            return false;
        }
        // Attribute::update_data may resize the backing vector. Its actual
        // bytes, including interleaved offsets and padding, define this upload.
        let required = if attr.count == 0 {
            Some(attr.offset)
        } else {
            u64::from(attr.count - 1)
                .checked_mul(attr.stride)
                .and_then(|last| last.checked_add(first_end))
        };
        required.is_some_and(|required| required <= data.len() as u64)
    })
}

// Position, normal and tangent displacements use three floats per vertex per target.
// Only Geometry's packed streams are used by the draw, including after asset removal.
fn cpu_backed_morph_targets(geometry: &Geometry) -> bool {
    let Some(size) = (geometry.morph_vertex_count() as usize)
        .checked_mul(geometry.morph_target_count() as usize)
        .and_then(|n| n.checked_mul(size_of::<[f32; 3]>()))
    else {
        return false;
    };
    size != 0
        && geometry.morph_position_buffer.is_some()
        && [
            (
                &geometry.morph_position_buffer,
                geometry.morph_position_bytes(),
            ),
            (&geometry.morph_normal_buffer, geometry.morph_normal_bytes()),
            (
                &geometry.morph_tangent_buffer,
                geometry.morph_tangent_bytes(),
            ),
        ]
        .into_iter()
        .all(|(buffer, bytes)| match (buffer, bytes) {
            (Some(buffer), Some(bytes)) => {
                buffer.usage.contains(wgpu::BufferUsages::STORAGE)
                    && buffer.size == size
                    && bytes.len() == size
            }
            (None, None) => true,
            _ => false,
        })
}

fn select_texture_images(
    textures: &Selection<TextureHandle, Texture>,
    mut snapshot: impl FnMut(ImageHandle) -> AssetSnapshot<ImageHandle, Image>,
) -> ExtractedImages {
    let mut images = FxHashMap::default();
    for texture in textures.values().filter_map(|entry| entry.loaded()) {
        let handle = texture.asset().image;
        images.entry(handle).or_insert_with(|| snapshot(handle));
    }
    images
}

fn still_selected<H: Key, T>(storage: &AssetStorage<H, T>, retained: &Selection<H, T>) -> bool {
    let current = select(storage, retained.keys().copied());
    current
        .iter()
        .all(|(handle, entry)| stamp(entry) == stamp(&retained[handle]))
}

/// Asset-backed descriptors and sampled images selected at the receiving view's
/// publication boundaries. All users of the same handle share its first generation.
#[derive(Default)]
pub(crate) struct ViewTextureSelection {
    textures: ViewAssets<TextureHandle, Texture>,
    images: ViewAssets<ImageHandle, Image>,
}

/// Extra sources can be registered on a composer without copying the base
/// selection shared by other views. The first capture owns each handle.
pub(crate) struct ViewAssets<H: Key, T> {
    base: Arc<Selection<H, T>>,
    additional: Option<Box<Selection<H, T>>>,
}

impl<H: Key, T> Default for ViewAssets<H, T> {
    fn default() -> Self {
        Self::from(Arc::default())
    }
}

impl<H: Key, T> From<Arc<Selection<H, T>>> for ViewAssets<H, T> {
    fn from(base: Arc<Selection<H, T>>) -> Self {
        Self { base, additional: None }
    }
}

impl<H: Key, T> ViewAssets<H, T> {
    fn get(&self, handle: &H) -> Option<&AssetSnapshot<H, T>> {
        self.base.get(handle).or_else(|| self.additional.as_ref()?.get(handle))
    }

    fn contains_key(&self, handle: &H) -> bool {
        self.get(handle).is_some()
    }

    fn insert(&mut self, handle: H, snapshot: AssetSnapshot<H, T>) {
        self.additional.get_or_insert_with(Box::default).insert(handle, snapshot);
    }
}

impl ViewTextureSelection {
    pub(crate) fn extend(&mut self, source: &AssetServer, handles: &[TextureHandle]) {
        let before = source.textures.global_version();
        let textures = select(
            &source.textures,
            handles.iter().copied().filter(|h| !self.textures.contains_key(h)),
        );
        for (handle, mut descriptor) in textures {
            if let Some(texture) = descriptor.loaded() {
                let image = texture.asset().image;
                if !self.images.contains_key(&image) {
                    self.images.insert(image, source.images.snapshot_image(image));
                }
            }
            if source.textures.global_version() != before
                && source.textures.get_version_and_identity(handle) != stamp(&descriptor)
            {
                descriptor = AssetSnapshot::unavailable(handle);
            }
            self.textures.insert(handle, descriptor);
        }
    }

    pub(crate) fn capture(
        source: &AssetServer,
        handles: impl Iterator<Item = TextureHandle>,
        mesh_textures: Arc<[TextureHandle]>,
        cache: &mut RetainedTextureSelection,
    ) -> Option<Self> {
        let mut handles = handles.peekable();
        if mesh_textures.is_empty() && handles.peek().is_none() {
            cache.selected = None;
            cache.namespace = None;
            return None;
        }
        let before = [
            source.textures.global_version(),
            source.images.global_version(),
        ];
        let (mut textures, images) = cache.select(
            source,
            MaterialTextureTopology::Authored(Arc::clone(&mesh_textures)),
            mesh_textures.iter().copied(),
            handles,
            before,
        );
        if source.textures.global_version() != before[0] {
            for (handle, snapshot) in Arc::make_mut(&mut textures) {
                if source.textures.get_version_and_identity(*handle) != stamp(snapshot) {
                    *snapshot = AssetSnapshot::unavailable(*handle);
                }
            }
        }
        Some(Self { textures: textures.into(), images: images.into() })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RenderAssetSource<'a> {
    Live(&'a AssetServer, Option<&'a ViewTextureSelection>),
    Extracted(&'a ExtractedAssets),
}

impl<'a> From<&'a AssetServer> for RenderAssetSource<'a> {
    fn from(server: &'a AssetServer) -> Self {
        Self::Live(server, None)
    }
}

impl<'a> RenderAssetSource<'a> {
    pub(crate) fn material_revision_matches(self, handle: MaterialHandle, revision: u64) -> bool {
        match self {
            Self::Live(..) => true,
            Self::Extracted(frame) => frame
                .recipes
                .get(&handle)
                .is_some_and(|entry| entry.generation.publication_revision == revision),
        }
    }

    pub(crate) fn recipe(self, handle: MaterialHandle) -> Option<&'a PlannedMaterialRecipe> {
        match self {
            Self::Live(..) => None,
            Self::Extracted(frame) => frame.recipes.get(&handle).map(|entry| &entry.recipe),
        }
    }
    pub(crate) fn is_extracted(self) -> bool {
        matches!(self, Self::Extracted(_))
    }
    pub(crate) fn geometries(self) -> AssetRead<'a, GeometryHandle, Geometry> {
        match self {
            Self::Live(s, _) => AssetRead::Live(&s.geometries),
            Self::Extracted(s) => AssetRead::Selection(&s.geometries),
        }
    }
    pub(crate) fn materials(self) -> AssetRead<'a, MaterialHandle, Material> {
        match self {
            Self::Live(s, _) => AssetRead::Live(&s.materials),
            Self::Extracted(s) => AssetRead::Selection(&s.materials),
        }
    }
    pub(crate) fn textures(self) -> AssetRead<'a, TextureHandle, Texture> {
        match self {
            Self::Live(s, Some(selected)) => {
                AssetRead::WithSelection(&s.textures, &selected.textures)
            }
            Self::Live(s, None) => AssetRead::Live(&s.textures),
            Self::Extracted(s) => AssetRead::Selection(&s.textures),
        }
    }
    pub(crate) fn images(self) -> AssetRead<'a, ImageHandle, Image> {
        match self {
            Self::Live(s, Some(selected)) => AssetRead::WithSelection(&s.images, &selected.images),
            Self::Live(s, None) => AssetRead::Live(&s.images),
            Self::Extracted(s) => AssetRead::Selection(&s.images),
        }
    }
}

pub(crate) enum AssetRead<'a, H: Key, T> {
    Live(&'a AssetStorage<H, T>),
    WithSelection(&'a AssetStorage<H, T>, &'a ViewAssets<H, T>),
    Selection(&'a Selection<H, T>),
}

impl<H: Key, T> AssetRead<'_, H, T> {
    pub(crate) fn is_selected(&self, handle: H) -> bool {
        match self {
            Self::Live(_) => false,
            Self::Selection(_) => true,
            Self::WithSelection(_, selection) => selection.contains_key(&handle),
        }
    }

    pub(crate) fn get_entry_with_identity(&self, handle: H) -> Option<(Arc<T>, u32, u64)> {
        let selected = match self {
            Self::Live(storage) => return storage.get_entry_with_identity(handle),
            Self::WithSelection(storage, sources) => match sources.get(&handle) {
                Some(selected) => selected,
                None => return storage.get_entry_with_identity(handle),
            },
            Self::Selection(sources) => sources.get(&handle)?,
        };
        let entry = selected.loaded()?;
        Some((Arc::clone(entry.asset()), entry.version(), entry.identity()))
    }

    pub(crate) fn snapshot_batched(&self, handles: &[H], out: &mut Vec<AssetSnapshot<H, T>>) {
        match self {
            Self::Live(s) => s.snapshot_batched(handles, out),
            Self::WithSelection(s, selected) => {
                s.snapshot_batched(handles, out);
                for entry in out {
                    if let Some(frozen) = selected.get(&entry.handle()) {
                        *entry = frozen.clone();
                    }
                }
            }
            Self::Selection(s) => {
                out.clear();
                out.extend(handles.iter().map(|h| {
                    s.get(h)
                        .cloned()
                        .unwrap_or_else(|| AssetSnapshot::unavailable(*h))
                }));
            }
        }
    }
    pub(crate) fn global_version(&self) -> u64 {
        match self {
            Self::Live(s) | Self::WithSelection(s, _) => s.global_version(),
            Self::Selection(_) => 0,
        }
    }
    pub(crate) fn revalidate_batched(&self, items: &[AssetSnapshot<H, T>], out: &mut Vec<bool>) {
        match self {
            Self::Live(s) => s.revalidate_batched(items, out),
            Self::WithSelection(s, selected) => {
                s.revalidate_batched(items, out);
                for (item, valid) in items.iter().zip(out) {
                    if let Some(frozen) = selected.get(&item.handle()) {
                        *valid = stamp(frozen) == stamp(item);
                    }
                }
            }
            Self::Selection(s) => {
                out.clear();
                out.extend(items.iter().map(|item| {
                    s.get(&item.handle())
                        .is_some_and(|entry| stamp(entry) == stamp(item))
                }));
            }
        }
    }
    pub(crate) fn revalidate_selected_batched(
        &self,
        items: &[AssetSnapshot<H, T>],
        indices: &[usize],
        out: &mut Vec<bool>,
    ) {
        match self {
            Self::Live(storage) => storage.revalidate_selected_batched(items, indices, out),
            Self::WithSelection(..) => {
                self.revalidate_selected_batched_at_publish(items, indices, out, |_, _, _| {});
            }
            Self::Selection(selection) => Self::validate_selection(selection, items, indices, out),
        }
    }
    pub(crate) fn revalidate_selected_batched_at_publish(
        &self,
        items: &[AssetSnapshot<H, T>],
        indices: &[usize],
        out: &mut Vec<bool>,
        mut publish: impl FnMut(usize, &[usize], &[bool]),
    ) {
        match self {
            Self::Live(s) => s.revalidate_selected_batched_at_publish(items, indices, out, publish),
            Self::WithSelection(s, selected) => {
                let overlay = |indices: &[usize], mask: &mut [bool]| {
                    for (&index, valid) in indices.iter().zip(mask) {
                        if let Some(item) = items.get(index)
                            && let Some(frozen) = selected.get(&item.handle())
                        {
                            *valid = stamp(frozen) == stamp(item);
                        }
                    }
                };
                s.revalidate_selected_batched_at_publish(
                    items, indices, out, |offset, chunk, live| {
                        let mut mask = [false; myth_assets::ASSET_READ_BATCH_WIDTH];
                        let mask = &mut mask[..live.len()];
                        mask.copy_from_slice(live);
                        overlay(chunk, mask);
                        publish(offset, chunk, mask);
                    },
                );
                overlay(indices, out);
            }
            Self::Selection(s) => {
                Self::validate_selection(s, items, indices, out);
                publish(0, indices, out);
            }
        }
    }
    fn validate_selection(
        selected: &Selection<H, T>,
        items: &[AssetSnapshot<H, T>],
        indices: &[usize],
        out: &mut Vec<bool>,
    ) {
        out.clear();
        out.extend(indices.iter().map(|&index| {
            items.get(index).is_some_and(|item| {
                selected
                    .get(&item.handle())
                    .is_some_and(|entry| stamp(entry) == stamp(item))
            })
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_resources::{PhysicalMaterial, UnlitMaterial};

    #[test]
    fn detached_geometry_validates_padded_vertex_layout_draw_bounds_and_index_role() {
        use myth_resources::geometry::Attribute;
        let mut geometry = Geometry::new();
        // Two float3 positions, offset four, stride twenty, no final padding.
        let mut position =
            Attribute::new_from_owned_bytes(vec![0; 36], wgpu::VertexFormat::Float32x3, 20, 2);
        position.offset = 4;
        geometry.set_attribute("position", position);
        let mut constant = Attribute::new_planar(&[[0.0f32; 3]], wgpu::VertexFormat::Float32x3);
        constant.stride = 0;
        geometry.set_attribute("normal", constant);
        geometry.draw_range = 1..u32::MAX;
        assert!(cpu_backed_geometry_streams(&geometry));
        let position = geometry.get_attribute_mut("position").unwrap();
        Arc::make_mut(position.data.as_mut().unwrap())
            .pop()
            .unwrap();
        assert!(!cpu_backed_geometry_streams(&geometry));
        let position = geometry.get_attribute_mut("position").unwrap();
        Arc::make_mut(position.data.as_mut().unwrap()).push(0);
        geometry.draw_range = 0..3;
        assert!(!cpu_backed_geometry_streams(&geometry));
        geometry.draw_range = 0..2;
        let position = geometry.get_attribute_mut("position").unwrap();
        position.offset = u64::MAX;
        assert!(!cpu_backed_geometry_streams(&geometry));
        let position = geometry.get_attribute_mut("position").unwrap();
        position.offset = 4;
        position.buffer.usage = wgpu::BufferUsages::STORAGE;
        assert!(!cpu_backed_geometry_streams(&geometry));
        geometry.get_attribute_mut("position").unwrap().buffer.usage |= wgpu::BufferUsages::VERTEX;
        geometry.set_indices(&[0, 1, 0]);
        assert!(cpu_backed_geometry_streams(&geometry));
        let indices = geometry.index_attribute_mut().as_mut().unwrap();
        Arc::make_mut(indices.data.as_mut().unwrap()).pop().unwrap();
        assert!(!cpu_backed_geometry_streams(&geometry));
        let indices = geometry.index_attribute_mut().as_mut().unwrap();
        Arc::make_mut(indices.data.as_mut().unwrap()).push(0);
        geometry.index_attribute_mut().as_mut().unwrap().buffer.size = 5;
        assert!(!cpu_backed_geometry_streams(&geometry));
        let indices = geometry.index_attribute_mut().as_mut().unwrap();
        indices.buffer.size = 6;
        indices.buffer.usage = wgpu::BufferUsages::STORAGE;
        assert!(!cpu_backed_geometry_streams(&geometry));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn retained_registrations_follow_extra_draws_and_keep_pending_material_contents() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new_box(1., 1., 1.));
        let mut scene = myth_scene::Scene::new();
        for _ in 0..2 {
            let material = assets.materials.add(UnlitMaterial::new(glam::Vec4::ONE));
            scene.add_mesh(myth_resources::Mesh::new(geometry, material));
        }
        let mut world = crate::graph::ExtractedScene::new();
        let frame = scene.publish_frame();
        let camera =
            myth_scene::camera::Camera::new_perspective(45., 1., 0.1).extract_render_camera();
        world.extract_published(
            frame.scene(), &frame.mutations(), &camera, &assets, 0., 1, false,
        );
        let (base, extra) = world.render_items.split_at(1);
        let handle = base[0].material;
        let mut cache = RetainedSceneAssets::default();
        let mut recipes = ExtractedMaterialRecipes::default();
        let mut capture = |draws: &[&[ExtractedRenderItem]]| {
            ExtractedAssets::capture_retained(
                &assets, base, draws, None, &mut recipes, &mut cache, 1,
            )
        };
        let first = capture(&[extra]).unwrap();
        let material = assets.materials.get(handle).unwrap();
        material.as_unlit().unwrap().set_color(glam::Vec4::ZERO);
        let next = capture(&[extra]).unwrap();
        assert!(Arc::ptr_eq(&first.geometries, &next.geometries));
        assert!(Arc::ptr_eq(&first.materials, &next.materials));
        let uniform = |view: &ExtractedAssets| {
            view.recipes[&handle]
                .recipe
                .extracted_primary_uniform()
                .unwrap()
                .version
        };
        assert!(uniform(&next) > uniform(&first));
        let without = capture(&[]).unwrap();
        assert!(!without.materials.contains_key(&extra[0].material));
        assert!(first.materials.contains_key(&extra[0].material));
        assets.geometries.update(geometry, Geometry::new_box(2., 2., 2.)).unwrap();
        assert!(capture(&[]).err().unwrap().contains("geometry changed"));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn retained_morph_capture_rechecks_mesh_stride_and_accepts_partial_weights() {
        let assets = AssetServer::new();
        let mut scene = myth_scene::Scene::new();
        scene.ssao.set_enabled(false);
        let mut geometry = Geometry::new_box(1.0, 1.0, 1.0);
        let vertices = geometry.get_attribute("position").unwrap().count;
        geometry
            .set_morph_storage_data(
                2,
                vertices,
                Some(vec![0.0; 6 * vertices as usize]),
                None,
                None,
            )
            .unwrap();
        let material = assets.materials.add(UnlitMaterial::new(glam::Vec4::ONE));
        let node = scene.add_mesh(myth_resources::Mesh::new(
            assets.geometries.add(geometry),
            material,
        ));
        let camera = myth_scene::camera::Camera::new_perspective(45.0, 1.0, 0.1).sample();
        let mut producer = crate::OwnedViewExtractor::default();
        producer.enable_scene_stream();
        for (weights, stride, accepted) in [
            (0, 0, true),
            (1, vertices, true),
            (2, vertices + 1, false),
            (3, vertices, false),
            (2, vertices, true),
        ] {
            scene
                .mesh_mut(node)
                .unwrap()
                .init_morph_targets(weights, stride);
            let result =
                producer.capture(&scene.publish_frame(), &camera, &assets, Default::default());
            if accepted {
                assert!(
                    result.is_ok(),
                    "rejected {weights} weights at stride {stride}"
                );
            } else {
                assert!(
                    result
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("do not fit the selected geometry targets")
                );
            }
        }
    }

    #[test]
    fn extracted_morph_geometry_requires_cpu_data_for_every_bound_stream() {
        let assets = AssetServer::new();
        let handle = assets.geometries.reserve();
        let select = |geometry| {
            assets.geometries.insert_ready(handle, geometry);
            let (_, version, identity) = assets.geometries.get_entry_with_identity(handle).unwrap();
            let mut required = SceneAssetRequirements::default();
            required.geometries.insert(handle, (version, identity));
            ExtractedAssets::capture_required(
                &assets,
                (&required, &[]),
                &[],
                &mut ExtractedMaterialRecipes::default(),
                None,
                None,
                None,
            )
        };
        let make = || {
            let mut geometry = Geometry::new();
            geometry
                .set_morph_storage_data(1, 1, Some(vec![0.25, 0.0, 0.0]), None, None)
                .unwrap();
            geometry
        };
        let mut missing = make();
        missing.morph_normal_buffer = Some(BufferRef::new(12, wgpu::BufferUsages::STORAGE, None));
        assert!(select(missing).is_err());
        let mut truncated = make();
        truncated.morph_position_buffer.as_mut().unwrap().size = 4;
        assert!(select(truncated).is_err());

        let captured = select(make()).unwrap();
        assets.geometries.remove(handle);
        let owned = captured.geometries[&handle].loaded().unwrap().asset();
        assert_eq!(
            owned.morph_position_bytes().unwrap(),
            bytemuck::bytes_of(&[0.25_f32, 0.0, 0.0])
        );
    }

    #[test]
    fn material_selection_reuses_only_the_registered_pipeline_generation() {
        use myth_resources::material::AlphaMode;

        let storage = AssetStorage::<MaterialHandle, Material>::new();
        let handle = storage.add(UnlitMaterial::new(glam::Vec4::ONE));
        let selected = select(&storage, std::iter::once(handle));
        let mut recipes = ExtractedMaterialRecipes::default();
        recipes.select(&selected).unwrap();
        let pending = Arc::clone(&recipes.entries);
        let before = &pending[&handle].recipe;
        let uniform = before.extracted_primary_uniform().unwrap().clone();

        let material = storage.get(handle).unwrap();
        let unlit = material.as_unlit().unwrap();
        unlit.set_color(glam::Vec4::ZERO);
        let writing = material.publication_gate().write();
        assert!(recipes.select(&selected).is_err());
        assert!(Arc::ptr_eq(&pending, &recipes.entries));
        drop(writing);
        recipes.select(&selected).unwrap();
        let edited = &recipes.entries[&handle].recipe;
        assert!(Arc::ptr_eq(
            before.pipeline_snapshot(),
            edited.pipeline_snapshot()
        ));
        assert!(edited.extracted_primary_uniform().unwrap().version > uniform.version);
        assert_eq!(before.extracted_primary_uniform().unwrap(), &uniform);

        unlit.set_alpha_mode(AlphaMode::Blend);
        recipes.select(&selected).unwrap();
        let changed = Arc::clone(recipes.entries[&handle].recipe.pipeline_snapshot());
        assert!(!Arc::ptr_eq(before.pipeline_snapshot(), &changed));
        assert_eq!(changed.settings().alpha_mode, AlphaMode::Blend);
        assert_eq!(
            before.pipeline_snapshot().settings().alpha_mode,
            AlphaMode::Opaque
        );

        let pipeline_epoch = recipes.entries[&handle].generation.pipeline_version;
        storage.insert_ready(
            handle,
            UnlitMaterial::new(glam::Vec4::ONE).with_alpha_mode(AlphaMode::Mask),
        );
        let replacement = select(&storage, std::iter::once(handle));
        recipes.select(&replacement).unwrap();
        let replacement = &recipes.entries[&handle];
        assert_eq!(replacement.generation.pipeline_version, pipeline_epoch);
        let replaced = &replacement.recipe;
        assert!(!Arc::ptr_eq(&changed, replaced.pipeline_snapshot()));
        assert_eq!(
            replaced.pipeline_snapshot().settings().alpha_mode,
            AlphaMode::Mask
        );
        assert_ne!(uniform.id, replaced.extracted_primary_uniform().unwrap().id);
        storage.remove(handle);
        recipes.select(&Default::default()).unwrap();
        assert!(recipes.entries.is_empty());
        assert_eq!(before.extracted_primary_uniform().unwrap(), &uniform);
    }

    #[test]
    fn pending_material_selection_keeps_its_texture_after_rebinding() {
        let mut textures = slotmap::SlotMap::<TextureHandle, ()>::with_key();
        let old = textures.insert(());
        let new = textures.insert(());
        let storage = AssetStorage::<MaterialHandle, Material>::new();
        let handle = storage.add(PhysicalMaterial::new(glam::Vec4::ONE).with_map(old));
        let selected = select(&storage, std::iter::once(handle));
        let mut recipes = ExtractedMaterialRecipes::default();
        recipes.select(&selected).unwrap();
        let pending = Arc::clone(&recipes.entries);
        storage
            .get(handle)
            .unwrap()
            .as_physical()
            .unwrap()
            .set_map(Some(new));
        recipes.select(&selected).unwrap();
        assert_eq!(
            pending[&handle].recipe.topology_sources(),
            &[TextureSource::Asset(old)]
        );
        assert_eq!(
            recipes.entries[&handle].recipe.topology_sources(),
            &[TextureSource::Asset(new)]
        );
    }

    #[test]
    fn texture_selection_retains_old_pixels_across_image_updates_and_rebinds() {
        use myth_resources::image::{ImageDimension, PixelFormat};

        let assets = AssetServer::new();
        let image = assets.images.add(Image::new_dynamic(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            vec![1, 2, 3, 255],
        ));
        let alternate_image = assets.images.add(Image::new_dynamic(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            vec![7, 8, 9, 255],
        ));
        let texture = assets.textures.add(Texture::new_2d(None, image));
        let alternate = assets.textures.add(Texture::new_2d(None, alternate_image));
        let material = assets
            .materials
            .add(PhysicalMaterial::new(glam::Vec4::ONE).with_map(texture));
        let selected = select(&assets.materials, std::iter::once(material));
        let mut recipes = ExtractedMaterialRecipes::default();
        let mut cache = RetainedTextureSelection::default();
        let epochs = || {
            [
                assets.textures.global_version(),
                assets.images.global_version(),
            ]
        };

        recipes.select(&selected).unwrap();
        let (first, first_images) = cache.select_recipes(&assets, &recipes, None, epochs());
        assets
            .images
            .update_dynamic_data(image, &[4, 5, 6, 255])
            .unwrap();
        let (_, updated_images) = cache.select_recipes(&assets, &recipes, None, epochs());
        assets
            .materials
            .get(material)
            .unwrap()
            .as_physical()
            .unwrap()
            .set_map(Some(alternate));
        recipes.select(&selected).unwrap();
        let (rebound, rebound_images) = cache.select_recipes(&assets, &recipes, None, epochs());

        let bytes = |images: &ExtractedImages, handle| {
            images[&handle]
                .loaded()
                .unwrap()
                .asset()
                .data()
                .unwrap()
                .to_vec()
        };
        assert_eq!(bytes(&first_images, image), [1, 2, 3, 255]);
        assert_eq!(bytes(&updated_images, image), [4, 5, 6, 255]);
        assert_eq!(bytes(&rebound_images, alternate_image), [7, 8, 9, 255]);
        assert!(first.contains_key(&texture) && !first.contains_key(&alternate));
        assert!(rebound.contains_key(&alternate) && !rebound.contains_key(&texture));
    }

    #[test]
    fn warm_material_selection_rejects_a_busy_writer_and_recovers() {
        let storage = AssetStorage::<MaterialHandle, Material>::new();
        let handle = storage.add(UnlitMaterial::new(glam::Vec4::ONE));
        let selected = select(&storage, std::iter::once(handle));
        let material = storage.get(handle).unwrap();
        let mut recipes = ExtractedMaterialRecipes::default();
        recipes.select(&selected).unwrap();

        let writer = material.publication_gate().write();
        assert!(recipes.select(&selected).is_err());
        drop(writer);
        recipes.select(&selected).unwrap();
        assert_eq!(recipes.captures(), 2);
        recipes.select(&selected).unwrap();
        assert_eq!(recipes.captures(), 2);
    }

    #[test]
    fn authored_views_share_their_frozen_images_on_a_warm_selection() {
        use myth_resources::image::{ImageDimension, PixelFormat};

        let assets = AssetServer::new();
        let image = assets.images.add(Image::new_dynamic(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            vec![1, 2, 3, 255],
        ));
        let texture = assets.textures.add(Texture::new_2d(None, image));
        let epochs = [
            assets.textures.global_version(),
            assets.images.global_version(),
        ];
        let first = Arc::<[_]>::from([texture]);
        let second = Arc::<[_]>::from([texture]);
        let mut cache = RetainedTextureSelection::default();
        let (descriptors, pixels) = cache.select(
            &assets,
            MaterialTextureTopology::Authored(Arc::clone(&first)),
            std::iter::once(texture),
            None,
            epochs,
        );
        for handles in [first, second] {
            let (warm_descriptors, warm_pixels) = cache.select(
                &assets,
                MaterialTextureTopology::Authored(handles),
                std::iter::from_fn(|| panic!("warm view revisited material texture handles")),
                None,
                epochs,
            );
            assert!(Arc::ptr_eq(&descriptors, &warm_descriptors));
            assert!(Arc::ptr_eq(&pixels, &warm_pixels));
        }
    }

    #[test]
    fn retained_texture_selection_tracks_the_lut_without_storage_edits() {
        let assets = AssetServer::new();
        let first = assets.textures.reserve();
        let second = assets.textures.reserve();
        let epochs = [
            assets.textures.global_version(),
            assets.images.global_version(),
        ];
        let recipes = ExtractedMaterialRecipes::default();
        let mut cache = RetainedTextureSelection::default();
        let (a, _) = cache.select_recipes(&assets, &recipes, Some(first), epochs);
        let (reused, _) = cache.select_recipes(&assets, &recipes, Some(first), epochs);
        assert!(Arc::ptr_eq(&a, &reused));
        let (b, _) = cache.select_recipes(&assets, &recipes, Some(second), epochs);
        let (cleared, _) = cache.select_recipes(&assets, &recipes, None, epochs);
        assert!(a.contains_key(&first) && !a.contains_key(&second));
        assert!(b.contains_key(&second) && !b.contains_key(&first));
        assert!(cleared.is_empty());
    }
}
