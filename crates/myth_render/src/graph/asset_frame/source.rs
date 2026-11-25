//! Asset generations consumed by the ordinary graph after extracting a view.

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
use crate::graph::extracted::MaterialClassification;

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

    fn select(&mut self, materials: &Selection<MaterialHandle, Material>) -> Result<(), String> {
        self.shared_refreshes = 0;
        self.rebuilt_recipes = 0;
        if self.entries.keys().any(|h| !materials.contains_key(h)) {
            self.topology_revision += 1;
            Arc::make_mut(&mut self.entries).retain(|h, _| materials.contains_key(h));
        }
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
            let mut topology = Vec::new();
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
            let mut recipe = PlannedMaterialRecipe::new();
            recipe
                .capture(
                    material,
                    generation.pipeline_version,
                    &topology,
                    None,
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
    geometries: Selection<GeometryHandle, Geometry>,
    materials: Selection<MaterialHandle, Material>,
    textures: Arc<Selection<TextureHandle, Texture>>,
    images: Arc<ExtractedImages>,
    recipes: MaterialRecipes,
}

#[derive(Default)]
struct SceneAssetRequirements {
    geometries: FxHashMap<GeometryHandle, (u32, u64)>,
    materials: FxHashMap<MaterialHandle, (u32, u64, u64)>,
}

impl SceneAssetRequirements {
    fn collect<'a>(items: impl Iterator<Item = &'a ExtractedRenderItem>) -> Result<Self, String> {
        let mut result = Self::default();
        for item in items {
            if item
                .material_classification
                .contains(MaterialClassification::USES_TRANSMISSION)
            {
                return Err("material transmission requires a live view".into());
            }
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
        }
        Ok(result)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(crate) struct RetainedSceneAssets {
    required: Option<(u64, SceneAssetRequirements)>,
    textures: RetainedTextureSelection,
}

#[derive(Default)]
struct RetainedTextureSelection {
    namespace: Option<AssetServer>,
    selected: Option<TextureSelection>,
}

struct TextureSelection {
    topology_revision: u64,
    view_texture: Option<TextureHandle>,
    epochs: [u64; 2],
    textures: Arc<Selection<TextureHandle, Texture>>,
    images: Arc<ExtractedImages>,
}

impl RetainedTextureSelection {
    fn select(
        &mut self,
        source: &AssetServer,
        recipes: &ExtractedMaterialRecipes,
        view_texture: Option<TextureHandle>,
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

        let prior = self.selected.as_ref();
        let same_textures = prior.filter(|previous| {
            previous.topology_revision == recipes.topology_revision
                && previous.view_texture == view_texture
                && previous.epochs[0] == epochs[0]
        });
        let textures = same_textures.map_or_else(
            || Arc::new(select_view_textures(source, recipes, view_texture)),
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
            topology_revision: recipes.topology_revision,
            view_texture,
            epochs,
            textures: Arc::clone(&textures),
            images: Arc::clone(&images),
        });
        (textures, images)
    }
}

impl ExtractedAssets {
    pub(crate) fn capture(
        source: &AssetServer,
        items: &[ExtractedRenderItem],
        companions: &[ExtractedRenderItem],
        view_texture: Option<TextureHandle>,
        recipes: &mut ExtractedMaterialRecipes,
        batch: Option<&mut ExtractedAssetBatch>,
    ) -> Result<Self, String> {
        let required = SceneAssetRequirements::collect(items.iter().chain(companions))?;
        Self::capture_required(source, &[&required], recipes, view_texture, batch, None)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn capture_retained(
        source: &AssetServer,
        items: &[ExtractedRenderItem],
        companions: &[ExtractedRenderItem],
        view_texture: Option<TextureHandle>,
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
        }
        let ordinary = &cached
            .required
            .as_ref()
            .expect("mesh dependencies captured")
            .1;
        if companions.is_empty() {
            Self::capture_required(
                source,
                &[ordinary],
                recipes,
                view_texture,
                None,
                Some(&mut cached.textures),
            )
        } else {
            let companions = SceneAssetRequirements::collect(companions.iter())?;
            Self::capture_required(
                source,
                &[ordinary, &companions],
                recipes,
                view_texture,
                None,
                Some(&mut cached.textures),
            )
        }
    }

    fn capture_required(
        source: &AssetServer,
        required: &[&SceneAssetRequirements],
        recipes: &mut ExtractedMaterialRecipes,
        view_texture: Option<TextureHandle>,
        mut batch: Option<&mut ExtractedAssetBatch>,
        retained_textures: Option<&mut RetainedTextureSelection>,
    ) -> Result<Self, String> {
        let epochs = || {
            [
                source.geometries.global_version(),
                source.materials.global_version(),
                source.textures.global_version(),
                source.images.global_version(),
            ]
        };
        let before = epochs();
        let geometries = select(
            &source.geometries,
            required
                .iter()
                .flat_map(|set| set.geometries.keys().copied()),
        );
        let materials = select(
            &source.materials,
            required
                .iter()
                .flat_map(|set| set.materials.keys().copied()),
        );
        for geometry in geometries.values() {
            let geometry = geometry
                .loaded()
                .ok_or("geometry is unavailable during extraction")?
                .asset();
            if geometry.has_morph_targets()
                || geometry.attributes().values().any(|a| a.data.is_none())
                || geometry.index_attribute().is_some_and(|a| a.data.is_none())
            {
                return Err(
                    "extracted meshes require CPU-backed geometry without morph targets".into(),
                );
            }
        }

        recipes.select(&materials)?;
        for set in required {
            for (&handle, &expected) in &set.geometries {
                if stamp(&geometries[&handle]) != Some(expected) {
                    return Err("mesh geometry changed since scene extraction".into());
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
            retained.select(source, recipes, view_texture, [before[2], before[3]])
        } else {
            let textures = select_view_textures(source, recipes, view_texture);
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

fn select_view_textures(
    source: &AssetServer,
    recipes: &ExtractedMaterialRecipes,
    view_texture: Option<TextureHandle>,
) -> Selection<TextureHandle, Texture> {
    select(
        &source.textures,
        recipes
            .entries
            .values()
            .flat_map(|entry| entry.recipe.topology_sources())
            .filter_map(|source| match source {
                TextureSource::Asset(handle) => Some(*handle),
                _ => None,
            })
            .chain(view_texture),
    )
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

#[derive(Clone, Copy)]
pub(crate) enum RenderAssetSource<'a> {
    Live(&'a AssetServer),
    Extracted(&'a ExtractedAssets),
}

impl<'a> From<&'a AssetServer> for RenderAssetSource<'a> {
    fn from(server: &'a AssetServer) -> Self {
        Self::Live(server)
    }
}

impl<'a> RenderAssetSource<'a> {
    pub(crate) fn recipe(self, handle: MaterialHandle) -> Option<&'a PlannedMaterialRecipe> {
        match self {
            Self::Live(_) => None,
            Self::Extracted(frame) => frame.recipes.get(&handle).map(|entry| &entry.recipe),
        }
    }
    pub(crate) fn is_extracted(self) -> bool {
        matches!(self, Self::Extracted(_))
    }
    pub(crate) fn geometries(self) -> AssetRead<'a, GeometryHandle, Geometry> {
        match self {
            Self::Live(s) => AssetRead::Live(&s.geometries),
            Self::Extracted(s) => AssetRead::Selection(&s.geometries),
        }
    }
    pub(crate) fn materials(self) -> AssetRead<'a, MaterialHandle, Material> {
        match self {
            Self::Live(s) => AssetRead::Live(&s.materials),
            Self::Extracted(s) => AssetRead::Selection(&s.materials),
        }
    }
    pub(crate) fn textures(self) -> AssetRead<'a, TextureHandle, Texture> {
        match self {
            Self::Live(s) => AssetRead::Live(&s.textures),
            Self::Extracted(s) => AssetRead::Selection(&s.textures),
        }
    }
    pub(crate) fn images(self) -> AssetRead<'a, ImageHandle, Image> {
        match self {
            Self::Live(s) => AssetRead::Live(&s.images),
            Self::Extracted(s) => AssetRead::Selection(&s.images),
        }
    }
}

pub(crate) enum AssetRead<'a, H: Key, T> {
    Live(&'a AssetStorage<H, T>),
    Selection(&'a Selection<H, T>),
}

impl<H: Key, T> AssetRead<'_, H, T> {
    pub(crate) fn snapshot_batched(&self, handles: &[H], out: &mut Vec<AssetSnapshot<H, T>>) {
        match self {
            Self::Live(s) => s.snapshot_batched(handles, out),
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
            Self::Live(s) => s.global_version(),
            Self::Selection(_) => 0,
        }
    }
    pub(crate) fn revalidate_batched(&self, items: &[AssetSnapshot<H, T>], out: &mut Vec<bool>) {
        match self {
            Self::Live(s) => s.revalidate_batched(items, out),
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
        let (first, first_images) = cache.select(&assets, &recipes, None, epochs());
        assets
            .images
            .update_dynamic_data(image, &[4, 5, 6, 255])
            .unwrap();
        let (_, updated_images) = cache.select(&assets, &recipes, None, epochs());
        assets
            .materials
            .get(material)
            .unwrap()
            .as_physical()
            .unwrap()
            .set_map(Some(alternate));
        recipes.select(&selected).unwrap();
        let (rebound, rebound_images) = cache.select(&assets, &recipes, None, epochs());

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
        let (a, _) = cache.select(&assets, &recipes, Some(first), epochs);
        let (reused, _) = cache.select(&assets, &recipes, Some(first), epochs);
        assert!(Arc::ptr_eq(&a, &reused));
        let (b, _) = cache.select(&assets, &recipes, Some(second), epochs);
        let (cleared, _) = cache.select(&assets, &recipes, None, epochs);
        assert!(a.contains_key(&first) && !a.contains_key(&second));
        assert!(b.contains_key(&second) && !b.contains_key(&first));
        assert!(cleared.is_empty());
    }
}
