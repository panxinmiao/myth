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
    #[cfg(test)]
    captures: usize,
}

impl ExtractedMaterialRecipes {
    #[cfg(test)]
    pub(crate) fn captures(&self) -> usize {
        self.captures
    }

    fn select(&mut self, materials: &Selection<MaterialHandle, Material>) -> Result<(), String> {
        if self.entries.keys().any(|h| !materials.contains_key(h)) {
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
            Arc::make_mut(&mut self.entries)
                .insert(handle, Arc::new(ExtractedMaterial { generation, recipe }));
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
    textures: Selection<TextureHandle, Texture>,
    images: ExtractedImages,
    recipes: MaterialRecipes,
}

impl ExtractedAssets {
    pub(crate) fn capture(
        source: &AssetServer,
        items: &[ExtractedRenderItem],
        companions: &[ExtractedRenderItem],
        recipes: &mut ExtractedMaterialRecipes,
        mut batch: Option<&mut ExtractedAssetBatch>,
    ) -> Result<Self, String> {
        let epochs = || {
            [
                source.geometries.global_version(),
                source.materials.global_version(),
                source.textures.global_version(),
                source.images.global_version(),
            ]
        };
        let all_items = || items.iter().chain(companions);
        if all_items().any(|item| {
            item.material_classification
                .contains(MaterialClassification::USES_TRANSMISSION)
        }) {
            return Err("material transmission requires a live view".into());
        }
        let before = epochs();
        let geometries = select(&source.geometries, all_items().map(|item| item.geometry));
        let materials = select(&source.materials, all_items().map(|item| item.material));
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
        for item in all_items() {
            if stamp(&geometries[&item.geometry])
                != Some((item.geometry_asset_version, item.geometry_asset_identity))
                || stamp(&materials[&item.material])
                    != Some((item.material_asset_version, item.material_asset_identity))
                || recipes.entries[&item.material].generation.pipeline_version
                    != item.material_version
            {
                return Err("mesh asset changed since scene extraction".into());
            }
        }

        let textures = select(
            &source.textures,
            recipes
                .entries
                .values()
                .flat_map(|entry| entry.recipe.topology_sources())
                .filter_map(|s| match s {
                    TextureSource::Asset(h) => Some(*h),
                    _ => None,
                }),
        );
        let mut images = FxHashMap::default();
        for texture in textures.values().filter_map(|s| s.loaded()) {
            let handle = texture.asset().image;
            images.entry(handle).or_insert_with(|| {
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
        }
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
}
