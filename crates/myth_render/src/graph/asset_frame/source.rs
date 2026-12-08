//! Asset generations consumed by the ordinary graph after extracting a view.

mod ready;
mod registrations;
use registrations::Registrations;

use myth_assets::{
    AssetServer, AssetSnapshot, GeometryHandle, ImageHandle, MaterialHandle, TextureHandle,
    storage::AssetStorage,
};
use myth_resources::{
    Geometry, Image, Material, SharedBuffer, SharedBufferSnapshot, Texture,
    buffer::BufferRef,
    material::{MaterialType, RenderableMaterialTrait},
    texture::TextureSource,
};
use myth_scene::SkeletonKey;
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::Key;
use smallvec::SmallVec;
use std::sync::Arc;

use super::ExtractedRenderItem;
use crate::core::gpu::PlannedMaterialRecipe;

type Selection<H, T> = FxHashMap<H, AssetSnapshot<H, T>>;
type ExtractedImages = Selection<ImageHandle, Image>;
type StorageIds = SmallVec<[u64; 2]>;
type FrameStorage = FxHashMap<StorageIds, SmallVec<[SharedBufferSnapshot; 2]>>;

#[derive(Default)]
struct ExtractedBufferGenerations {
    uniforms: FxHashMap<u64, BufferRef>,
    shared: FxHashMap<u64, SharedBufferSnapshot>,
}

impl ExtractedBufferGenerations {
    fn retain(&mut self, recipe: &PlannedMaterialRecipe) -> Result<(), String> {
        // A batch permits reordered submission. A shared GPU buffer must not
        // be overwritten by an earlier submission at a different generation.
        let uniform = recipe
            .primary_uniform()
            .ok_or("extracted material has no primary uniform")?;
        let previous = self
            .uniforms
            .entry(uniform.id)
            .or_insert_with(|| uniform.clone());
        if previous != uniform {
            return Err("conflicting material uniform generations in extracted views".into());
        }
        for snapshot in recipe.captured_storage() {
            self.retain_storage(snapshot)?;
        }
        Ok(())
    }

    fn retain_storage(&mut self, snapshot: &SharedBufferSnapshot) -> Result<(), String> {
        let previous = self
            .shared
            .entry(snapshot.buffer().id)
            .or_insert_with(|| snapshot.clone());
        if !previous.same_snapshot(snapshot) {
            return Err("conflicting shared storage generations in extracted views".into());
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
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
    static_surface: Option<myth_resources::material::CanonicalMaterialBindingStamp>,
    generation: MaterialGeneration,
    recipe: PlannedMaterialRecipe,
    storage_ids: StorageIds,
    portable_custom: bool,
}

impl ExtractedMaterial {
    fn portable_uniform(&self) -> Option<&BufferRef> {
        self.recipe
            .primary_uniform()
            .filter(|_| self.portable_custom)
    }
}

type MaterialRecipes = Arc<FxHashMap<MaterialHandle, Arc<ExtractedMaterial>>>;

/// A unique buffer id can have only one complete descriptor in a publication.
/// Track the selected multiset so changing one recipe need not revisit all others.
#[derive(Default)]
struct MaterialUniforms {
    users_by_id: FxHashMap<u64, usize>,
    users_by_descriptor: FxHashMap<BufferRef, usize>,
}

impl MaterialUniforms {
    fn replace(&mut self, old: Option<&BufferRef>, new: Option<&BufferRef>) {
        fn replace_key<K: Clone + Eq + std::hash::Hash>(
            users: &mut FxHashMap<K, usize>,
            old: Option<&K>,
            new: Option<&K>,
        ) {
            if old == new {
                return;
            }
            if let Some(old) = old {
                let count = users.get_mut(old).expect("registered material uniform");
                *count -= 1;
                if *count == 0 {
                    users.remove(old);
                }
            }
            if let Some(new) = new {
                *users.entry(new.clone()).or_default() += 1;
            }
        }
        replace_key(
            &mut self.users_by_id,
            old.map(|uniform| &uniform.id),
            new.map(|uniform| &uniform.id),
        );
        replace_key(&mut self.users_by_descriptor, old, new);
    }

    fn validate(&self) -> Result<(), String> {
        // Every descriptor has exactly one id. Equal cardinalities prove that
        // all aliases agree after the entire selection has been updated.
        if self.users_by_id.len() != self.users_by_descriptor.len() {
            return Err("conflicting material uniform generations in extracted views".into());
        }
        Ok(())
    }
}

/// Texture selection depends on the union of material bindings. Adding another
/// draw that uses an already-selected texture keeps the frozen selection valid.
#[derive(Default)]
struct MaterialTextures {
    users: FxHashMap<TextureHandle, usize>,
    revision: u64,
}

impl MaterialTextures {
    fn replace(&mut self, old: &[TextureSource], new: &[TextureSource]) {
        if old == new {
            return;
        }
        // Add first so a texture that moved between binding slots stays selected.
        for source in new {
            if let TextureSource::Asset(handle) = source {
                let count = self.users.entry(*handle).or_default();
                if *count == 0 {
                    self.revision += 1;
                }
                *count += 1;
            }
        }
        for source in old {
            if let TextureSource::Asset(handle) = source {
                let count = self
                    .users
                    .get_mut(handle)
                    .expect("registered material texture");
                *count -= 1;
                if *count == 0 {
                    self.users.remove(handle);
                    self.revision += 1;
                }
            }
        }
    }
}

/// Only the extractor holds live owners. A detached view gets immutable
/// generations grouped in the binding order expected by its material recipes.
#[derive(Default)]
struct MaterialStorageSources {
    groups: FxHashMap<StorageIds, (usize, SmallVec<[SharedBuffer; 2]>)>,
}

impl MaterialStorageSources {
    fn remove(&mut self, ids: &StorageIds) {
        if let Some((users, _)) = self.groups.get_mut(ids) {
            *users -= 1;
            if *users == 0 {
                self.groups.remove(ids);
            }
        }
    }

    fn insert(&mut self, ids: &StorageIds, owners: &[&SharedBuffer]) {
        if !ids.is_empty() {
            self.groups
                .entry(ids.clone())
                .or_insert_with(|| (0, owners.iter().map(|owner| (*owner).clone()).collect()))
                .0 += 1;
        }
    }

    fn freeze(
        &self,
        batch: &mut ExtractedBufferGenerations,
    ) -> Result<(FrameStorage, u32), String> {
        let mut generations = FxHashMap::default();
        let mut groups = FrameStorage::default();
        for (ids, (_, owners)) in &self.groups {
            let storage = ids
                .iter()
                .zip(owners)
                .map(|(&id, owner)| {
                    generations
                        .entry(id)
                        .or_insert_with(|| owner.snapshot())
                        .clone()
                })
                .collect();
            groups.insert(ids.clone(), storage);
        }
        for snapshot in generations.values() {
            batch.retain_storage(snapshot)?;
        }
        Ok((groups, generations.len() as u32))
    }
}

/// Views sharing a selection retain one table. Replacing a generation while a
/// view is pending shares the unchanged recipes with the previous table.
#[derive(Default)]
pub(crate) struct ExtractedMaterialRecipes {
    entries: MaterialRecipes,
    cursor: myth_resources::asset_changes::AssetChangeCursor,
    uniforms: MaterialUniforms,
    embedded_storage: FxHashSet<MaterialHandle>,
    local_materials: FxHashMap<MaterialHandle, &'static str>,
    externally_polled: FxHashSet<MaterialHandle>,
    pub(crate) examined_recipes: u32,
    pub(crate) registrations_read: u32,
    sources: MaterialStorageSources,
    textures: MaterialTextures,
    pub(crate) shared_refreshes: u32,
    pub(crate) frozen_storage_owners: u32,
    pub(crate) rebuilt_recipes: u32,
    #[cfg(test)]
    captures: usize,
}

impl ExtractedMaterialRecipes {
    #[cfg(test)]
    pub(crate) fn captures(&self) -> usize {
        self.captures
    }

    fn select(&mut self, materials: &Selection<MaterialHandle, Material>) -> Result<(), String> {
        let retired: Vec<_> = self
            .entries
            .keys()
            .filter(|h| !materials.contains_key(h))
            .copied()
            .collect();
        self.remove(&retired);
        let mut topology = Vec::new();
        for (&handle, snapshot) in materials {
            self.select_one(handle, snapshot, &mut topology)?;
        }
        Ok(())
    }

    fn remove(&mut self, retired: &[MaterialHandle]) {
        for handle in retired {
            if let Some(previous) = Arc::make_mut(&mut self.entries).remove(handle) {
                self.sources.remove(&previous.storage_ids);
                self.externally_polled.remove(handle);
                self.uniforms.replace(previous.portable_uniform(), None);
                self.embedded_storage.remove(handle);
                self.local_materials.remove(handle);
                self.textures
                    .replace(previous.recipe.topology_sources(), &[]);
            }
        }
    }

    fn select_one(
        &mut self,
        handle: MaterialHandle,
        snapshot: &AssetSnapshot<MaterialHandle, Material>,
        topology: &mut Vec<TextureSource>,
    ) -> Result<(), String> {
        self.examined_recipes += 1;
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
        if cached.is_some_and(|entry| !custom || !entry.storage_ids.is_empty()) {
            return Ok(());
        }
        let publication = material
            .try_read_publication()
            .ok_or("material is being edited during extraction")?;
        if publication.revision() != revision {
            return Err("material content changed during extraction".into());
        }
        let mut local_reason = (custom && !material.data.supports_extracted_rendering())
            .then_some("custom material requires an explicit extraction publication contract");
        let sources = material.data.shared_storage_sources();
        let storage = sources
            .as_ref()
            .map(myth_resources::material::SharedStorageMaterialSources::snapshot)
            .or_else(|| material.data.shared_storage_binding_snapshot());
        if cached.is_some_and(|entry| entry.recipe.matches_extracted_storage(storage.as_ref())) {
            return Ok(());
        }
        if let Some(storage) = storage.as_ref()
            && let Some(cached) = Arc::get_mut(&mut self.entries)
                .and_then(|entries| entries.get_mut(&handle))
                .and_then(Arc::get_mut)
            && cached.generation == generation
            && cached.recipe.refresh_extracted_storage(storage)
        {
            self.shared_refreshes += 1;
            return Ok(());
        }
        topology.clear();
        material
            .data
            .visit_textures(&mut |source| topology.push(*source));
        if topology
            .iter()
            .any(|source| matches!(source, TextureSource::Attachment(_, _)))
        {
            local_reason = Some("material reads an attachment owned by another view");
        }
        let static_surface = crate::graph::passes::taa_stability::static_surface_stamp(material);
        let previous = self
            .entries
            .get(&handle)
            .filter(|entry| entry.generation.same_pipeline(generation));
        let revised = previous.and_then(|entry| {
            let same_owners = match (&sources, &storage) {
                (Some(_), Some(snapshot)) => entry
                    .storage_ids
                    .iter()
                    .copied()
                    .eq(snapshot.storage.iter().map(|buffer| buffer.buffer().id)),
                (None, None) => entry.storage_ids.is_empty(),
                _ => false,
            };
            if !same_owners || self.local_materials.contains_key(&handle) {
                return None;
            }
            entry
                .recipe
                .with_updated_uniform(material, topology, storage.as_ref())
        });
        drop(publication);
        let built_layout = revised.is_none();
        let mut recipe = if let Some(recipe) = revised {
            recipe
        } else {
            let pipeline = previous.map(|entry| Arc::clone(entry.recipe.pipeline_snapshot()));
            let mut recipe = PlannedMaterialRecipe::new();
            recipe
                .capture(
                    material,
                    generation.pipeline_version,
                    topology,
                    pipeline,
                    None,
                    None,
                )
                .map_err(|err| format!("material changed during extraction: {err:?}"))?;
            recipe
        };
        if custom && !recipe.matches_extracted_storage(storage.as_ref()) {
            local_reason.get_or_insert(
                "custom material shared storage changed or disagrees with its bindings",
            );
        }
        // capture takes its own read guard. A uniform-only edit between
        // the two reads must not associate these bytes with the old key.
        if material.publication_gate().idle_revision() != Some(generation.publication_revision) {
            return Err("material content changed during extraction".into());
        }
        self.textures.replace(
            self.entries
                .get(&handle)
                .map_or(&[], |old| old.recipe.topology_sources()),
            recipe.topology_sources(),
        );
        let mut storage_ids = StorageIds::new();
        if sources.is_some() && !recipe.captured_storage().is_empty() {
            storage_ids.extend(recipe.captured_storage().iter().map(|s| s.buffer().id));
            recipe.detach_storage();
        }
        if custom && let Err(reason) = recipe.extracted_primary_uniform() {
            local_reason.get_or_insert(reason);
        }
        if let Some(reason) = local_reason {
            self.local_materials.insert(handle, reason);
        } else {
            self.local_materials.remove(&handle);
        }
        let portable_custom = custom && local_reason.is_none();
        if portable_custom && !recipe.captured_storage().is_empty() {
            self.embedded_storage.insert(handle);
        } else {
            self.embedded_storage.remove(&handle);
        }
        let publication_tracks_bindings =
            portable_custom && storage.is_none() && recipe.has_canonical_uniform_and_textures();
        if custom && storage_ids.is_empty() && !publication_tracks_bindings {
            self.externally_polled.insert(handle);
        } else {
            self.externally_polled.remove(&handle);
        }
        let previous = self.entries.get(&handle);
        if previous.is_none_or(|entry| entry.storage_ids != storage_ids) {
            if let Some(entry) = previous {
                self.sources.remove(&entry.storage_ids);
            }
            if let Some(sources) = sources {
                self.sources.insert(&storage_ids, &sources.storage);
            }
        }
        self.uniforms.replace(
            previous.and_then(|entry| entry.portable_uniform()),
            recipe.primary_uniform().filter(|_| portable_custom),
        );
        Arc::make_mut(&mut self.entries).insert(
            handle,
            Arc::new(ExtractedMaterial {
                static_surface,
                generation,
                recipe,
                storage_ids,
                portable_custom,
            }),
        );
        self.rebuilt_recipes += u32::from(built_layout);
        #[cfg(test)]
        {
            self.captures += 1;
        }
        Ok(())
    }
}

/// The original storage stamps identify GPU cache entries. Immutable CPU
/// allocations are retained, while mutable pixels and uniform data are read
/// during extraction. No asset handles are allocated by the renderer.
#[derive(Clone)]
pub(crate) struct ExtractedAssets {
    pub(crate) static_mesh_signature: std::sync::OnceLock<Option<u64>>,
    local_reason: Option<&'static str>,
    geometries: Arc<Selection<GeometryHandle, Geometry>>,
    materials: Arc<Selection<MaterialHandle, Material>>,
    textures: Arc<Selection<TextureHandle, Texture>>,
    images: Arc<ExtractedImages>,
    recipes: MaterialRecipes,
    storage: FrameStorage,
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

#[derive(Default)]
pub(crate) struct RetainedSceneAssets {
    required_shape: Option<u64>,
    required: SceneAssetRequirements,
    skeletons: FxHashSet<SkeletonKey>,
    selected: SceneAssetSelection,
}

impl RetainedSceneAssets {
    pub(crate) fn skeletons(&self) -> &FxHashSet<SkeletonKey> {
        &self.skeletons
    }
}

#[derive(Default)]
struct SceneAssetSelection {
    local_geometries: FxHashMap<GeometryHandle, &'static str>,
    geometries: Registrations<GeometryHandle, Geometry>,
    materials: Registrations<MaterialHandle, Material>,
    textures: RetainedTextureSelection,
    complete_shape: Option<u64>,
}

#[derive(Default)]
struct RetainedTextureSelection {
    namespace: Option<AssetServer>,
    selected: Option<TextureSelection>,
}

struct TextureSelection {
    topology: u64,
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
            recipes.textures.revision,
            recipes.textures.users.keys().copied(),
            view_textures,
            epochs,
        )
    }

    fn select(
        &mut self,
        source: &AssetServer,
        topology: u64,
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
            previous.topology == topology
                && previous.view_textures == view_textures
                && previous.epochs[0] == epochs[0]
        });
        let textures = same_textures.map_or_else(
            || {
                Arc::new(select(
                    &source.textures,
                    material_textures.chain(view_textures.iter().copied()),
                ))
            },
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
    pub(crate) fn hash_static_surface(
        &self,
        handle: MaterialHandle,
        hash: &mut impl std::hash::Hasher,
    ) -> Option<&[TextureSource]> {
        use std::hash::Hash;
        let entry = self.recipes.get(&handle)?;
        let textures = entry.recipe.topology_sources();
        (handle, entry.generation, entry.static_surface?, textures).hash(hash);
        Some(textures)
    }

    pub(crate) fn static_image(&self, handle: ImageHandle) -> bool {
        self.images
            .get(&handle)
            .and_then(AssetSnapshot::loaded)
            .is_some_and(|image| !image.is_frozen_copy())
    }

    pub(crate) fn require_portable(&self) -> Result<(), String> {
        self.local_reason
            .map_or(Ok(()), |reason| Err(reason.into()))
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
    ) -> Result<Self, String> {
        let required = SceneAssetRequirements::collect(items.iter())?;
        let selected = Self::capture_required(
            source,
            (&required, items),
            additional_draws,
            recipes,
            view_textures,
            None,
        )?;
        selected.require_portable()?;
        Ok(selected)
    }

    pub(crate) fn capture_retained(
        source: &AssetServer,
        items: &[ExtractedRenderItem],
        additional_draws: &[&[ExtractedRenderItem]],
        view_textures: impl IntoIterator<Item = TextureHandle>,
        recipes: &mut ExtractedMaterialRecipes,
        cached: &mut RetainedSceneAssets,
        asset_shape: u64,
    ) -> Result<Self, String> {
        if cached.required_shape != Some(asset_shape) {
            let mut skeletons = FxHashSet::default();
            cached.required = SceneAssetRequirements::collect(items.iter().inspect(|item| {
                if let Some(key) = item.skeleton {
                    skeletons.insert(key);
                }
            }))?;
            cached.skeletons = skeletons;
            cached.required_shape = Some(asset_shape);
        }
        Self::capture_required(
            source,
            (&cached.required, items),
            additional_draws,
            recipes,
            view_textures,
            Some((&mut cached.selected, asset_shape)),
        )
    }

    fn capture_required(
        source: &AssetServer,
        ordinary: (&SceneAssetRequirements, &[ExtractedRenderItem]),
        additional_draws: &[&[ExtractedRenderItem]],
        recipes: &mut ExtractedMaterialRecipes,
        view_textures: impl IntoIterator<Item = TextureHandle>,
        retained: Option<(&mut SceneAssetSelection, u64)>,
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
        let mut fresh = SceneAssetSelection::default();
        let (cached, shape) = match retained {
            Some((cached, shape)) => (cached, Some(shape)),
            None => (&mut fresh, None),
        };
        let publications = source.materials.publications();
        let mut edits = Vec::new();
        let frontier = publications.changes_since(recipes.cursor, &mut edits);
        let capture_start = frontier.unwrap_or_else(|| publications.cursor());
        // A failed capture may have consumed part of the edit list. On retry
        // reconcile the complete selection before accepting another delta.
        let previous_shape = cached.complete_shape.take();
        let same_shape = shape.is_some() && shape == previous_shape;
        let (geometry_reads, retired_geometry) = cached.geometries.select(
            &source.geometries,
            shape,
            &ordinary.0.geometries,
            additional
                .iter()
                .flat_map(|(set, _)| set.geometries.iter().map(|(&h, &v)| (h, v))),
            |&v| v,
            |_| Ok(()),
            "mesh geometry changed since scene extraction",
        )?;
        for handle in &retired_geometry {
            cached.local_geometries.remove(handle);
        }
        for handle in &geometry_reads {
            let geometry = cached.geometries.entries[handle]
                .loaded()
                .expect("selected geometry");
            if let Err(reason) = certify_geometry(geometry.asset()) {
                cached.local_geometries.insert(*handle, reason);
            } else {
                cached.local_geometries.remove(handle);
            }
        }
        let (material_reads, retired) = cached.materials.select(
            &source.materials,
            shape,
            &ordinary.0.materials,
            additional
                .iter()
                .flat_map(|(set, _)| set.materials.iter().map(|(&h, &(v, id, _))| (h, (v, id)))),
            |&(v, id, _)| (v, id),
            |_| Ok(()),
            "mesh material changed since scene extraction",
        )?;
        let geometries = &cached.geometries.entries;
        let materials = &cached.materials.entries;
        recipes.registrations_read = (geometry_reads.len() + material_reads.len()) as u32;
        recipes.shared_refreshes = 0;
        recipes.rebuilt_recipes = 0;
        recipes.examined_recipes = 0;
        if previous_shape.is_some() && frontier.is_some() {
            recipes.remove(&retired);
            let mut changed = FxHashSet::default();
            changed.extend(edits.iter().copied());
            // Registration reads include added and replaced additional draws.
            changed.extend(material_reads);
            changed.extend(recipes.externally_polled.iter().copied());
            let mut topology = Vec::new();
            for handle in changed {
                if let Some(snapshot) = materials.get(&handle) {
                    recipes.select_one(handle, snapshot, &mut topology)?;
                    if let Some(&(_, _, pipeline)) = ordinary.0.materials.get(&handle)
                        && recipes.entries[&handle].generation.pipeline_version != pipeline
                    {
                        return Err("mesh material changed since scene extraction".into());
                    }
                }
            }
        } else {
            recipes.select(materials)?;
        }
        for (set, items) in required() {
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
        }
        let check_pipelines = |set: &SceneAssetRequirements| {
            set.materials.iter().all(|(h, &(_, _, pipeline))| {
                recipes.entries[h].generation.pipeline_version == pipeline
            })
        };
        if (!same_shape && !check_pipelines(ordinary.0))
            || additional.iter().any(|(set, _)| !check_pipelines(set))
        {
            return Err("mesh material changed since scene extraction".into());
        }

        let (textures, images) = if shape.is_some() {
            cached
                .textures
                .select_recipes(source, recipes, view_textures, [before[2], before[3]])
        } else {
            let textures = select(
                &source.textures,
                recipes.textures.users.keys().copied().chain(view_textures),
            );
            let images =
                select_texture_images(&textures, |handle| source.images.snapshot_image(handle));
            (Arc::new(textures), Arc::new(images))
        };
        let mut buffers = ExtractedBufferGenerations::default();
        let (storage, frozen_owners) = recipes.sources.freeze(&mut buffers)?;
        recipes.frozen_storage_owners = frozen_owners;
        // A concurrent writer only invalidates its selected registrations. A
        // reader that missed history reconciles the complete selection once.
        if publications
            .changes_since(capture_start, &mut edits)
            .is_none()
        {
            edits.extend(recipes.entries.keys().copied());
        }
        for handle in edits {
            if let Some(entry) = recipes.entries.get(&handle) {
                let material = materials[&handle].loaded().unwrap().asset();
                if material.publication_gate().idle_revision()
                    != Some(entry.generation.publication_revision)
                {
                    return Err("material content changed during extraction".into());
                }
            }
        }
        recipes.uniforms.validate()?;
        for handle in &recipes.embedded_storage {
            for snapshot in recipes.entries[handle].recipe.captured_storage() {
                buffers.retain_storage(snapshot)?;
            }
        }
        let after = epochs();
        if (before[0] != after[0] && !still_selected(&source.geometries, geometries))
            || (before[1] != after[1] && !still_selected(&source.materials, materials))
            || (before[2] != after[2] && !still_selected(&source.textures, &textures))
            || (before[3] != after[3] && !still_selected(&source.images, &images))
        {
            return Err("mesh asset storage changed during extraction".into());
        }
        recipes.cursor = capture_start;
        cached.complete_shape = shape;
        Ok(Self {
            static_mesh_signature: std::sync::OnceLock::new(),
            local_reason: cached
                .local_geometries
                .values()
                .chain(recipes.local_materials.values())
                .next()
                .copied(),
            geometries: Arc::clone(geometries),
            materials: Arc::clone(materials),
            textures,
            images,
            recipes: Arc::clone(&recipes.entries),
            storage,
        })
    }
}

fn certify_geometry(geometry: &Geometry) -> Result<(), &'static str> {
    if !cpu_backed_geometry_streams(geometry) {
        return Err(
            "extracted meshes require CPU-backed vertex and index data covering their draw layout",
        );
    }
    if geometry.morph_target_count() != 0 && !cpu_backed_morph_targets(geometry) {
        return Err("extracted morph targets require complete CPU storage data");
    }
    Ok(())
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

#[derive(Clone, Copy)]
pub(crate) enum RenderAssetSource<'a> {
    Live(&'a AssetServer),
    Extracted(&'a ExtractedAssets),
    /// Local graph imports and renderer-produced draws may name assets outside the world.
    Local(&'a ExtractedAssets, &'a AssetServer),
}

impl<'a> From<&'a AssetServer> for RenderAssetSource<'a> {
    fn from(server: &'a AssetServer) -> Self {
        Self::Live(server)
    }
}

impl<'a> RenderAssetSource<'a> {
    fn frame(self) -> Option<&'a ExtractedAssets> {
        match self {
            Self::Live(_) => None,
            Self::Extracted(f) | Self::Local(f, ..) => Some(f),
        }
    }
    fn namespace(self) -> Option<&'a AssetServer> {
        match self {
            Self::Live(s) | Self::Local(_, s) => Some(s),
            Self::Extracted(_) => None,
        }
    }
    pub(crate) fn recipe(
        self,
        handle: MaterialHandle,
    ) -> Option<(&'a PlannedMaterialRecipe, &'a [SharedBufferSnapshot])> {
        let frame = self.frame()?;
        let entry = frame.recipes.get(&handle)?;
        let storage = if entry.storage_ids.is_empty() {
            entry.recipe.captured_storage()
        } else {
            frame.storage[&entry.storage_ids].as_slice()
        };
        Some((&entry.recipe, storage))
    }
    pub(crate) fn geometries(self) -> AssetRead<'a, GeometryHandle, Geometry> {
        AssetRead::new(
            self.namespace().map(|s| s.geometries.as_ref()),
            self.frame().map(|f| f.geometries.as_ref()),
        )
    }
    pub(crate) fn materials(self) -> AssetRead<'a, MaterialHandle, Material> {
        AssetRead::new(
            self.namespace().map(|s| s.materials.as_ref()),
            self.frame().map(|f| f.materials.as_ref()),
        )
    }
    pub(crate) fn textures(self) -> AssetRead<'a, TextureHandle, Texture> {
        AssetRead::new(
            self.namespace().map(|s| s.textures.as_ref()),
            self.frame().map(|f| f.textures.as_ref()),
        )
    }
    pub(crate) fn images(self) -> AssetRead<'a, ImageHandle, Image> {
        AssetRead::new(
            self.namespace().map(|s| s.images.as_ref()),
            self.frame().map(|f| f.images.as_ref()),
        )
    }
}

pub(crate) struct AssetRead<'a, H: Key, T> {
    live: Option<&'a AssetStorage<H, T>>,
    selected: Option<&'a Selection<H, T>>,
}

impl<'a, H: Key, T> AssetRead<'a, H, T> {
    fn new(live: Option<&'a AssetStorage<H, T>>, selected: Option<&'a Selection<H, T>>) -> Self {
        Self { live, selected }
    }
    fn frozen(&self, handle: H) -> Option<&AssetSnapshot<H, T>> {
        self.selected?.get(&handle)
    }
    pub(crate) fn is_selected(&self, handle: H) -> bool {
        self.live.is_none() || self.frozen(handle).is_some()
    }
    pub(crate) fn get_entry_with_identity(&self, handle: H) -> Option<(Arc<T>, u32, u64)> {
        if let Some(selected) = self.frozen(handle) {
            let entry = selected.loaded()?;
            return Some((Arc::clone(entry.asset()), entry.version(), entry.identity()));
        }
        self.live?.get_entry_with_identity(handle)
    }
    pub(crate) fn snapshot_batched(&self, handles: &[H], out: &mut Vec<AssetSnapshot<H, T>>) {
        if self.selected.is_none()
            && let Some(live) = self.live
        {
            return live.snapshot_batched(handles, out);
        }
        out.clear();
        let mut external = Vec::new();
        for group in handles.chunk_by(|a, b| self.is_selected(*a) == self.is_selected(*b)) {
            if self.is_selected(group[0]) {
                out.extend(group.iter().map(|&h| {
                    self.frozen(h)
                        .cloned()
                        .unwrap_or_else(|| AssetSnapshot::unavailable(h))
                }));
            } else if let Some(live) = self.live {
                live.snapshot_batched(group, &mut external);
                out.append(&mut external);
            }
        }
    }
    pub(crate) fn global_version(&self) -> u64 {
        self.live.map_or(0, AssetStorage::global_version)
    }
    pub(crate) fn revalidate_batched(&self, items: &[AssetSnapshot<H, T>], out: &mut Vec<bool>) {
        if self.selected.is_none()
            && let Some(live) = self.live
        {
            return live.revalidate_batched(items, out);
        }
        out.clear();
        let mut external = Vec::new();
        for group in
            items.chunk_by(|a, b| self.is_selected(a.handle()) == self.is_selected(b.handle()))
        {
            if self.is_selected(group[0].handle()) {
                out.extend(group.iter().map(|item| {
                    self.frozen(item.handle())
                        .is_some_and(|f| stamp(f) == stamp(item))
                }));
            } else if let Some(live) = self.live {
                live.revalidate_batched(group, &mut external);
                out.append(&mut external);
            }
        }
    }
    pub(crate) fn revalidate_selected_batched(
        &self,
        items: &[AssetSnapshot<H, T>],
        indices: &[usize],
        out: &mut Vec<bool>,
    ) {
        self.revalidate_selected_batched_at_publish(items, indices, out, |_, _, _| {});
    }
    pub(crate) fn revalidate_selected_batched_at_publish(
        &self,
        items: &[AssetSnapshot<H, T>],
        indices: &[usize],
        out: &mut Vec<bool>,
        mut publish: impl FnMut(usize, &[usize], &[bool]),
    ) {
        if self.selected.is_none()
            && let Some(live) = self.live
        {
            return live.revalidate_selected_batched_at_publish(items, indices, out, publish);
        }
        out.clear();
        let is_frozen = |&i: &usize| {
            items
                .get(i)
                .is_none_or(|item| self.is_selected(item.handle()))
        };
        let mut external = Vec::new();
        for group in indices.chunk_by(|a, b| is_frozen(a) == is_frozen(b)) {
            let start = out.len();
            if is_frozen(&group[0]) {
                out.extend(group.iter().map(|&i| {
                    items.get(i).is_some_and(|item| {
                        self.frozen(item.handle())
                            .is_some_and(|f| stamp(f) == stamp(item))
                    })
                }));
                publish(start, group, &out[start..]);
            } else if let Some(live) = self.live {
                live.revalidate_selected_batched_at_publish(
                    items,
                    group,
                    &mut external,
                    |offset, part, mask| publish(start + offset, part, mask),
                );
                out.append(&mut external);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_resources::{PhysicalMaterial, UnlitMaterial, uniforms::Mat3Uniform};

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
            )
            .and_then(|selection| {
                selection.require_portable()?;
                Ok(selection)
            })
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
    fn retained_view_consumes_material_edits_and_rejects_a_replaced_slot() {
        let assets = AssetServer::new();
        let handle = assets.materials.add(UnlitMaterial::new(glam::Vec4::ONE));
        let (material, version, id) = assets.materials.get_entry_with_identity(handle).unwrap();
        let mut rows = SceneAssetRequirements::default();
        rows.materials
            .insert(handle, (version, id, material.data.version()));
        let mut selected = SceneAssetSelection::default();
        let mut recipes = ExtractedMaterialRecipes::default();
        let mut capture = |rows: &SceneAssetRequirements, shape| {
            ExtractedAssets::capture_required(
                &assets,
                (rows, &[]),
                &[],
                &mut recipes,
                None,
                Some((&mut selected, shape)),
            )
        };
        let first = capture(&rows, 1).unwrap();
        let uniform = |view: &ExtractedAssets| {
            view.recipes[&handle]
                .recipe
                .extracted_primary_uniform()
                .unwrap()
                .clone()
        };
        let prior = uniform(&first);
        // A later extraction receives the committed uniform edit even when the row is unchanged.
        material.as_unlit().unwrap().set_color(glam::Vec4::ZERO);
        let next = capture(&rows, 1).unwrap();
        assert!(uniform(&next).version > prior.version);
        assets
            .materials
            .insert_ready(handle, UnlitMaterial::new(glam::Vec4::ONE));
        assert!(capture(&rows, 1).is_err());
        let requirement = |handle| {
            let (material, version, id) = assets.materials.get_entry_with_identity(handle).unwrap();
            (version, id, material.data.version())
        };
        rows.materials.insert(handle, requirement(handle));
        let replaced = capture(&rows, 2).unwrap();
        // Changing membership while the previous packet is in flight must
        // resolve a newly visible registration and retire the old handle.
        let other = assets.materials.add(UnlitMaterial::new(glam::Vec4::ZERO));
        rows.materials.clear();
        rows.materials.insert(other, requirement(other));
        let different_layout = capture(&rows, 3).unwrap();
        assert_eq!(different_layout.recipes.len(), 1);
        assert!(different_layout.recipes.contains_key(&other));
        assert!(replaced.recipes.contains_key(&handle));
        assert_eq!(uniform(&first), prior);
    }

    #[test]
    fn retained_companion_material_follows_publications_and_preserves_old_packets() {
        use crate::TransparentCompanion;
        use crate::graph::extracted::{ExtractedScene, OwnedRenderScene};
        use myth_assets::SceneExt;
        use myth_resources::material::AlphaMode;

        let assets = AssetServer::new();
        let mut scene = myth_scene::Scene::new();
        let source = scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(glam::Vec4::ONE), &assets);
        let blended = || {
            let material = UnlitMaterial::new(glam::Vec4::ONE);
            material.set_alpha_mode(AlphaMode::Blend);
            material
        };
        let handle = assets.materials.add(blended());
        let requests = [TransparentCompanion {
            source,
            material: handle,
        }];
        let mut producer = ExtractedScene::new();
        let (world, cursor) = OwnedRenderScene::capture_retained(
            &scene.publish_frame(),
            &mut producer,
            &assets,
            0.0,
            None,
        )
        .unwrap();
        let companion_rows = || world.capture_transparent_companions(&assets, &requests);
        let mut retained = RetainedSceneAssets::default();
        let mut recipes = ExtractedMaterialRecipes::default();
        let mut capture = |additional: &[ExtractedRenderItem]| {
            ExtractedAssets::capture_retained(
                &assets,
                producer.render_items.authored(),
                &[additional],
                None,
                &mut recipes,
                &mut retained,
                cursor.asset_shape(),
            )
        };
        let uniform = |packet: &ExtractedAssets| {
            packet.recipes[&handle]
                .recipe
                .extracted_primary_uniform()
                .unwrap()
                .clone()
        };

        let rows = companion_rows();
        let first = capture(&rows).unwrap();
        let original = uniform(&first);
        assert_eq!(uniform(&capture(&rows).unwrap()), original);

        let material = assets.materials.get(handle).unwrap();
        {
            // The declaration has already been read. The asset phase still
            // rejects a writer that starts before it selects the bindings.
            let _writer = material.publication_gate().write();
            assert_eq!(
                capture(&rows).err().as_deref(),
                Some("material is being edited during extraction")
            );
        }
        capture(&rows).unwrap();
        material.as_unlit().unwrap().set_color(glam::Vec4::ZERO);
        let edited = capture(&rows).unwrap();
        assert_ne!(uniform(&edited), original);

        material
            .as_unlit()
            .unwrap()
            .set_alpha_mode(AlphaMode::BlendMask);
        assert_eq!(
            capture(&rows).err().as_deref(),
            Some("mesh material changed since scene extraction")
        );
        let restamped = companion_rows();
        let changed = capture(&restamped).unwrap();
        assert_eq!(
            changed.recipes[&handle]
                .recipe
                .pipeline_snapshot()
                .settings()
                .alpha_mode,
            AlphaMode::BlendMask
        );

        assets.materials.insert_ready(handle, blended());
        assert!(capture(&restamped).is_err());
        let replacement = capture(&companion_rows()).unwrap();
        assert_ne!(uniform(&replacement).id, original.id);
        let retired = capture(&[]).unwrap();
        assert!(!retired.recipes.contains_key(&handle));
        assert_eq!(uniform(&first), original);
        assert_eq!(
            first.recipes[&handle]
                .recipe
                .pipeline_snapshot()
                .settings()
                .alpha_mode,
            AlphaMode::Blend
        );
    }

    #[myth_resources::myth_material(shader = "test/published_recipe", extracted_rendering)]
    struct PublishedRecipeFixture {
        #[uniform]
        intensity: f32,
        #[texture]
        map: TextureSlot,
    }

    #[test]
    fn canonical_custom_recipe_refreshes_from_publications_and_keeps_frozen_bindings() {
        let assets = AssetServer::new();
        let texture = |rgba: [u8; 4]| {
            let image = assets.images.add(Image::new(
                1,
                1,
                1,
                myth_resources::ImageDimension::D2,
                myth_resources::PixelFormat::Rgba8Unorm,
                Some(rgba.to_vec()),
            ));
            assets.textures.add(Texture::new_2d(None, image))
        };
        let original_texture = texture([255, 0, 0, 255]);
        let replacement_texture = texture([0, 255, 0, 255]);
        let material = PublishedRecipeFixture::default().with_map(original_texture);
        let handle = assets.materials.add(Material::new_custom(material));
        let (asset, version, identity) = assets.materials.get_entry_with_identity(handle).unwrap();
        let spec = || {
            let mut rows = SceneAssetRequirements::default();
            rows.materials
                .insert(handle, (version, identity, asset.data.version()));
            rows
        };
        let mut recipes = ExtractedMaterialRecipes::default();
        let mut selected = SceneAssetSelection::default();
        let mut capture = |rows: &SceneAssetRequirements, shape| {
            let assets = ExtractedAssets::capture_required(
                &assets,
                (rows, &[]),
                &[],
                &mut recipes,
                None,
                Some((&mut selected, shape)),
            )
            .unwrap();
            assets.require_portable().unwrap();
            (assets, recipes.examined_recipes)
        };
        let uniform = |frame: &ExtractedAssets| {
            frame.recipes[&handle]
                .recipe
                .extracted_primary_uniform()
                .unwrap()
                .clone()
        };
        let material = asset.as_custom::<PublishedRecipeFixture>().unwrap();
        let initial_rows = spec();
        let (first, _) = capture(&initial_rows, 1);
        let (_, warm_checks) = capture(&initial_rows, 1);
        assert_eq!(warm_checks, 0, "settled canonical material is not polled");

        let initial_uniform = uniform(&first);
        material.set_intensity(0.75);
        let (edited, _) = capture(&initial_rows, 1);
        assert!(uniform(&edited).version > initial_uniform.version);
        assert_eq!(uniform(&first), initial_uniform);
        assert_eq!(capture(&initial_rows, 1).1, 0);

        material.set_map(Some(replacement_texture));
        let (rebound, _) = capture(&spec(), 2);
        assert_eq!(
            rebound.recipes[&handle].recipe.topology_sources(),
            &[TextureSource::Asset(replacement_texture)]
        );
        assert_eq!(
            first.recipes[&handle].recipe.topology_sources(),
            &[TextureSource::Asset(original_texture)]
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
        let initial_layouts = recipes.rebuilt_recipes;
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
        assert_eq!(recipes.rebuilt_recipes, initial_layouts);

        unlit.set_alpha_mode(AlphaMode::Blend);
        recipes.select(&selected).unwrap();
        assert_eq!(recipes.rebuilt_recipes, initial_layouts + 1);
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
        let companion = assets
            .materials
            .add(PhysicalMaterial::new(glam::Vec4::ONE).with_map(texture));
        let both = select(&assets.materials, [material, companion].into_iter());
        recipes.select(&both).unwrap();
        let (shared, shared_images) = cache.select_recipes(&assets, &recipes, None, epochs());
        assert!(Arc::ptr_eq(&first, &shared) && Arc::ptr_eq(&first_images, &shared_images));
        recipes.select(&selected).unwrap();
        let (remaining, _) = cache.select_recipes(&assets, &recipes, None, epochs());
        assert!(Arc::ptr_eq(&first, &remaining));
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
