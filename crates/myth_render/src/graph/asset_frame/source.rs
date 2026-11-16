//! Asset generations consumed by the ordinary graph after extracting a view.

use myth_assets::{
    AssetServer, AssetSnapshot, GeometryHandle, ImageHandle, MaterialHandle, TextureHandle,
    storage::AssetStorage,
};
use myth_resources::{
    Geometry, Image, Material, Texture,
    material::{MaterialType, RenderableMaterialTrait},
    texture::TextureSource,
};
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::Key;

use super::ExtractedRenderItem;
use crate::core::gpu::PlannedMaterialRecipe;

type Selection<H, T> = FxHashMap<H, AssetSnapshot<H, T>>;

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

/// The original storage stamps identify GPU cache entries. Immutable CPU
/// allocations are retained, while mutable pixels and uniform data are read
/// during extraction. No asset handles are allocated by the renderer.
pub(crate) struct ExtractedAssets {
    geometries: Selection<GeometryHandle, Geometry>,
    materials: Selection<MaterialHandle, Material>,
    textures: Selection<TextureHandle, Texture>,
    images: Selection<ImageHandle, Image>,
    recipes: FxHashMap<MaterialHandle, PlannedMaterialRecipe>,
}

impl ExtractedAssets {
    pub(crate) fn capture(
        source: &AssetServer,
        items: &[ExtractedRenderItem],
    ) -> Result<Self, String> {
        let epochs = || {
            [
                source.geometries.global_version(),
                source.materials.global_version(),
                source.textures.global_version(),
                source.images.global_version(),
            ]
        };
        if items.iter().any(|item| {
            !item
                .material_classification
                .is_gpu_scene_prefrustum_opaque()
        }) {
            return Err("transparent or transmissive material requires a live view".into());
        }
        let before = epochs();
        let geometries = select(&source.geometries, items.iter().map(|item| item.geometry));
        let materials = select(&source.materials, items.iter().map(|item| item.material));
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

        let mut recipes = FxHashMap::default();
        let mut material_epochs = FxHashMap::default();
        for (&handle, snapshot) in &materials {
            let material = snapshot
                .loaded()
                .ok_or("material is unavailable during extraction")?
                .asset();
            if !matches!(
                material.data,
                MaterialType::Physical(_) | MaterialType::Unlit(_) | MaterialType::Phong(_)
            ) {
                return Err(
                    "custom material extraction requires an explicit publication contract".into(),
                );
            }
            let guard = material
                .try_read_publication()
                .ok_or("material is being edited during extraction")?;
            let revision = guard.revision();
            let version = material.data.version();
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
            drop(guard);
            let mut recipe = PlannedMaterialRecipe::new();
            recipe
                .capture(material, version, &topology, None, None, None)
                .map_err(|err| format!("material changed during extraction: {err:?}"))?;
            material_epochs.insert(handle, (revision, version));
            recipes.insert(handle, recipe);
        }
        for item in items {
            if stamp(&geometries[&item.geometry])
                != Some((item.geometry_asset_version, item.geometry_asset_identity))
                || stamp(&materials[&item.material])
                    != Some((item.material_asset_version, item.material_asset_identity))
                || material_epochs[&item.material].1 != item.material_version
            {
                return Err("mesh asset changed since scene extraction".into());
            }
        }

        let textures = select(
            &source.textures,
            recipes
                .values()
                .flat_map(|r| r.topology_sources())
                .filter_map(|s| match s {
                    TextureSource::Asset(h) => Some(*h),
                    _ => None,
                }),
        );
        let mut images = FxHashMap::default();
        for texture in textures.values().filter_map(|s| s.loaded()) {
            let handle = texture.asset().image;
            images
                .entry(handle)
                .or_insert_with(|| source.images.snapshot_image(handle));
        }
        for (&handle, &(revision, _)) in &material_epochs {
            if materials[&handle]
                .loaded()
                .unwrap()
                .asset()
                .publication_gate()
                .idle_revision()
                != Some(revision)
            {
                return Err("material content changed during extraction".into());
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
            recipes,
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
            Self::Extracted(frame) => frame.recipes.get(&handle),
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
