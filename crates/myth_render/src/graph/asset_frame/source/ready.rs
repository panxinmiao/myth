//! Join immutable render-side page selections with the producer's view selection.
use std::sync::Arc;

#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
use myth_assets::{AssetServer, AssetSnapshot};
use myth_resources::material::MaterialType;
#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
use myth_resources::material::RenderableMaterialTrait;
use rustc_hash::FxHashMap;
#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
use rustc_hash::FxHashSet;
use slotmap::Key;

#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
use super::still_selected;
use super::{ExtractedAssets, ExtractedBufferGenerations, stamp};

impl ExtractedAssets {
    /// A storage epoch change requires exact registration checks. Material edits
    /// through an existing CPU handle advance only its publication revision.
    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    pub(crate) fn ready_materials_current(
        &self,
        check_registrations: Option<&AssetServer>,
    ) -> bool {
        let mut checked_storage = FxHashSet::default();
        check_registrations.is_none_or(|source| {
            still_selected(&source.geometries, &self.geometries)
                && still_selected(&source.materials, &self.materials)
        }) && self.recipes.iter().all(|(handle, entry)| {
            self.materials
                .get(handle)
                .and_then(AssetSnapshot::loaded)
                .is_some_and(|loaded| {
                    let material = loaded.asset();
                    if entry.storage_ids.is_empty() || !checked_storage.insert(&entry.storage_ids) {
                        return material.publication_gate().idle_revision()
                            == Some(entry.generation.publication_revision);
                    }
                    let Some(publication) = material.try_read_publication() else {
                        return false;
                    };
                    let frozen = &self.storage[&entry.storage_ids];
                    publication.revision() == entry.generation.publication_revision
                        && material
                            .data
                            .shared_storage_sources()
                            .is_some_and(|sources| {
                                sources.storage.len() == frozen.len()
                                    && sources
                                        .storage
                                        .iter()
                                        .zip(frozen)
                                        .all(|(owner, old)| owner.snapshot().same_snapshot(old))
                            })
                })
        })
    }

    /// The graph resolves a handle once per view. Refuse conflicting generations
    /// across ordinary meshes, transparent companions and selected terrain owners.
    pub(crate) fn include_ready<'a>(
        mut self,
        ready: impl Iterator<Item = &'a Self>,
    ) -> Result<Self, String> {
        let mut buffers = None;
        for pages in ready {
            self.static_mesh_signature.take();
            if !self.recipes.is_empty() && !pages.recipes.is_empty() {
                let generations = if let Some(known) = &mut buffers {
                    known
                } else {
                    let mut initial = ExtractedBufferGenerations::default();
                    self.retain_custom_buffers(&mut initial)?;
                    buffers.insert(initial)
                };
                pages.retain_custom_buffers(generations)?;
            }
            include_shared(&mut self.geometries, &pages.geometries, |a, b| {
                stamp(a) == stamp(b)
            })?;
            include_shared(&mut self.materials, &pages.materials, |a, b| {
                stamp(a) == stamp(b)
            })?;
            include_shared(&mut self.textures, &pages.textures, |a, b| {
                stamp(a) == stamp(b)
            })?;
            include_shared(&mut self.images, &pages.images, |a, b| stamp(a) == stamp(b))?;
            include_shared(&mut self.recipes, &pages.recipes, |a, b| {
                a.generation == b.generation && a.storage_ids == b.storage_ids
            })
            .map_err(|_| "conflicting material generations in the extracted view".to_owned())?;
            for (ids, storage) in &pages.storage {
                self.storage
                    .entry(ids.clone())
                    .or_insert_with(|| storage.clone());
            }
        }
        Ok(self)
    }

    fn retain_custom_buffers(
        &self,
        buffers: &mut ExtractedBufferGenerations,
    ) -> Result<(), String> {
        for snapshot in self.storage.values().flatten() {
            buffers.retain_storage(snapshot)?;
        }
        for (handle, selected) in self.materials.iter() {
            if selected
                .loaded()
                .is_some_and(|entry| matches!(entry.asset().data, MaterialType::Custom(_)))
            {
                buffers.retain(&self.recipes[handle].recipe)?;
            }
        }
        Ok(())
    }
}

fn include_shared<H: Key, T: Clone>(
    view: &mut Arc<FxHashMap<H, T>>,
    pages: &Arc<FxHashMap<H, T>>,
    compatible: impl Fn(&T, &T) -> bool,
) -> Result<(), String> {
    if view.is_empty() {
        *view = Arc::clone(pages);
    } else if !Arc::ptr_eq(view, pages) {
        for (&handle, page) in pages.iter() {
            if let Some(selected) = view.get(&handle) {
                if !compatible(selected, page) {
                    return Err("conflicting asset generations in ready terrain and view".into());
                }
            } else {
                // Only detach a retained table when we actually insert a key.
                Arc::make_mut(view).insert(handle, page.clone());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use myth_assets::AssetServer;
    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    use myth_assets::MaterialHandle;
    use myth_resources::{Image, Texture};
    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    use myth_resources::{
        Material,
        material::{TerrainMaterial, TerrainMaterialTextures},
    };

    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    use super::super::{ExtractedMaterialRecipes, SceneAssetRequirements, select};
    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    use super::RenderableMaterialTrait;
    use super::{Arc, ExtractedAssets};

    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    fn capture_material(assets: &AssetServer, handle: MaterialHandle) -> ExtractedAssets {
        let (material, version, identity) =
            assets.materials.get_entry_with_identity(handle).unwrap();
        let mut rows = SceneAssetRequirements::default();
        rows.materials
            .insert(handle, (version, identity, material.data.version()));
        ExtractedAssets::capture_required(
            assets,
            (&rows, &[]),
            &[],
            &mut Default::default(),
            None,
            None,
        )
        .unwrap()
    }

    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    #[test]
    fn joined_views_respect_material_edits_and_uniform_aliases_across_handles() {
        let assets = AssetServer::new();
        let tex = assets.textures.reserve();
        let material = Arc::new(Material::new_custom(TerrainMaterial::new(
            Default::default(),
            TerrainMaterialTextures {
                weights: tex,
                albedo_layers: tex,
                normal_pbr_layers: tex,
            },
        )));
        let page = assets.materials.add_shared(Arc::clone(&material));
        let mesh = assets.materials.add_shared(Arc::clone(&material));
        let ready = capture_material(&assets, page);
        let a = capture_material(&assets, mesh);
        let selected = select(&assets.materials, [page, mesh].into_iter());
        let mut recipes = ExtractedMaterialRecipes::default();
        recipes.select(&selected).unwrap();
        recipes.uniforms.validate().unwrap();
        let version = a.recipes[&mesh]
            .recipe
            .extracted_primary_uniform()
            .unwrap()
            .clone();
        let joined = a.include_ready([&ready, &ready].into_iter()).unwrap();
        assert_eq!(joined.recipes.len(), 2);
        assert_eq!(
            joined.recipes[&page]
                .recipe
                .extracted_primary_uniform()
                .unwrap(),
            &version
        );
        assert!(ready.ready_materials_current(Some(&assets)));

        let terrain = material.as_custom::<TerrainMaterial>().unwrap();
        terrain.set_morph_phase(0.5, 0.0);
        assert!(!ready.ready_materials_current(None));
        // Two registrations may reconcile one at a time. Until both agree,
        // the scratch selection must reject the mixed generations on every retry.
        let mut topology = Vec::new();
        recipes
            .select_one(mesh, &selected[&mesh], &mut topology)
            .unwrap();
        assert!(recipes.uniforms.validate().is_err());
        recipes
            .select_one(mesh, &selected[&mesh], &mut topology)
            .unwrap();
        assert!(recipes.uniforms.validate().is_err());
        recipes
            .select_one(page, &selected[&page], &mut topology)
            .unwrap();
        recipes.uniforms.validate().unwrap();
        // Same logical buffer, different version under a different material handle.
        assert!(
            capture_material(&assets, mesh)
                .include_ready([&ready].into_iter())
                .err()
                .unwrap()
                .contains("uniform generations")
        );

        terrain.fork_morph_phase(1.0, 0.5);
        recipes
            .select_one(mesh, &selected[&mesh], &mut topology)
            .unwrap();
        recipes.uniforms.validate().unwrap();
        recipes.remove(&[page, mesh]);
        assert!(recipes.uniforms.users_by_id.is_empty());
        assert!(recipes.uniforms.users_by_descriptor.is_empty());
        // A new buffer ID resolves the buffer alias but one material handle
        // still cannot resolve two different recipes in the same view.
        assert!(
            capture_material(&assets, page)
                .include_ready([&ready].into_iter())
                .err()
                .unwrap()
                .contains("material generations")
        );
    }

    #[test]
    fn tone_lut_and_ready_page_cannot_select_different_pixels_or_textures_at_one_handle() {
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
        let tex = assets.textures.add(Texture::new_2d(None, image));
        let capture = |lut| {
            ExtractedAssets::capture(&assets, &[], &[], lut, &mut Default::default()).unwrap()
        };
        let ready = capture(Some(tex));
        let only_pages = capture(None).include_ready([&ready].into_iter()).unwrap();
        assert!(Arc::ptr_eq(&only_pages.images, &ready.images));
        assert!(Arc::ptr_eq(&only_pages.textures, &ready.textures));
        assert!(
            capture(Some(tex))
                .include_ready([&ready].into_iter())
                .is_ok()
        );
        assets
            .images
            .update_dynamic_data(image, &[4, 5, 6, 255])
            .unwrap();
        assert!(
            capture(Some(tex))
                .include_ready([&ready].into_iter())
                .is_err()
        );
        let current = capture(Some(tex));
        assets
            .textures
            .update(tex, Texture::new_2d(None, image))
            .unwrap();
        assert!(
            capture(Some(tex))
                .include_ready([&current].into_iter())
                .is_err()
        );
    }
}
