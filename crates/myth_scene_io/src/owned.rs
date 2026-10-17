//! Registration and native-file persistence for authored CPU resources.

use std::collections::BTreeMap;

use myth_assets::AssetServer;
use myth_resources::{GeometryHandle, MaterialHandle, TextureHandle};

use crate::{AssetDocument, AssetId, LoadedScene, Result, SceneBindings, SceneIoError};

impl SceneBindings {
    /// Registers a loaded immutable terrain root, retaining its actual source URI
    /// and revision. Page caches and generated mesh resources are never authored.
    #[cfg(feature = "terrain")]
    pub fn register_terrain(
        &mut self,
        id: impl Into<AssetId>,
        handle: myth_resources::TerrainHandle,
        server: &AssetServer,
    ) -> Result<()> {
        let id = id.into();
        self.check_new_asset_id(&id)?;
        if self.assets.terrain_id(handle).is_some() {
            return Err(SceneIoError::Invalid(
                "terrain handle is already registered; reuse its asset ID".into(),
            ));
        }
        let (asset, version, identity) = server
            .terrains
            .get_entry_with_identity(handle)
            .ok_or_else(|| SceneIoError::Asset("terrain metadata is unavailable".into()))?;
        let uri = server.terrain_source_uri(handle).ok_or_else(|| {
            SceneIoError::Unsupported("terrain has no registered portable source URI".into())
        })?;
        let source = crate::TerrainSourceDocument {
            uri,
            expected_revision: asset.root.revision_id.clone(),
        };
        source.validate()?;
        self.asset_documents
            .insert(id.clone(), AssetDocument::Terrain(source));
        self.assets
            .terrain_stamps
            .insert(id.clone(), (version, identity));
        self.assets.terrains.insert(id, handle);
        Ok(())
    }

    /// Register resident packed Gaussian data for native persistence on save.
    #[cfg(feature = "3dgs")]
    pub fn register_gaussian(
        &mut self,
        id: impl Into<AssetId>,
        handle: myth_resources::GaussianAssetHandle,
        server: &AssetServer,
    ) -> Result<()> {
        let id = id.into();
        self.check_new_asset_id(&id)?;
        if self.assets.gaussian_id(handle).is_some() {
            return Err(SceneIoError::Invalid(
                "Gaussian handle is already registered; reuse its asset ID".into(),
            ));
        }
        let asset = server
            .gaussian_assets
            .get(handle)
            .ok_or_else(|| SceneIoError::Asset("Gaussian asset is unavailable".into()))?;
        myth_assets::native_gaussian::encode_gaussian(&asset)
            .map_err(|error| SceneIoError::Unsupported(error.to_string()))?;
        self.assets.pending_gaussians.insert(id.clone());
        self.assets.gaussians.insert(id, handle);
        Ok(())
    }

    fn check_new_asset_id(&self, id: &str) -> Result<()> {
        crate::document::validate_id(id)?;
        if self.asset_documents.contains_key(id)
            || self.assets.geometries.contains_key(id)
            || self.assets.textures.contains_key(id)
            || self.assets.materials.contains_key(id)
            || self.assets.gaussians.contains_key(id)
            || self.assets.terrains.contains_key(id)
            || self.assets.sss_profiles.contains_key(id)
        {
            return Err(SceneIoError::Invalid(format!(
                "asset ID '{id}' is already registered"
            )));
        }
        Ok(())
    }

    /// Register CPU geometry for the next native file save. Reuse this ID for
    /// every node that shares the same handle. No disk I/O occurs here.
    pub fn register_geometry(
        &mut self,
        id: impl Into<AssetId>,
        handle: GeometryHandle,
        server: &AssetServer,
    ) -> Result<()> {
        let id = id.into();
        self.check_new_asset_id(&id)?;
        if self.assets.geometry_id(handle).is_some() {
            return Err(SceneIoError::Invalid(
                "geometry handle is already registered; reuse its asset ID".into(),
            ));
        }
        if server.geometries.get(handle).is_none() {
            return Err(SceneIoError::Asset("geometry is unavailable".into()));
        }
        self.assets.pending_geometries.insert(id.clone());
        self.assets.geometries.insert(id, handle);
        Ok(())
    }

    /// Register a texture and its CPU image dependency for the next file save.
    /// Multiple registered views of one image retain that image's sharing.
    pub fn register_texture(
        &mut self,
        id: impl Into<AssetId>,
        handle: TextureHandle,
        server: &AssetServer,
    ) -> Result<()> {
        let id = id.into();
        self.check_new_asset_id(&id)?;
        if self.assets.texture_id(handle).is_some() {
            return Err(SceneIoError::Invalid(
                "texture handle is already registered; reuse its asset ID".into(),
            ));
        }
        crate::assets::texture_stamp(server, handle)?;
        self.assets.pending_textures.insert(id.clone());
        self.assets.textures.insert(id, handle);
        Ok(())
    }

    /// Register an authored material. Register its textures and registry assets
    /// first, and install a codec before registering a custom Rust material.
    pub fn register_material(
        &mut self,
        id: impl Into<AssetId>,
        handle: MaterialHandle,
        server: &AssetServer,
    ) -> Result<()> {
        let id = id.into();
        self.check_new_asset_id(&id)?;
        if self.assets.material_id(handle).is_some() {
            return Err(SceneIoError::Invalid(
                "material handle is already registered; reuse its asset ID".into(),
            ));
        }
        let material = server
            .materials
            .get(handle)
            .ok_or_else(|| SceneIoError::Asset("material is unavailable".into()))?;
        let mut generated = BTreeMap::new();
        let document = crate::assets::snapshot_material(
            &material,
            &self.assets,
            &mut generated,
            server,
            &self.registries.materials,
        )?;
        for (generated_id, value) in &generated {
            let registered_profile_update = matches!(value, AssetDocument::SssProfile(_))
                && self.assets.sss_profiles.contains_key(generated_id)
                && matches!(
                    self.asset_documents.get(generated_id),
                    Some(AssetDocument::SssProfile(_))
                );
            if generated_id == &id
                || self.assets.pending_geometries.contains(generated_id)
                || self.assets.pending_textures.contains(generated_id)
                || self.assets.gaussians.contains_key(generated_id)
                || self.assets.terrains.contains_key(generated_id)
                || (!registered_profile_update
                    && self
                        .asset_documents
                        .get(generated_id)
                        .is_some_and(|old| old != value))
            {
                return Err(SceneIoError::Invalid(format!(
                    "generated asset ID '{generated_id}' collides with another asset"
                )));
            }
        }
        self.asset_documents.extend(generated);
        self.asset_documents
            .insert(id.clone(), AssetDocument::Material(document));
        self.assets.materials.insert(id, handle);
        Ok(())
    }
}

impl LoadedScene {
    #[cfg(feature = "terrain")]
    pub fn register_terrain(
        &mut self,
        id: impl Into<AssetId>,
        handle: myth_resources::TerrainHandle,
    ) -> Result<()> {
        self.bindings.register_terrain(id, handle, &self.assets)
    }

    #[cfg(feature = "3dgs")]
    pub fn register_gaussian(
        &mut self,
        id: impl Into<AssetId>,
        handle: myth_resources::GaussianAssetHandle,
    ) -> Result<()> {
        self.bindings.register_gaussian(id, handle, &self.assets)
    }

    pub fn register_geometry(
        &mut self,
        id: impl Into<AssetId>,
        handle: GeometryHandle,
    ) -> Result<()> {
        self.bindings.register_geometry(id, handle, &self.assets)
    }

    pub fn register_texture(
        &mut self,
        id: impl Into<AssetId>,
        handle: TextureHandle,
    ) -> Result<()> {
        self.bindings.register_texture(id, handle, &self.assets)
    }

    pub fn register_material(
        &mut self,
        id: impl Into<AssetId>,
        handle: MaterialHandle,
    ) -> Result<()> {
        self.bindings.register_material(id, handle, &self.assets)
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::path::{Path, PathBuf};

    use myth_assets::native_geometry::encode_geometry;
    use myth_assets::native_image::{NativeTextureSettings, encode_image};
    use sha2::{Digest, Sha256};

    use super::{AssetDocument, AssetServer, Result, SceneBindings, SceneIoError};
    use crate::assets::{source_texture_id, texture_stamp};
    use crate::{GeometryDocument, TextureDocument, capture_scene};

    /// Save an existing runtime scene, including registered CPU resources.
    ///
    /// External sources stay referenced unless their loaded CPU data changed.
    /// New/edited/native resources are written beside the destination under
    /// `<scene filename>.assets/`, using immutable SHA-256 content filenames.
    /// The scene JSON is replaced last. Failed saves preserve bindings and the
    /// old scene; fully written, unreferenced resource files may remain.
    pub fn save_scene_to_file(
        scene: &myth_scene::Scene,
        server: &AssetServer,
        bindings: &mut SceneBindings,
        asset_base: impl AsRef<Path>,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        save_scene_to_file_with_options(
            scene,
            server,
            bindings,
            asset_base,
            path,
            &crate::SceneSaveOptions::default(),
        )
    }

    pub fn save_scene_to_file_with_options(
        scene: &myth_scene::Scene,
        server: &AssetServer,
        bindings: &mut SceneBindings,
        asset_base: impl AsRef<Path>,
        path: impl AsRef<Path>,
        options: &crate::SceneSaveOptions,
    ) -> Result<()> {
        let path = path.as_ref();
        let base = crate::file::absolute_directory(asset_base.as_ref())?;
        let destination = crate::file::absolute_directory(crate::file::parent_directory(path))?;
        let filename = path
            .file_name()
            .ok_or_else(|| SceneIoError::Invalid("scene destination has no filename".into()))?;
        let mut dirname = filename.to_os_string();
        dirname.push(".assets");
        let directory = destination.join(dirname);
        let mut staged = bindings.clone();
        let mut files = BTreeMap::new();
        stage_geometry(server, &mut staged, &directory, &mut files)?;
        stage_textures(server, &mut staged, &directory, &mut files)?;
        #[cfg(feature = "3dgs")]
        {
            stage_gaussians(server, &mut staged, &directory, &mut files)?;
            staged.assets.pending_gaussians.clear();
        }
        staged.assets.pending_geometries.clear();
        staged.assets.pending_textures.clear();
        let mut document = capture_scene(scene, server, &mut staged)?;
        document.rebase_assets(&base, &destination)?;
        // Validate and size-check the final JSON before creating resource files.
        let stored = crate::animation_storage::stage_animation_document(
            &document,
            &directory,
            &mut files,
            options.animation_storage,
        )?;
        let json = stored.to_json()?;
        let mut committed = document.clone();
        committed.rebase_assets(&destination, &base)?;
        staged.asset_documents = committed.assets;
        if !files.is_empty() {
            std::fs::create_dir_all(&directory)?;
        }
        for (file, bytes) in files {
            write_content_file(&file, &bytes)?;
        }
        crate::file::atomic_write(path, json.as_bytes())?;
        *bindings = staged;
        Ok(())
    }

    fn content_file(
        directory: &Path,
        suffix: &str,
        bytes: Vec<u8>,
        files: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> String {
        let digest = Sha256::digest(&bytes);
        let path = directory.join(format!("{digest:x}.{suffix}"));
        let uri = path.to_string_lossy().replace('\\', "/");
        files.entry(path).or_insert(bytes);
        uri
    }

    pub(crate) fn write_content_file(path: &Path, bytes: &[u8]) -> Result<()> {
        match std::fs::metadata(path) {
            Ok(metadata) => {
                if !metadata.is_file()
                    || metadata.len() != bytes.len() as u64
                    || std::fs::read(path)? != bytes
                {
                    return Err(SceneIoError::Asset(format!(
                        "native resource file is corrupt or conflicts with its content hash: {}",
                        path.display()
                    )));
                }
                Ok(())
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                crate::file::atomic_write(path, bytes)
            }
            Err(error) => Err(error.into()),
        }
    }

    fn stage_geometry(
        server: &AssetServer,
        bindings: &mut SceneBindings,
        directory: &Path,
        files: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> Result<()> {
        for (id, handle) in &bindings.assets.geometries {
            let stamp = server
                .geometries
                .get_version_and_identity(*handle)
                .ok_or_else(|| SceneIoError::Asset(format!("geometry '{id}' is unavailable")))?;
            let native = matches!(
                bindings.asset_documents.get(id),
                Some(AssetDocument::Geometry(GeometryDocument::Native { .. }))
            );
            if native
                || bindings.assets.pending_geometries.contains(id)
                || bindings.assets.geometry_stamps.get(id) != Some(&stamp)
            {
                let geometry = server.geometries.get(*handle).ok_or_else(|| {
                    SceneIoError::Asset(format!("geometry '{id}' is unavailable"))
                })?;
                let bytes = encode_geometry(&geometry).map_err(|error| {
                    SceneIoError::Unsupported(format!("geometry '{id}': {error}"))
                })?;
                let uri = content_file(directory, "myth-geometry", bytes, files);
                let geometry_id = bindings
                    .assets
                    .native_geometry_ids
                    .entry(*handle)
                    .or_insert_with(|| uuid::Uuid::new_v4().to_string())
                    .clone();
                bindings.asset_documents.insert(
                    id.clone(),
                    AssetDocument::Geometry(GeometryDocument::Native { uri, geometry_id }),
                );
                bindings.assets.geometry_stamps.insert(id.clone(), stamp);
            }
        }
        Ok(())
    }

    #[cfg(feature = "3dgs")]
    fn stage_gaussians(
        server: &AssetServer,
        bindings: &mut SceneBindings,
        directory: &Path,
        files: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> Result<()> {
        for (id, handle) in &bindings.assets.gaussians {
            let stamp = server
                .gaussian_assets
                .get_version_and_identity(*handle)
                .ok_or_else(|| SceneIoError::Asset(format!("Gaussian '{id}' is unavailable")))?;
            let native = matches!(
                bindings.asset_documents.get(id),
                Some(AssetDocument::Gaussian(
                    crate::GaussianSourceDocument::Native { .. }
                ))
            );
            if native || bindings.assets.pending_gaussians.contains(id) {
                let asset = server.gaussian_assets.get(*handle).ok_or_else(|| {
                    SceneIoError::Asset(format!("Gaussian '{id}' is unavailable"))
                })?;
                let bytes =
                    myth_assets::native_gaussian::encode_gaussian(&asset).map_err(|error| {
                        SceneIoError::Unsupported(format!("Gaussian '{id}': {error}"))
                    })?;
                let uri = content_file(directory, "myth-gaussian", bytes, files);
                bindings.asset_documents.insert(
                    id.clone(),
                    AssetDocument::Gaussian(crate::GaussianSourceDocument::Native { uri }),
                );
                bindings.assets.gaussian_stamps.insert(id.clone(), stamp);
            }
        }
        Ok(())
    }

    fn stage_textures(
        server: &AssetServer,
        bindings: &mut SceneBindings,
        directory: &Path,
        files: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> Result<()> {
        // Imported material slots can still refer to a texture that has never
        // needed an explicit document entry. Include these in sharing analysis.
        let mut handles: HashSet<_> = bindings.assets.textures.values().copied().collect();
        handles.extend(bindings.assets.imported_textures.keys().copied());
        let mut images_to_write = HashSet::new();
        for handle in &handles {
            let stamp = texture_stamp(server, *handle)?;
            let id = bindings.assets.texture_id(*handle);
            let native = id.is_some_and(|id| {
                matches!(
                    bindings.asset_documents.get(id),
                    Some(AssetDocument::Texture(TextureDocument::Native { .. }))
                )
            });
            let pending = id.is_some_and(|id| bindings.assets.pending_textures.contains(id));
            if native || pending || bindings.assets.texture_stamps.get(handle) != Some(&stamp) {
                let texture = server
                    .textures
                    .get(*handle)
                    .ok_or_else(|| SceneIoError::Asset("texture is unavailable".into()))?;
                images_to_write.insert(texture.image);
            }
        }
        let mut image_files = HashMap::new();
        for handle in handles {
            let stamp = texture_stamp(server, handle)?;
            let texture = server
                .textures
                .get(handle)
                .ok_or_else(|| SceneIoError::Asset("texture is unavailable".into()))?;
            if !images_to_write.contains(&texture.image) {
                continue;
            }
            let image = server
                .images
                .get(texture.image)
                .ok_or_else(|| SceneIoError::Asset("texture CPU image is unavailable".into()))?;
            let settings = NativeTextureSettings::from_texture(&texture)
                .map_err(|error| SceneIoError::Unsupported(error.to_string()))?;
            settings
                .validate_image(&image)
                .map_err(|error| SceneIoError::Unsupported(error.to_string()))?;
            let uri = if let Some(uri) = image_files.get(&texture.image) {
                String::clone(uri)
            } else {
                let bytes = encode_image(&image)
                    .map_err(|error| SceneIoError::Unsupported(error.to_string()))?;
                let uri = content_file(directory, "myth-image", bytes, files);
                image_files.insert(texture.image, uri.clone());
                uri
            };
            let image_id = bindings
                .assets
                .image_ids
                .entry(texture.image)
                .or_insert_with(|| uuid::Uuid::new_v4().to_string())
                .clone();
            let texture_id = bindings
                .assets
                .native_texture_ids
                .entry(handle)
                .or_insert_with(|| uuid::Uuid::new_v4().to_string())
                .clone();
            let source = TextureDocument::Native {
                uri,
                image_id,
                texture_id,
                settings,
            };
            let ids: Vec<_> = bindings
                .assets
                .textures
                .iter()
                .filter_map(|(id, value)| (*value == handle).then_some(id.clone()))
                .collect();
            if ids.is_empty() {
                let original = bindings
                    .assets
                    .imported_textures
                    .get(&handle)
                    .ok_or_else(|| SceneIoError::Invalid("unregistered texture".into()))?;
                let id = source_texture_id(original)?;
                if bindings
                    .asset_documents
                    .get(&id)
                    .is_some_and(|value| value != &AssetDocument::Texture(original.clone()))
                {
                    return Err(SceneIoError::Invalid(format!(
                        "generated texture ID '{id}' collides with another asset"
                    )));
                }
                bindings
                    .asset_documents
                    .insert(id.clone(), AssetDocument::Texture(source.clone()));
                bindings.assets.textures.insert(id, handle);
            } else {
                for id in ids {
                    bindings
                        .asset_documents
                        .insert(id, AssetDocument::Texture(source.clone()));
                }
            }
            if let Some(imported) = bindings.assets.imported_textures.get_mut(&handle) {
                *imported = source;
            }
            bindings.assets.texture_stamps.insert(handle, stamp);
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::write_content_file;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{save_scene_to_file, save_scene_to_file_with_options};

#[cfg(test)]
mod tests {
    use glam::{Vec3, Vec4};
    use myth_resources::{Geometry, Material, SssProfile};

    use super::*;
    use crate::{MaterialDocument, SceneDocument, SssProfileDocument, TextureDocument};

    #[test]
    fn registering_material_refreshes_an_edited_registered_sss_profile() {
        let server = AssetServer::new();
        let mut bindings = SceneBindings::default();
        let profile = server
            .sss_registry
            .write()
            .add(&SssProfile::new(Vec3::ONE, 0.5))
            .unwrap();
        bindings
            .assets
            .sss_profiles
            .insert("skin-profile".into(), profile);
        bindings.asset_documents.insert(
            "skin-profile".into(),
            AssetDocument::SssProfile(SssProfileDocument {
                scatter_color: [1.0; 3],
                scatter_radius: 0.5,
            }),
        );
        server
            .sss_registry
            .write()
            .update(profile, &SssProfile::new(Vec3::new(0.7, 0.5, 0.2), 1.25));
        let mut material = Material::new_physical(Vec4::ONE);
        material
            .as_physical_mut()
            .unwrap()
            .set_sss_id(Some(profile));
        let material = server.materials.add(material);

        bindings
            .register_material("new-skin-material", material, &server)
            .unwrap();
        let expected = AssetDocument::SssProfile(SssProfileDocument {
            scatter_color: [0.7, 0.5, 0.2],
            scatter_radius: 1.25,
        });
        assert_eq!(bindings.asset_documents["skin-profile"], expected);
        assert_eq!(bindings.assets.sss_profiles["skin-profile"], profile);
        assert_eq!(bindings.assets.materials["new-skin-material"], material);
        let scene = myth_scene::Scene::new();
        let snapshot = crate::capture_scene(&scene, &server, &mut bindings).unwrap();
        let saved = SceneDocument::from_json(&snapshot.to_json().unwrap()).unwrap();
        assert_eq!(saved.assets["skin-profile"], expected);
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            &saved.assets["new-skin-material"]
        else {
            panic!("registered material changed kind");
        };
        assert_eq!(material.sss_profile.as_deref(), Some("skin-profile"));
    }

    #[test]
    fn generated_source_collisions_leave_pending_registrations_unchanged() {
        for pending_geometry in [true, false] {
            let server = AssetServer::new();
            let mut bindings = SceneBindings::default();
            let imported_texture = server.checkerboard(2, 1);
            let source = TextureDocument::Gltf {
                uri: "source.glb".into(),
                node_index: 0,
                slot: "map".into(),
            };
            let generated_id = crate::assets::source_texture_id(&source).unwrap();
            bindings
                .assets
                .imported_textures
                .insert(imported_texture, source);
            if pending_geometry {
                let geometry = server.geometries.add(Geometry::new());
                bindings
                    .register_geometry(&generated_id, geometry, &server)
                    .unwrap();
            } else {
                let other_texture = server.checkerboard(4, 2);
                bindings
                    .register_texture(&generated_id, other_texture, &server)
                    .unwrap();
            }
            let mut material = Material::new_unlit(Vec4::ONE);
            material
                .as_unlit_mut()
                .unwrap()
                .set_map(Some(imported_texture));
            let material = server.materials.add(material);
            let before = bindings.clone();

            let error = bindings
                .register_material("authored-material", material, &server)
                .unwrap_err();
            assert!(error.to_string().contains("collides"));
            assert_eq!(bindings.asset_documents, before.asset_documents);
            assert_eq!(bindings.assets.geometries, before.assets.geometries);
            assert_eq!(bindings.assets.textures, before.assets.textures);
            assert_eq!(bindings.assets.materials, before.assets.materials);
            assert_eq!(
                bindings.assets.pending_geometries,
                before.assets.pending_geometries
            );
            assert_eq!(
                bindings.assets.pending_textures,
                before.assets.pending_textures
            );
            assert_eq!(
                bindings.assets.imported_textures,
                before.assets.imported_textures
            );
            assert_eq!(
                bindings.assets.geometry_stamps,
                before.assets.geometry_stamps
            );
            assert_eq!(bindings.assets.texture_stamps, before.assets.texture_stamps);
        }
    }
}
