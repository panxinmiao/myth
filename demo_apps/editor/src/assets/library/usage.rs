//! Import registered project assets through the same isolated scene workflows
//! as the editor. File ownership is verified before this module is called.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path};

use myth_scene_io::{
    AssetDocument, LoadedScene, MaterialDocument, Result, SceneDocument, SceneIoError,
    TextureDocument,
};

use super::{LibraryEntry, LibraryFacts, LibraryKind, ResolvedEntry, environment};
use crate::scene::{session::EditorSession, workflow};
use crate::ui::render_settings::{EnvironmentImportTarget, apply_environment_texture};

#[derive(Clone, Debug)]
pub struct ImportedAsset {
    /// A new root node for models/Gaussians, or a scene material/texture ID.
    pub id: String,
    pub kind: LibraryKind,
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Project library: {message}"))
}

pub fn instantiate(
    session: EditorSession,
    resolved: ResolvedEntry,
) -> impl std::future::Future<Output = Result<(EditorSession, LoadedScene, ImportedAsset)>> + Send {
    // Loading owns both authoring documents and runtime assets across await
    // points. Keep that state off the caller's async task stack.
    Box::pin(instantiate_inner(session, resolved))
}

async fn instantiate_inner(
    session: EditorSession,
    resolved: ResolvedEntry,
) -> Result<(EditorSession, LoadedScene, ImportedAsset)> {
    let ResolvedEntry { entry, path } = resolved;
    match entry.kind {
        LibraryKind::Model | LibraryKind::Gaussian => {
            let mut authoring = session.clone();
            let (mut session, mut loaded) = if entry.kind == LibraryKind::Model {
                Box::pin(workflow::import(session, path)).await?
            } else {
                Box::pin(crate::assets::gaussian::import::import(
                    session,
                    path,
                    crate::assets::gaussian::import::GaussianImportFormat::Auto,
                ))
                .await?
            };
            let id = session
                .selected
                .clone()
                .ok_or_else(|| invalid("import has no root"))?;
            // Name changes belong to this new instance, not the shared source.
            if let Some(node) = session.document.nodes.iter_mut().find(|node| node.id == id) {
                node.name = Some(entry.metadata.name.clone());
            }
            if let Some(handle) = loaded.node(&id) {
                loaded.scene.set_name(handle, &entry.metadata.name);
            }
            authoring.apply_document("Add library instance", session.document)?;
            authoring.selected = Some(id.clone());
            Ok((
                authoring,
                loaded,
                ImportedAsset {
                    id,
                    kind: entry.kind,
                },
            ))
        }
        LibraryKind::Texture | LibraryKind::Environment => {
            let mut session = session;
            let mut document = session.document.clone();
            let id = add_texture(&mut document, entry.clone(), path).await?;
            document.rebase_assets(&session.asset_base, &session.asset_base)?;
            let loaded = Box::pin(workflow::instantiate_document(
                &document,
                &session.asset_base,
            ))
            .await?;
            session.apply_document("Add library texture", document)?;
            Ok((
                session,
                loaded,
                ImportedAsset {
                    id,
                    kind: entry.kind,
                },
            ))
        }
        LibraryKind::Material => {
            let mut session = session;
            let bundle_path = path.clone();
            let mut bundle =
                tokio::task::spawn_blocking(move || read_material_bundle(&bundle_path))
                    .await
                    .map_err(|_| invalid("material reader stopped"))??;
            validate_bundle_uris(&bundle, &entry)?;
            let source_id = entry
                .root_asset
                .as_deref()
                .ok_or_else(|| invalid("material entry has no root asset"))?;
            bundle.rebase_assets(path.parent().unwrap_or(Path::new(".")), &session.asset_base)?;
            let (document, id) = merge_material_bundle(&session.document, &bundle, source_id)?;
            let loaded = Box::pin(workflow::instantiate_document(
                &document,
                &session.asset_base,
            ))
            .await?;
            session.apply_document("Add library material", document)?;
            Ok((
                session,
                loaded,
                ImportedAsset {
                    id,
                    kind: entry.kind,
                },
            ))
        }
    }
}

/// Resolve a reusable environment and bind it in one scene transaction. The
/// source has already been verified/adopted into the project by the caller.
pub fn apply_environment(
    session: EditorSession,
    resolved: ResolvedEntry,
    target: EnvironmentImportTarget,
) -> impl std::future::Future<Output = Result<(EditorSession, LoadedScene, ImportedAsset)>> + Send {
    Box::pin(async move {
        if resolved.entry.kind != LibraryKind::Environment {
            return Err(invalid(
                "choose an Environment asset, not an ordinary texture",
            ));
        }
        // Fail sky conflicts before file loading or building any candidate state.
        let mut settings = session.document.settings.clone();
        apply_environment_texture(&mut settings, "validated-environment", target)?;
        let mut document = session.document.clone();
        let id = add_texture(&mut document, resolved.entry, resolved.path).await?;
        apply_environment_texture(&mut document.settings, &id, target)?;
        if let myth_scene_io::BackgroundDocument::Texture {
            texture, mapping, ..
        } = &mut document.settings.background
            && texture == &id
            && matches!(
                target,
                EnvironmentImportTarget::Background | EnvironmentImportTarget::Both
            )
        {
            *mapping = if matches!(document.assets.get(&id), Some(AssetDocument::Texture(texture))
                if texture.view_dimension() == wgpu::TextureViewDimension::Cube)
            {
                myth_scene_io::BackgroundMappingDocument::Cube
            } else {
                myth_scene_io::BackgroundMappingDocument::Equirectangular
            };
        }
        document.rebase_assets(&session.asset_base, &session.asset_base)?;
        let loaded = Box::pin(workflow::instantiate_document(
            &document,
            &session.asset_base,
        ))
        .await?;
        let mut session = session;
        session.apply_document("Apply library environment", document)?;
        Ok((
            session,
            loaded,
            ImportedAsset {
                id,
                kind: LibraryKind::Environment,
            },
        ))
    })
}

async fn add_texture(
    document: &mut SceneDocument,
    entry: LibraryEntry,
    path: std::path::PathBuf,
) -> Result<String> {
    if let Some(id) = environment::existing(document, &entry) {
        if entry.kind == LibraryKind::Environment
            && !environment::is_environment_asset(document, &id)
        {
            return Err(invalid(
                "the existing environment binding no longer has a supported texture view",
            ));
        }
        return Ok(id);
    }
    let id = format!("library-texture-{}", uuid::Uuid::new_v4());
    let texture_entry = entry.clone();
    let texture = tokio::task::spawn_blocking(move || texture_document(&texture_entry, &path))
        .await
        .map_err(|_| invalid("texture reader stopped"))??;
    document
        .assets
        .insert(id.clone(), AssetDocument::Texture(texture));
    environment::record(document, &id, &entry);
    Ok(id)
}

/// Build a texture view for a verified library source. Native image metadata is
/// read synchronously; callers on UI/async threads should use a blocking worker.
pub fn texture_document(entry: &LibraryEntry, path: &Path) -> Result<TextureDocument> {
    texture_document_with_size(entry, path).map(|(texture, _)| texture)
}

/// Native pixels are decoded once to infer both the view and preview aspect.
/// Other formats retain their normal loader and report no decoded dimensions.
pub fn texture_document_with_size(
    entry: &LibraryEntry,
    path: &Path,
) -> Result<(TextureDocument, Option<(u32, u32)>)> {
    let uri = path.to_string_lossy().replace('\\', "/");
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("myth-image"))
    {
        use myth::assets::native_image::{
            MAX_NATIVE_IMAGE_BYTES, NativeTextureSettings, decode_image,
        };
        use myth::resources::{ImageDimension, ImageHandle, Texture};
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(invalid)?
            .take(MAX_NATIVE_IMAGE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(invalid)?;
        let image = decode_image(&bytes).map_err(invalid)?;
        let mut texture = match (image.dimension, image.depth) {
            (ImageDimension::D2, 1) => {
                Texture::new_2d(Some(&entry.metadata.name), ImageHandle::default())
            }
            (ImageDimension::D2, 6)
                if image.width == image.height && entry.kind == LibraryKind::Environment =>
            {
                Texture::new_cube(Some(&entry.metadata.name), ImageHandle::default())
            }
            _ => {
                return Err(invalid(
                    "native environments require a 2D panorama or six square cubemap faces; ordinary textures require one 2D image",
                ));
            }
        };
        // Native image bytes deliberately carry no color-space semantics. The
        // catalog preserves this when promoting an existing environment view.
        texture.color_space = entry.color_space.into();
        let settings = NativeTextureSettings::from_texture(&texture).map_err(invalid)?;
        settings.validate_image(&image).map_err(invalid)?;
        return Ok((
            TextureDocument::Native {
                uri,
                image_id: uuid::Uuid::new_v4().to_string(),
                texture_id: uuid::Uuid::new_v4().to_string(),
                settings,
            },
            Some((image.width, image.height)),
        ));
    }
    Ok((
        if entry.kind == LibraryKind::Environment {
            TextureDocument::Hdr { uri }
        } else {
            TextureDocument::Image {
                uri,
                color_space: entry.color_space,
                mipmaps: true,
            }
        },
        None,
    ))
}

fn read_material_bundle(path: &Path) -> Result<SceneDocument> {
    // Our resource bundles have no animation sidecars. Decode the inline
    // document before resolving any URI, including for hand-edited catalogs.
    const MAX_BYTES: u64 = 64 * 1024 * 1024;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(invalid)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(invalid)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(invalid("material bundle exceeds 64 MiB"));
    }
    let json = std::str::from_utf8(&bytes).map_err(invalid)?;
    SceneDocument::from_json(json)
}

/// Check the copied source with the engine before publishing the catalog entry.
/// The temporary session is never installed into the user's current scene.
pub async fn validate_import(entry: &LibraryEntry, path: &Path) -> Result<LibraryFacts> {
    let session = EditorSession::from_document(
        SceneDocument::new(),
        path.parent().unwrap_or(Path::new(".")).into(),
        None,
    )?;
    let (session, loaded, imported) = instantiate(
        session,
        ResolvedEntry {
            entry: entry.clone(),
            path: path.into(),
        },
    )
    .await?;
    // Only advertise complete static bounds. Animated, skinned, or Gaussian
    // content retains an unknown bound rather than pretending it was measured.
    let bounds = if entry.kind == LibraryKind::Model {
        crate::previs::loaded_bounds::subject_bounds(&session.document, &loaded, &imported.id)
            .ok()
            .map(|bounds| [bounds.min, bounds.max])
    } else {
        None
    };
    Ok(LibraryFacts {
        bounds,
        nodes: session.document.nodes.len(),
        materials: session
            .document
            .assets
            .values()
            .filter(|asset| matches!(asset, AssetDocument::Material(_)))
            .count(),
        animations: session.document.animation.clips.len(),
    })
}

fn validate_bundle_uris(document: &SceneDocument, entry: &LibraryEntry) -> Result<()> {
    if !document.nodes.is_empty()
        || !document.behaviors.is_empty()
        || !document.animation.clips.is_empty()
    {
        return Err(invalid(
            "a material bundle may contain only material resources",
        ));
    }
    for asset in document.assets.values() {
        if !matches!(
            asset,
            AssetDocument::Material(_) | AssetDocument::Texture(_) | AssetDocument::SssProfile(_)
        ) {
            return Err(invalid(
                "a material bundle contains an unsupported resource",
            ));
        }
        let mut copy = asset.clone();
        copy.map_uris(|uri| {
            let path = Path::new(uri);
            if uri.contains([':', '\\'])
                || path
                    .components()
                    .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
                || !entry.files.iter().any(|file| {
                    Path::new(&entry.source)
                        .parent()
                        .unwrap_or_else(|| Path::new(""))
                        .join(path)
                        .to_string_lossy()
                        .replace('\\', "/")
                        == file.path
                })
            {
                return Err(invalid(
                    "material dependency is outside the registered asset bundle",
                ));
            }
            Ok(uri.to_owned())
        })?;
    }
    Ok(())
}

/// Pure resource merge: remap every standard material reference, preserving UV
/// transforms, sampler metadata and SSS profiles across conflicting scene IDs.
pub fn merge_material_bundle(
    scene: &SceneDocument,
    bundle: &SceneDocument,
    root_material: &str,
) -> Result<(SceneDocument, String)> {
    bundle.validate()?;
    if !matches!(
        bundle.assets.get(root_material),
        Some(AssetDocument::Material(_))
    ) {
        return Err(invalid("bundle root is not a material"));
    }
    let prefix = format!("library-{}", uuid::Uuid::new_v4());
    let ids: BTreeMap<_, _> = bundle
        .assets
        .keys()
        .enumerate()
        .map(|(index, id)| (id.clone(), format!("{prefix}/{index}")))
        .collect();
    let mut document = scene.clone();
    let mut images = BTreeMap::new();
    let mut textures = BTreeMap::new();
    for (old, asset) in &bundle.assets {
        let mut asset = asset.clone();
        match &mut asset {
            AssetDocument::Material(material) => remap_material(material, &ids)?,
            AssetDocument::Texture(TextureDocument::Native {
                image_id,
                texture_id,
                ..
            }) => {
                // A copied native image has a new URI. Retaining the source
                // identity would collide when adding the bundle back to its
                // original scene. Preserve sharing only within this instance.
                let next_image = format!("{prefix}/image/{}", images.len());
                image_id.clone_from(images.entry(image_id.clone()).or_insert(next_image));
                let next_texture = format!("{prefix}/texture/{}", textures.len());
                texture_id.clone_from(textures.entry(texture_id.clone()).or_insert(next_texture));
            }
            AssetDocument::Texture(_) | AssetDocument::SssProfile(_) => (),
            _ => {
                return Err(invalid(
                    "only material resources can be merged from a material bundle",
                ));
            }
        }
        document.assets.insert(ids[old].clone(), asset);
    }
    document.validate()?;
    Ok((document, ids[root_material].clone()))
}

fn remap_material(material: &mut MaterialDocument, ids: &BTreeMap<String, String>) -> Result<()> {
    let slots = match material {
        MaterialDocument::Physical(material) => {
            if let Some(id) = &mut material.sss_profile {
                *id = remap_id(id, ids)?;
            }
            &mut material.data.textures
        }
        MaterialDocument::Phong(material) => &mut material.textures,
        MaterialDocument::Unlit(material) => &mut material.textures,
        MaterialDocument::Gltf {
            overrides: Some(material),
            ..
        } => return remap_material(material, ids),
        MaterialDocument::Gltf {
            overrides: None, ..
        } => {
            return Err(invalid(
                "load a glTF material before saving it to the library",
            ));
        }
        MaterialDocument::Custom(_) => {
            return Err(invalid(
                "custom materials require a dedicated portable asset codec",
            ));
        }
    };
    for slot in slots.values_mut() {
        if let Some(id) = &mut slot.asset {
            *id = remap_id(id, ids)?;
        }
    }
    Ok(())
}

fn remap_id(id: &str, ids: &BTreeMap<String, String>) -> Result<String> {
    ids.get(id)
        .cloned()
        .ok_or_else(|| invalid(format!("material dependency '{id}' is absent")))
}

#[cfg(test)]
#[path = "usage_tests.rs"]
mod tests;
