//! Gaussian source import and reusable scene instances. Loading is an isolated
//! document transaction; neither failed decoding nor a failed runtime rebuild
//! replaces the caller's scene. External PLY/MGS files retain their source URI.
//! Native Gaussian and explicit Memory Grove surfel imports use immutable,
//! content-addressed staging before Save writes their owned binary sidecars.
//! Their original paths are retained only as editor provenance.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use myth::prelude::{GaussianInstance, GaussianNativeSurfaceSettings};
use myth::resources::GaussianAssetHandle;
use myth_scene_io::{
    AssetDocument, GaussianDocument, GaussianSourceDocument, LoadedScene, NodeDocument, NodeId,
    Result, SceneDocument, SceneIoError,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::scene::session::EditorSession;
use crate::scene::workflow;

const METADATA_KEY: &str = "myth.editor.gaussian-imports.v1";
const MAX_SURFEL_BYTES: u64 = 16 + 256 * 12 + 120_000 * 44;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GaussianImportFormat {
    #[default]
    Auto,
    Ply,
    Mgs,
    Native,
    MemoryGroveSurfels,
}

impl GaussianImportFormat {
    /// Only extensions with an explicit format contract are detected. In
    /// particular, a generic `.bin` file is never guessed to be a surfel file.
    #[must_use]
    pub fn detect(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "ply" => Some(Self::Ply),
            "mgs" => Some(Self::Mgs),
            "myth-gaussian" => Some(Self::Native),
            "surfels" => Some(Self::MemoryGroveSurfels),
            _ => None,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Detect from extension",
            Self::Ply => "Gaussian PLY",
            Self::Mgs => "Myth Gaussian Stream",
            Self::Native => "Native Gaussian",
            Self::MemoryGroveSurfels => "Memory Grove leaf surfaces (MGROVE1)",
        }
    }
}

/// Editor provenance, independent of the scene's rebased runtime asset URI.
/// `original_source` is informative; loading a saved native asset never needs
/// the original surfel file. Defaults belong to the imported asset, so a new
/// instance does not unexpectedly inherit another instance's edited settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaussianImportSource {
    pub name: String,
    pub original_source: PathBuf,
    pub format: GaussianImportFormat,
    pub content_sha256: Option<String>,
    pub defaults: GaussianDocument,
}

#[must_use]
pub fn source_info(document: &SceneDocument, asset_id: &str) -> Option<GaussianImportSource> {
    serde_json::from_value(
        document
            .editor_metadata
            .get(METADATA_KEY)?
            .get(asset_id)?
            .clone(),
    )
    .ok()
}

/// Import one source and select its new root instance. Importing the same
/// external source again reuses its existing asset, while all instances retain
/// independent transforms, visibility, presentation and surface settings.
pub async fn import(
    mut session: EditorSession,
    path: PathBuf,
    format: GaussianImportFormat,
) -> Result<(EditorSession, LoadedScene)> {
    let path = crate::project::assets::ordinary_path(std::fs::canonicalize(path)?);
    if !path.is_file() {
        return Err(invalid("Choose a Gaussian source file, not a directory."));
    }
    let format = if format == GaussianImportFormat::Auto {
        GaussianImportFormat::detect(&path).ok_or_else(|| {
            invalid("Choose a .ply, .mgs, .myth-gaussian or .surfels file. Generic .bin files require an explicit format selection.")
        })?
    } else {
        format
    };
    let (source, content_sha256) = source_document(&path, format)?;
    let mut document = session.document.clone();
    let asset_id = find_existing(
        &document,
        &session.asset_base,
        &path,
        &source,
        content_sha256.as_deref(),
    )?
    .unwrap_or_else(|| format!("gaussian-{}", uuid::Uuid::new_v4()));
    if !document.assets.contains_key(&asset_id) {
        document
            .assets
            .insert(asset_id.clone(), AssetDocument::Gaussian(source));
        let defaults = initial_component(asset_id.clone(), format)?;
        let info = GaussianImportSource {
            name: source_name(&path),
            original_source: path,
            format,
            content_sha256,
            defaults,
        };
        let entries = document
            .editor_metadata
            .entry(METADATA_KEY.into())
            .or_insert_with(|| serde_json::json!({}));
        entries
            .as_object_mut()
            .ok_or_else(|| invalid("Gaussian source metadata is not an object."))?
            .insert(
                asset_id.clone(),
                serde_json::to_value(info).map_err(|error| invalid(error.to_string()))?,
            );
    }
    let selected = append_instance(&mut document, &asset_id)?;
    document.rebase_assets(&session.asset_base, &session.asset_base)?;
    let mut loaded = workflow::instantiate_document(&document, &session.asset_base).await?;
    workflow::resolve_inspector_assets(&mut document, &mut loaded)?;
    session.apply_document("Import Gaussian asset", document)?;
    session.selected = Some(selected);
    Ok((session, loaded))
}

/// Create another scene instance from an already imported source. No original
/// import path is consulted; saved native sidecars work after moving a project.
pub async fn instantiate_asset(
    mut session: EditorSession,
    asset_id: &str,
) -> Result<(EditorSession, LoadedScene)> {
    let mut document = session.document.clone();
    let selected = append_instance(&mut document, asset_id)?;
    let mut loaded = workflow::instantiate_document(&document, &session.asset_base).await?;
    workflow::resolve_inspector_assets(&mut document, &mut loaded)?;
    session.apply_document("Instantiate Gaussian asset", document)?;
    session.selected = Some(selected);
    Ok((session, loaded))
}

fn append_instance(document: &mut SceneDocument, asset_id: &str) -> Result<NodeId> {
    let Some(AssetDocument::Gaussian(source)) = document.assets.get(asset_id) else {
        return Err(invalid("The selected asset is not a Gaussian source."));
    };
    let info = source_info(document, asset_id);
    let name = info.as_ref().map_or_else(
        || source_name(Path::new(source_uri(source))),
        |info| info.name.clone(),
    );
    let component = if let Some(info) = info {
        let mut component = info.defaults;
        component.asset = asset_id.into();
        component.validate()?;
        component
    } else {
        initial_component(asset_id.into(), GaussianImportFormat::Native)?
    };
    let id = format!("gaussian-instance-{}", uuid::Uuid::new_v4());
    let mut node = NodeDocument::new(id.clone());
    node.name = Some(name);
    node.gaussian = Some(component);
    document.nodes.push(node);
    document.roots.push(id.clone());
    crate::scene::node_policy::set_select_as_unit(document, &id, true)?;
    document.validate()?;
    Ok(id)
}

fn initial_component(asset_id: String, format: GaussianImportFormat) -> Result<GaussianDocument> {
    let mut instance = GaussianInstance::new(GaussianAssetHandle::default());
    if format == GaussianImportFormat::MemoryGroveSurfels {
        // MGROVE1 encodes known linear albedo, not captured radiance. Enable its
        // native surface lighting instead of displaying it as an unlit scan.
        let mut native = GaussianNativeSurfaceSettings::max_density_plane();
        let material = native.material_mut();
        material.set_roughness(0.68).map_err(invalid)?;
        material.set_metalness(0.0).map_err(invalid)?;
        material.set_baked_radiance_strength(0.0).map_err(invalid)?;
        material.set_direct_strength(1.0).map_err(invalid)?;
        material.set_ibl_strength(0.55).map_err(invalid)?;
        material.set_ambient_strength(1.0).map_err(invalid)?;
        material.set_receive_shadows(true);
        instance.native_surface = native;
        instance.cast_shadows = true;
    }
    GaussianDocument::from_runtime(&instance, asset_id)
}

fn source_document(
    path: &Path,
    format: GaussianImportFormat,
) -> Result<(GaussianSourceDocument, Option<String>)> {
    let uri = path.to_string_lossy().replace('\\', "/");
    let source = match format {
        GaussianImportFormat::Ply => GaussianSourceDocument::Ply { uri },
        GaussianImportFormat::Mgs => GaussianSourceDocument::Mgs { uri },
        GaussianImportFormat::Native => {
            let mut bytes = Vec::new();
            std::fs::File::open(path)?
                .take(myth::assets::native_gaussian::MAX_NATIVE_GAUSSIAN_BYTES + 1)
                .read_to_end(&mut bytes)?;
            // Validate before publishing the immutable cache entry. Importing a
            // changed file creates a new asset; existing instances retain the
            // earlier bytes, even when the scene has not been saved yet.
            myth::assets::native_gaussian::decode_gaussian(&bytes)
                .map_err(|error| SceneIoError::Asset(error.to_string()))?;
            let digest = format!("{:x}", Sha256::digest(&bytes));
            return Ok((
                GaussianSourceDocument::Native {
                    uri: stage_native(&bytes, &digest)?,
                },
                Some(digest),
            ));
        }
        GaussianImportFormat::MemoryGroveSurfels => {
            let mut bytes = Vec::new();
            std::fs::File::open(path)?
                .take(MAX_SURFEL_BYTES + 1)
                .read_to_end(&mut bytes)?;
            if bytes.len() as u64 > MAX_SURFEL_BYTES {
                return Err(invalid(
                    "Memory Grove leaf surfaces exceed the 120,000 surfel format limit.",
                ));
            }
            // The shared decoder validates MGROVE1 magic, exact record lengths,
            // palette values, transforms and the format's count limits.
            let asset = showcase::grove::load_canopy(&bytes, false).map_err(SceneIoError::Asset)?;
            let native = myth::assets::native_gaussian::encode_gaussian(&asset)
                .map_err(|error| SceneIoError::Asset(error.to_string()))?;
            let digest = format!("{:x}", Sha256::digest(&native));
            return Ok((
                GaussianSourceDocument::Native {
                    uri: stage_native(&native, &digest)?,
                },
                Some(digest),
            ));
        }
        GaussianImportFormat::Auto => {
            return Err(invalid("Choose a concrete Gaussian import format."));
        }
    };
    Ok((source, None))
}

fn find_existing(
    document: &SceneDocument,
    base: &Path,
    original: &Path,
    source: &GaussianSourceDocument,
    digest: Option<&str>,
) -> Result<Option<String>> {
    for (id, asset) in &document.assets {
        let AssetDocument::Gaussian(existing) = asset else {
            continue;
        };
        if let Some(digest) = digest {
            if let Some(info) = source_info(document, id)
                && info.original_source == original
                && info.content_sha256.as_deref() == Some(digest)
            {
                return Ok(Some(id.clone()));
            }
        } else if std::mem::discriminant(existing) == std::mem::discriminant(source) {
            let uri = myth_scene_io::resolve_asset_uri(base, source_uri(existing))?;
            if let Ok(path) = std::fs::canonicalize(uri)
                && crate::project::assets::ordinary_path(path) == original
            {
                return Ok(Some(id.clone()));
            }
        }
    }
    Ok(None)
}

fn source_uri(source: &GaussianSourceDocument) -> &str {
    match source {
        GaussianSourceDocument::Ply { uri }
        | GaussianSourceDocument::Mgs { uri }
        | GaussianSourceDocument::Native { uri } => uri,
    }
}

fn source_name(path: &Path) -> String {
    path.file_stem().map_or_else(
        || "Gaussian".into(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn stage_native(bytes: &[u8], digest: &str) -> Result<String> {
    let directory = std::env::temp_dir().join("myth-editor-gaussian-imports");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("{digest}.myth-gaussian"));
    if !path.try_exists()? {
        let temporary = directory.join(format!("{}.tmp", uuid::Uuid::new_v4()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        let result = (|| -> std::io::Result<()> {
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            // Publishing an immutable cache entry must never overwrite another
            // import's file, including simultaneous imports of the same source.
            match std::fs::hard_link(&temporary, &path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
                Err(error) => Err(error),
            }
        })();
        let _ = std::fs::remove_file(&temporary);
        result?;
    }
    let mut existing = Vec::new();
    std::fs::File::open(&path)?
        .take(bytes.len() as u64 + 1)
        .read_to_end(&mut existing)?;
    if existing != bytes {
        return Err(SceneIoError::Asset(
            "Gaussian import cache conflicts with its content hash.".into(),
        ));
    }
    Ok(path.to_string_lossy().replace('\\', "/"))
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(message.to_string())
}
