//! Runtime loading for Myth Gaussian Package documents.
//!
//! Package resources are resolved through their logical catalog rather than
//! through filesystem enumeration or format-specific path guessing. Every
//! fetched resource is checked against its declared length and SHA-256 before
//! a decoder can observe it.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::Arc;

#[cfg(feature = "3dgs-sog")]
use futures::{StreamExt as _, TryStreamExt as _};
#[cfg(feature = "3dgs-voxel")]
use glam::Quat;
use myth_core::{AssetError, Error, Result};
#[cfg(feature = "3dgs-voxel")]
use myth_gaussian::package::GaussianPackageCompanionFormat;
#[cfg(feature = "3dgs-sog")]
use myth_gaussian::package::GaussianStreamedSogCompatibility;
use myth_gaussian::package::{
    GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES, GaussianContentFormat, GaussianPackage,
    GaussianPackageCompanionKind, GaussianPackageResource, GaussianPackageTransform,
    GaussianSpzFrame, parse_gaussian_package,
};
use myth_resources::gaussian_splat::GaussianAsset;
use myth_resources::{GaussianAssetHandle, PrefabHandle, VoxelCollisionHandle};
use sha2::{Digest as _, Sha256};

use crate::AssetServer;
use crate::io::{AssetReadCancellation, AssetReaderVariant, AssetSource, asset_source_for_log};
use crate::server::{CommittedGaussianAssetLease, GaussianAssetTransactionLease};
use crate::stream_retry::{
    STREAM_TRANSPORT_RETRY_BASE_DELAY, STREAM_TRANSPORT_RETRY_LIMIT,
    is_transient_stream_transport_error, stream_transport_retry_delay,
    wait_for_stream_transport_retry,
};

/// Loaded experience document and its visual Gaussian runtime asset.
///
/// Streamed content is considered loaded once its manifest and bootstrap
/// representation have settled; finer pages remain governed by the normal
/// out-of-core runtime.
///
/// This value is also the ownership token for anonymous package resources.
/// Keep at least one clone alive for as long as a scene uses any handle
/// returned by [`Self::visual`], [`Self::collision`], or
/// [`Self::relighting_proxy`]. Before releasing the final clone, detach those
/// handles from the scene and finish any render work that can still observe
/// them. The final clone reclaims the package-owned resource closure; cached
/// streaming visuals remain owned by the [`AssetServer`].
#[derive(Clone, Debug)]
pub struct GaussianPackageAsset {
    document: Arc<GaussianPackage>,
    visual: GaussianAssetHandle,
    collision: Option<GaussianPackageCollisionBinding>,
    relighting_proxy: Option<GaussianPackageRelightingBinding>,
    source: Arc<str>,
    _lease: Arc<GaussianPackageAssetLease>,
}

/// Engine-owned lifetime receipt for every anonymous resource published by a
/// loaded package.
///
/// The public bindings deliberately stay plain handles. Ownership instead
/// follows the package value and is shared by all of its clones, preventing an
/// early release by stale-request cleanup while another clone is still live.
struct GaussianPackageAssetLease {
    assets: AssetServer,
    package_owned_visual: Option<GaussianAssetHandle>,
    collision: Option<VoxelCollisionHandle>,
    relighting_prefab: Option<PrefabHandle>,
    #[cfg(feature = "gltf")]
    relighting_assets: Option<crate::loaders::gltf::PackageGltfAssetReceipt>,
}

impl std::fmt::Debug for GaussianPackageAssetLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaussianPackageAssetLease")
            .field("package_owned_visual", &self.package_owned_visual)
            .field("collision", &self.collision)
            .field("relighting_prefab", &self.relighting_prefab)
            .finish_non_exhaustive()
    }
}

impl Drop for GaussianPackageAssetLease {
    fn drop(&mut self) {
        if let Some(handle) = self.relighting_prefab.take() {
            self.assets.prefabs.remove(handle);
        }
        #[cfg(feature = "gltf")]
        if let Some(receipt) = self.relighting_assets.take() {
            receipt.release(&self.assets);
        }
        #[cfg(feature = "3dgs-voxel")]
        if let Some(handle) = self.collision.take() {
            self.assets.voxel_collisions.remove(handle);
        }
        if let Some(handle) = self.package_owned_visual.take() {
            self.assets.gaussian_assets.remove(handle);
        }
    }
}

/// Loaded collision companion and its effective asset-local to package-local
/// transform.
///
/// Format canonicalization is already composed into this transform. For
/// PlayCanvas voxel 1.1 this includes the 180-degree Y-axis adapter into
/// Myth Gaussian render-local space; callers must not apply it a second time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianPackageCollisionBinding {
    handle: VoxelCollisionHandle,
    resource_to_package: GaussianPackageTransform,
}

impl GaussianPackageCollisionBinding {
    #[must_use]
    pub const fn handle(self) -> VoxelCollisionHandle {
        self.handle
    }

    #[must_use]
    pub const fn resource_to_package(self) -> GaussianPackageTransform {
        self.resource_to_package
    }
}

/// Loaded glTF relighting proxy and its package-local transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianPackageRelightingBinding {
    handle: PrefabHandle,
    resource_to_package: GaussianPackageTransform,
    #[cfg(feature = "gltf")]
    verification_receipt:
        Option<crate::relighting_proxy::GaussianRelightingProxyVerificationReceipt>,
}

impl GaussianPackageRelightingBinding {
    #[must_use]
    pub const fn handle(self) -> PrefabHandle {
        self.handle
    }

    #[must_use]
    pub const fn resource_to_package(self) -> GaussianPackageTransform {
        self.resource_to_package
    }

    /// Admission-time proof for an authored `relighting` object.
    ///
    /// A proxy attached to a Package whose `relighting` field is explicit
    /// JSON `null` is still loadable, but returns `None` and remains inactive.
    #[cfg(feature = "gltf")]
    #[must_use]
    pub const fn verification_receipt(
        self,
    ) -> Option<crate::relighting_proxy::GaussianRelightingProxyVerificationReceipt> {
        self.verification_receipt
    }
}

impl GaussianPackageAsset {
    /// Immutable validated package document.
    #[inline]
    #[must_use]
    pub fn document(&self) -> &GaussianPackage {
        &self.document
    }

    /// Visual Gaussian asset or streamed metadata handle.
    #[inline]
    #[must_use]
    pub const fn visual(&self) -> GaussianAssetHandle {
        self.visual
    }

    /// Optional collision companion.
    #[inline]
    #[must_use]
    pub const fn collision(&self) -> Option<GaussianPackageCollisionBinding> {
        self.collision
    }

    /// Optional relighting-proxy companion.
    #[inline]
    #[must_use]
    pub const fn relighting_proxy(&self) -> Option<GaussianPackageRelightingBinding> {
        self.relighting_proxy
    }

    /// Original package path or URL.
    #[inline]
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Releases this package owner's claim on its runtime resources.
    ///
    /// Cloned package values share one ownership lease. Consequently this
    /// consumes only the current clone; anonymous resources are reclaimed when
    /// the final clone is released. Deterministically cached streaming visuals
    /// remain owned by the [`AssetServer`] and are never removed by a package.
    pub fn release(self) {
        drop(self);
    }
}

#[derive(Clone)]
pub(crate) struct CatalogResource {
    byte_length: u64,
    sha256: Box<str>,
}

/// Transport-independent resolver used by package-aware decoders and the
/// Gaussian stream scheduler.
#[derive(Clone)]
pub(crate) enum AssetResourceResolver {
    Unrestricted(AssetReaderVariant),
    Catalog {
        reader: AssetReaderVariant,
        resources: Arc<BTreeMap<String, CatalogResource>>,
        scope: Arc<str>,
    },
}

impl AssetResourceResolver {
    #[cfg(feature = "3dgs-sog")]
    pub(crate) const fn unrestricted(reader: AssetReaderVariant) -> Self {
        Self::Unrestricted(reader)
    }

    fn catalog(reader: AssetReaderVariant, resources: &[GaussianPackageResource]) -> Self {
        let resources = resources
            .iter()
            .map(|resource| {
                (
                    resource.uri().to_string(),
                    CatalogResource {
                        byte_length: resource.byte_length(),
                        sha256: resource.sha256().into(),
                    },
                )
            })
            .collect();
        Self::Catalog {
            reader,
            resources: Arc::new(resources),
            scope: Arc::from(""),
        }
    }

    pub(crate) fn scoped_to_resource(&self, uri: &str) -> Result<Self> {
        match self {
            Self::Unrestricted(reader) => Ok(Self::Unrestricted(reader.scoped_to_resource(uri)?)),
            Self::Catalog {
                reader,
                resources,
                scope,
            } => {
                let logical_uri = resolve_logical_uri(scope, uri)?;
                if !resources.contains_key(&logical_uri) {
                    return Err(undeclared_resource_error(&logical_uri));
                }
                let parent = logical_uri
                    .rsplit_once('/')
                    .map_or("", |(parent, _)| parent);
                Ok(Self::Catalog {
                    reader: reader.clone(),
                    resources: Arc::clone(resources),
                    scope: Arc::from(parent),
                })
            }
        }
    }

    /// Returns the physical reader rooted beside one declared logical
    /// resource. This is used only after a format-specific manifest has been
    /// authenticated and its complete dependency catalog has been matched
    /// against this package resolver.
    pub(crate) fn reader_scoped_to_resource(&self, uri: &str) -> Result<AssetReaderVariant> {
        match self {
            Self::Unrestricted(reader) => reader.scoped_to_resource(uri),
            Self::Catalog {
                reader,
                resources,
                scope,
            } => {
                let logical_uri = resolve_logical_uri(scope, uri)?;
                if !resources.contains_key(&logical_uri) {
                    return Err(undeclared_resource_error(&logical_uri));
                }
                reader.scoped_to_resource(&logical_uri)
            }
        }
    }

    /// Proves that one authenticated child manifest names exactly the same
    /// immutable object as the enclosing package catalog.
    pub(crate) fn verify_catalog_binding(
        &self,
        uri: &str,
        byte_length: u64,
        sha256: &str,
    ) -> Result<()> {
        let Self::Catalog {
            resources, scope, ..
        } = self
        else {
            return Ok(());
        };
        let logical_uri = resolve_logical_uri(scope, uri)?;
        let resource = resources
            .get(&logical_uri)
            .ok_or_else(|| undeclared_resource_error(&logical_uri))?;
        if resource.byte_length != byte_length || resource.sha256.as_ref() != sha256 {
            return Err(Error::Asset(AssetError::InvalidData(format!(
                "package resource '{logical_uri}' does not match the authenticated child \
                 manifest length and SHA-256"
            ))));
        }
        Ok(())
    }

    pub(crate) async fn read_bytes_limited(&self, uri: &str, max_bytes: u64) -> Result<Vec<u8>> {
        self.read_bytes_limited_cancellable(uri, max_bytes, AssetReadCancellation::default())
            .await
    }

    #[cfg(feature = "gltf")]
    pub(crate) async fn read_bytes(&self, uri: &str) -> Result<Vec<u8>> {
        #[cfg(target_arch = "wasm32")]
        const MAX_RUNTIME_RESOURCE_BYTES: u64 = 256 * 1024 * 1024;
        #[cfg(not(target_arch = "wasm32"))]
        const MAX_RUNTIME_RESOURCE_BYTES: u64 = 1024 * 1024 * 1024;
        self.read_bytes_limited(uri, MAX_RUNTIME_RESOURCE_BYTES)
            .await
    }

    pub(crate) async fn read_bytes_limited_cancellable(
        &self,
        uri: &str,
        max_bytes: u64,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        match self {
            Self::Unrestricted(reader) => {
                reader
                    .read_bytes_limited_cancellable(uri, max_bytes, cancellation)
                    .await
            }
            Self::Catalog {
                reader,
                resources,
                scope,
            } => {
                let logical_uri = resolve_logical_uri(scope, uri)?;
                let resource = resources
                    .get(&logical_uri)
                    .ok_or_else(|| undeclared_resource_error(&logical_uri))?;
                if resource.byte_length > max_bytes {
                    return Err(Error::Asset(AssetError::InvalidData(format!(
                        "package resource '{logical_uri}' has {} bytes, exceeding the \
                         {max_bytes} byte decoder limit",
                        resource.byte_length
                    ))));
                }
                let bytes = reader
                    .read_bytes_limited_cancellable(
                        &logical_uri,
                        resource.byte_length,
                        cancellation,
                    )
                    .await?;
                verify_resource_bytes(&logical_uri, resource, &bytes)?;
                Ok(bytes)
            }
        }
    }
}

fn resolve_logical_uri(scope: &str, reference: &str) -> Result<String> {
    if reference.is_empty()
        || reference.starts_with(['/', '\\'])
        || reference.contains('\\')
        || reference.contains(['?', '#', '%'])
        || reference
            .split('/')
            .any(|part| part.is_empty() || matches!(part, "." | ".."))
    {
        return Err(Error::Asset(AssetError::Format(
            "package resource reference is not a safe relative URI".to_string(),
        )));
    }
    if scope.is_empty() {
        Ok(reference.to_string())
    } else {
        Ok(format!("{scope}/{reference}"))
    }
}

fn undeclared_resource_error(uri: &str) -> Error {
    Error::Asset(AssetError::InvalidData(format!(
        "package payload references undeclared resource '{uri}'"
    )))
}

fn verify_resource_bytes(uri: &str, resource: &CatalogResource, bytes: &[u8]) -> Result<()> {
    if bytes.len() as u64 != resource.byte_length {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "package resource '{uri}' has {} bytes, expected {}",
            bytes.len(),
            resource.byte_length
        ))));
    }
    let digest = format!("{:x}", Sha256::digest(bytes));
    if digest != resource.sha256.as_ref() {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "package resource '{uri}' failed SHA-256 verification"
        ))));
    }
    Ok(())
}

/// Retries only a package metadata read whose failure is transport-transient.
/// Parsing and catalog/integrity validation remain outside this boundary, so
/// immutable malformed input never consumes retry attempts.
async fn read_package_metadata_with_retry<F, Fut>(mut read: F) -> Result<Vec<u8>>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<Vec<u8>>>,
{
    let mut retries_used = 0;
    loop {
        match read().await {
            Ok(bytes) => return Ok(bytes),
            Err(error)
                if is_transient_stream_transport_error(&error)
                    && retries_used < STREAM_TRANSPORT_RETRY_LIMIT =>
            {
                let delay =
                    stream_transport_retry_delay(STREAM_TRANSPORT_RETRY_BASE_DELAY, retries_used)
                        .expect("the shared retry curve covers every admitted retry");
                retries_used += 1;
                wait_for_stream_transport_retry(delay).await;
            }
            Err(error) => return Err(error),
        }
    }
}

pub(crate) async fn load_gaussian_package_asset(
    assets: &AssetServer,
    source: impl AssetSource,
) -> Result<GaussianPackageAsset> {
    let source_uri = source.uri().into_owned();
    let source_label = asset_source_for_log(&source_uri);
    let filename = source.filename().ok_or_else(|| {
        Error::Asset(AssetError::Format(format!(
            "Gaussian package '{source_label}' has no filename"
        )))
    })?;
    let reader = AssetReaderVariant::new(&source)?;
    let maximum = u64::try_from(GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES)
        .expect("package document limit fits u64");
    let bytes =
        read_package_metadata_with_retry(|| reader.read_bytes_limited(filename.as_ref(), maximum))
            .await
            .map_err(|error| {
                Error::Asset(AssetError::Format(format!(
                    "Failed to read Gaussian package '{source_label}': {error}"
                )))
            })?;
    let document = Arc::new(parse_gaussian_package(&bytes).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "Failed to parse Gaussian package '{source_label}': {error}"
        )))
    })?);
    let resolver = AssetResourceResolver::catalog(reader, document.resources());
    let entry = document
        .resource(document.content().entry())
        .expect("validated package content entry exists");
    let visual = load_package_visual(assets, &source_uri, &document, &resolver, entry).await?;
    let companions = load_package_companions(assets, &document, &resolver).await?;
    let CommittedGaussianAssetLease {
        handle: visual,
        package_owned,
    } = visual.commit();
    let PackageCompanionCommit {
        collision,
        relighting_proxy,
        #[cfg(feature = "gltf")]
        relighting_assets,
    } = companions.commit();

    let lease = Arc::new(GaussianPackageAssetLease {
        assets: assets.clone(),
        package_owned_visual: package_owned.then_some(visual),
        collision: collision.map(GaussianPackageCollisionBinding::handle),
        relighting_prefab: relighting_proxy.map(GaussianPackageRelightingBinding::handle),
        #[cfg(feature = "gltf")]
        relighting_assets,
    });

    Ok(GaussianPackageAsset {
        document,
        visual,
        collision,
        relighting_proxy,
        source: source_uri.into(),
        _lease: lease,
    })
}

struct PackageCompanionCommit {
    collision: Option<GaussianPackageCollisionBinding>,
    relighting_proxy: Option<GaussianPackageRelightingBinding>,
    #[cfg(feature = "gltf")]
    relighting_assets: Option<crate::loaders::gltf::PackageGltfAssetReceipt>,
}

/// Attempt-scoped owner for package companions.
///
/// This guard lives across every companion await. Returning an error or
/// cancelling the package future therefore rolls back all assets published by
/// earlier companions. A successful package transfers the exact receipt into
/// its clone-shared lifetime lease.
struct PackageCompanionTransaction {
    assets: AssetServer,
    collision: Option<GaussianPackageCollisionBinding>,
    relighting_proxy: Option<GaussianPackageRelightingBinding>,
    #[cfg(feature = "gltf")]
    relighting_assets: Option<crate::loaders::gltf::PackageGltfAssetReceipt>,
    committed: bool,
}

impl PackageCompanionTransaction {
    fn new(assets: &AssetServer) -> Self {
        Self {
            assets: assets.clone(),
            collision: None,
            relighting_proxy: None,
            #[cfg(feature = "gltf")]
            relighting_assets: None,
            committed: false,
        }
    }

    fn commit(mut self) -> PackageCompanionCommit {
        self.committed = true;
        PackageCompanionCommit {
            collision: self.collision.take(),
            relighting_proxy: self.relighting_proxy.take(),
            #[cfg(feature = "gltf")]
            relighting_assets: self.relighting_assets.take(),
        }
    }
}

impl Drop for PackageCompanionTransaction {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Some(binding) = self.relighting_proxy.take() {
            self.assets.prefabs.remove(binding.handle());
        }
        #[cfg(feature = "gltf")]
        if let Some(receipt) = self.relighting_assets.take() {
            receipt.release(&self.assets);
        }
        #[cfg(feature = "3dgs-voxel")]
        if let Some(binding) = self.collision.take() {
            self.assets.voxel_collisions.remove(binding.handle());
        }
    }
}

#[cfg(any(feature = "3dgs-voxel", feature = "gltf"))]
async fn load_package_companions(
    assets: &AssetServer,
    package: &GaussianPackage,
    resolver: &AssetResourceResolver,
) -> Result<PackageCompanionTransaction> {
    let mut transaction = PackageCompanionTransaction::new(assets);
    for companion in package.companions() {
        match companion.kind() {
            GaussianPackageCompanionKind::Collision => {
                #[cfg(feature = "3dgs-voxel")]
                {
                    let resource = package
                        .resource(companion.resource())
                        .expect("validated companion resource exists");
                    let asset = load_package_voxel(resolver, resource, companion.format()).await?;
                    let resource_to_package =
                        playcanvas_voxel_to_package_transform(companion.resource_to_package())?;
                    transaction.collision = Some(GaussianPackageCollisionBinding {
                        handle: assets.voxel_collisions.add(asset),
                        resource_to_package,
                    });
                }
                #[cfg(not(feature = "3dgs-voxel"))]
                {
                    return Err(feature_not_enabled("3dgs-voxel"));
                }
            }
            GaussianPackageCompanionKind::RelightingProxy => {
                #[cfg(feature = "gltf")]
                {
                    let resource = package
                        .resource(companion.resource())
                        .expect("validated companion resource exists");
                    let load = async {
                        let scoped = resolver.scoped_to_resource(resource.uri())?;
                        let filename = resource.uri().rsplit('/').next().unwrap_or(resource.uri());
                        let bytes = if package.relighting().is_some() {
                            scoped
                                .read_bytes_limited(
                                    filename,
                                    crate::relighting_proxy::GAUSSIAN_RELIGHTING_PROXY_MAX_SOURCE_BYTES,
                                )
                                .await?
                        } else {
                            scoped.read_bytes(filename).await?
                        };
                        let verification_plan = package
                            .relighting()
                            .is_some()
                            .then(|| {
                                crate::relighting_proxy::GaussianRelightingProxyVerificationPlan::from_glb_bytes(
                                    &bytes,
                                )
                            })
                            .transpose()
                            .map_err(relighting_proxy_verification_error)?;
                        let load = crate::loaders::GltfLoader::load_with_package_resolver(
                            bytes,
                            scoped,
                            Arc::new(assets.clone()),
                        )
                        .await?;
                        Ok::<_, Error>((load, verification_plan))
                    }
                    .await;
                    let (load, verification_plan) = load?;
                    let crate::loaders::gltf::PackageGltfLoad {
                        prefab,
                        assets: relighting_assets,
                    } = load;
                    // Transfer decoded ownership before any fallible post-decode
                    // verification. Transaction rollback then reclaims the full
                    // geometry/material/image/texture closure on every error.
                    transaction.relighting_assets = Some(relighting_assets);
                    let verification_receipt = verification_plan
                        .map(|plan| plan.verify_decoded(&prefab, assets))
                        .transpose()
                        .map_err(relighting_proxy_verification_error)?;
                    transaction.relighting_proxy = Some(GaussianPackageRelightingBinding {
                        handle: assets.prefabs.add(prefab),
                        resource_to_package: companion.resource_to_package(),
                        verification_receipt,
                    });
                }
                #[cfg(not(feature = "gltf"))]
                {
                    return Err(feature_not_enabled("gltf"));
                }
            }
        }
    }
    Ok(transaction)
}

#[cfg(feature = "gltf")]
fn relighting_proxy_verification_error(
    error: crate::relighting_proxy::GaussianRelightingProxyVerificationError,
) -> Error {
    Error::Asset(AssetError::InvalidData(format!(
        "relighting proxy failed {} at {}: {}",
        error.code().as_str(),
        error.pointer(),
        error.message()
    )))
}

#[cfg(not(any(feature = "3dgs-voxel", feature = "gltf")))]
fn load_package_companions(
    _assets: &AssetServer,
    package: &GaussianPackage,
    _resolver: &AssetResourceResolver,
) -> std::future::Ready<Result<PackageCompanionTransaction>> {
    let result = match package
        .companions()
        .first()
        .map(myth_gaussian::package::GaussianPackageCompanion::kind)
    {
        Some(GaussianPackageCompanionKind::Collision) => Err(feature_not_enabled("3dgs-voxel")),
        Some(GaussianPackageCompanionKind::RelightingProxy) => Err(feature_not_enabled("gltf")),
        None => Ok(PackageCompanionTransaction::new(_assets)),
    };
    std::future::ready(result)
}

#[cfg(feature = "3dgs-voxel")]
fn playcanvas_voxel_to_package_transform(
    authored: GaussianPackageTransform,
) -> Result<GaussianPackageTransform> {
    // Voxel 1.1 is stored in PlayCanvas render space. Its decoder-canonical
    // frame for Myth is a 180-degree Y rotation into Gaussian render-local
    // space. The authored Package transform starts after that canonicalization.
    //
    // The adapter commutes with the positive diagonal authored scale, so the
    // composed affine transform remains representable by the Package TRS
    // contract without introducing a forbidden negative scale.
    let rotation = (Quat::from_array(authored.rotation())
        * Quat::from_rotation_y(std::f32::consts::PI))
    .normalize();
    GaussianPackageTransform::new(
        authored.translation(),
        rotation.to_array(),
        authored.scale(),
    )
    .map_err(|error| {
        Error::Asset(AssetError::InvalidData(format!(
            "invalid effective voxel companion transform: {error}"
        )))
    })
}

#[cfg(feature = "3dgs-voxel")]
async fn load_package_voxel(
    resolver: &AssetResourceResolver,
    resource: &GaussianPackageResource,
    format: GaussianPackageCompanionFormat,
) -> Result<myth_resources::VoxelCollisionAsset> {
    let scoped = resolver.scoped_to_resource(resource.uri())?;
    let filename = resource.uri().rsplit('/').next().unwrap_or(resource.uri());
    match format {
        GaussianPackageCompanionFormat::PlayCanvasVoxelZip => {
            let bytes = scoped
                .read_bytes_limited(filename, crate::loaders::voxel::MAX_VOXEL_ARCHIVE_BYTES)
                .await?;
            #[cfg(not(target_arch = "wasm32"))]
            return tokio::task::spawn_blocking(move || {
                crate::loaders::voxel::decode_voxel_collision_archive(Cursor::new(bytes))
            })
            .await
            .map_err(|error| Error::Asset(AssetError::TaskJoin(error.to_string())))?;
            #[cfg(target_arch = "wasm32")]
            crate::loaders::voxel::decode_voxel_collision_archive(Cursor::new(bytes))
        }
        GaussianPackageCompanionFormat::PlayCanvasVoxelJson => {
            const JSON_SUFFIX: &str = ".voxel.json";
            let stem = filename
                .get(..filename.len().saturating_sub(JSON_SUFFIX.len()))
                .ok_or_else(|| {
                    Error::Asset(AssetError::Format(
                        "voxel JSON companion has an invalid filename".to_string(),
                    ))
                })?;
            let binary_name = format!("{stem}.voxel.bin");
            let metadata = scoped
                .read_bytes_limited(filename, crate::loaders::voxel::MAX_VOXEL_METADATA_BYTES)
                .await?;
            let parsed = crate::loaders::voxel::parse_voxel_collision_metadata(&metadata)?;
            let binary = scoped
                .read_bytes_limited(&binary_name, parsed.binary_byte_len())
                .await?;
            #[cfg(not(target_arch = "wasm32"))]
            return tokio::task::spawn_blocking(move || {
                crate::loaders::voxel::decode_voxel_collision(&metadata, &binary)
            })
            .await
            .map_err(|error| Error::Asset(AssetError::TaskJoin(error.to_string())))?;
            #[cfg(target_arch = "wasm32")]
            crate::loaders::voxel::decode_voxel_collision(&metadata, &binary)
        }
        GaussianPackageCompanionFormat::Gltf20 => Err(Error::Asset(AssetError::InvalidData(
            "glTF is not a collision companion format".to_string(),
        ))),
    }
}

async fn load_package_visual(
    assets: &AssetServer,
    package_source: &str,
    package: &GaussianPackage,
    resolver: &AssetResourceResolver,
    entry: &GaussianPackageResource,
) -> Result<GaussianAssetTransactionLease> {
    #[cfg(not(feature = "3dgs-sog"))]
    let _ = package_source;
    let format = package.content().format();
    if format.is_myth_gaussian_stream() {
        return load_package_myth_gaussian_stream(assets, package_source, package, resolver, entry)
            .await;
    }
    if format == GaussianContentFormat::PlayCanvasStreamedSogV1 {
        #[cfg(feature = "3dgs-sog")]
        {
            let scoped = resolver.scoped_to_resource(entry.uri())?;
            let filename = entry.uri().rsplit('/').next().unwrap_or(entry.uri());
            let compatibility = match package.content().decoder_options().and_then(
                myth_gaussian::package::GaussianPackageDecoderOptions::streamed_sog_compatibility,
            ) {
                None => crate::gaussian_stream::GaussianStreamCompatibilityPolicy::FormalV1,
                Some(GaussianStreamedSogCompatibility::PlayCanvasCompat) => {
                    crate::gaussian_stream::GaussianStreamCompatibilityPolicy::PlayCanvas
                }
            };
            return assets
                .load_package_gaussian_stream(
                    package_source,
                    entry.sha256(),
                    scoped,
                    filename.to_string(),
                    compatibility,
                )
                .await;
        }
        #[cfg(not(feature = "3dgs-sog"))]
        return Err(feature_not_enabled("3dgs-sog"));
    }

    let maximum = encoded_limit(format)?;
    let bytes = resolver.read_bytes_limited(entry.uri(), maximum).await?;
    let spz_frame = package
        .content()
        .decoder_options()
        .and_then(myth_gaussian::package::GaussianPackageDecoderOptions::spz_frame);
    let asset = if format == GaussianContentFormat::PlayCanvasSogV2Unbundled {
        #[cfg(feature = "3dgs-sog")]
        {
            let scoped = resolver.scoped_to_resource(entry.uri())?;
            let filename = entry.uri().rsplit('/').next().unwrap_or(entry.uri());
            decode_unbundled_sog(scoped, filename, bytes).await?
        }
        #[cfg(not(feature = "3dgs-sog"))]
        return Err(feature_not_enabled("3dgs-sog"));
    } else {
        decode_static(format, spz_frame, bytes).await?
    };
    Ok(assets.lease_exclusive_gaussian_asset(asset))
}

async fn load_package_myth_gaussian_stream(
    assets: &AssetServer,
    package_source: &str,
    package: &GaussianPackage,
    resolver: &AssetResourceResolver,
    entry: &GaussianPackageResource,
) -> Result<GaussianAssetTransactionLease> {
    let format = package.content().format();
    let filename = entry.uri().rsplit('/').next().unwrap_or(entry.uri());
    let scoped_catalog = resolver.scoped_to_resource(entry.uri())?;

    if format.is_myth_gaussian_stream_loose() {
        // Authenticate and parse the child manifest once up front so the
        // enclosing package can prove that its declared dependency closure is
        // exact. The constrained MGS open below authenticates its own second
        // read as well, closing the filesystem/HTTP TOCTOU window.
        let bytes = read_package_metadata_with_retry(|| {
            scoped_catalog.read_bytes_limited(
                filename,
                myth_gaussian::stream::GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES as u64,
            )
        })
        .await?;
        let stream =
            myth_gaussian::stream::parse_gaussian_stream_canonical(&bytes).map_err(|error| {
                Error::Asset(AssetError::InvalidData(format!(
                    "invalid loose Myth Gaussian Stream package entry: {error}"
                )))
            })?;
        validate_package_mgs_schema(format, stream.schema_version())?;
        for resource in stream.resources() {
            scoped_catalog.verify_catalog_binding(
                resource.uri(),
                resource.byte_length(),
                resource.sha256(),
            )?;
        }
    }

    let expected_root_sha256 = match format {
        format if format.is_myth_gaussian_stream_loose() => entry.sha256(),
        format if format.is_myth_gaussian_stream_packed() => package
            .content()
            .packed_index_digest()
            .expect("package validation requires a packed MGS index digest")
            .value(),
        _ => unreachable!("caller admits only Myth Gaussian Stream formats"),
    };
    let reader = resolver.reader_scoped_to_resource(entry.uri())?;
    let handle = assets
        .load_myth_gaussian_stream_with_reader(
            package_source,
            entry.sha256(),
            reader,
            filename.to_string(),
            Some(expected_root_sha256),
            Some(entry.byte_length()),
        )
        .await?;
    let snapshot = assets
        .myth_gaussian_stream_snapshot(handle)
        .ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "loaded Myth Gaussian Stream package entry has no runtime snapshot".to_string(),
            ))
        })?;
    validate_package_mgs_schema(format, snapshot.manifest().schema_version())?;
    Ok(assets.lease_shared_gaussian_asset(handle))
}

fn validate_package_mgs_schema(format: GaussianContentFormat, actual: &str) -> Result<()> {
    let expected = format
        .myth_gaussian_stream_schema_version()
        .expect("caller admits only typed Myth Gaussian Stream formats");
    if actual != expected {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "package content format '{}' requires MGS schema {expected}, but the entry declares {actual}",
            format.as_str()
        ))));
    }
    Ok(())
}

fn encoded_limit(format: GaussianContentFormat) -> Result<u64> {
    match format {
        GaussianContentFormat::Ply => Ok(crate::loaders::ply::MAX_PLY_SOURCE_BYTES),
        GaussianContentFormat::Npz => {
            #[cfg(feature = "3dgs-npz")]
            return Ok(crate::loaders::npz::MAX_NPZ_ARCHIVE_BYTES);
            #[cfg(not(feature = "3dgs-npz"))]
            Err(feature_not_enabled("3dgs-npz"))
        }
        GaussianContentFormat::SpzV4 => {
            #[cfg(feature = "3dgs-spz")]
            return Ok(crate::loaders::spz::MAX_SPZ_ENCODED_SOURCE_BYTES);
            #[cfg(not(feature = "3dgs-spz"))]
            Err(feature_not_enabled("3dgs-spz"))
        }
        GaussianContentFormat::PlayCanvasSogV2Bundled => {
            #[cfg(feature = "3dgs-sog")]
            return Ok(crate::loaders::sog::MAX_SOG_ARCHIVE_BYTES);
            #[cfg(not(feature = "3dgs-sog"))]
            Err(feature_not_enabled("3dgs-sog"))
        }
        GaussianContentFormat::PlayCanvasSogV2Unbundled => {
            #[cfg(feature = "3dgs-sog")]
            return Ok(crate::loaders::sog::MAX_SOG_METADATA_BYTES);
            #[cfg(not(feature = "3dgs-sog"))]
            Err(feature_not_enabled("3dgs-sog"))
        }
        GaussianContentFormat::PlayCanvasStreamedSogV1 => {
            #[cfg(feature = "3dgs-sog")]
            return Ok(crate::loaders::streamed_sog::MAX_STREAMED_SOG_MANIFEST_BYTES);
            #[cfg(not(feature = "3dgs-sog"))]
            Err(feature_not_enabled("3dgs-sog"))
        }
        GaussianContentFormat::MythGaussianStreamV011Loose => {
            Ok(myth_gaussian::stream::GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES as u64)
        }
        GaussianContentFormat::MythGaussianStreamV011Packed => {
            Err(Error::Asset(AssetError::InvalidData(
                "packed Myth Gaussian Stream content must use the range-addressable loader"
                    .to_string(),
            )))
        }
    }
}

async fn decode_static(
    format: GaussianContentFormat,
    spz_frame: Option<GaussianSpzFrame>,
    bytes: Vec<u8>,
) -> Result<GaussianAsset> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        tokio::task::spawn_blocking(move || decode_static_sync(format, spz_frame, bytes))
            .await
            .map_err(|error| Error::Asset(AssetError::TaskJoin(error.to_string())))?
    }
    #[cfg(target_arch = "wasm32")]
    decode_static_sync(format, spz_frame, bytes)
}

fn decode_static_sync(
    format: GaussianContentFormat,
    spz_frame: Option<GaussianSpzFrame>,
    bytes: Vec<u8>,
) -> Result<GaussianAsset> {
    #[cfg(not(feature = "3dgs-spz"))]
    let _ = spz_frame;
    match format {
        GaussianContentFormat::Ply => crate::loaders::load_gaussian_ply(Cursor::new(bytes)),
        GaussianContentFormat::Npz => {
            #[cfg(feature = "3dgs-npz")]
            return crate::loaders::load_gaussian_npz(Cursor::new(bytes));
            #[cfg(not(feature = "3dgs-npz"))]
            Err(feature_not_enabled("3dgs-npz"))
        }
        GaussianContentFormat::SpzV4 => {
            #[cfg(feature = "3dgs-spz")]
            {
                let expected = spz_frame.ok_or_else(|| {
                    Error::Asset(AssetError::InvalidData(
                        "SPZ package entry is missing decoderOptions.spzFrame".to_string(),
                    ))
                })?;
                let declaration = crate::loaders::inspect_gaussian_spz_v4(Cursor::new(&bytes))?
                    .coordinate_declaration();
                let untagged_source_frame = match (expected, declaration) {
                    (
                        GaussianSpzFrame::Tagged,
                        crate::loaders::SpzCoordinateDeclaration::Tagged(_),
                    )
                    | (GaussianSpzFrame::Rub, crate::loaders::SpzCoordinateDeclaration::Untagged) => {
                        crate::loaders::SpzUntaggedSourceFrame::OfficialRub
                    }
                    (GaussianSpzFrame::Rdf, crate::loaders::SpzCoordinateDeclaration::Untagged) => {
                        crate::loaders::SpzUntaggedSourceFrame::SplatTransformRawRdf
                    }
                    (
                        GaussianSpzFrame::Tagged,
                        crate::loaders::SpzCoordinateDeclaration::Untagged,
                    ) => {
                        return Err(Error::Asset(AssetError::InvalidData(
                            "package decoderOptions.spzFrame is 'tagged', but the SPZ entry has no concrete Adobe coordinate-system tag"
                                .to_string(),
                        )));
                    }
                    (
                        GaussianSpzFrame::Rub | GaussianSpzFrame::Rdf,
                        crate::loaders::SpzCoordinateDeclaration::Tagged(tag),
                    ) => {
                        return Err(Error::Asset(AssetError::InvalidData(format!(
                            "package decoderOptions.spzFrame requires an untagged SPZ entry, but the entry declares Adobe coordinate-system tag {tag}; use 'tagged'"
                        ))));
                    }
                };
                crate::loaders::load_gaussian_spz_with_options(
                    Cursor::new(bytes),
                    crate::loaders::SpzLoadOptions {
                        untagged_source_frame,
                    },
                )
            }
            #[cfg(not(feature = "3dgs-spz"))]
            Err(feature_not_enabled("3dgs-spz"))
        }
        GaussianContentFormat::PlayCanvasSogV2Bundled => {
            #[cfg(feature = "3dgs-sog")]
            return crate::loaders::load_gaussian_sog(Cursor::new(bytes));
            #[cfg(not(feature = "3dgs-sog"))]
            Err(feature_not_enabled("3dgs-sog"))
        }
        GaussianContentFormat::PlayCanvasSogV2Unbundled
        | GaussianContentFormat::PlayCanvasStreamedSogV1
        | GaussianContentFormat::MythGaussianStreamV011Loose
        | GaussianContentFormat::MythGaussianStreamV011Packed => Err(Error::Asset(
            AssetError::InvalidData("streaming Gaussian payload reached static decoder".into()),
        )),
    }
}

#[cfg(feature = "3dgs-sog")]
async fn decode_unbundled_sog(
    resolver: AssetResourceResolver,
    metadata_name: &str,
    metadata_bytes: Vec<u8>,
) -> Result<GaussianAsset> {
    let metadata = crate::loaders::sog::parse_gaussian_sog_meta(&metadata_bytes)?;
    let files = metadata
        .stream_files()
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let stream_count = files.len();
    let (streams, _) = futures::stream::iter(files.into_iter().map(|file| {
        let resolver = resolver.clone();
        async move {
            let bytes = resolver
                .read_bytes_limited(&file, crate::loaders::sog::MAX_SOG_ENCODED_STREAM_BYTES)
                .await?;
            Ok::<_, Error>((file, bytes))
        }
    }))
    .buffer_unordered(3)
    .try_fold(
        (Vec::with_capacity(stream_count), 0_u64),
        |(mut streams, total), (file, bytes)| async move {
            let total = total.checked_add(bytes.len() as u64).ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(
                    "Gaussian SOG stream byte total overflowed".to_string(),
                ))
            })?;
            if total > crate::loaders::sog::MAX_SOG_TOTAL_ENCODED_STREAM_BYTES {
                return Err(Error::Asset(AssetError::InvalidData(format!(
                    "SOG streams for '{metadata_name}' have {total} bytes, exceeding the {} \
                     byte limit",
                    crate::loaders::sog::MAX_SOG_TOTAL_ENCODED_STREAM_BYTES
                ))));
            }
            streams.push((file, bytes));
            Ok((streams, total))
        },
    )
    .await?;

    #[cfg(not(target_arch = "wasm32"))]
    {
        tokio::task::spawn_blocking(move || {
            crate::loaders::sog::decode_gaussian_sog_streams(metadata, streams)
        })
        .await
        .map_err(|error| Error::Asset(AssetError::TaskJoin(error.to_string())))?
    }
    #[cfg(target_arch = "wasm32")]
    crate::loaders::sog::decode_gaussian_sog_streams(metadata, streams)
}

#[allow(dead_code)] // Used by intentionally supported reduced feature combinations.
fn feature_not_enabled(feature: &str) -> Error {
    Error::Platform(myth_core::PlatformError::FeatureNotEnabled(
        feature.to_string(),
    ))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    #[cfg(all(feature = "3dgs-voxel", feature = "gltf"))]
    use std::collections::HashSet;
    use std::fmt::Write as _;
    #[cfg(all(feature = "3dgs-voxel", feature = "gltf"))]
    use std::io::Write as _;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[cfg(feature = "3dgs-voxel")]
    use myth_gaussian::package::{
        GaussianPackageCompanion, GaussianPackageCompanionFormat, GaussianPackageTransform,
    };
    #[cfg(all(feature = "gltf", not(feature = "3dgs-voxel")))]
    use myth_gaussian::package::{GaussianPackageCompanion, GaussianPackageTransform};
    #[cfg(feature = "gltf")]
    use myth_gaussian::package::{
        GaussianPackageCompositingDomain, GaussianPackageRelighting,
        GaussianPackageRelightingAmbient, GaussianPackageRelightingComposite,
    };
    use myth_gaussian::package::{GaussianPackageContent, GaussianPackageResource};
    #[cfg(feature = "3dgs-voxel")]
    use myth_gaussian::stream::{
        GaussianRegion, GaussianRepresentation, GaussianRepresentationId, GaussianSharedTable,
        GaussianSharedTableId, GaussianSpatialIndex, GaussianStream,
        GaussianStreamAppearanceEncoding, GaussianStreamBounds, GaussianStreamPage,
        GaussianStreamPageId, GaussianStreamProfile, GaussianStreamResource,
        GaussianStreamResourceId, GaussianStreamSpan, GaussianStreamSpanId,
    };
    #[cfg(feature = "3dgs-voxel")]
    use myth_resources::gaussian_splat::GaussianPackedV1Splat;

    use super::*;

    static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(1);

    struct FixtureDirectory(PathBuf);

    impl Drop for FixtureDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn one_splat_ply() -> Vec<u8> {
        let mut header = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
        for name in [
            "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
            "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        ] {
            let _ = writeln!(header, "property float {name}");
        }
        header.push_str("end_header\n");
        let mut bytes = header.into_bytes();
        for value in [
            0.0_f32, 1.0, 2.0, 0.5, 0.4, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[cfg(all(feature = "3dgs-voxel", feature = "gltf"))]
    fn triangle_glb(with_late_material_failure: bool) -> Vec<u8> {
        let mut binary = Vec::new();
        for value in [-1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        for index in [0_u16, 1, 2] {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        let image_offset = binary.len();
        let image =
            include_bytes!("../../myth_render/assets/internal/blue_noise_single_64_rgba.png");
        binary.extend_from_slice(image);
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }

        let mut materials = vec![serde_json::json!({
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}
        })];
        if with_late_material_failure {
            // The first material has already published its image, texture and
            // material before this built-in extension returns an error.
            materials.push(serde_json::json!({
                "extensions": {"KHR_materials_clearcoat": 5}
            }));
        }
        let mut root = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": binary.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
                {"buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963},
                {"buffer": 0, "byteOffset": image_offset, "byteLength": image.len()}
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [-1.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                },
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "images": [{"bufferView": 2, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": materials,
            "meshes": [{
                "primitives": [{
                    "attributes": {"POSITION": 0},
                    "indices": 1,
                    "material": 0
                }]
            }],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0
        });
        if with_late_material_failure {
            root["extensionsUsed"] = serde_json::json!(["KHR_materials_clearcoat"]);
        }

        let mut json = serde_json::to_vec(&root).unwrap();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let total_len = 12 + 8 + json.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&u32::try_from(total_len).unwrap().to_le_bytes());
        glb.extend_from_slice(&u32::try_from(json.len()).unwrap().to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&u32::try_from(binary.len()).unwrap().to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }

    #[cfg(feature = "gltf")]
    fn neutral_triangle_glb(roughness: f32) -> Vec<u8> {
        let mut binary = Vec::new();
        for value in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // POSITION
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, // NORMAL
        ] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        let root = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": binary.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36, "target": 34962}
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                },
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}
            ],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.5, 0.5, 0.5, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": roughness
                },
                "emissiveFactor": [0.0, 0.0, 0.0],
                "alphaMode": "OPAQUE",
                "doubleSided": false
            }],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1},
                "material": 0,
                "mode": 4
            }]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0
        });
        let mut json = serde_json::to_vec(&root).unwrap();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&u32::try_from(total).unwrap().to_le_bytes());
        glb.extend_from_slice(&u32::try_from(json.len()).unwrap().to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&u32::try_from(binary.len()).unwrap().to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }

    #[cfg(feature = "3dgs-voxel")]
    const VOXEL_METADATA: &[u8] = br#"{
        "version":"1.1",
        "asset":{"generator":"SplatTransform"},
        "gridBounds":{"min":[0,0,0],"max":[8,8,8]},
        "sceneBounds":{"min":[0,0,0],"max":[8,8,8]},
        "voxelResolution":1,
        "leafSize":4,
        "treeDepth":1,
        "numInteriorNodes":1,
        "numMixedLeaves":1,
        "nodeCount":3,
        "leafDataCount":2
    }"#;

    #[cfg(feature = "3dgs-voxel")]
    fn voxel_binary() -> Vec<u8> {
        [(0b0000_0011 << 24) | 1, 0, 0xff00_0000, 0, 1 << 25]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    #[cfg(all(feature = "3dgs-voxel", feature = "gltf"))]
    fn voxel_archive() -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut archive = zip::ZipWriter::new(cursor);
        archive
            .start_file(
                "fixture.voxel.json",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        archive.write_all(VOXEL_METADATA).unwrap();
        archive
            .start_file(
                "fixture.voxel.bin",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        archive.write_all(&voxel_binary()).unwrap();
        archive.finish().unwrap().into_inner()
    }

    #[cfg(feature = "3dgs-spz")]
    fn with_spz_coordinate_tag(mut bytes: Vec<u8>, tag: u32) -> Vec<u8> {
        const HEADER_SIZE: usize = 32;
        const FLAG_HAS_EXTENSIONS: u8 = 0x2;
        const EXT_ADOBE_COORDINATE_SYSTEM: u32 = 0xADBE_0003;

        assert_eq!(bytes[14] & FLAG_HAS_EXTENSIONS, 0);
        assert_eq!(
            u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            HEADER_SIZE as u32
        );
        let mut extension = Vec::with_capacity(12);
        extension.extend_from_slice(&EXT_ADOBE_COORDINATE_SYSTEM.to_le_bytes());
        extension.extend_from_slice(&4_u32.to_le_bytes());
        extension.extend_from_slice(&tag.to_le_bytes());
        bytes[14] |= FLAG_HAS_EXTENSIONS;
        bytes[16..20].copy_from_slice(
            &u32::try_from(HEADER_SIZE + extension.len())
                .unwrap()
                .to_le_bytes(),
        );
        bytes.splice(HEADER_SIZE..HEADER_SIZE, extension);
        bytes
    }

    #[cfg(feature = "3dgs-spz")]
    #[test]
    fn package_spz_frame_must_match_the_entry_declaration() {
        let untagged = include_bytes!(
            "../tests/fixtures/spz_v4_producer_pair/adobe_spz_0_2_2_sh3_rdf_to_rub.spz"
        )
        .to_vec();

        assert!(
            decode_static_sync(
                GaussianContentFormat::SpzV4,
                Some(GaussianSpzFrame::Rub),
                untagged.clone(),
            )
            .is_ok()
        );
        assert!(
            decode_static_sync(
                GaussianContentFormat::SpzV4,
                Some(GaussianSpzFrame::Rdf),
                untagged.clone(),
            )
            .is_ok()
        );
        let error = decode_static_sync(
            GaussianContentFormat::SpzV4,
            Some(GaussianSpzFrame::Tagged),
            untagged.clone(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("has no concrete Adobe"));

        let unspecified = with_spz_coordinate_tag(untagged.clone(), 0);
        assert!(
            decode_static_sync(
                GaussianContentFormat::SpzV4,
                Some(GaussianSpzFrame::Rub),
                unspecified.clone(),
            )
            .is_ok()
        );
        assert!(
            decode_static_sync(
                GaussianContentFormat::SpzV4,
                Some(GaussianSpzFrame::Tagged),
                unspecified,
            )
            .unwrap_err()
            .to_string()
            .contains("has no concrete Adobe")
        );

        let tagged = with_spz_coordinate_tag(untagged, 4);
        assert!(
            decode_static_sync(
                GaussianContentFormat::SpzV4,
                Some(GaussianSpzFrame::Tagged),
                tagged.clone(),
            )
            .is_ok()
        );
        for frame in [GaussianSpzFrame::Rub, GaussianSpzFrame::Rdf] {
            let error =
                decode_static_sync(GaussianContentFormat::SpzV4, Some(frame), tagged.clone())
                    .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("declares Adobe coordinate-system tag 4")
            );
        }

        let error = decode_static_sync(GaussianContentFormat::SpzV4, None, tagged).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("missing decoderOptions.spzFrame")
        );
    }

    #[test]
    fn typed_mgs_package_format_must_match_entry_schema() {
        assert!(
            validate_package_mgs_schema(GaussianContentFormat::MythGaussianStreamV011Loose, "0.11")
                .is_ok()
        );
        assert!(
            validate_package_mgs_schema(
                GaussianContentFormat::MythGaussianStreamV011Packed,
                "0.11"
            )
            .is_ok()
        );
        assert!(
            validate_package_mgs_schema(GaussianContentFormat::MythGaussianStreamV011Loose, "0.10")
                .unwrap_err()
                .to_string()
                .contains("requires MGS schema 0.11")
        );
    }

    #[test]
    fn package_metadata_retry_is_bounded_and_transport_only() {
        let runtime = crate::server::get_asset_runtime();

        let root = std::env::temp_dir().join(format!(
            "myth-gaussian-package-metadata-retry-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let fixture = FixtureDirectory(root);
        std::fs::create_dir_all(&fixture.0).unwrap();
        let manifest_path = fixture.0.join("scene.myth-gaussian.json");
        std::fs::write(&manifest_path, b"manifest").unwrap();
        let reader =
            AssetReaderVariant::new(&manifest_path.to_string_lossy().into_owned()).unwrap();
        std::fs::remove_file(&manifest_path).unwrap();

        let recovering_attempts = AtomicU64::new(0);
        let recovered = runtime
            .block_on(read_package_metadata_with_retry(|| {
                let attempt = recovering_attempts.fetch_add(1, Ordering::Relaxed);
                if attempt == 1 {
                    std::fs::write(&manifest_path, b"manifest").unwrap();
                }
                reader.read_bytes_limited("scene.myth-gaussian.json", 1024)
            }))
            .unwrap();
        assert_eq!(recovered, b"manifest");
        assert_eq!(recovering_attempts.load(Ordering::Relaxed), 2);

        let exhausted_attempts = AtomicU64::new(0);
        let exhausted = runtime
            .block_on(read_package_metadata_with_retry(|| {
                exhausted_attempts.fetch_add(1, Ordering::Relaxed);
                std::future::ready(Err(Error::Asset(AssetError::Network(
                    "still unavailable".to_owned(),
                ))))
            }))
            .unwrap_err();
        assert!(matches!(exhausted, Error::Asset(AssetError::Network(_))));
        assert_eq!(
            exhausted_attempts.load(Ordering::Relaxed),
            u64::from(STREAM_TRANSPORT_RETRY_LIMIT) + 1
        );

        for error in [
            AssetError::Cancelled,
            AssetError::InvalidData("catalog digest mismatch".to_owned()),
            AssetError::Format("malformed package".to_owned()),
        ] {
            let attempts = AtomicU64::new(0);
            let result = runtime.block_on(read_package_metadata_with_retry(|| {
                attempts.fetch_add(1, Ordering::Relaxed);
                std::future::ready(Err(Error::Asset(match &error {
                    AssetError::Cancelled => AssetError::Cancelled,
                    AssetError::InvalidData(message) => AssetError::InvalidData(message.clone()),
                    AssetError::Format(message) => AssetError::Format(message.clone()),
                    _ => unreachable!("test admits only deterministic failures"),
                })))
            }));
            assert!(result.is_err());
            assert_eq!(attempts.load(Ordering::Relaxed), 1);
        }
    }

    #[cfg(feature = "3dgs-voxel")]
    fn loose_mgs_package_parts(
        root: &std::path::Path,
    ) -> (GaussianPackageContent, Vec<GaussianPackageResource>) {
        const MANIFEST_NAME: &str = "scene.myth-gaussian-stream.json";

        let splat = GaussianPackedV1Splat::try_from_components(
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1],
            1.0,
        )
        .unwrap();
        let geometry = splat
            .words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let sh_table = vec![0_u8; 8];
        let stored_resources = [("geometry.bin", geometry), ("sh.bin", sh_table)];
        let catalog = stored_resources
            .iter()
            .map(|(uri, bytes)| {
                GaussianStreamResource::new(
                    *uri,
                    bytes.len() as u64,
                    format!("{:x}", Sha256::digest(bytes)),
                )
                .unwrap()
            })
            .collect();
        let bounds = GaussianStreamBounds::new([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]).unwrap();
        let stream = GaussianStream::new(
            GaussianStreamProfile::new(
                0,
                [1, 2, 3],
                false,
                0.3,
                GaussianStreamAppearanceEncoding::Gamma22,
            )
            .unwrap(),
            bounds,
            catalog,
            vec![GaussianSharedTable::myth_sh_f16_v1(
                1,
                GaussianStreamResourceId::new(1),
            )],
            vec![GaussianStreamPage::myth_packed_v1_direct(
                1,
                GaussianStreamResourceId::new(0),
                GaussianSharedTableId::new(0),
                0,
            )],
            vec![GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 1)],
            vec![GaussianRepresentation::new(
                0,
                Some(0.0),
                bounds,
                1,
                vec![GaussianStreamSpanId::new(0)],
            )],
            vec![GaussianRegion::always_resident(
                bounds,
                GaussianRepresentationId::new(0),
            )],
            GaussianSpatialIndex::empty(),
        )
        .unwrap();
        let manifest_bytes = stream.to_json_canonical().unwrap().into_bytes();
        let stream_root = root.join("stream");
        std::fs::create_dir_all(&stream_root).unwrap();
        std::fs::write(stream_root.join(MANIFEST_NAME), &manifest_bytes).unwrap();
        for (uri, bytes) in &stored_resources {
            std::fs::write(stream_root.join(uri), bytes).unwrap();
        }

        let entry_uri = format!("stream/{MANIFEST_NAME}");
        let mut resources = vec![
            GaussianPackageResource::new(
                "visual.entry",
                entry_uri,
                manifest_bytes.len() as u64,
                format!("{:x}", Sha256::digest(&manifest_bytes)),
            )
            .unwrap(),
        ];
        resources.extend(
            stored_resources
                .iter()
                .enumerate()
                .map(|(index, (uri, bytes))| {
                    GaussianPackageResource::new(
                        format!("visual.payload.{index:06}"),
                        format!("stream/{uri}"),
                        bytes.len() as u64,
                        format!("{:x}", Sha256::digest(bytes)),
                    )
                    .unwrap()
                }),
        );
        let content = GaussianPackageContent::new(
            "visual.entry",
            GaussianContentFormat::MythGaussianStreamV011Loose,
        )
        .unwrap();
        (content, resources)
    }

    #[test]
    fn package_runtime_resolves_nested_catalog_and_rejects_tampering() {
        let root = std::env::temp_dir().join(format!(
            "myth-gaussian-package-runtime-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let fixture = FixtureDirectory(root);
        let visual_dir = fixture.0.join("visual");
        std::fs::create_dir_all(&visual_dir).unwrap();
        let ply = one_splat_ply();
        let ply_path = visual_dir.join("scene.ply");
        std::fs::write(&ply_path, &ply).unwrap();

        let digest = format!("{:x}", Sha256::digest(&ply));
        let content =
            GaussianPackageContent::new("visual.entry", GaussianContentFormat::Ply).unwrap();
        let resource = GaussianPackageResource::new(
            "visual.entry",
            "visual/scene.ply",
            ply.len() as u64,
            digest,
        )
        .unwrap();
        let package = GaussianPackage::new(content, vec![resource]).unwrap();
        let package_path = fixture.0.join("scene.myth-gaussian.json");
        std::fs::write(&package_path, package.to_json_pretty().unwrap()).unwrap();

        let assets = AssetServer::new();
        let loaded = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap();
        assert_eq!(
            assets
                .gaussian_assets
                .get(loaded.visual())
                .unwrap()
                .num_points(),
            1
        );

        let last = ply.len() - 1;
        let mut tampered = ply;
        tampered[last] ^= 1;
        std::fs::write(ply_path, tampered).unwrap();
        let error = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap_err();
        assert!(error.to_string().contains("SHA-256"));
    }

    #[cfg(feature = "gltf")]
    fn disabled_relighting_contract() -> GaussianPackageRelighting {
        GaussianPackageRelighting::neutral_proxy_modulation_v1(
            false,
            GaussianPackageCompositingDomain::ReferenceEncoded,
            GaussianPackageRelightingComposite::new(1.0, 1.0, 1.0, 1.0).unwrap(),
            GaussianPackageRelightingAmbient::new([0.0, 0.0, 0.0], 0.0).unwrap(),
            None,
        )
        .unwrap()
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn package_relighting_object_requires_receipt_even_when_disabled_but_null_does_not() {
        let root = std::env::temp_dir().join(format!(
            "myth-gaussian-package-relighting-receipt-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let fixture = FixtureDirectory(root);
        std::fs::create_dir_all(&fixture.0).unwrap();
        let ply = one_splat_ply();
        let glb = neutral_triangle_glb(1.0);
        std::fs::write(fixture.0.join("scene.ply"), &ply).unwrap();
        std::fs::write(fixture.0.join("proxy.glb"), &glb).unwrap();
        let resources = [
            ("visual.entry", "scene.ply", ply.as_slice()),
            ("relighting.main", "proxy.glb", glb.as_slice()),
        ]
        .into_iter()
        .map(|(id, uri, bytes)| {
            GaussianPackageResource::new(
                id,
                uri,
                bytes.len() as u64,
                format!("{:x}", Sha256::digest(bytes)),
            )
            .unwrap()
        })
        .collect();
        let mut package = GaussianPackage::new(
            GaussianPackageContent::new("visual.entry", GaussianContentFormat::Ply).unwrap(),
            resources,
        )
        .unwrap();
        package
            .set_companions(vec![
                GaussianPackageCompanion::relighting_proxy(
                    "relighting.main",
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        package
            .set_relighting(Some(disabled_relighting_contract()))
            .unwrap();
        let package_path = fixture.0.join("scene.myth-gaussian.json");
        std::fs::write(&package_path, package.to_json_pretty().unwrap()).unwrap();

        let assets = AssetServer::new();
        let loaded = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap();
        let receipt = loaded
            .relighting_proxy()
            .unwrap()
            .verification_receipt()
            .expect("an authored object must be admitted even when disabled");
        assert_eq!(receipt.reachable_primitive_instance_count(), 1);
        assert_eq!(receipt.verified_vertex_count(), 3);
        loaded.release();

        package.set_relighting(None).unwrap();
        std::fs::write(&package_path, package.to_json_pretty().unwrap()).unwrap();
        let loaded = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap();
        assert_eq!(
            loaded.relighting_proxy().unwrap().verification_receipt(),
            None,
            "explicit null must not silently certify the companion"
        );
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn invalid_authored_proxy_rolls_back_visual_before_generic_gltf_decode() {
        let root = std::env::temp_dir().join(format!(
            "myth-gaussian-package-relighting-rollback-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let fixture = FixtureDirectory(root);
        std::fs::create_dir_all(&fixture.0).unwrap();
        let ply = one_splat_ply();
        let glb = neutral_triangle_glb(0.5);
        std::fs::write(fixture.0.join("scene.ply"), &ply).unwrap();
        std::fs::write(fixture.0.join("proxy.glb"), &glb).unwrap();
        let resources = [
            ("visual.entry", "scene.ply", ply.as_slice()),
            ("relighting.main", "proxy.glb", glb.as_slice()),
        ]
        .into_iter()
        .map(|(id, uri, bytes)| {
            GaussianPackageResource::new(
                id,
                uri,
                bytes.len() as u64,
                format!("{:x}", Sha256::digest(bytes)),
            )
            .unwrap()
        })
        .collect();
        let mut package = GaussianPackage::new(
            GaussianPackageContent::new("visual.entry", GaussianContentFormat::Ply).unwrap(),
            resources,
        )
        .unwrap();
        package
            .set_companions(vec![
                GaussianPackageCompanion::relighting_proxy(
                    "relighting.main",
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        package
            .set_relighting(Some(disabled_relighting_contract()))
            .unwrap();
        let package_path = fixture.0.join("scene.myth-gaussian.json");
        std::fs::write(&package_path, package.to_json_pretty().unwrap()).unwrap();

        let assets = AssetServer::new();
        let baseline = (
            assets.gaussian_assets.slot_count(),
            assets.prefabs.slot_count(),
            assets.geometries.slot_count(),
            assets.materials.slot_count(),
        );
        let error = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap_err();
        assert!(error.to_string().contains("invalid-material"));
        assert_eq!(
            (
                assets.gaussian_assets.slot_count(),
                assets.prefabs.slot_count(),
                assets.geometries.slot_count(),
                assets.materials.slot_count(),
            ),
            baseline
        );
    }

    #[cfg(all(feature = "3dgs-voxel", feature = "gltf"))]
    #[test]
    fn failed_package_gltf_decode_rolls_back_its_complete_partial_asset_set() {
        let root = std::env::temp_dir().join(format!(
            "myth-gaussian-package-gltf-rollback-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let fixture = FixtureDirectory(root);
        std::fs::create_dir_all(&fixture.0).unwrap();
        let ply = one_splat_ply();
        let voxel = voxel_archive();
        let glb = triangle_glb(true);
        std::fs::write(fixture.0.join("scene.ply"), &ply).unwrap();
        std::fs::write(fixture.0.join("scene.voxel.zip"), &voxel).unwrap();
        std::fs::write(fixture.0.join("proxy.glb"), &glb).unwrap();

        let resources = vec![
            GaussianPackageResource::new(
                "visual.entry",
                "scene.ply",
                ply.len() as u64,
                format!("{:x}", Sha256::digest(&ply)),
            )
            .unwrap(),
            GaussianPackageResource::new(
                "collision.main",
                "scene.voxel.zip",
                voxel.len() as u64,
                format!("{:x}", Sha256::digest(&voxel)),
            )
            .unwrap(),
            GaussianPackageResource::new(
                "relighting.main",
                "proxy.glb",
                glb.len() as u64,
                format!("{:x}", Sha256::digest(&glb)),
            )
            .unwrap(),
        ];
        let mut package = GaussianPackage::new(
            GaussianPackageContent::new("visual.entry", GaussianContentFormat::Ply).unwrap(),
            resources,
        )
        .unwrap();
        package
            .set_companions(vec![
                GaussianPackageCompanion::collision(
                    "collision.main",
                    GaussianPackageCompanionFormat::PlayCanvasVoxelZip,
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
                GaussianPackageCompanion::relighting_proxy(
                    "relighting.main",
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        let package_path = fixture.0.join("scene.myth-gaussian.json");
        std::fs::write(&package_path, package.to_json_pretty().unwrap()).unwrap();

        let assets = AssetServer::new();
        let baseline = (
            assets.gaussian_assets.slot_count(),
            assets.voxel_collisions.slot_count(),
            assets.prefabs.slot_count(),
            assets.geometries.slot_count(),
            assets.materials.slot_count(),
            assets.textures.slot_count(),
            assets.images.slot_count(),
        );
        let error = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Invalid clearcoat extension data")
        );
        assert_eq!(
            (
                assets.gaussian_assets.slot_count(),
                assets.voxel_collisions.slot_count(),
                assets.prefabs.slot_count(),
                assets.geometries.slot_count(),
                assets.materials.slot_count(),
                assets.textures.slot_count(),
                assets.images.slot_count(),
            ),
            baseline,
            "a late material failure must roll back the visual and every glTF asset already added"
        );
    }

    #[cfg(all(feature = "3dgs-voxel", feature = "gltf"))]
    #[test]
    fn package_clone_owns_real_visual_voxel_prefab_and_gltf_dependencies_until_final_release() {
        let root = std::env::temp_dir().join(format!(
            "myth-gaussian-package-owned-closure-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let fixture = FixtureDirectory(root);
        std::fs::create_dir_all(&fixture.0).unwrap();
        let ply = one_splat_ply();
        let voxel = voxel_archive();
        let glb = triangle_glb(false);
        std::fs::write(fixture.0.join("scene.ply"), &ply).unwrap();
        std::fs::write(fixture.0.join("scene.voxel.zip"), &voxel).unwrap();
        std::fs::write(fixture.0.join("proxy.glb"), &glb).unwrap();

        let resources = [
            ("visual.entry", "scene.ply", ply.as_slice()),
            ("collision.main", "scene.voxel.zip", voxel.as_slice()),
            ("relighting.main", "proxy.glb", glb.as_slice()),
        ]
        .into_iter()
        .map(|(id, uri, bytes)| {
            GaussianPackageResource::new(
                id,
                uri,
                bytes.len() as u64,
                format!("{:x}", Sha256::digest(bytes)),
            )
            .unwrap()
        })
        .collect();
        let mut package = GaussianPackage::new(
            GaussianPackageContent::new("visual.entry", GaussianContentFormat::Ply).unwrap(),
            resources,
        )
        .unwrap();
        package
            .set_companions(vec![
                GaussianPackageCompanion::collision(
                    "collision.main",
                    GaussianPackageCompanionFormat::PlayCanvasVoxelZip,
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
                GaussianPackageCompanion::relighting_proxy(
                    "relighting.main",
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        let package_path = fixture.0.join("scene.myth-gaussian.json");
        std::fs::write(&package_path, package.to_json_pretty().unwrap()).unwrap();

        let assets = AssetServer::new();
        let default_textures = [
            assets.default_white_texture,
            assets.default_black_texture,
            assets.default_normal_texture,
        ];
        let shared_material = assets
            .materials
            .add(myth_resources::Material::new_physical(glam::Vec4::ONE));
        let loaded = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap();
        let visual = loaded.visual();
        let collision = loaded.collision().unwrap().handle();
        let prefab = loaded.relighting_proxy().unwrap().handle();
        let prefab_asset = assets.prefabs.get(prefab).unwrap();
        let mut geometries = HashSet::new();
        let mut materials = HashSet::new();
        let mut textures = HashSet::new();
        let mut images = HashSet::new();
        for node in &prefab_asset.nodes {
            let Some(mesh) = &node.mesh else {
                continue;
            };
            geometries.insert(mesh.geometry);
            materials.insert(mesh.material);
            let material = assets.materials.get(mesh.material).unwrap();
            if let Some(texture) = material
                .as_physical()
                .and_then(myth_resources::PhysicalMaterial::map)
            {
                textures.insert(texture);
                images.insert(assets.textures.get(texture).unwrap().image);
            }
        }
        assert!(!geometries.is_empty());
        assert!(!materials.is_empty());
        assert!(!textures.is_empty());
        assert!(!images.is_empty());

        let released_clone = loaded.clone();
        let final_owner = loaded.clone();
        drop(loaded);
        released_clone.release();
        assert!(assets.gaussian_assets.get(visual).is_some());
        assert!(assets.voxel_collisions.get(collision).is_some());
        assert!(assets.prefabs.get(prefab).is_some());
        for handle in &geometries {
            assert!(assets.geometries.get(*handle).is_some());
        }
        for handle in &materials {
            assert!(assets.materials.get(*handle).is_some());
        }
        for handle in &textures {
            assert!(assets.textures.get(*handle).is_some());
        }
        for handle in &images {
            assert!(assets.images.get(*handle).is_some());
        }

        final_owner.release();
        assert!(assets.gaussian_assets.get(visual).is_none());
        assert!(assets.voxel_collisions.get(collision).is_none());
        assert!(assets.prefabs.get(prefab).is_none());
        for handle in geometries {
            assert!(assets.geometries.get(handle).is_none());
        }
        for handle in materials {
            assert!(assets.materials.get(handle).is_none());
        }
        for handle in textures {
            assert!(assets.textures.get(handle).is_none());
        }
        for handle in images {
            assert!(assets.images.get(handle).is_none());
        }
        for handle in default_textures {
            assert!(
                assets.textures.get(handle).is_some(),
                "package release must not remove AssetServer defaults"
            );
        }
        assert!(
            assets.materials.get(shared_material).is_some(),
            "the glTF receipt must not infer and remove a material owned outside the loader"
        );
    }

    #[cfg(feature = "3dgs-voxel")]
    #[test]
    fn cancelling_a_companion_future_drops_its_attempt_scoped_assets() {
        let assets = AssetServer::new();
        let collision =
            crate::loaders::voxel::decode_voxel_collision(VOXEL_METADATA, &voxel_binary()).unwrap();
        let handle = assets.voxel_collisions.add(collision);
        let future = async {
            let mut transaction = PackageCompanionTransaction::new(&assets);
            transaction.collision = Some(GaussianPackageCollisionBinding {
                handle,
                resource_to_package: GaussianPackageTransform::default(),
            });
            std::future::pending::<()>().await;
            transaction
        };
        let mut future = Box::pin(future);
        let waker = futures::task::noop_waker();
        let mut context = std::task::Context::from_waker(&waker);
        assert!(std::future::Future::poll(future.as_mut(), &mut context).is_pending());
        assert!(assets.voxel_collisions.get(handle).is_some());
        drop(future);
        assert!(assets.voxel_collisions.get(handle).is_none());
    }

    #[cfg(feature = "3dgs-voxel")]
    #[test]
    fn failed_package_companion_does_not_remove_a_shared_stream_visual() {
        let root = std::env::temp_dir().join(format!(
            "myth-gaussian-package-shared-visual-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let fixture = FixtureDirectory(root);
        std::fs::create_dir_all(&fixture.0).unwrap();
        let (content, resources) = loose_mgs_package_parts(&fixture.0);
        let package_path = fixture.0.join("scene.myth-gaussian.json");

        let package = GaussianPackage::new(content.clone(), resources.clone()).unwrap();
        std::fs::write(&package_path, package.to_json_pretty().unwrap()).unwrap();

        let assets = AssetServer::new();
        let loaded = crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap();
        let shared_visual = loaded.visual();
        assert!(assets.gaussian_assets.get(shared_visual).is_some());
        assert!(
            assets
                .myth_gaussian_stream_snapshot(shared_visual)
                .is_some()
        );

        // Reuse the same package URI and unchanged visual entry digest so the
        // second transaction receives the existing deterministic MGS handle.
        // Its malformed companion must roll back only transaction-exclusive
        // resources, never the already shared visual.
        let collision_bytes = b"not a voxel zip";
        let collision_dir = fixture.0.join("collision");
        std::fs::create_dir_all(&collision_dir).unwrap();
        std::fs::write(collision_dir.join("broken.voxel.zip"), collision_bytes).unwrap();
        let mut failing_resources = resources;
        failing_resources.push(
            GaussianPackageResource::new(
                "collision.main",
                "collision/broken.voxel.zip",
                collision_bytes.len() as u64,
                format!("{:x}", Sha256::digest(collision_bytes)),
            )
            .unwrap(),
        );
        let mut failing_package = GaussianPackage::new(content, failing_resources).unwrap();
        failing_package
            .set_companions(vec![
                GaussianPackageCompanion::collision(
                    "collision.main",
                    GaussianPackageCompanionFormat::PlayCanvasVoxelZip,
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        std::fs::write(&package_path, failing_package.to_json_pretty().unwrap()).unwrap();

        crate::server::get_asset_runtime()
            .block_on(
                assets.load_gaussian_package_async(package_path.to_string_lossy().into_owned()),
            )
            .unwrap_err();

        assert!(
            assets.gaussian_assets.get(shared_visual).is_some(),
            "a failed package transaction removed a visual owned by another package"
        );
        assert!(
            assets
                .myth_gaussian_stream_snapshot(shared_visual)
                .is_some(),
            "a failed package transaction detached the shared MGS runtime"
        );

        drop(loaded);
        assert!(
            assets.gaussian_assets.get(shared_visual).is_some(),
            "dropping the final package owner must not remove a server-shared visual"
        );
        assert!(
            assets
                .myth_gaussian_stream_snapshot(shared_visual)
                .is_some(),
            "dropping the final package owner must not detach a server-shared runtime"
        );
    }

    #[cfg(feature = "3dgs-voxel")]
    #[test]
    fn playcanvas_voxel_binding_composes_the_decoder_canonical_frame() {
        let authored = GaussianPackageTransform::new(
            [3.0, -2.0, 5.0],
            glam::Quat::from_rotation_y(0.37).to_array(),
            [2.0, 3.0, 4.0],
        )
        .unwrap();
        let effective = playcanvas_voxel_to_package_transform(authored).unwrap();
        let point = glam::Vec3::new(1.0, 2.0, 3.0);

        let expected = glam::Vec3::from(authored.translation())
            + glam::Quat::from_array(authored.rotation())
                * (glam::Vec3::from(authored.scale())
                    * (glam::Quat::from_rotation_y(std::f32::consts::PI) * point));
        let actual = glam::Vec3::from(effective.translation())
            + glam::Quat::from_array(effective.rotation())
                * (glam::Vec3::from(effective.scale()) * point);

        assert!(actual.abs_diff_eq(expected, 1.0e-5));
    }
}
