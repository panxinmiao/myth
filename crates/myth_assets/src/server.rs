use flume::{Receiver, Sender, unbounded};
use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use uuid::Uuid;

#[cfg(feature = "3dgs")]
use crate::collision_stream::{
    MythCollisionRangeConfig, MythCollisionRangeDemand, MythCollisionRangeError,
};
#[cfg(feature = "3dgs")]
use crate::gaussian_policy::{
    GaussianStreamingResourcePolicy, GaussianStreamingResourcePolicyError,
};
#[cfg(feature = "3dgs-sog")]
use crate::gaussian_stream::{
    GaussianStreamChunkDemand as StreamedSogChunkDemand, GaussianStreamCompatibilityPolicy,
    GaussianStreamDemandProducer as StreamedSogDemandProducer,
    GaussianStreamLodDemand as StreamedSogLodDemand, GaussianStreamManager,
    GaussianStreamSnapshot as StreamedSogSnapshot, run_chunk_job, run_manifest_job,
};
#[cfg(feature = "3dgs")]
use crate::io::OwnedAssetSource;
use crate::io::{AssetReaderVariant, AssetSource, asset_diagnostic_for_log, asset_source_for_log};
#[cfg(feature = "3dgs")]
use crate::mgs::{
    GaussianRepresentationId, MythGaussianStreamAdmissionSnapshot, MythGaussianStreamDemandToken,
    MythGaussianStreamManager, MythGaussianStreamRepresentationDemand, MythGaussianStreamSnapshot,
};
#[cfg(feature = "3dgs-sog")]
use crate::package::AssetResourceResolver;
#[cfg(feature = "3dgs")]
use crate::package::GaussianPackageMythCollisionBinding;
use crate::prefab::SharedPrefab;
use crate::storage::AssetStorage;
use myth_core::{AssetError, Error, Result};
#[cfg(feature = "3dgs")]
use myth_resources::gaussian_splat::GaussianAsset;
use myth_resources::geometry::Geometry;
use myth_resources::image::{ColorSpace, Image, ImageDimension, PixelFormat};
use myth_resources::material::Material;
use myth_resources::ssss::SssRegistry;
use myth_resources::texture::Texture;
#[cfg(feature = "3dgs")]
use myth_resources::{GaussianAssetHandle, MythCollisionCoveragePlan};
use myth_resources::{GeometryHandle, ImageHandle, MaterialHandle, PrefabHandle, TextureHandle};
#[cfg(feature = "3dgs-voxel")]
use myth_resources::{VoxelCollisionAsset, VoxelCollisionHandle};

#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;
#[cfg(not(target_arch = "wasm32"))]
use tokio::runtime::Runtime;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn get_asset_runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| Runtime::new().expect("Failed to create asset loader runtime"))
}

// ────────────────────────────────────────────────────────────────────────────
// Cross-platform async task spawning
// ────────────────────────────────────────────────────────────────────────────

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn spawn_asset_task<F>(f: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    get_asset_runtime().spawn(f);
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn spawn_asset_task<F>(f: F)
where
    F: std::future::Future<Output = ()> + 'static,
{
    wasm_bindgen_futures::spawn_local(f);
}

// ────────────────────────────────────────────────────────────────────────────
// Internal loading events
// ────────────────────────────────────────────────────────────────────────────

/// Completed or failed image load event from a background I/O + decode task.
struct ImageLoadEvent {
    handle: ImageHandle,
    result: std::result::Result<Image, String>,
}

/// Completed glTF prefab load event.
struct PrefabLoadEvent {
    handle: PrefabHandle,
    source: String,
    result: std::result::Result<SharedPrefab, String>,
}

/// Completed 3D Gaussian runtime-asset load event.
#[cfg(feature = "3dgs")]
struct GaussianAssetLoadEvent {
    handle: GaussianAssetHandle,
    source: String,
    result: std::result::Result<GaussianAsset, String>,
}

/// Completed voxel collision companion load event.
#[cfg(feature = "3dgs-voxel")]
struct VoxelCollisionLoadEvent {
    handle: VoxelCollisionHandle,
    source: String,
    result: std::result::Result<VoxelCollisionAsset, String>,
}

/// Internal channel pair for background → main thread communication.
struct LoadingChannel<T> {
    tx: Sender<T>,
    rx: Receiver<T>,
}

impl<T> LoadingChannel<T> {
    fn new() -> Self {
        let (tx, rx) = unbounded();
        Self { tx, rx }
    }

    fn sender(&self) -> Sender<T> {
        self.tx.clone()
    }
}

/// Snapshot of the fire-and-forget asset pipeline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AssetLoadingProgress {
    /// Number of background tasks that have not settled yet.
    pub pending: u32,
    /// Number of background tasks that have completed or failed.
    pub completed: u32,
}

impl AssetLoadingProgress {
    #[inline]
    #[must_use]
    pub fn total_requested(self) -> u32 {
        self.pending.saturating_add(self.completed)
    }

    #[inline]
    #[must_use]
    pub fn is_idle(self) -> bool {
        self.pending == 0
    }

    #[inline]
    #[must_use]
    pub fn completion_ratio(self) -> f32 {
        let total = self.total_requested();
        if total == 0 {
            1.0
        } else {
            self.completed as f32 / total as f32
        }
    }
}

struct LoadingStats {
    pending: AtomicU32,
    completed: AtomicU32,
}

impl LoadingStats {
    fn new() -> Self {
        Self {
            pending: AtomicU32::new(0),
            completed: AtomicU32::new(0),
        }
    }

    #[inline]
    fn begin_request(&self) {
        self.pending.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn finish_request(&self) {
        let previous = self.pending.fetch_sub(1, Ordering::Relaxed);
        debug_assert!(previous > 0, "asset loading counter underflowed");
        self.completed.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn snapshot(&self) -> AssetLoadingProgress {
        AssetLoadingProgress {
            pending: self.pending.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
        }
    }
}

/// Shared state for the internal background-loading pipeline.
struct LoadingPipeline {
    image_channel: LoadingChannel<ImageLoadEvent>,
    prefab_channel: LoadingChannel<PrefabLoadEvent>,
    #[cfg(feature = "3dgs")]
    gaussian_asset_channel: LoadingChannel<GaussianAssetLoadEvent>,
    #[cfg(feature = "3dgs-voxel")]
    voxel_collision_channel: LoadingChannel<VoxelCollisionLoadEvent>,
    stats: LoadingStats,
}

// ────────────────────────────────────────────────────────────────────────────
// AssetServer
// ────────────────────────────────────────────────────────────────────────────

// ────────────────────────────────────────────────────────────────────────────
// UUID v5 namespace for deterministic asset deduplication
// ────────────────────────────────────────────────────────────────────────────

/// Fixed namespace UUID for asset signature hashing (DNS namespace from RFC 4122).
const MYTH_ASSET_NAMESPACE: Uuid = uuid::uuid!("6ba7b810-9dad-11d1-80b4-00c04fd430c8");

/// Central asset manager for the engine.
///
/// `AssetServer` is lightweight and `Clone`-friendly — all inner state lives
/// behind `Arc`. Cloning the server gives access to the same storage,
/// channels, and default resources.
///
/// # Fire-and-Forget Loading
///
/// The primary loading API ([`load_texture`](Self::load_texture),
/// [`load_hdr_texture`](Self::load_hdr_texture),
/// [`load_gaussian_ply`](Self::load_gaussian_ply), etc.) returns a handle
/// **immediately** and schedules the actual I/O + decode on a background
/// task.  Call [`process_loading_events`](Self::process_loading_events)
/// once per frame (the engine does this automatically) to promote completed
/// loads into the storage.
///
/// Until the data arrives the handle's slot is `Loading`, so
/// [`AssetStorage::get`] returns `None`. The render pipeline is designed to
/// fall back to default placeholder textures in this case.
///
/// # UUID-Based Deduplication
///
/// Every fire-and-forget load generates a deterministic UUID v5 from the
/// resource URI and its loading parameters (color space, mipmap, etc.).
/// Requesting the same resource twice returns the same handle without
/// spawning a redundant background task.
#[derive(Clone)]
pub struct AssetServer {
    #[cfg(feature = "terrain")]
    pub terrains: Arc<AssetStorage<myth_resources::TerrainHandle, myth_resources::TerrainAsset>>,
    #[cfg(feature = "terrain")]
    pub(crate) terrain_sources: Arc<RwLock<crate::terrain::TerrainSources>>,
    pub geometries: Arc<AssetStorage<GeometryHandle, Geometry>>,
    pub materials: Arc<AssetStorage<MaterialHandle, Material>>,
    pub images: Arc<AssetStorage<ImageHandle, Image>>,
    pub textures: Arc<AssetStorage<TextureHandle, Texture>>,
    pub prefabs: Arc<AssetStorage<PrefabHandle, SharedPrefab>>,
    #[cfg(feature = "3dgs")]
    pub gaussian_assets: Arc<AssetStorage<GaussianAssetHandle, GaussianAsset>>,
    #[cfg(feature = "3dgs-voxel")]
    pub voxel_collisions: Arc<AssetStorage<VoxelCollisionHandle, VoxelCollisionAsset>>,
    #[cfg(feature = "3dgs-sog")]
    gaussian_streams: Arc<GaussianStreamManager>,
    #[cfg(feature = "3dgs")]
    myth_gaussian_streams: Arc<MythGaussianStreamManager>,
    #[cfg(feature = "3dgs")]
    myth_collision_range_config: Arc<RwLock<MythCollisionRangeConfig>>,

    pub sss_registry: Arc<RwLock<SssRegistry>>,

    /// Internal background-loading infrastructure (shared across clones).
    loading: Arc<LoadingPipeline>,

    /// 1×1 white RGBA texture, used as fallback for albedo maps.
    pub default_white_texture: TextureHandle,
    /// 1×1 black RGBA texture, used as fallback for emission / AO maps.
    pub default_black_texture: TextureHandle,
    /// 1×1 flat normal map (`[128, 128, 255, 255]`).
    pub default_normal_texture: TextureHandle,
}

#[cfg(feature = "3dgs")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GaussianAssetLeaseOwnership {
    TransactionExclusive,
    ServerShared,
}

/// Transaction guard for a Gaussian visual being assembled into a compound asset.
///
/// Anonymous assets inserted specifically for the transaction are removed if the
/// transaction fails. Deterministically cached assets remain owned by the
/// `AssetServer`: even the request that first created such a handle cannot assume
/// exclusivity because another request may reuse it before the transaction commits.
#[cfg(feature = "3dgs")]
pub(crate) struct GaussianAssetTransactionLease {
    assets: AssetServer,
    handle: GaussianAssetHandle,
    ownership: GaussianAssetLeaseOwnership,
    committed: bool,
}

/// Result of committing one Gaussian visual into a compound package asset.
///
/// Anonymous static assets remain package-owned after the loading transaction,
/// while deterministically cached streaming assets remain server-owned.  The
/// package loader carries this distinction into its long-lived ownership
/// receipt instead of making callers infer it from the content format.
#[cfg(feature = "3dgs")]
pub(crate) struct CommittedGaussianAssetLease {
    pub(crate) handle: GaussianAssetHandle,
    pub(crate) package_owned: bool,
}

#[cfg(feature = "3dgs")]
impl GaussianAssetTransactionLease {
    fn new(
        assets: &AssetServer,
        handle: GaussianAssetHandle,
        ownership: GaussianAssetLeaseOwnership,
    ) -> Self {
        Self {
            assets: assets.clone(),
            handle,
            ownership,
            committed: false,
        }
    }

    /// Transfers the visual handle and its ownership class out of the loading
    /// transaction.
    pub(crate) fn commit(mut self) -> CommittedGaussianAssetLease {
        self.committed = true;
        CommittedGaussianAssetLease {
            handle: self.handle,
            package_owned: self.ownership == GaussianAssetLeaseOwnership::TransactionExclusive,
        }
    }
}

#[cfg(feature = "3dgs")]
impl Drop for GaussianAssetTransactionLease {
    fn drop(&mut self) {
        if !self.committed && self.ownership == GaussianAssetLeaseOwnership::TransactionExclusive {
            self.assets.gaussian_assets.remove(self.handle);
        }
    }
}

/// Attempt-scoped settlement for the async MGS bootstrap owner.
///
/// The owner future itself is public and may be dropped at any `.await`.
/// Keeping the progress counter and loading slot in one RAII guard makes that
/// cancellation an ordinary failed settlement instead of a permanently
/// pending UUID entry. Conditional storage transitions prevent an old owner
/// from touching a removed, retried, or already-published generation.
#[cfg(feature = "3dgs")]
struct MythGaussianStreamOwnerSettlement {
    assets: AssetServer,
    handle: GaussianAssetHandle,
    finished: bool,
}

#[cfg(feature = "3dgs")]
impl MythGaussianStreamOwnerSettlement {
    fn begin(assets: &AssetServer, handle: GaussianAssetHandle) -> Self {
        assets.begin_background_load();
        Self {
            assets: assets.clone(),
            handle,
            finished: false,
        }
    }

    fn finish(mut self) {
        self.finished = true;
        self.assets.finish_background_load();
    }
}

#[cfg(feature = "3dgs")]
impl Drop for MythGaussianStreamOwnerSettlement {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.assets
            .gaussian_assets
            .mark_failed_if_loading(self.handle, Error::Asset(AssetError::Cancelled).to_string());
        self.assets.finish_background_load();
        self.finished = true;
    }
}

impl Default for AssetServer {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetServer {
    /// Whether handles and cached asset facts refer to the same storage owners.
    ///
    /// Clones share a namespace until a public storage field or a fallback
    /// handle is replaced. Matching handles, entry versions and storage epochs
    /// alone do not establish this identity. Asset contents may still change
    /// inside a namespace; consumers must also validate their normal versions.
    ///
    /// This performs a fixed number of pointer/value comparisons without
    /// locking or allocating. A consumer retaining this identity across calls
    /// should keep an `AssetServer` clone, rather than saving raw Arc addresses,
    /// so a dropped storage cannot be mistaken for a later allocation.
    #[must_use]
    pub fn same_namespace(&self, other: &Self) -> bool {
        #[cfg(feature = "terrain")]
        if !Arc::ptr_eq(&self.terrains, &other.terrains)
            || !Arc::ptr_eq(&self.terrain_sources, &other.terrain_sources)
        {
            return false;
        }
        let same_namespace = Arc::ptr_eq(&self.geometries, &other.geometries)
            && Arc::ptr_eq(&self.materials, &other.materials)
            && Arc::ptr_eq(&self.images, &other.images)
            && Arc::ptr_eq(&self.textures, &other.textures)
            && Arc::ptr_eq(&self.prefabs, &other.prefabs)
            && Arc::ptr_eq(&self.sss_registry, &other.sss_registry)
            && self.default_white_texture == other.default_white_texture
            && self.default_black_texture == other.default_black_texture
            && self.default_normal_texture == other.default_normal_texture;
        #[cfg(feature = "3dgs")]
        let same_namespace = same_namespace
            && Arc::ptr_eq(&self.gaussian_assets, &other.gaussian_assets)
            && Arc::ptr_eq(&self.myth_gaussian_streams, &other.myth_gaussian_streams);
        #[cfg(feature = "3dgs-sog")]
        let same_namespace =
            same_namespace && Arc::ptr_eq(&self.gaussian_streams, &other.gaussian_streams);
        #[cfg(feature = "3dgs-voxel")]
        let same_namespace =
            same_namespace && Arc::ptr_eq(&self.voxel_collisions, &other.voxel_collisions);
        same_namespace
    }

    #[must_use]
    pub fn new() -> Self {
        let images = Arc::new(AssetStorage::new());
        let textures = Arc::new(AssetStorage::new());

        let white_img = images.add(Image::solid_color([255, 255, 255, 255]));
        let mut white_tex = Texture::new_2d(Some("default_white"), white_img);
        white_tex.color_space = ColorSpace::Srgb;
        let default_white_texture = textures.add(white_tex);

        let black_img = images.add(Image::solid_color([0, 0, 0, 255]));
        let mut black_tex = Texture::new_2d(Some("default_black"), black_img);
        black_tex.color_space = ColorSpace::Srgb;
        let default_black_texture = textures.add(black_tex);

        let normal_img = images.add(Image::solid_color([128, 128, 255, 255]));
        let mut normal_tex = Texture::new_2d(Some("default_normal"), normal_img);
        normal_tex.color_space = ColorSpace::Linear;
        let default_normal_texture = textures.add(normal_tex);

        Self {
            #[cfg(feature = "terrain")]
            terrains: Arc::new(AssetStorage::new()),
            #[cfg(feature = "terrain")]
            terrain_sources: Arc::default(),
            geometries: Arc::new(AssetStorage::new()),
            materials: Arc::new(AssetStorage::new()),
            images,
            textures,
            prefabs: Arc::new(AssetStorage::new()),
            #[cfg(feature = "3dgs")]
            gaussian_assets: Arc::new(AssetStorage::new()),
            #[cfg(feature = "3dgs-voxel")]
            voxel_collisions: Arc::new(AssetStorage::new()),
            #[cfg(feature = "3dgs-sog")]
            gaussian_streams: Arc::new(GaussianStreamManager::new()),
            #[cfg(feature = "3dgs")]
            myth_gaussian_streams: Arc::new(MythGaussianStreamManager::default()),
            #[cfg(feature = "3dgs")]
            myth_collision_range_config: Arc::new(RwLock::new(MythCollisionRangeConfig::default())),

            sss_registry: Arc::new(RwLock::new(SssRegistry::new())),

            loading: Arc::new(LoadingPipeline {
                image_channel: LoadingChannel::new(),
                prefab_channel: LoadingChannel::new(),
                #[cfg(feature = "3dgs")]
                gaussian_asset_channel: LoadingChannel::new(),
                #[cfg(feature = "3dgs-voxel")]
                voxel_collision_channel: LoadingChannel::new(),
                stats: LoadingStats::new(),
            }),

            default_white_texture,
            default_black_texture,
            default_normal_texture,
        }
    }

    // ========================================================================
    // Fire-and-Forget Loading API (Primary)
    // ========================================================================

    /// Generates a deterministic UUID v5 from the asset type, URI, and
    /// loading parameters to serve as a deduplication key.
    pub(crate) fn generate_asset_uuid(type_tag: &str, uri: &str, params: &str) -> Uuid {
        let signature = format!("{type_tag}|{uri}|{params}");
        Uuid::new_v5(&MYTH_ASSET_NAMESPACE, signature.as_bytes())
    }

    #[inline]
    fn begin_background_load(&self) {
        self.loading.stats.begin_request();
    }

    #[inline]
    fn finish_background_load(&self) {
        self.loading.stats.finish_request();
    }

    /// Returns the current background-loading snapshot.
    #[inline]
    #[must_use]
    pub fn loading_progress(&self) -> AssetLoadingProgress {
        self.loading.stats.snapshot()
    }

    /// Returns the limits captured by subsequently opened MCS sources.
    ///
    /// Existing managers retain the exact configuration with which their
    /// authenticated bootstrap was admitted.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn myth_collision_range_config(&self) -> MythCollisionRangeConfig {
        *self.myth_collision_range_config.read()
    }

    /// Replaces the limits captured by subsequently opened MCS sources.
    ///
    /// Validation is transactional; an invalid value leaves the previous
    /// policy unchanged. Existing managers are not silently re-budgeted.
    #[cfg(feature = "3dgs")]
    pub fn set_myth_collision_range_config(
        &self,
        config: MythCollisionRangeConfig,
    ) -> std::result::Result<(), MythCollisionRangeError> {
        let config = config.validate()?;
        *self.myth_collision_range_config.write() = config;
        Ok(())
    }

    fn expected_image_byte_len(
        width: u32,
        height: u32,
        depth_or_array_layers: u32,
        format: PixelFormat,
    ) -> Result<usize> {
        let texel_count = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|count| count.checked_mul(u64::from(depth_or_array_layers)))
            .ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(
                    "image dimensions overflow byte-length calculation".to_string(),
                ))
            })?;

        let byte_len = texel_count
            .checked_mul(u64::from(format.block_copy_size()))
            .ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(
                    "image byte-length overflowed u64".to_string(),
                ))
            })?;

        usize::try_from(byte_len).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "image byte-length does not fit in usize".to_string(),
            ))
        })
    }

    // ── Image loading (fire-and-forget, URI-only deduplication) ─────────

    /// Loads a raw [`Image`] asset from the given URI, returning a handle
    /// immediately.
    ///
    /// The underlying I/O and CPU decode run on a background task.
    /// Duplicate requests for the **same URI** (regardless of colour-space
    /// or mipmap parameters) are deduplicated — at most one decode task
    /// runs per file.
    fn load_image(&self, uri: &str, filename: &str, pixel_format: PixelFormat) -> ImageHandle {
        let uuid = Self::generate_asset_uuid("Image", uri, "");
        let (handle, is_new) = self.images.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.image_channel.sender();
        let uri_owned = uri.to_string();
        let filename_owned = filename.to_string();

        spawn_asset_task(async move {
            let result = Self::load_image_task(&uri_owned, &filename_owned, pixel_format).await;
            let event = match result {
                Ok(image) => ImageLoadEvent {
                    handle,
                    result: Ok(image),
                },
                Err(e) => ImageLoadEvent {
                    handle,
                    result: Err(e.to_string()),
                },
            };
            let _ = tx.send(event);
        });

        handle
    }

    /// Loads a raw [`Image`] from an HDR file, returning a handle
    /// immediately.  Deduplicated by URI.
    fn load_hdr_image(&self, uri: &str, filename: &str) -> ImageHandle {
        let uuid = Self::generate_asset_uuid("Image", uri, "HDR");
        let (handle, is_new) = self.images.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.image_channel.sender();
        let uri_owned = uri.to_string();
        let filename_owned = filename.to_string();

        spawn_asset_task(async move {
            let result = Self::load_hdr_image_task(&uri_owned, &filename_owned).await;
            let event = match result {
                Ok(image) => ImageLoadEvent {
                    handle,
                    result: Ok(image),
                },
                Err(e) => ImageLoadEvent {
                    handle,
                    result: Err(e.to_string()),
                },
            };
            let _ = tx.send(event);
        });

        handle
    }

    /// Loads a raw [`Image`] from a `.cube` or `.bin` file, returning a handle
    /// immediately.  Deduplicated by URI.
    fn load_lut_image(&self, uri: &str, filename: &str) -> ImageHandle {
        let uuid = Self::generate_asset_uuid("Image", uri, "LUT");
        let (handle, is_new) = self.images.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.image_channel.sender();
        let uri_owned = uri.to_string();
        let filename_owned = filename.to_string();

        spawn_asset_task(async move {
            let result = Self::load_lut_image_task(&uri_owned, &filename_owned).await;
            let event = match result {
                Ok(image) => ImageLoadEvent {
                    handle,
                    result: Ok(image),
                },
                Err(e) => ImageLoadEvent {
                    handle,
                    result: Err(e.to_string()),
                },
            };
            let _ = tx.send(event);
        });

        handle
    }

    // ── Texture loading (synchronous, referencing async Image) ──────────

    /// Loads a 2D texture, returning a handle immediately.
    ///
    /// The underlying [`Image`] is loaded asynchronously and deduplicated
    /// by URI alone. The `Texture` descriptor is created **synchronously**
    /// with the requested colour-space and mipmap settings, and is
    /// immediately available for material binding.
    ///
    /// Until the `Image` data arrives the render pipeline substitutes a
    /// default placeholder texture.
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_texture(
        &self,
        source: impl AssetSource,
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> TextureHandle {
        let uri = source.uri().to_string();
        let filename = source
            .filename()
            .map_or_else(|| "unknown".to_string(), |c| c.to_string());

        let tex_uuid = Self::generate_asset_uuid(
            "Tex2D",
            &uri,
            &format!("{color_space:?}|{generate_mipmaps}"),
        );
        let (tex_handle, is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !is_new {
            return tex_handle;
        }

        let image_handle = self.load_image(&uri, &filename, PixelFormat::Rgba8Unorm);

        let mut texture = Texture::new_2d(Some(&uri), image_handle);
        texture.color_space = color_space;
        texture.generate_mipmaps = generate_mipmaps;
        self.textures.insert_ready(tex_handle, texture);

        tex_handle
    }

    /// Loads an HDR environment map, returning a handle immediately.
    ///
    /// Deduplicated by URI.
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_hdr_texture(&self, source: impl AssetSource) -> TextureHandle {
        let uri = source.uri().to_string();
        let filename = source
            .filename()
            .map_or_else(|| "unknown".to_string(), |c| c.to_string());

        let tex_uuid = Self::generate_asset_uuid("HDR", &uri, "");
        let (tex_handle, is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !is_new {
            return tex_handle;
        }

        let image_handle = self.load_hdr_image(&uri, &filename);

        let mut texture = Texture::new_2d(Some(&uri), image_handle);
        texture.color_space = ColorSpace::Linear;
        texture.sampler.address_mode_u = wgpu::AddressMode::ClampToEdge;
        texture.sampler.address_mode_v = wgpu::AddressMode::ClampToEdge;
        texture.sampler.mag_filter = wgpu::FilterMode::Linear;
        texture.sampler.min_filter = wgpu::FilterMode::Linear;
        self.textures.insert_ready(tex_handle, texture);

        tex_handle
    }

    /// Loads a 3D LUT from a `.cube` or `.bin` file, returning a handle immediately.
    ///
    /// Deduplicated by URI.
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_lut_texture(&self, source: impl AssetSource) -> TextureHandle {
        let uri = source.uri().to_string();
        let filename = source
            .filename()
            .map_or_else(|| "unknown".to_string(), |c| c.to_string());

        let tex_uuid = Self::generate_asset_uuid("LUT", &uri, "");
        let (tex_handle, is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !is_new {
            return tex_handle;
        }

        let image_handle = self.load_lut_image(&uri, &filename);

        let mut texture = Texture::new_3d(Some(&uri), image_handle);
        texture.color_space = ColorSpace::Linear;
        self.textures.insert_ready(tex_handle, texture);

        tex_handle
    }

    /// Loads a cube map texture from 6 face images, returning a handle
    /// immediately.
    ///
    /// The six underlying face images are combined into a single [`Image`]
    /// asset, loaded asynchronously and deduplicated by the composite URI
    /// of all six faces.
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_cube_texture(
        &self,
        sources: [impl AssetSource; 6],
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> TextureHandle {
        let uris: Vec<String> = sources.iter().map(|s| s.uri().to_string()).collect();
        let filenames: Vec<String> = sources
            .iter()
            .map(|s| {
                s.filename()
                    .map_or_else(|| "unknown".to_string(), |c| c.to_string())
            })
            .collect();
        let combined_uri = uris.join("|");

        let tex_uuid = Self::generate_asset_uuid(
            "CubeMap",
            &combined_uri,
            &format!("{color_space:?}|{generate_mipmaps}"),
        );
        let (tex_handle, is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !is_new {
            return tex_handle;
        }

        let img_uuid = Self::generate_asset_uuid("Image", &combined_uri, "Cube");
        let (image_handle, img_is_new) = self.images.reserve_with_uuid(img_uuid);

        if img_is_new {
            self.begin_background_load();
            let tx = self.loading.image_channel.sender();

            spawn_asset_task(async move {
                let result = Self::load_cube_image_task(&uris, &filenames).await;
                let event = match result {
                    Ok(image) => ImageLoadEvent {
                        handle: image_handle,
                        result: Ok(image),
                    },
                    Err(e) => ImageLoadEvent {
                        handle: image_handle,
                        result: Err(e.to_string()),
                    },
                };
                let _ = tx.send(event);
            });
        }

        let mut texture = Texture::new_cube(Some(&combined_uri), image_handle);
        texture.color_space = color_space;
        texture.generate_mipmaps = generate_mipmaps;
        self.textures.insert_ready(tex_handle, texture);

        tex_handle
    }

    /// Loads a 3D Gaussian splatting cloud from a `.ply`, returning a handle immediately.
    ///
    /// The underlying I/O and parse run on a background task and completed
    /// loads are promoted by [`process_loading_events`](Self::process_loading_events).
    /// Duplicate requests for the same URI return the same handle.
    #[cfg(feature = "3dgs")]
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_gaussian_ply(&self, source: impl AssetSource) -> GaussianAssetHandle {
        let source = OwnedAssetSource::new(&source);
        let uri = source.uri().into_owned();
        let uuid = Self::generate_asset_uuid("GaussianPly", &uri, "");
        let (handle, is_new) = self.gaussian_assets.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.gaussian_asset_channel.sender();
        let source_str = uri.clone();

        spawn_asset_task(async move {
            let result = crate::load_gaussian_ply_from_source_async(source).await;
            let event = GaussianAssetLoadEvent {
                handle,
                source: source_str,
                result: result.map_err(|e| e.to_string()),
            };
            let _ = tx.send(event);
        });

        handle
    }

    /// Loads a compressed 3D Gaussian splatting cloud from a `.npz`,
    /// returning a handle immediately.
    ///
    /// The underlying I/O and parse run on a background task and completed
    /// loads are promoted by [`process_loading_events`](Self::process_loading_events).
    /// Duplicate requests for the same URI return the same handle.
    #[cfg(feature = "3dgs-npz")]
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_gaussian_npz(&self, source: impl AssetSource) -> GaussianAssetHandle {
        let source = OwnedAssetSource::new(&source);
        let uri = source.uri().into_owned();
        let uuid = Self::generate_asset_uuid("GaussianNpz", &uri, "");
        let (handle, is_new) = self.gaussian_assets.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.gaussian_asset_channel.sender();
        let source_str = uri.clone();

        spawn_asset_task(async move {
            let result = crate::load_gaussian_npz_from_source_async(source).await;
            let event = GaussianAssetLoadEvent {
                handle,
                source: source_str,
                result: result.map_err(|e| e.to_string()),
            };
            let _ = tx.send(event);
        });

        handle
    }

    /// Loads an SPZ v4 3D Gaussian splatting cloud from a `.spz`,
    /// returning a handle immediately.
    ///
    /// The underlying I/O and parse run on a background task and completed
    /// loads are promoted by [`process_loading_events`](Self::process_loading_events).
    /// Duplicate requests for the same URI return the same handle.
    #[cfg(feature = "3dgs-spz")]
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_gaussian_spz(&self, source: impl AssetSource) -> GaussianAssetHandle {
        self.load_gaussian_spz_with_options(source, crate::loaders::spz::SpzLoadOptions::default())
    }

    /// Loads an SPZ v4 cloud with an explicit policy for files that omit a
    /// concrete Adobe coordinate-system extension.
    ///
    /// Requests for the same URI but different options use distinct asset
    /// handles. A concrete coordinate tag in the file overrides the option.
    #[cfg(feature = "3dgs-spz")]
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_gaussian_spz_with_options(
        &self,
        source: impl AssetSource,
        options: crate::loaders::spz::SpzLoadOptions,
    ) -> GaussianAssetHandle {
        let source = OwnedAssetSource::new(&source);
        let uri = source.uri().into_owned();
        let uuid = Self::generate_asset_uuid(
            "GaussianSpz",
            &uri,
            options.untagged_source_frame.cache_key(),
        );
        let (handle, is_new) = self.gaussian_assets.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.gaussian_asset_channel.sender();
        let source_str = uri.clone();

        spawn_asset_task(async move {
            let result =
                crate::load_gaussian_spz_from_source_with_options_async(source, options).await;
            let event = GaussianAssetLoadEvent {
                handle,
                source: source_str,
                result: result.map_err(|e| e.to_string()),
            };
            let _ = tx.send(event);
        });

        handle
    }

    /// Returns the immutable runtime view of a Myth Gaussian Stream source.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn myth_gaussian_stream_snapshot(
        &self,
        handle: GaussianAssetHandle,
    ) -> Option<MythGaussianStreamSnapshot> {
        self.prune_myth_gaussian_streams();
        self.myth_gaussian_streams.snapshot(handle)
    }

    /// Returns a lock-free snapshot of cross-source MGS I/O and decode
    /// admission. This is suitable for diagnostics and streaming overlays;
    /// decoded cache residency remains available on each source snapshot.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn myth_gaussian_stream_admission_snapshot(&self) -> MythGaussianStreamAdmissionSnapshot {
        self.myth_gaussian_streams.admission_snapshot()
    }

    /// Creates one immutable RAII lease for an authored MGS Representation.
    ///
    /// The demand starts in a pending state and automatically joins the
    /// source's single background worker. Clones share one identity, while the
    /// source coalesces physical Page retention across demands for the same
    /// Representation. Dropping the last retaining lease immediately reapplies
    /// the global MGS CPU cache budget.
    #[cfg(feature = "3dgs")]
    pub fn request_myth_gaussian_stream_representation(
        &self,
        handle: GaussianAssetHandle,
        representation: GaussianRepresentationId,
    ) -> Result<MythGaussianStreamRepresentationDemand> {
        self.request_mgs_representation(handle, None, representation)
    }

    /// Requests pages only if this handle still denotes the published source.
    #[cfg(feature = "3dgs")]
    pub fn request_myth_gaussian_stream_source_representation(
        &self,
        handle: GaussianAssetHandle,
        source_identity: u64,
        representation: GaussianRepresentationId,
    ) -> Result<MythGaussianStreamRepresentationDemand> {
        self.prune_myth_gaussian_streams();
        self.request_mgs_representation(handle, Some(source_identity), representation)
    }

    #[cfg(feature = "3dgs")]
    fn request_mgs_representation(
        &self,
        handle: GaussianAssetHandle,
        source_identity: Option<u64>,
        representation: GaussianRepresentationId,
    ) -> Result<MythGaussianStreamRepresentationDemand> {
        let (demand, worker_source) = self.myth_gaussian_streams.request_representation(
            handle,
            source_identity,
            representation,
        )?;
        if let Some(source) = worker_source {
            let streams = Arc::clone(&self.myth_gaussian_streams);
            spawn_asset_task(async move {
                streams.run_queued_demands(source).await;
            });
        }
        Ok(demand)
    }

    /// Requests one exact Package-owned MCS coverage plan in the background.
    ///
    /// AssetServer schedules at most one worker for a source and does not own
    /// that source. Dropping the Package's final shared lease still retires the
    /// range manager and invalidates every late worker result.
    #[cfg(feature = "3dgs")]
    pub fn request_package_myth_collision_range(
        &self,
        source: &GaussianPackageMythCollisionBinding,
        plan: &MythCollisionCoveragePlan,
    ) -> std::result::Result<MythCollisionRangeDemand, MythCollisionRangeError> {
        let (demand, worker) = source.manager().request_background(plan)?;
        if let Some(worker) = worker {
            spawn_asset_task(worker.run_queued_demands());
        }
        Ok(demand)
    }

    /// Validates that a demand token still names a live CPU-ready closure.
    ///
    /// Pending, failed, dropped, stale, and handle-reused tokens return
    /// `false`. This does not publish Asset-side presentation state; the
    /// renderer remains the owner of GPU residency and view presentation.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn validate_myth_gaussian_stream_gpu_demand(
        &self,
        token: MythGaussianStreamDemandToken,
    ) -> bool {
        self.prune_myth_gaussian_streams();
        self.myth_gaussian_streams.validate_demand(token)
    }

    /// Validates an ordered batch of MGS demand tokens.
    ///
    /// Consecutive tokens for one source share the source-table and source
    /// state read critical sections. The returned entries preserve input
    /// order and have the same validity rules as the scalar query.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn validate_myth_gaussian_stream_gpu_demands(
        &self,
        tokens: &[MythGaussianStreamDemandToken],
    ) -> Vec<bool> {
        if !tokens.is_empty() {
            self.prune_myth_gaussian_streams();
        }
        self.myth_gaussian_streams.validate_demands(tokens)
    }

    /// Returns the complete out-of-core Gaussian resource policy.
    ///
    /// MGS and Streamed SOG retain independent cache accounting. The returned
    /// policy exposes both backends explicitly rather than presenting their
    /// budgets as one shared physical cache.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn gaussian_streaming_resource_policy(&self) -> GaussianStreamingResourcePolicy {
        GaussianStreamingResourcePolicy {
            mgs: self.myth_gaussian_streams.policy().into(),
            #[cfg(feature = "3dgs-sog")]
            streamed_sog: self.gaussian_streams.policy().into(),
        }
    }

    /// Validates the complete policy before replacing both out-of-core
    /// Gaussian resource sub-policies.
    ///
    /// MGS cache and admission changes take effect immediately. Existing MGS
    /// admission leases are not revoked; queued jobs which no longer fit a
    /// tightened hard limit fail closed. Streamed SOG request
    /// concurrency changes apply to subsequent scheduling, and its cache
    /// budget is enforced by the next asset update. Tightening the packed-MGS
    /// complete-response policy immediately releases responses that are no
    /// longer permitted.
    #[cfg(feature = "3dgs")]
    pub fn set_gaussian_streaming_resource_policy(
        &self,
        policy: GaussianStreamingResourcePolicy,
    ) -> std::result::Result<(), GaussianStreamingResourcePolicyError> {
        policy.validate()?;
        self.myth_gaussian_streams.set_policy(policy.mgs.into());
        #[cfg(feature = "3dgs-sog")]
        self.gaussian_streams
            .set_policy(policy.streamed_sog.into())
            .expect("validated Streamed SOG resource policy diverged");
        Ok(())
    }

    /// Loads a PlayCanvas/SplatTransform 1.1 voxel collision companion,
    /// returning a handle immediately.
    ///
    /// `source` may name a `.voxel.json`, whose sibling `.voxel.bin` is
    /// resolved by the loader, or a `.voxel.zip` containing exactly one
    /// same-stem pair. Duplicate requests for the same source URI share one
    /// background load and storage slot.
    #[cfg(feature = "3dgs-voxel")]
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_voxel_collision(&self, source: impl AssetSource) -> VoxelCollisionHandle {
        let source = OwnedAssetSource::new(&source);
        let uri = source.uri().into_owned();
        let uuid = Self::generate_asset_uuid("VoxelCollision11", &uri, "");
        let (handle, is_new) = self.voxel_collisions.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.voxel_collision_channel.sender();
        let source_str = uri.clone();
        spawn_asset_task(async move {
            let result = crate::load_voxel_collision_from_source_async(source).await;
            let event = VoxelCollisionLoadEvent {
                handle,
                source: source_str,
                result: result.map_err(|error| error.to_string()),
            };
            let _ = tx.send(event);
        });

        handle
    }

    /// Loads an official PlayCanvas SOG v2 asset, returning a handle immediately.
    ///
    /// `source` may name a bundled `.sog` archive or an unbundled `meta.json`.
    /// The underlying I/O and decode run on a background task and completed
    /// loads are promoted by [`process_loading_events`](Self::process_loading_events).
    /// Duplicate requests for the same URI return the same handle.
    #[cfg(feature = "3dgs-sog")]
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_gaussian_sog(&self, source: impl AssetSource) -> GaussianAssetHandle {
        let source = OwnedAssetSource::new(&source);
        let uri = source.uri().into_owned();
        let uuid = Self::generate_asset_uuid("GaussianSog", &uri, "");
        let (handle, is_new) = self.gaussian_assets.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        if source.filename().as_deref() == Some("lod-meta.json") {
            match AssetReaderVariant::new(&source) {
                Ok(reader) => {
                    let job = self.gaussian_streams.begin_source(
                        handle,
                        uri,
                        AssetResourceResolver::unrestricted(reader),
                        "lod-meta.json".to_string(),
                        GaussianStreamCompatibilityPolicy::PlayCanvas,
                    );
                    let tx = self.gaussian_streams.sender();
                    spawn_asset_task(run_manifest_job(job, tx));
                }
                Err(error) => {
                    let event = GaussianAssetLoadEvent {
                        handle,
                        source: uri,
                        result: Err(error.to_string()),
                    };
                    let _ = self.loading.gaussian_asset_channel.sender().send(event);
                }
            }
            return handle;
        }

        let tx = self.loading.gaussian_asset_channel.sender();
        let source_str = uri.clone();

        spawn_asset_task(async move {
            let result = crate::load_gaussian_sog_from_source_async(source).await;
            let event = GaussianAssetLoadEvent {
                handle,
                source: source_str,
                result: result.map_err(|error| error.to_string()),
            };
            let _ = tx.send(event);
        });

        handle
    }

    #[cfg(feature = "3dgs")]
    pub(crate) fn lease_exclusive_gaussian_asset(
        &self,
        asset: GaussianAsset,
    ) -> GaussianAssetTransactionLease {
        let handle = self.gaussian_assets.add(asset);
        GaussianAssetTransactionLease::new(
            self,
            handle,
            GaussianAssetLeaseOwnership::TransactionExclusive,
        )
    }

    #[cfg(feature = "3dgs")]
    pub(crate) fn lease_shared_gaussian_asset(
        &self,
        handle: GaussianAssetHandle,
    ) -> GaussianAssetTransactionLease {
        GaussianAssetTransactionLease::new(self, handle, GaussianAssetLeaseOwnership::ServerShared)
    }

    #[cfg(feature = "3dgs-sog")]
    pub(crate) async fn load_package_gaussian_stream(
        &self,
        package_source: &str,
        entry_digest: &str,
        reader: AssetResourceResolver,
        filename: String,
        compatibility: GaussianStreamCompatibilityPolicy,
    ) -> Result<GaussianAssetTransactionLease> {
        let compatibility_identity = match compatibility {
            GaussianStreamCompatibilityPolicy::FormalV1 => "formal-v1",
            GaussianStreamCompatibilityPolicy::PlayCanvas => "playcanvas-compat",
        };
        let identity = format!("{entry_digest}\0compatibility={compatibility_identity}");
        let uuid = Self::generate_asset_uuid("GaussianPackageStream", package_source, &identity);
        let (handle, is_new) = self.gaussian_assets.reserve_with_uuid(uuid);
        if is_new {
            self.begin_background_load();
            let job = self.gaussian_streams.begin_source(
                handle,
                package_source.to_string(),
                reader,
                filename,
                compatibility,
            );
            let tx = self.gaussian_streams.sender();
            spawn_asset_task(run_manifest_job(job, tx));
        }
        self.wait_for_gaussian_asset(handle).await?;
        Ok(self.lease_shared_gaussian_asset(handle))
    }

    /// Returns the immutable runtime view of a Streamed SOG source.
    #[cfg(feature = "3dgs-sog")]
    #[must_use]
    pub fn streamed_sog_snapshot(
        &self,
        handle: GaussianAssetHandle,
    ) -> Option<StreamedSogSnapshot> {
        self.gaussian_streams.snapshot(handle)
    }

    /// Replaces the renderer demand set for `epoch` with aggregated leaf/LOD requests.
    #[cfg(feature = "3dgs-sog")]
    #[must_use]
    pub fn submit_streamed_sog_demands(
        &self,
        handle: GaussianAssetHandle,
        epoch: u64,
        demands: &[StreamedSogLodDemand],
    ) -> bool {
        self.gaussian_streams.submit_demands(handle, epoch, demands)
    }

    /// Replaces one source's renderer demand with physical chunk aggregates.
    /// This is equivalent to range demands after all ranges sharing a chunk
    /// have been folded together, but keeps high-cardinality Region work out
    /// of the locked stream-manager path.
    #[cfg(feature = "3dgs-sog")]
    #[must_use]
    pub fn submit_streamed_sog_chunk_demands(
        &self,
        handle: GaussianAssetHandle,
        epoch: u64,
        demands: &[StreamedSogChunkDemand],
    ) -> bool {
        self.gaussian_streams
            .submit_chunk_demands(handle, epoch, demands)
    }

    /// Begins the compatibility consumer's streamed-Gaussian demand epoch.
    ///
    /// Call this once per render frame even when no streamed sources are
    /// visible, then submit every visible source with the same `epoch`. This
    /// legacy lane has one clock: independent views should use the producer API.
    /// Advancing it never clears producer-scoped view demands.
    #[cfg(feature = "3dgs-sog")]
    #[must_use]
    pub fn begin_streamed_sog_demand_epoch(&self, epoch: u64) -> bool {
        self.gaussian_streams.begin_demand_epoch(epoch)
    }

    /// Starts one view's authoritative demand set, including an empty set.
    /// Epochs are compared only within this producer; scene changes clear its
    /// former scene's claims. Other views retain their last submitted demands.
    /// Repeating the same scene/epoch is idempotent. Call for invisible views
    /// too, so their old selection is released immediately.
    ///
    /// Unrefreshed producers expire after 30 seconds of monotonic time, during
    /// asset updates. Their chunks then follow the ordinary cancellation/cache
    /// cooldown. Use `cancel_streamed_sog_view_demands` for immediate release of
    /// demand protection when a view closes. A paused retained image can allow
    /// its lease to expire; resuming rendering establishes fresh demand.
    #[cfg(feature = "3dgs-sog")]
    #[must_use]
    pub fn begin_streamed_sog_view_demands(
        &self,
        producer: StreamedSogDemandProducer,
        scene_id: u32,
        epoch: u64,
    ) -> bool {
        self.gaussian_streams
            .begin_view_demands(producer, scene_id, epoch)
    }

    /// Moves this source's already-aggregated chunk demands into the view's
    /// lease without cloning the Vec. Replaces the same view/source submission;
    /// overlapping view demands sum references and take the maximum priority.
    #[cfg(feature = "3dgs-sog")]
    #[must_use]
    pub fn submit_streamed_sog_view_chunk_demands(
        &self,
        handle: GaussianAssetHandle,
        producer: StreamedSogDemandProducer,
        scene_id: u32,
        epoch: u64,
        demands: Vec<StreamedSogChunkDemand>,
    ) -> bool {
        self.gaussian_streams
            .submit_view_chunk_demands(handle, None, producer, scene_id, epoch, demands)
    }

    /// Submits a rendered view's chunk demand only to the captured source generation.
    #[cfg(feature = "3dgs-sog")]
    #[must_use]
    pub fn submit_streamed_sog_source_view_chunk_demands(
        &self,
        handle: GaussianAssetHandle,
        source_identity: u64,
        producer: StreamedSogDemandProducer,
        scene_id: u32,
        epoch: u64,
        demands: Vec<StreamedSogChunkDemand>,
    ) -> bool {
        self.prune_gaussian_streams();
        self.gaussian_streams.submit_view_chunk_demands(
            handle,
            Some(source_identity),
            producer,
            scene_id,
            epoch,
            demands,
        )
    }

    /// Releases only this producer's demand protection. Other views' shared
    /// chunks remain protected; unused requests/cache follow normal cooldown.
    #[cfg(feature = "3dgs-sog")]
    pub fn cancel_streamed_sog_view_demands(&self, producer: StreamedSogDemandProducer) {
        self.gaussian_streams.cancel_view_demands(producer);
    }

    /// Loads a glTF/GLB model, returning a [`PrefabHandle`] immediately.
    ///
    /// The handle can be polled via [`AssetStorage::get`] on
    /// [`prefabs`](Self::prefabs) to check when loading completes.
    /// Completed loads are promoted automatically by
    /// [`process_loading_events`](Self::process_loading_events).
    ///
    /// Deduplicated by URI — loading the same model twice returns the same
    /// handle without spawning a redundant parsing task.
    #[cfg(feature = "gltf")]
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_gltf(&self, source: impl AssetSource) -> PrefabHandle {
        let uri = source.uri().to_string();
        let uuid = Self::generate_asset_uuid("GLTF", &uri, "");
        let (handle, is_new) = self.prefabs.reserve_with_uuid(uuid);
        if !is_new {
            return handle;
        }

        self.begin_background_load();
        let tx = self.loading.prefab_channel.sender();
        let assets = self.clone();

        spawn_asset_task(async move {
            let source_str = uri.clone();
            let result = crate::loaders::GltfLoader::load_async(uri, assets).await;
            let event = PrefabLoadEvent {
                handle,
                source: source_str,
                result: result.map_err(|e| e.to_string()),
            };
            let _ = tx.send(event);
        });

        handle
    }

    // ========================================================================
    // Event Processing (called once per frame by Engine)
    // ========================================================================

    /// Processes all completed background loads (images and prefabs),
    /// promoting `Loading` slots to `Loaded` (or `Failed`).
    ///
    /// This is called automatically by the engine's `Engine::update` each frame.
    pub fn process_loading_events(&self) {
        #[cfg(feature = "3dgs")]
        self.prune_myth_gaussian_streams();
        #[cfg(feature = "3dgs-sog")]
        self.prune_gaussian_streams();

        // Drain image completions.
        while let Ok(event) = self.loading.image_channel.rx.try_recv() {
            match event.result {
                Ok(image) => {
                    self.images.insert_ready(event.handle, image);
                }
                Err(ref msg) => {
                    log::error!("Image load failed: {msg}");
                    self.images.mark_failed(event.handle, msg.clone());
                }
            }

            self.finish_background_load();
        }

        // Drain prefab completions into unified AssetStorage.
        while let Ok(event) = self.loading.prefab_channel.rx.try_recv() {
            match event.result {
                Ok(prefab) => {
                    self.prefabs.insert_ready(event.handle, prefab);
                    log::info!("Prefab loaded: {}", asset_source_for_log(&event.source));
                }
                Err(ref msg) => {
                    let source = asset_source_for_log(&event.source);
                    let message = asset_diagnostic_for_log(msg, &event.source);
                    log::error!("glTF load failed ({source}): {message}");
                    self.prefabs.mark_failed(event.handle, message);
                }
            }

            self.finish_background_load();
        }

        #[cfg(feature = "3dgs")]
        while let Ok(event) = self.loading.gaussian_asset_channel.rx.try_recv() {
            match event.result {
                Ok(asset) => {
                    self.gaussian_assets.insert_ready(event.handle, asset);
                    log::info!(
                        "Gaussian asset loaded: {}",
                        asset_source_for_log(&event.source)
                    );
                }
                Err(ref msg) => {
                    let source = asset_source_for_log(&event.source);
                    let message = asset_diagnostic_for_log(msg, &event.source);
                    log::error!("Gaussian asset load failed ({source}): {message}");
                    self.gaussian_assets.mark_failed(event.handle, message);
                }
            }

            self.finish_background_load();
        }

        #[cfg(feature = "3dgs-voxel")]
        while let Ok(event) = self.loading.voxel_collision_channel.rx.try_recv() {
            match event.result {
                Ok(collision) => {
                    self.voxel_collisions.insert_ready(event.handle, collision);
                    log::info!(
                        "Voxel collision loaded: {}",
                        asset_source_for_log(&event.source)
                    );
                }
                Err(ref message) => {
                    let source = asset_source_for_log(&event.source);
                    let message = asset_diagnostic_for_log(message, &event.source);
                    log::error!("Voxel collision load failed ({source}): {message}");
                    self.voxel_collisions.mark_failed(event.handle, message);
                }
            }

            self.finish_background_load();
        }

        #[cfg(feature = "3dgs-sog")]
        {
            let update = self.gaussian_streams.update();
            for job in update.jobs {
                let tx = self.gaussian_streams.sender();
                spawn_asset_task(run_chunk_job(job, tx));
            }
            for settlement in update.settlements {
                match settlement.result {
                    Ok(metadata) => {
                        self.gaussian_assets
                            .insert_ready(settlement.handle, metadata);
                        log::info!(
                            "Streamed Gaussian coarse set loaded: {}",
                            asset_source_for_log(&settlement.source)
                        );
                    }
                    Err(message) => {
                        let source = asset_source_for_log(&settlement.source);
                        let message = asset_diagnostic_for_log(&message, &settlement.source);
                        log::error!("Streamed Gaussian load failed ({source}): {message}");
                        self.gaussian_assets.mark_failed(settlement.handle, message);
                    }
                }
                self.finish_background_load();
            }
        }
    }

    /// Responds to operating-system memory pressure without evicting currently
    /// protected streamed-Gaussian worksets.
    pub fn handle_memory_pressure(&self) {
        #[cfg(feature = "3dgs")]
        {
            self.prune_myth_gaussian_streams();
            let (evicted, evicted_bytes) = self.myth_gaussian_streams.handle_memory_pressure();
            if evicted > 0 || evicted_bytes > 0 {
                log::info!(
                    "Myth Gaussian Stream memory pressure: evicted {evicted} cache entries and {evicted_bytes} CPU bytes"
                );
            }
        }
        #[cfg(feature = "3dgs-sog")]
        {
            self.prune_gaussian_streams();
            let (cancelled, evicted_bytes) = self.gaussian_streams.handle_memory_pressure();
            if cancelled > 0 || evicted_bytes > 0 {
                log::info!(
                    "Gaussian memory pressure: cancelled {cancelled} unprotected reads and evicted {evicted_bytes} CPU bytes"
                );
            }
        }
    }

    #[cfg(feature = "3dgs")]
    fn prune_myth_gaussian_streams(&self) {
        let removed = self
            .myth_gaussian_streams
            .prune_sources(&self.gaussian_assets);
        if removed > 0 {
            log::debug!("Pruned {removed} detached Myth Gaussian Stream source(s)");
        }
    }

    #[cfg(feature = "3dgs-sog")]
    fn prune_gaussian_streams(&self) {
        let tracked = self
            .gaussian_streams
            .tracked_sources(self.gaussian_assets.global_version());
        if tracked.is_empty() {
            return;
        }
        let removed: Vec<_> = tracked
            .into_iter()
            .filter_map(|source| {
                let keep = if source.top_settled {
                    self.gaussian_assets
                        .get(source.handle)
                        .is_some_and(|asset| {
                            asset.is_streaming_metadata()
                                && Some(asset.source_identity()) == source.metadata_source_identity
                        })
                } else {
                    self.gaussian_assets.is_loading(source.handle)
                };
                (!keep).then_some(source.handle)
            })
            .collect();
        let unsettled = self.gaussian_streams.prune_sources(&removed);
        for _ in 0..unsettled {
            self.finish_background_load();
        }
    }

    // ========================================================================
    // Blocking (Synchronous) Loading — Native Only
    // ========================================================================

    /// Loads a 2D texture synchronously, blocking the calling thread.
    ///
    /// Delegates to the fire-and-forget entry point for full UUID
    /// deduplication, then blocks until the underlying [`Image`] is ready.
    ///
    /// Prefer [`load_texture`](Self::load_texture) for non-blocking loads.
    pub fn load_texture_blocking(
        &self,
        source: impl AssetSource,
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            get_asset_runtime().block_on(self.load_texture_async(
                source,
                color_space,
                generate_mipmaps,
            ))
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.load_texture_blocking_wasm(source, color_space, generate_mipmaps)
        }
    }

    /// Loads a cube map synchronously, blocking the calling thread.
    ///
    /// Delegates to the fire-and-forget entry point for full UUID
    /// deduplication, then blocks until the underlying [`Image`] is ready.
    pub fn load_cube_texture_blocking(
        &self,
        sources: [impl AssetSource; 6],
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            get_asset_runtime().block_on(self.load_cube_texture_async(
                sources,
                color_space,
                generate_mipmaps,
            ))
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.load_cube_texture_blocking_wasm(sources, color_space, generate_mipmaps)
        }
    }

    /// Loads an HDR texture synchronously, blocking the calling thread.
    pub fn load_hdr_texture_blocking(&self, source: impl AssetSource) -> Result<TextureHandle> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            get_asset_runtime().block_on(self.load_hdr_texture_async(source))
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.load_hdr_texture_blocking_wasm(source)
        }
    }

    /// Loads a 3D LUT synchronously, blocking the calling thread.
    pub fn load_lut_texture_blocking(&self, source: impl AssetSource) -> Result<TextureHandle> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            get_asset_runtime().block_on(self.load_lut_texture_async(source))
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.load_lut_texture_blocking_wasm(source)
        }
    }

    // ========================================================================
    // Async Methods (Cross-Platform, full control)
    // ========================================================================

    /// Asynchronously loads a 2D texture and waits for the underlying
    /// [`Image`] to finish decoding.
    ///
    /// Internally delegates to the fire-and-forget [`load_texture`](Self::load_texture)
    /// and then polls until the image data is available, ensuring full
    /// UUID-based deduplication.
    pub async fn load_texture_async(
        &self,
        source: impl AssetSource,
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        let handle = self.load_texture(source, color_space, generate_mipmaps);
        let texture = self
            .textures
            .get(handle)
            .expect("Texture is immediately available after load_texture");
        self.wait_for_image(texture.image).await?;
        Ok(handle)
    }

    /// Asynchronously loads a cube map and waits for the underlying
    /// combined [`Image`] to finish decoding.
    ///
    /// Delegates to the fire-and-forget [`load_cube_texture`](Self::load_cube_texture).
    pub async fn load_cube_texture_async(
        &self,
        sources: [impl AssetSource; 6],
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        let handle = self.load_cube_texture(sources, color_space, generate_mipmaps);
        let texture = self
            .textures
            .get(handle)
            .expect("Texture is immediately available after load_cube_texture");
        self.wait_for_image(texture.image).await?;
        Ok(handle)
    }

    /// Asynchronously loads an HDR environment map and waits for the
    /// underlying [`Image`] to finish decoding.
    ///
    /// Delegates to the fire-and-forget [`load_hdr_texture`](Self::load_hdr_texture).
    pub async fn load_hdr_texture_async(&self, source: impl AssetSource) -> Result<TextureHandle> {
        let handle = self.load_hdr_texture(source);
        let texture = self
            .textures
            .get(handle)
            .expect("Texture is immediately available after load_hdr_texture");
        self.wait_for_image(texture.image).await?;
        Ok(handle)
    }

    /// Asynchronously loads a 3D Gaussian splatting cloud from a `.ply`
    /// and waits for it to finish parsing.
    #[cfg(feature = "3dgs")]
    pub async fn load_gaussian_ply_async(
        &self,
        source: impl AssetSource,
    ) -> Result<GaussianAssetHandle> {
        let handle = self.load_gaussian_ply(source);
        self.wait_for_gaussian_asset(handle).await?;
        Ok(handle)
    }

    /// Asynchronously loads a compressed 3D Gaussian splatting cloud from a `.npz`
    /// and waits for it to finish parsing.
    #[cfg(feature = "3dgs-npz")]
    pub async fn load_gaussian_npz_async(
        &self,
        source: impl AssetSource,
    ) -> Result<GaussianAssetHandle> {
        let handle = self.load_gaussian_npz(source);
        self.wait_for_gaussian_asset(handle).await?;
        Ok(handle)
    }

    /// Asynchronously loads an SPZ v4 3D Gaussian splatting cloud from a `.spz`
    /// and waits for it to finish parsing.
    #[cfg(feature = "3dgs-spz")]
    pub async fn load_gaussian_spz_async(
        &self,
        source: impl AssetSource,
    ) -> Result<GaussianAssetHandle> {
        let handle = self.load_gaussian_spz(source);
        self.wait_for_gaussian_asset(handle).await?;
        Ok(handle)
    }

    /// Asynchronously loads an SPZ v4 cloud with an explicit untagged-source
    /// frame policy and waits for it to finish parsing.
    #[cfg(feature = "3dgs-spz")]
    pub async fn load_gaussian_spz_with_options_async(
        &self,
        source: impl AssetSource,
        options: crate::loaders::spz::SpzLoadOptions,
    ) -> Result<GaussianAssetHandle> {
        let handle = self.load_gaussian_spz_with_options(source, options);
        self.wait_for_gaussian_asset(handle).await?;
        Ok(handle)
    }

    /// Asynchronously loads an official PlayCanvas SOG v2 asset and waits
    /// for it to finish decoding.
    #[cfg(feature = "3dgs-sog")]
    pub async fn load_gaussian_sog_async(
        &self,
        source: impl AssetSource,
    ) -> Result<GaussianAssetHandle> {
        let handle = self.load_gaussian_sog(source);
        self.wait_for_gaussian_asset(handle).await?;
        Ok(handle)
    }

    /// Opens a loose `.myth-gaussian-stream.json` or packed `.mgs` source,
    /// verifies and decodes every always-resident representation, and
    /// publishes that bootstrap set as a directly renderable Gaussian asset.
    ///
    /// Adaptive regions remain out of core until
    /// [`request_myth_gaussian_stream_representation`](Self::request_myth_gaussian_stream_representation)
    /// retains an authored Representation.
    #[cfg(feature = "3dgs")]
    #[allow(clippy::needless_pass_by_value)]
    pub async fn load_myth_gaussian_stream_async(
        &self,
        source: impl AssetSource,
    ) -> Result<GaussianAssetHandle> {
        let source = OwnedAssetSource::new(&source);
        let uri = source.uri().into_owned();
        let filename = source
            .filename()
            .map(std::borrow::Cow::into_owned)
            .ok_or_else(|| {
                Error::Asset(AssetError::Format(
                    "Myth Gaussian Stream source has no filename".to_string(),
                ))
            })?;
        let reader = AssetReaderVariant::new(&source)?;
        self.load_myth_gaussian_stream_with_reader(&uri, "", reader, filename, None, None)
            .await
    }

    /// Internal MGS entry point for callers that already own a correctly
    /// scoped reader (for example, a package resource closure).
    ///
    /// `expected_root_sha256` binds the complete loose manifest, or exactly the
    /// packed `header || canonical manifest || binding table`. The length
    /// constraint binds the loose manifest or complete packed container.
    #[cfg(feature = "3dgs")]
    pub(crate) async fn load_myth_gaussian_stream_with_reader(
        &self,
        identity_uri: &str,
        identity_digest: &str,
        reader: AssetReaderVariant,
        filename: String,
        expected_root_sha256: Option<&str>,
        expected_complete_length: Option<u64>,
    ) -> Result<GaussianAssetHandle> {
        let transport_identity = if filename
            .rsplit_once('.')
            .is_some_and(|(_, extension)| extension.eq_ignore_ascii_case("mgs"))
        {
            "packed-v1"
        } else if filename.ends_with(".myth-gaussian-stream.json") {
            "loose"
        } else {
            "unsupported"
        };
        let root_identity = expected_root_sha256.unwrap_or("<unconstrained>");
        let length_identity = expected_complete_length.map_or_else(
            || "<unconstrained>".to_string(),
            |length| length.to_string(),
        );
        let identity = format!(
            "{identity_digest}\0transport={transport_identity}\0root={root_identity}\0length={length_identity}"
        );
        let uuid = Self::generate_asset_uuid("MythGaussianStream", identity_uri, &identity);
        let (handle, is_new) = self.gaussian_assets.reserve_retrying_failed_with_uuid(uuid);
        if !is_new {
            self.wait_for_gaussian_asset(handle).await?;
            return Ok(handle);
        }

        let settlement = MythGaussianStreamOwnerSettlement::begin(self, handle);
        let result = self
            .myth_gaussian_streams
            .open_and_bootstrap_constrained(
                reader,
                filename,
                expected_root_sha256,
                expected_complete_length,
            )
            .await;
        match result {
            Ok((runtime, bootstrap)) => {
                self.myth_gaussian_streams
                    .insert_provisional(handle, Arc::clone(&runtime));
                if !self
                    .gaussian_assets
                    .insert_ready_if_loading(handle, bootstrap)
                {
                    self.myth_gaussian_streams
                        .discard_provisional(handle, &runtime);
                    settlement.finish();
                    return Err(Error::Asset(AssetError::Cancelled));
                }
                if !self
                    .myth_gaussian_streams
                    .complete_publication(handle, &self.gaussian_assets)
                {
                    self.myth_gaussian_streams
                        .discard_provisional(handle, &runtime);
                    settlement.finish();
                    return Err(Error::Asset(AssetError::Cancelled));
                }
                settlement.finish();
                Ok(handle)
            }
            Err(error) => {
                self.gaussian_assets
                    .mark_failed_if_loading(handle, error.to_string());
                settlement.finish();
                Err(error)
            }
        }
    }

    /// Loads and validates a Myth Gaussian Package, then resolves its visual
    /// asset through the package's integrity-constrained resource catalog.
    ///
    /// Streamed content returns after its bootstrap representation settles;
    /// finer LOD requests continue through the normal Gaussian stream runtime.
    #[cfg(feature = "3dgs")]
    #[allow(clippy::needless_pass_by_value)]
    pub async fn load_gaussian_package_async(
        &self,
        source: impl AssetSource,
    ) -> Result<crate::package::GaussianPackageAsset> {
        crate::package::load_gaussian_package_asset(self, source).await
    }

    /// Asynchronously loads a voxel collision companion and waits for it to
    /// become available in [`Self::voxel_collisions`].
    #[cfg(feature = "3dgs-voxel")]
    pub async fn load_voxel_collision_async(
        &self,
        source: impl AssetSource,
    ) -> Result<VoxelCollisionHandle> {
        let handle = self.load_voxel_collision(source);
        self.wait_for_voxel_collision(handle).await?;
        Ok(handle)
    }

    /// Loads a 2D texture from raw bytes.
    ///
    /// Bytes-based loads cannot be URI-deduplicated, but still honour the
    /// decoupled Image / Texture architecture.
    pub async fn load_texture_from_bytes_async(
        &self,
        name: &str,
        bytes: Vec<u8>,
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        let image = Self::decode_image_async(bytes, name.to_string()).await?;
        let image_handle = self.images.add(image);
        let mut texture = Texture::new_2d(Some(name), image_handle);
        texture.color_space = color_space;
        texture.generate_mipmaps = generate_mipmaps;
        let handle = self.textures.add(texture);
        Ok(handle)
    }

    /// Loads an HDR environment map from raw bytes.
    pub async fn load_hdr_texture_from_bytes_async(
        &self,
        name: &str,
        bytes: Vec<u8>,
    ) -> Result<TextureHandle> {
        let image = Self::decode_hdr_async(bytes).await?;
        let image_handle = self.images.add(image);
        let mut texture = Texture::new_2d(Some(name), image_handle);
        texture.color_space = ColorSpace::Linear;
        texture.sampler.address_mode_u = wgpu::AddressMode::ClampToEdge;
        texture.sampler.address_mode_v = wgpu::AddressMode::ClampToEdge;
        texture.sampler.mag_filter = wgpu::FilterMode::Linear;
        texture.sampler.min_filter = wgpu::FilterMode::Linear;
        let handle = self.textures.add(texture);
        Ok(handle)
    }

    /// Asynchronously loads a 3D LUT from a `.cube` file and waits for
    /// the underlying [`Image`] to finish decoding.
    ///
    /// Delegates to the fire-and-forget [`load_lut_texture`](Self::load_lut_texture).
    pub async fn load_lut_texture_async(&self, source: impl AssetSource) -> Result<TextureHandle> {
        let handle = self.load_lut_texture(source);
        let texture = self
            .textures
            .get(handle)
            .expect("Texture is immediately available after load_lut_texture");
        self.wait_for_image(texture.image).await?;
        Ok(handle)
    }

    /// Loads a 3D LUT from raw bytes.
    pub async fn load_lut_texture_from_bytes_async(
        &self,
        name: &str,
        bytes: Vec<u8>,
    ) -> Result<TextureHandle> {
        let image = Self::decode_cube_async(bytes).await?;
        let image_handle = self.images.add(image);
        let mut texture = Texture::new_3d(Some(name), image_handle);
        texture.color_space = ColorSpace::Linear;
        let handle = self.textures.add(texture);
        Ok(handle)
    }

    /// Creates a dynamic 2D RGBA8 texture backed by a reusable CPU buffer.
    ///
    /// This is intended for streaming workloads such as video frames or camera
    /// feeds. The returned [`TextureHandle`] can be assigned to materials like
    /// any other texture, while subsequent content updates can reuse the same
    /// CPU allocation and GPU texture object.
    pub fn create_dynamic_texture(
        &self,
        name: &str,
        width: u32,
        height: u32,
        initial_bytes: Vec<u8>,
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        let expected_len =
            Self::expected_image_byte_len(width, height, 1, PixelFormat::Rgba8Unorm)?;
        if initial_bytes.len() != expected_len {
            return Err(Error::Asset(AssetError::InvalidData(format!(
                "dynamic texture '{name}' expects {expected_len} bytes for {width}x{height} RGBA8 data, got {}",
                initial_bytes.len()
            ))));
        }

        let image = Image::new_dynamic(
            width,
            height,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            initial_bytes,
        );
        let image_handle = self.images.add(image);

        let mut texture = Texture::new_2d(Some(name), image_handle);
        texture.color_space = color_space;
        texture.generate_mipmaps = generate_mipmaps;
        Ok(self.textures.add(texture))
    }

    /// Updates a dynamic texture's image bytes in place and bumps its version.
    ///
    /// The texture must have been created with [`create_dynamic_texture`](Self::create_dynamic_texture),
    /// and `new_bytes` must match the original buffer length exactly.
    pub fn update_dynamic_texture(&self, handle: TextureHandle, new_bytes: &[u8]) -> Result<u32> {
        let texture = self.textures.get(handle).ok_or_else(|| {
            Error::Asset(AssetError::NotFound(format!(
                "dynamic texture handle {handle:?} is not loaded"
            )))
        })?;

        self.images
            .update_dynamic_data(texture.image, new_bytes)
            .map_err(|err| {
                Error::Asset(AssetError::InvalidData(format!(
                    "dynamic texture update failed: {err}"
                )))
            })
    }

    // ========================================================================
    // Utility
    // ========================================================================

    /// Creates a simple checkerboard texture (useful for testing).
    #[must_use]
    pub fn checkerboard(&self, size: u32, squares: u32) -> TextureHandle {
        let image = Image::checkerboard(size, size, squares);
        let image_handle = self.images.add(image);
        let texture = Texture::new_2d(Some("Checkerboard"), image_handle);
        self.textures.add(texture)
    }

    // ========================================================================
    // Cache Invalidation
    // ========================================================================

    /// Invalidates a cached texture so a fresh reload can be dispatched.
    ///
    /// Use this when the underlying file has been replaced on disk (same URI
    /// but different content). The next call to [`load_texture`](Self::load_texture) with the
    /// same parameters will trigger a new background I/O task.
    pub fn invalidate_texture(&self, type_tag: &str, uri: &str, params: &str) {
        let uuid = Self::generate_asset_uuid(type_tag, uri, params);
        self.textures.invalidate_uuid(&uuid);
    }

    /// Convenience wrapper: invalidate and immediately re-dispatch a 2D
    /// texture load. Returns the (same or new) handle.
    #[allow(clippy::needless_pass_by_value)]
    pub fn reload_texture(
        &self,
        source: impl AssetSource,
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> TextureHandle {
        let uri = source.uri().to_string();
        let params = format!("{color_space:?}|{generate_mipmaps}");
        self.invalidate_texture("Tex2D", &uri, &params);
        self.load_texture(uri, color_space, generate_mipmaps)
    }

    /// Invalidates **all** UUID-cached textures, forcing a full reload on
    /// subsequent load requests.
    pub fn invalidate_all_textures(&self) {
        self.textures.invalidate_all_uuids();
    }

    /// Invalidates a cached prefab so a fresh reload can be dispatched.
    pub fn invalidate_prefab(&self, uri: &str) {
        let uuid = Self::generate_asset_uuid("GLTF", uri, "");
        self.prefabs.invalidate_uuid(&uuid);
    }

    // ========================================================================
    // WASM Blocking Helpers (synchronous I/O with UUID deduplication)
    // ========================================================================

    #[cfg(target_arch = "wasm32")]
    fn load_texture_blocking_wasm(
        &self,
        source: impl AssetSource,
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        let uri = source.uri().to_string();

        let tex_uuid = Self::generate_asset_uuid(
            "Tex2D",
            &uri,
            &format!("{color_space:?}|{generate_mipmaps}"),
        );
        let (tex_handle, tex_is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !tex_is_new {
            return Ok(tex_handle);
        }

        let img_uuid = Self::generate_asset_uuid("Image", &uri, "");
        let image_handle = self.get_or_load_image_sync(img_uuid, || {
            let (data, width, height) = crate::load_image_from_file(&uri)?;
            Ok(Image::new(
                width,
                height,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(data),
            ))
        })?;

        let mut texture = Texture::new_2d(Some(&uri), image_handle);
        texture.color_space = color_space;
        texture.generate_mipmaps = generate_mipmaps;
        self.textures.insert_ready(tex_handle, texture);
        Ok(tex_handle)
    }

    #[cfg(target_arch = "wasm32")]
    fn load_cube_texture_blocking_wasm(
        &self,
        sources: [impl AssetSource; 6],
        color_space: ColorSpace,
        generate_mipmaps: bool,
    ) -> Result<TextureHandle> {
        let uris: Vec<String> = sources.iter().map(|s| s.uri().to_string()).collect();
        let combined_uri = uris.join("|");

        let tex_uuid = Self::generate_asset_uuid(
            "CubeMap",
            &combined_uri,
            &format!("{color_space:?}|{generate_mipmaps}"),
        );
        let (tex_handle, tex_is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !tex_is_new {
            return Ok(tex_handle);
        }

        let img_uuid = Self::generate_asset_uuid("Image", &combined_uri, "Cube");
        let image_handle = self.get_or_load_image_sync(img_uuid, || {
            let paths: Vec<String> = sources.iter().map(|s| s.uri().to_string()).collect();
            let paths_arr: [String; 6] = paths.try_into().unwrap();
            let (image, _, _) =
                crate::load_cube_texture_from_files(&paths_arr, ColorSpace::Linear)?;
            Ok(image)
        })?;

        let mut texture = Texture::new_cube(Some(&combined_uri), image_handle);
        texture.color_space = color_space;
        texture.generate_mipmaps = generate_mipmaps;
        self.textures.insert_ready(tex_handle, texture);
        Ok(tex_handle)
    }

    #[cfg(target_arch = "wasm32")]
    fn load_hdr_texture_blocking_wasm(&self, source: impl AssetSource) -> Result<TextureHandle> {
        let uri = source.uri().to_string();

        let tex_uuid = Self::generate_asset_uuid("HDR", &uri, "");
        let (tex_handle, tex_is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !tex_is_new {
            return Ok(tex_handle);
        }

        let img_uuid = Self::generate_asset_uuid("Image", &uri, "HDR");
        let image_handle = self.get_or_load_image_sync(img_uuid, || {
            let (image, _, _) = crate::load_hdr_texture_from_file(&uri)?;
            Ok(image)
        })?;

        let mut texture = Texture::new_2d(Some(&uri), image_handle);
        texture.color_space = ColorSpace::Linear;
        texture.sampler.address_mode_u = wgpu::AddressMode::ClampToEdge;
        texture.sampler.address_mode_v = wgpu::AddressMode::ClampToEdge;
        texture.sampler.mag_filter = wgpu::FilterMode::Linear;
        texture.sampler.min_filter = wgpu::FilterMode::Linear;
        self.textures.insert_ready(tex_handle, texture);
        Ok(tex_handle)
    }

    #[cfg(target_arch = "wasm32")]
    fn load_lut_texture_blocking_wasm(&self, source: impl AssetSource) -> Result<TextureHandle> {
        let uri = source.uri().to_string();

        let tex_uuid = Self::generate_asset_uuid("LUT", &uri, "");
        let (tex_handle, tex_is_new) = self.textures.reserve_with_uuid(tex_uuid);
        if !tex_is_new {
            return Ok(tex_handle);
        }

        let img_uuid = Self::generate_asset_uuid("Image", &uri, "LUT");
        let image_handle = self.get_or_load_image_sync(img_uuid, || {
            let (image, _, _) = crate::load_lut_texture_from_file(&uri)?;
            Ok(image)
        })?;

        let mut texture = Texture::new_3d(Some(&uri), image_handle);
        texture.color_space = ColorSpace::Linear;
        self.textures.insert_ready(tex_handle, texture);
        Ok(tex_handle)
    }

    /// Helper: retrieve cached image or load and insert synchronously.
    #[cfg(target_arch = "wasm32")]
    fn get_or_load_image_sync(
        &self,
        uuid: Uuid,
        load_fn: impl FnOnce() -> Result<Image>,
    ) -> Result<ImageHandle> {
        let (handle, is_new) = self.images.reserve_with_uuid(uuid);
        if is_new {
            match load_fn() {
                Ok(image) => self.images.insert_ready(handle, image),
                Err(e) => {
                    self.images.mark_failed(handle, e.to_string());
                    return Err(e);
                }
            }
        }
        Ok(handle)
    }

    // ========================================================================
    // Internal Task Implementations
    // ========================================================================

    /// Background task: read + decode a standard image.
    async fn load_image_task(
        uri: &str,
        filename: &str,
        _pixel_format: PixelFormat,
    ) -> Result<Image> {
        let reader = AssetReaderVariant::new(&uri)?;
        let bytes = reader.read_bytes(filename).await?;
        Self::decode_image_async(bytes, filename.to_string()).await
    }

    /// Background task: read + decode an HDR image.
    async fn load_hdr_image_task(uri: &str, filename: &str) -> Result<Image> {
        let reader = AssetReaderVariant::new(&uri)?;
        let bytes = reader.read_bytes(filename).await?;
        Self::decode_hdr_async(bytes).await
    }

    /// Background task: read + decode a .cube LUT image.
    async fn load_lut_image_task(uri: &str, filename: &str) -> Result<Image> {
        let reader = AssetReaderVariant::new(&uri)?;
        let bytes = reader.read_bytes(filename).await?;

        if std::path::Path::new(filename)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
        {
            Self::decode_cube_bin_cpu(&bytes)
        } else if std::path::Path::new(filename)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("cube"))
        {
            Self::decode_cube_cpu(&bytes)
        } else {
            Err(Error::Asset(AssetError::Format(format!(
                "Unsupported LUT file extension: {filename}",
            ))))
        }
    }

    /// Background task: read + decode 6 cube-map face images and combine
    /// them into a single [`Image`] with `depth = 6`.
    async fn load_cube_image_task(uris: &[String], filenames: &[String]) -> Result<Image> {
        let mut futures = Vec::with_capacity(6);

        for (uri, filename) in uris.iter().zip(filenames.iter()) {
            let uri = uri.clone();
            let filename = filename.clone();
            futures.push(async move {
                let reader = AssetReaderVariant::new(&uri)?;
                let bytes = reader.read_bytes(&filename).await?;
                Self::decode_image_async(bytes, filename).await
            });
        }

        let face_images = futures::future::try_join_all(futures).await?;

        let width = face_images[0].width;
        let height = face_images[0].height;
        if face_images
            .iter()
            .any(|img| img.width != width || img.height != height)
        {
            return Err(Error::Asset(AssetError::InvalidData(
                "Cube map faces must have the same dimensions".to_string(),
            )));
        }

        let mut combined_data = Vec::with_capacity((width * height * 4 * 6) as usize);
        for img in &face_images {
            img.with_data(|data| combined_data.extend_from_slice(data));
        }

        Ok(Image::new(
            width,
            height,
            6,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(combined_data),
        ))
    }

    // ========================================================================
    // Async Wait Helpers
    // ========================================================================

    /// Polls the loading channel and waits until the [`Image`] behind
    /// `handle` transitions out of the `Loading` state.
    ///
    /// On success the image data is available via
    /// [`AssetStorage::get`](crate::storage::AssetStorage::get).
    /// Returns an error if the background decode task failed.
    async fn wait_for_image(&self, handle: ImageHandle) -> Result<()> {
        loop {
            self.process_loading_events();

            if self.images.is_loaded(handle) {
                return Ok(());
            }
            if let Some(msg) = self.images.get_error(handle) {
                return Err(Error::Asset(AssetError::Format(msg)));
            }

            #[cfg(not(target_arch = "wasm32"))]
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;

            #[cfg(target_arch = "wasm32")]
            {
                // WASM doesn't have blocking sleep, so we use a short timeout to yield to the event loop.
                let promise = js_sys::Promise::new(&mut |resolve, _| {
                    web_sys::window()
                        .unwrap()
                        .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 5)
                        .unwrap();
                });
                wasm_bindgen_futures::JsFuture::from(promise).await.ok();
            }
        }
    }

    /// Polls the loading channel and waits until the [`GaussianAsset`] behind
    /// `handle` transitions out of the `Loading` state.
    #[cfg(feature = "3dgs")]
    pub(crate) async fn wait_for_gaussian_asset(&self, handle: GaussianAssetHandle) -> Result<()> {
        loop {
            self.process_loading_events();

            if self.gaussian_assets.is_loaded(handle) {
                return Ok(());
            }
            if let Some(msg) = self.gaussian_assets.get_error(handle) {
                return Err(Error::Asset(AssetError::Format(msg)));
            }
            if self.gaussian_assets.get_state(handle).is_none() {
                return Err(Error::Asset(AssetError::Cancelled));
            }

            #[cfg(not(target_arch = "wasm32"))]
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;

            #[cfg(target_arch = "wasm32")]
            {
                let promise = js_sys::Promise::new(&mut |resolve, _| {
                    web_sys::window()
                        .unwrap()
                        .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 5)
                        .unwrap();
                });
                wasm_bindgen_futures::JsFuture::from(promise).await.ok();
            }
        }
    }

    #[cfg(feature = "3dgs-voxel")]
    async fn wait_for_voxel_collision(&self, handle: VoxelCollisionHandle) -> Result<()> {
        loop {
            self.process_loading_events();

            if self.voxel_collisions.is_loaded(handle) {
                return Ok(());
            }
            if let Some(message) = self.voxel_collisions.get_error(handle) {
                return Err(Error::Asset(AssetError::Format(message)));
            }

            #[cfg(not(target_arch = "wasm32"))]
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;

            #[cfg(target_arch = "wasm32")]
            {
                let promise = js_sys::Promise::new(&mut |resolve, _| {
                    web_sys::window()
                        .unwrap()
                        .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 5)
                        .unwrap();
                });
                wasm_bindgen_futures::JsFuture::from(promise).await.ok();
            }
        }
    }

    // ========================================================================
    // Internal Decode Helpers
    // ========================================================================

    /// Unified image decoding helper (automatically offloads to native thread pool).
    ///
    /// Decodes to `PixelFormat::Rgba8Unorm` — colour-space is not baked in.
    async fn decode_image_async(bytes: Vec<u8>, label: String) -> Result<Image> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            tokio::task::spawn_blocking(move || Self::decode_image_cpu(&bytes, &label))
                .await
                .map_err(|e| {
                    myth_core::Error::Asset(myth_core::AssetError::TaskJoin(e.to_string()))
                })?
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::decode_image_cpu(&bytes, &label)
        }
    }

    /// CPU image decoding logic.
    ///
    /// Always produces `PixelFormat::Rgba8Unorm`; colour-space interpretation
    /// is deferred to the [`Texture`] that references this image.
    fn decode_image_cpu(bytes: &[u8], label: &str) -> Result<Image> {
        use image::GenericImageView;

        let img = image::load_from_memory(bytes).map_err(|e| {
            Error::Asset(AssetError::Format(format!(
                "Failed to decode image {label}: {e}"
            )))
        })?;

        let (width, height) = img.dimensions();
        let rgba = img.to_rgba8();

        Ok(Image::new(
            width,
            height,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(rgba.into_vec()),
        ))
    }

    /// Unified HDR decoding helper.
    async fn decode_hdr_async(bytes: Vec<u8>) -> Result<Image> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            tokio::task::spawn_blocking(move || Self::decode_hdr_cpu(&bytes))
                .await
                .map_err(|e| {
                    myth_core::Error::Asset(myth_core::AssetError::TaskJoin(e.to_string()))
                })?
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::decode_hdr_cpu(&bytes)
        }
    }

    /// CPU HDR decoding logic (converts to `PixelFormat::Rgba16Float`).
    fn decode_hdr_cpu(bytes: &[u8]) -> Result<Image> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| Error::Asset(AssetError::Format(format!("Failed to decode HDR: {e}"))))?;

        let width = img.width();
        let height = img.height();
        let rgb32f = img.into_rgb32f();

        let mut rgba_f16_data = Vec::with_capacity((width * height * 4) as usize * 2);

        for pixel in rgb32f.pixels() {
            let r = half::f16::from_f32(pixel[0]);
            let g = half::f16::from_f32(pixel[1]);
            let b = half::f16::from_f32(pixel[2]);
            let a = half::f16::from_f32(1.0);

            rgba_f16_data.extend_from_slice(&r.to_le_bytes());
            rgba_f16_data.extend_from_slice(&g.to_le_bytes());
            rgba_f16_data.extend_from_slice(&b.to_le_bytes());
            rgba_f16_data.extend_from_slice(&a.to_le_bytes());
        }

        Ok(Image::new(
            width,
            height,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba16Float,
            Some(rgba_f16_data),
        ))
    }

    // ========================================================================
    // .cube LUT Decoding
    // ========================================================================

    /// Unified .cube decoding helper (automatically offloads to native thread pool).
    async fn decode_cube_async(bytes: Vec<u8>) -> Result<Image> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            tokio::task::spawn_blocking(move || Self::decode_cube_cpu(&bytes))
                .await
                .map_err(|e| {
                    myth_core::Error::Asset(myth_core::AssetError::TaskJoin(e.to_string()))
                })?
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::decode_cube_cpu(&bytes)
        }
    }

    /// CPU .cube binary file decoding logic (directly uses `PixelFormat::Rgba16Float` 3D image).
    pub(crate) fn decode_cube_bin_cpu(bytes: &[u8]) -> Result<Image> {
        // PixelFormat::Rgba16Float 占用 8 bytes (4 channels * 2 bytes)
        let bytes_per_pixel = 8;

        if bytes.is_empty() || !bytes.len().is_multiple_of(bytes_per_pixel) {
            return Err(Error::Asset(AssetError::Format(
                "Invalid baked LUT binary: Byte length is not aligned to Rgba16Float.".to_string(),
            )));
        }

        let pixel_count = bytes.len() / bytes_per_pixel;
        let size = (pixel_count as f64).cbrt().round() as u32;

        if (size * size * size) as usize != pixel_count {
            return Err(Error::Asset(AssetError::Format(format!(
                "Baked LUT data length ({}) does not form a perfect cube.",
                bytes.len()
            ))));
        }

        Ok(Image::new(
            size,
            size,
            size,
            ImageDimension::D3,
            PixelFormat::Rgba16Float,
            Some(bytes.to_vec()),
        ))
    }

    /// CPU .cube file decoding logic (parses text, converts to `PixelFormat::Rgba16Float` 3D image).
    pub(crate) fn decode_cube_cpu(bytes: &[u8]) -> Result<Image> {
        let raw_text = std::str::from_utf8(bytes).map_err(|e| {
            Error::Asset(AssetError::Format(format!(
                "Failed to parse .cube file as UTF-8: {e}"
            )))
        })?;

        // Remove potential UTF-8 BOM (Windows specific)
        let text = raw_text.strip_prefix('\u{FEFF}').unwrap_or(raw_text);

        let mut size = 0;
        let mut data = Vec::new();

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            if line.starts_with("LUT_3D_SIZE") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() == 2 {
                    size = parts[1].parse::<u32>().map_err(|_| {
                        Error::Asset(AssetError::Format("Invalid LUT_3D_SIZE".to_string()))
                    })?;
                }
                continue;
            }

            if line.starts_with("TITLE")
                || line.starts_with("DOMAIN_")
                || line.starts_with("LUT_1D_")
                || line.starts_with("LUT_3D_INPUT_RANGE")
            {
                continue;
            }

            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() == 3
                && let (Ok(r), Ok(g), Ok(b)) = (
                    parts[0].parse::<f32>(),
                    parts[1].parse::<f32>(),
                    parts[2].parse::<f32>(),
                )
            {
                data.push(r);
                data.push(g);
                data.push(b);
            }
        }

        if size == 0 {
            return Err(Error::Asset(AssetError::Format(
                "Missing LUT_3D_SIZE in .cube file. (Did you accidentally download an HTML file?)"
                    .to_string(),
            )));
        }

        let expected_len = (size * size * size * 3) as usize;
        if data.len() < expected_len {
            return Err(Error::Asset(AssetError::Format(format!(
                "LUT data too short! Expected {} float values, but found {}.",
                expected_len,
                data.len()
            ))));
        }

        let start_index = data.len() - expected_len;
        let lut_3d_data = &data[start_index..];

        // Convert RGB32F to RGBA16F (half float) for GPU usage
        let mut rgba_f16_data = Vec::with_capacity((size * size * size * 4) as usize * 2);
        for &[red, green, blue] in lut_3d_data.as_chunks::<3>().0 {
            let r = half::f16::from_f32(red);
            let g = half::f16::from_f32(green);
            let b = half::f16::from_f32(blue);
            let a = half::f16::from_f32(1.0); // Alpha is fully opaque

            rgba_f16_data.extend_from_slice(&r.to_le_bytes());
            rgba_f16_data.extend_from_slice(&g.to_le_bytes());
            rgba_f16_data.extend_from_slice(&b.to_le_bytes());
            rgba_f16_data.extend_from_slice(&a.to_le_bytes());
        }

        Ok(Image::new(
            size,
            size,
            size,
            ImageDimension::D3,
            PixelFormat::Rgba16Float,
            Some(rgba_f16_data),
        ))
    }
}

impl myth_scene::GeometryQuery for AssetServer {
    fn get_geometry_bbox(&self, handle: GeometryHandle) -> Option<myth_resources::BoundingBox> {
        self.geometries.get(handle).map(|g| g.bounding_box)
    }

    fn get_geometry_snapshot(
        &self,
        handle: GeometryHandle,
    ) -> Option<myth_scene::GeometrySnapshot> {
        self.geometries
            .get_entry_with_identity(handle)
            .map(
                |(geometry, version, identity)| myth_scene::GeometrySnapshot {
                    geometry,
                    version,
                    identity,
                },
            )
    }
}

#[cfg(test)]
mod namespace_tests {
    use super::*;

    #[test]
    fn clones_share_namespace_but_equal_handle_versions_do_not() {
        let assets = AssetServer::new();
        let retained = assets.clone();
        assert!(assets.same_namespace(&retained));
        assert!(!assets.same_namespace(&AssetServer::new()));

        let old_handle = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
        let mut replacement = assets.clone();
        replacement.geometries = Arc::new(AssetStorage::new());
        let new_handle = replacement.geometries.add(Geometry::new_box(2.0, 2.0, 2.0));
        assert_eq!(old_handle, new_handle);
        assert_eq!(
            assets.geometries.global_version(),
            replacement.geometries.global_version()
        );
        assert!(!retained.same_namespace(&replacement));
        assert!(!replacement.same_namespace(&retained));
        assert!(assets.same_namespace(&retained));
    }

    #[test]
    fn every_public_storage_owner_and_fallback_is_part_of_namespace() {
        let assets = AssetServer::new();
        let other = AssetServer::new();
        macro_rules! changed_field {
            ($field:ident) => {{
                let mut changed = assets.clone();
                changed.$field = other.$field.clone();
                assert!(!assets.same_namespace(&changed), stringify!($field));
            }};
        }
        changed_field!(geometries);
        changed_field!(materials);
        changed_field!(images);
        changed_field!(textures);
        changed_field!(prefabs);
        changed_field!(sss_registry);
        #[cfg(feature = "3dgs")]
        {
            changed_field!(gaussian_assets);
            changed_field!(myth_gaussian_streams);
        }
        #[cfg(feature = "3dgs-sog")]
        changed_field!(gaussian_streams);
        #[cfg(feature = "3dgs-voxel")]
        changed_field!(voxel_collisions);

        let mut changed = assets.clone();
        changed.default_white_texture = assets.default_black_texture;
        assert!(!assets.same_namespace(&changed));
        changed = assets.clone();
        changed.default_black_texture = assets.default_normal_texture;
        assert!(!assets.same_namespace(&changed));
        changed = assets.clone();
        changed.default_normal_texture = assets.default_white_texture;
        assert!(!assets.same_namespace(&changed));
    }

    #[test]
    fn in_place_asset_updates_preserve_namespace() {
        let assets = AssetServer::new();
        let retained = assets.clone();
        assets.images.add(Image::solid_color([255, 0, 0, 255]));
        assets.sss_registry.write().version += 1;
        assert!(assets.same_namespace(&retained));
        assert_eq!(Arc::strong_count(&assets.geometries), 2);
    }
}
