//! Frame-owned Gaussian asset snapshots.
//!
//! Gaussian assets are reference-counted and therefore cannot be stored in the
//! no-drop [`FrameArena`](super::FrameArena). `GraphStorage` owns the exact
//! asset versions captured while the graph is built; pass nodes retain only a
//! Copy batch/index pair and resolve the assets during live preparation.

use std::sync::Arc;

use myth_assets::AssetServer;
use myth_assets::mgs::MythGaussianStreamSnapshot;
use myth_gaussian::stream::GaussianStreamPageId;
use myth_resources::GaussianAssetHandle;
use myth_resources::gaussian_splat::{GaussianAsset, GaussianPage};
use rustc_hash::FxHashMap;

#[cfg(feature = "3dgs-sog")]
use myth_assets::StreamedSogSnapshot;

use crate::graph::gaussian_render_domain::{GaussianGpuPage, GaussianRenderAttemptView};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GaussianFrameBatchId(u32);

impl GaussianFrameBatchId {
    #[inline]
    #[must_use]
    pub(crate) fn from_index(index: usize) -> Self {
        Self(u32::try_from(index).expect("Gaussian frame batch index exceeds u32"))
    }

    #[inline]
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// CPU pages visible when the scene is published. Every view of a batch shares
/// the same ready set; GPU residency and selection belong to the receiving view.
#[derive(Clone, Default)]
pub(crate) struct GaussianSourcePages(Option<Arc<FxHashMap<GaussianAssetHandle, SourcePages>>>);

enum SourcePages {
    Mgs(MythGaussianStreamSnapshot),
    #[cfg(feature = "3dgs-sog")]
    Sog(StreamedSogSnapshot),
}

impl GaussianSourcePages {
    pub(crate) fn has_mgs(&self) -> bool {
        self.0.as_ref().is_some_and(|sources| {
            sources
                .values()
                .any(|source| matches!(source, SourcePages::Mgs(_)))
        })
    }

    pub(crate) fn capture(scene: &myth_scene::Scene, assets: &AssetServer) -> Self {
        let mut streams = Vec::new();
        if !scene.gaussian_instances.is_empty() {
            let rows = assets.gaussian_assets.read_lock();
            for (_, instance) in scene.gaussian_instances.iter() {
                if let Some(entry) = rows.get_loaded(instance.asset)
                    && entry.is_streaming_metadata()
                {
                    streams.push((instance.asset, entry.source_identity()));
                }
            }
        }
        streams.sort_unstable();
        streams.dedup();
        let mut snapshots = FxHashMap::default();
        for (handle, identity) in streams {
            if let Some(source) = assets.myth_gaussian_stream_snapshot(handle)
                && source.source_identity() == identity
            {
                snapshots.insert(handle, SourcePages::Mgs(source));
                continue;
            }
            #[cfg(feature = "3dgs-sog")]
            if let Some(source) = assets.streamed_sog_snapshot(handle)
                && source.source_identity() == identity
            {
                snapshots.insert(handle, SourcePages::Sog(source));
            }
        }
        Self((!snapshots.is_empty()).then(|| Arc::new(snapshots)))
    }
}

pub(crate) struct GaussianFrameAsset {
    pub(crate) handle: GaussianAssetHandle,
    pub(crate) version: u32,
    /// Identity of the exact `AssetStorage` allocation retained by `asset`.
    pub(crate) identity: u64,
    pub(crate) batched: bool,
    pub(crate) fully_resident: bool,
    pub(crate) asset: Arc<GaussianAsset>,
    /// Exact decoded-page/cache snapshot for a Myth Gaussian Stream source.
    pub(crate) mgs: Option<MythGaussianStreamSnapshot>,
    /// Exact ready-set snapshot for an out-of-core source. The top-level
    /// `asset` remains the authoritative settings/bounds/version metadata.
    #[cfg(feature = "3dgs-sog")]
    pub(crate) stream: Option<StreamedSogSnapshot>,
}

impl GaussianFrameAsset {
    pub(crate) fn from_instance(
        instance: &crate::graph::extracted::ExtractedGaussianInstance,
        pages: &GaussianSourcePages,
    ) -> Option<Self> {
        let asset = instance.asset.as_ref()?;
        let mut frame = Self {
            handle: instance.asset_handle,
            version: instance.asset_version,
            identity: instance.asset_identity,
            asset: Arc::clone(asset),
            batched: false,
            fully_resident: false,
            mgs: None,
            #[cfg(feature = "3dgs-sog")]
            stream: None,
        };
        if asset.is_streaming_metadata() {
            match pages.0.as_ref()?.get(&instance.asset_handle)? {
                SourcePages::Mgs(source) if source.source_identity() == asset.source_identity() => {
                    frame.mgs = Some(source.clone());
                }
                #[cfg(feature = "3dgs-sog")]
                SourcePages::Sog(source) if source.source_identity() == asset.source_identity() => {
                    frame.stream = Some(source.clone());
                }
                _ => return None,
            }
        }
        Some(frame)
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_streamed_pages(&self) -> bool {
        if self.mgs.is_some() {
            return true;
        }
        #[cfg(feature = "3dgs-sog")]
        {
            self.stream.is_some()
        }
        #[cfg(not(feature = "3dgs-sog"))]
        {
            false
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn residency_identity(&self) -> u64 {
        #[cfg(feature = "3dgs-sog")]
        if let Some(stream) = &self.stream {
            return stream.source_identity();
        }
        self.asset.source_identity()
    }

    #[cfg(feature = "3dgs-sog")]
    #[inline]
    #[must_use]
    pub(crate) fn stream_payload_asset(&self, payload_index: u32) -> &GaussianAsset {
        self.stream
            .as_ref()
            .expect("streamed Gaussian page references a static frame asset")
            .payload_at(payload_index as usize)
            .expect("streamed Gaussian payload vanished from its frame snapshot")
            .asset()
    }

    #[cfg(feature = "3dgs-sog")]
    #[inline]
    #[must_use]
    pub(crate) fn stream_page(&self, payload_index: u32, page_index: u32) -> &GaussianPage {
        &self.stream_payload_asset(payload_index).pages()[page_index as usize]
    }

    #[inline]
    #[must_use]
    pub(crate) fn mgs_page_asset(&self, page_index: u32) -> &GaussianAsset {
        self.mgs
            .as_ref()
            .expect("MGS page references a non-MGS frame asset")
            .page(GaussianStreamPageId::new(page_index))
            .expect("MGS page vanished from its frame snapshot")
            .asset()
    }

    #[inline]
    #[must_use]
    pub(crate) fn mgs_page(&self, page_index: u32) -> &GaussianPage {
        self.mgs_page_asset(page_index)
            .pages()
            .first()
            .expect("MGS physical page asset is empty")
    }
}

pub(crate) struct GaussianFrameBatch {
    assets: Vec<GaussianFrameAsset>,
    residency: GaussianRenderAttemptView<GaussianGpuPage>,
}

impl GaussianFrameBatch {
    #[must_use]
    pub(crate) fn new(
        assets: Vec<GaussianFrameAsset>,
        residency: GaussianRenderAttemptView<GaussianGpuPage>,
    ) -> Self {
        Self { assets, residency }
    }

    #[inline]
    #[must_use]
    fn asset(&self, index: u32) -> &GaussianFrameAsset {
        &self.assets[index as usize]
    }

    #[inline]
    #[must_use]
    fn assets(&self) -> &[GaussianFrameAsset] {
        &self.assets
    }

    #[inline]
    #[must_use]
    fn residency(&self) -> GaussianRenderAttemptView<GaussianGpuPage> {
        self.residency.clone()
    }
}

/// Narrow exact-version asset lookup used only by Gaussian live prepare.
#[derive(Clone, Copy)]
pub(crate) struct GaussianFrameResolver<'a> {
    batches: &'a [Option<GaussianFrameBatch>],
}

impl<'a> GaussianFrameResolver<'a> {
    #[must_use]
    pub(crate) const fn new(batches: &'a [Option<GaussianFrameBatch>]) -> Self {
        Self { batches }
    }

    #[must_use]
    pub(crate) fn asset(self, batch: GaussianFrameBatchId, index: u32) -> &'a GaussianFrameAsset {
        self.batches[batch.index()]
            .as_ref()
            .expect("Gaussian frame batch released before live prepare")
            .asset(index)
    }

    #[must_use]
    pub(crate) fn assets(self, batch: GaussianFrameBatchId) -> &'a [GaussianFrameAsset] {
        self.batches[batch.index()]
            .as_ref()
            .expect("Gaussian frame batch released before live prepare")
            .assets()
    }

    #[must_use]
    pub(crate) fn residency(
        self,
        batch: GaussianFrameBatchId,
    ) -> GaussianRenderAttemptView<GaussianGpuPage> {
        self.batches[batch.index()]
            .as_ref()
            .expect("Gaussian frame batch released before live prepare")
            .residency()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::core::{FrameArena, GraphStorage, RenderGraph};
    use crate::graph::gaussian_render_domain::GaussianRenderDomain;
    use myth_resources::gaussian_splat::{GaussianAssetSettings, GaussianSourceBasis};

    fn empty_asset() -> GaussianAsset {
        GaussianAsset::new(
            Vec::new(),
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap()
    }

    #[test]
    fn graph_batch_owns_exact_asset_until_explicit_release() {
        let handle = GaussianAssetHandle::from(slotmap::KeyData::from_ffi(0x0000_0001_0000_0001));
        let asset = Arc::new(empty_asset());
        let retained = asset.clone();
        let residency = GaussianRenderDomain::<GaussianGpuPage>::default();
        let attempt = residency.begin_attempt(7, 0.0);
        let mut batches = vec![Some(GaussianFrameBatch::new(
            vec![GaussianFrameAsset {
                handle,
                version: 7,
                identity: 11,
                batched: false,
                fully_resident: false,
                asset,
                mgs: None,
                #[cfg(feature = "3dgs-sog")]
                stream: None,
            }],
            attempt.view(),
        ))];

        {
            let resolved =
                GaussianFrameResolver::new(&batches).asset(GaussianFrameBatchId::from_index(0), 0);
            assert_eq!(resolved.handle, handle);
            assert_eq!(resolved.version, 7);
            assert!(Arc::ptr_eq(&resolved.asset, &retained));
            assert_eq!(Arc::strong_count(&retained), 2);
        }

        batches[0].take();
        assert_eq!(Arc::strong_count(&retained), 1);
    }

    #[test]
    fn render_graph_drop_releases_exact_asset_owner() {
        let handle = GaussianAssetHandle::from(slotmap::KeyData::from_ffi(0x0000_0001_0000_0001));
        let retained = Arc::new(empty_asset());
        let residency = GaussianRenderDomain::<GaussianGpuPage>::default();
        let attempt = residency.begin_attempt(7, 0.0);
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();

        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let batch = graph
                .stage_gaussian_frame_batch(
                    vec![GaussianFrameAsset {
                        handle,
                        version: 7,
                        identity: 11,
                        batched: false,
                        fully_resident: false,
                        asset: retained.clone(),
                        mgs: None,
                        #[cfg(feature = "3dgs-sog")]
                        stream: None,
                    }],
                    attempt.view(),
                )
                .expect("Gaussian frame batch must be staged");
            assert_eq!(batch.index(), 0);
            assert_eq!(Arc::strong_count(&retained), 2);
        }

        assert!(storage.gaussian_frame_batches.is_empty());
        assert_eq!(Arc::strong_count(&retained), 1);
    }
}
