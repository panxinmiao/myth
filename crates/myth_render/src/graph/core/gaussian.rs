//! Frame-owned Gaussian asset snapshots.
//!
//! Gaussian assets are reference-counted and therefore cannot be stored in the
//! no-drop [`FrameArena`](super::FrameArena). `GraphStorage` owns the exact
//! asset versions captured while the graph is built; pass nodes retain only a
//! Copy batch/index pair and resolve the assets during live preparation.

use std::sync::Arc;

use myth_resources::GaussianCloudHandle;
use myth_resources::gaussian_splat::GaussianAsset;
#[cfg(feature = "3dgs-sog")]
use myth_resources::gaussian_splat::GaussianPage;

#[cfg(feature = "3dgs-sog")]
use myth_assets::gaussian_stream::GaussianStreamSnapshot;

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

pub(crate) struct GaussianFrameCloud {
    pub(crate) handle: GaussianCloudHandle,
    pub(crate) version: u32,
    /// Identity of the exact `AssetStorage` allocation retained by `asset`.
    pub(crate) identity: u64,
    pub(crate) batched: bool,
    pub(crate) fully_resident: bool,
    pub(crate) asset: Arc<GaussianAsset>,
    /// Exact ready-set snapshot for an out-of-core source. The top-level
    /// `asset` remains the authoritative settings/bounds/version metadata.
    #[cfg(feature = "3dgs-sog")]
    pub(crate) stream: Option<GaussianStreamSnapshot>,
}

impl GaussianFrameCloud {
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
            .expect("streamed Gaussian page references a static frame cloud")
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
}

pub(crate) struct GaussianFrameBatch {
    clouds: Vec<GaussianFrameCloud>,
    residency: GaussianRenderAttemptView<GaussianGpuPage>,
}

impl GaussianFrameBatch {
    #[must_use]
    pub(crate) fn new(
        clouds: Vec<GaussianFrameCloud>,
        residency: GaussianRenderAttemptView<GaussianGpuPage>,
    ) -> Self {
        Self { clouds, residency }
    }

    #[inline]
    #[must_use]
    fn cloud(&self, index: u32) -> &GaussianFrameCloud {
        &self.clouds[index as usize]
    }

    #[inline]
    #[must_use]
    fn clouds(&self) -> &[GaussianFrameCloud] {
        &self.clouds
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
    pub(crate) fn cloud(self, batch: GaussianFrameBatchId, index: u32) -> &'a GaussianFrameCloud {
        self.batches[batch.index()]
            .as_ref()
            .expect("Gaussian frame batch released before live prepare")
            .cloud(index)
    }

    #[must_use]
    pub(crate) fn clouds(self, batch: GaussianFrameBatchId) -> &'a [GaussianFrameCloud] {
        self.batches[batch.index()]
            .as_ref()
            .expect("Gaussian frame batch released before live prepare")
            .clouds()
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

    fn empty_cloud() -> GaussianAsset {
        GaussianAsset::new(
            Vec::new(),
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap()
    }

    #[test]
    fn graph_batch_owns_exact_asset_until_explicit_release() {
        let handle = GaussianCloudHandle::from(slotmap::KeyData::from_ffi(0x0000_0001_0000_0001));
        let asset = Arc::new(empty_cloud());
        let retained = asset.clone();
        let residency = GaussianRenderDomain::<GaussianGpuPage>::default();
        let attempt = residency.begin_attempt(7, 0.0);
        let mut batches = vec![Some(GaussianFrameBatch::new(
            vec![GaussianFrameCloud {
                handle,
                version: 7,
                identity: 11,
                batched: false,
                fully_resident: false,
                asset,
                #[cfg(feature = "3dgs-sog")]
                stream: None,
            }],
            attempt.view(),
        ))];

        {
            let resolved =
                GaussianFrameResolver::new(&batches).cloud(GaussianFrameBatchId::from_index(0), 0);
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
        let handle = GaussianCloudHandle::from(slotmap::KeyData::from_ffi(0x0000_0001_0000_0001));
        let retained = Arc::new(empty_cloud());
        let residency = GaussianRenderDomain::<GaussianGpuPage>::default();
        let attempt = residency.begin_attempt(7, 0.0);
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();

        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let batch = graph
                .stage_gaussian_frame_batch(
                    vec![GaussianFrameCloud {
                        handle,
                        version: 7,
                        identity: 11,
                        batched: false,
                        fully_resident: false,
                        asset: retained.clone(),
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
