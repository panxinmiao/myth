//! Budgeted surface allocations leave residency after both their readers
//! and the queue that consumed their final submission have finished.
use super::{DrawPatch, ResidentCut, patch_bytes, uniform_bytes};
use crate::core::ResourceManager;
use myth_assets::{AssetServer, GeometryHandle, MaterialHandle};
use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, Ordering},
};

enum Resources {
    Geometry {
        assets: AssetServer,
        handle: GeometryHandle,
        identity: u64,
        bytes: u64,
    },
    Pages {
        assets: AssetServer,
        patches: Vec<DrawPatch>,
        bytes: u64,
    },
    Uniforms(Vec<(MaterialHandle, (u64, u64))>),
}

impl Resources {
    fn unregister_geometry(&self) {
        if let Self::Geometry {
            assets,
            handle,
            identity,
            ..
        } = self
        {
            assets.geometries.remove_if_identity(*handle, *identity);
        }
        if let Self::Pages {
            assets, patches, ..
        } = self
        {
            for patch in patches {
                assets
                    .geometries
                    .remove_if_identity(patch.geometry, patch.geometry_identity);
            }
        }
    }

    fn release(&mut self, resources: &mut ResourceManager) {
        match self {
            Self::Geometry {
                handle, identity, ..
            } => resources.retire_terrain_geometry(*handle, *identity),
            Self::Pages { patches, .. } => {
                for patch in patches.drain(..) {
                    // Release page weights per owner. Shared layers outlive all but
                    // the final surface using the same array allocation.
                    let release_shared_layers = Arc::strong_count(&patch.surface) == 1
                        && patch.surface.owns_last_layer_reference();
                    resources.retire_terrain_page(
                        patch.geometry,
                        patch.geometry_identity,
                        &patch.surface,
                        release_shared_layers,
                    );
                    resources.retire_terrain_buffer(patch.surface.material, patch.uniform.0);
                }
            }
            Self::Uniforms(uniforms) => {
                for &(material, (id, _)) in uniforms.iter() {
                    resources.retire_terrain_buffer(material, id);
                }
            }
        }
    }
}

enum Retirement {
    Readers(Weak<()>),
    Queue(Arc<AtomicBool>),
}

#[derive(Default)]
pub(crate) struct TerrainRetirement {
    entries: Vec<(Resources, Retirement)>,
}

impl TerrainRetirement {
    pub(super) fn pages(&self) -> impl Iterator<Item = &DrawPatch> {
        self.entries.iter().flat_map(|(payload, _)| match payload {
            Resources::Pages { patches, .. } => patches.as_slice(),
            Resources::Uniforms(_) | Resources::Geometry { .. } => &[],
        })
    }

    pub(crate) fn geometry_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|(payload, _)| match payload {
                Resources::Pages { bytes, .. } | Resources::Geometry { bytes, .. } => *bytes,
                Resources::Uniforms(_) => 0,
            })
            .sum()
    }

    pub(super) fn uniform_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|(payload, _)| match payload {
                Resources::Pages { patches, .. } => uniform_bytes(patches),
                Resources::Uniforms(uniforms) => {
                    uniforms.iter().map(|(_, uniform)| uniform.1).sum()
                }
                Resources::Geometry { .. } => 0,
            })
            .sum()
    }

    pub(crate) fn retire_geometry(
        &mut self,
        assets: &AssetServer,
        handle: GeometryHandle,
        identity: u64,
        bytes: u64,
        lease: Option<Arc<()>>,
    ) {
        self.defer(
            Resources::Geometry {
                assets: assets.clone(),
                handle,
                identity,
                bytes,
            },
            lease,
        );
    }

    pub(super) fn retire_cut(&mut self, cut: ResidentCut, assets: &AssetServer) {
        self.retire_pages(cut.patches, assets, cut.lease.into_inner());
    }

    pub(super) fn retire_staging(&mut self, patches: Vec<DrawPatch>, assets: &AssetServer) {
        self.retire_pages(patches, assets, None);
    }

    fn retire_pages(
        &mut self,
        patches: Vec<DrawPatch>,
        assets: &AssetServer,
        lease: Option<Arc<()>>,
    ) {
        if !patches.is_empty() {
            self.defer(
                Resources::Pages {
                    assets: assets.clone(),
                    bytes: patch_bytes(&patches),
                    patches,
                },
                lease,
            );
        }
    }

    pub(super) fn retire_uniforms(
        &mut self,
        uniforms: Vec<(MaterialHandle, (u64, u64))>,
        lease: Option<Arc<()>>,
    ) {
        if !uniforms.is_empty() {
            self.defer(Resources::Uniforms(uniforms), lease);
        }
    }

    fn defer(&mut self, payload: Resources, lease: Option<Arc<()>>) {
        let waiting = lease.map_or_else(Weak::new, |lease| Arc::downgrade(&lease));
        self.entries.push((payload, Retirement::Readers(waiting)));
    }

    /// Reclaim signaled allocations before admission measures the available budget.
    pub(crate) fn collect_completed(&mut self, resources: &mut ResourceManager) -> bool {
        let before = self.entries.len();
        self.entries.retain_mut(|(payload, state)| {
            if matches!(state, Retirement::Queue(fence) if fence.load(Ordering::Acquire)) {
                payload.release(resources);
                false
            } else {
                true
            }
        });
        before != self.entries.len()
    }

    /// A single fence covers every allocation whose last reader has gone.
    /// Submitting an empty command list also orders any queued staging writes.
    pub(crate) fn fence_ready(&mut self, resources: &ResourceManager) {
        let mut completed = None;
        for (payload, state) in &mut self.entries {
            if matches!(state, Retirement::Readers(readers) if readers.strong_count() == 0) {
                payload.unregister_geometry();
                let fence = completed.get_or_insert_with(|| Arc::new(AtomicBool::new(false)));
                *state = Retirement::Queue(Arc::clone(fence));
            }
        }
        if let Some(fence) = completed {
            resources.queue.submit([]);
            resources
                .queue
                .on_submitted_work_done(move || fence.store(true, Ordering::Release));
        }
    }
}

impl Drop for TerrainRetirement {
    fn drop(&mut self) {
        for (payload, state) in &self.entries {
            if matches!(state, Retirement::Readers(_)) {
                payload.unregister_geometry();
            }
        }
    }
}
