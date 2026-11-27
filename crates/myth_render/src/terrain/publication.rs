//! Read-only handoff of resident terrain surfaces, linear geometry and content cells.

use super::{
    PreparedTerrainCut, ResidentCut, SurfaceFeatures, TerrainFrameSnapshot, TerrainRenderConfig,
    TerrainRenderRuntime, append_cut,
};
use crate::{
    core::ResourceManager,
    graph::asset_frame::{ExtractedAssets, ExtractedMaterialRecipes},
};
use myth_assets::AssetServer;
use myth_core::NodeHandle;
use myth_scene::{Scene, TerrainInstance};
use myth_terrain::TerrainQueryFrame;
use smallvec::SmallVec;
use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
};

/// Terrain instances, source identities and active cameras from one publication.
/// Send it to the renderer and reuse it until an owner, source or camera changes.
pub struct TerrainDemand {
    publication: myth_scene::SceneFrameId,
    sequence: u64,
    namespace: AssetServer,
    owners: super::TerrainOwners,
    cameras: SmallVec<[super::TerrainCamera; 1]>,
}

impl TerrainDemand {
    /// Capture on the scene thread, including an empty scene after all terrain is removed.
    pub fn capture(
        frame: &myth_scene::SceneFrame<'_>,
        assets: &AssetServer,
        cameras: &[myth_scene::CameraSample],
    ) -> myth_core::Result<Self> {
        if cameras.is_empty() || cameras.len() > 32 {
            return Err(myth_core::Error::General(
                "terrain needs between one and 32 active cameras".into(),
            ));
        }
        // Vertical projection scale is independent of aspect. Apply the receiving
        // target's height on each maintenance tick, including after a resize.
        let mut cameras = cameras
            .iter()
            .map(|sample| {
                myth_scene::CameraViewState::default()
                    .prepare(sample, myth_scene::CameraViewSettings::new(1, 1))
                    .map(|camera| super::TerrainCamera::new(&camera))
                    .ok_or_else(|| myth_core::Error::General("invalid terrain camera".into()))
            })
            .collect::<myth_core::Result<SmallVec<[super::TerrainCamera; 1]>>>()?;
        // Changing the enumeration order of a camera set must not restart pending reads.
        cameras.sort_by_key(|camera| camera.source);
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Ok(Self {
            publication: frame.id(),
            sequence: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            namespace: assets.clone(),
            owners: super::TerrainOwners::capture(frame.scene(), assets),
            cameras,
        })
    }
}

/// Resident terrain published by one renderer for independent CPU extraction.
///
/// Cloning a publication shares its rows, frozen material bindings and GPU residency.
/// Holding it keeps these allocations in the renderer's terrain budgets. Each
/// camera selects content from the published cells. A captured view holds its
/// own surface and linear draws, so the producer can drop the set after capture.
#[derive(Clone)]
pub struct ReadyTerrainPages(Arc<PublishedPages>);

struct PublishedPages {
    backend: u64,
    namespace: Option<AssetServer>,
    features: SurfaceFeatures,
    attachments: super::attachments::ReadyAttachments,
    cuts: BTreeMap<(u32, NodeHandle), Arc<ReadyCut>>,
}

#[derive(Default)]
pub(super) struct CachedCut {
    ready: Weak<ReadyCut>,
    storage_epochs: [u64; 2],
}

struct ReadyCut {
    frame: TerrainFrameSnapshot,
    assets: ExtractedAssets,
    instance: TerrainInstance,
    placement: TerrainQueryFrame,
    // Weak so a producer never pins CPU streaming pages or transition work.
    source: Weak<PreparedTerrainCut>,
    _cut_reader: Arc<()>,
    _phase_reader: Option<Arc<()>>,
}

impl ResidentCut {
    fn publish(
        &self,
        namespace: &AssetServer,
        resources: &ResourceManager,
    ) -> Option<Arc<ReadyCut>> {
        let storage_epochs = [
            namespace.geometries.global_version(),
            namespace.materials.global_version(),
        ];
        // A renderer-owned strong reference would force a morph fork even with no consumers.
        let mut published = self.published.lock();
        if let Some(cut) = published.ready.upgrade()
            && cut.source.as_ptr() == Arc::as_ptr(&self.cut)
            && cut.assets.ready_materials_current(
                (published.storage_epochs != storage_epochs).then_some(namespace),
            )
        {
            cut.assets
                .require_resident_surfaces(&cut.frame.items, resources)
                .ok()?;
            published.storage_epochs = storage_epochs;
            return Some(cut);
        }
        let mut frame = TerrainFrameSnapshot::default();
        append_cut(Some(&mut frame), self, namespace).ok()?;
        let assets = ExtractedAssets::capture(
            namespace,
            &frame.items,
            &[],
            None,
            &mut ExtractedMaterialRecipes::default(),
            None,
        )
        .ok()?;
        assets
            .require_resident_surfaces(&frame.items, resources)
            .ok()?;
        let cut = Arc::new(ReadyCut {
            frame,
            assets,
            instance: self.cut.instance.clone(),
            placement: self.cut.frame,
            source: Arc::downgrade(&self.cut),
            _cut_reader: Arc::clone(self.lease.get_or_init(|| Arc::new(()))),
            _phase_reader: (self.alpha != 1.0 || self.previous_alpha != 1.0)
                .then(|| Arc::clone(self.phase_lease.get_or_init(|| Arc::new(())))),
        });
        *published = CachedCut {
            ready: Arc::downgrade(&cut),
            storage_epochs,
        };
        Some(cut)
    }
}

impl TerrainRenderRuntime {
    pub(crate) fn maintain_demand(
        &mut self,
        demand: &TerrainDemand,
        height: u32,
        time: crate::renderer::FrameTime,
        config: &TerrainRenderConfig,
        resources: &mut ResourceManager,
    ) -> Result<(), String> {
        let publication = demand.publication;
        if demand.cameras.len() + config.extra_focuses.len() > 32 {
            return Err("terrain supports at most 32 camera and extra focuses combined".into());
        }
        if demand.sequence < self.latest_demand
            || self.upload_frame.is_some_and(|(current, tick)| {
                current.scene_id() == publication.scene_id()
                    && (current.publication() > publication.publication()
                        || (current == publication && tick > time.frame_count))
            })
        {
            return Err("a newer terrain demand has already been maintained".into());
        }
        if demand
            .owners
            .owners
            .values()
            .any(|owner| !owner.input.source_binding_is_current(&demand.namespace))
        {
            return Err("terrain source changed after demand publication".into());
        }
        self.latest_demand = demand.sequence;
        self.maintain(
            publication,
            Some(super::TerrainViewInput {
                terrain: &demand.owners,
                cameras: &demand.cameras,
                height,
                collect_draws: false,
            }),
            &demand.namespace,
            time,
            config,
            resources,
        );
        Ok(())
    }

    pub(crate) fn publish_ready_terrain(
        &self,
        config: &TerrainRenderConfig,
        backend: u64,
        resources: &ResourceManager,
    ) -> ReadyTerrainPages {
        let features = SurfaceFeatures::from(config);
        let mut cuts = BTreeMap::new();
        if features.enabled
            && let Some(namespace) = &self.assets
        {
            for (&key, entry) in &self.entries {
                if let Some(active) = &entry.active
                    && namespace
                        .terrains
                        .get_version_and_identity(active.cut.instance.asset)
                        .is_some_and(|(_, identity)| identity == active.cut.asset_identity)
                    && let Some(cut) = active.publish(namespace, resources)
                    // Check the registrations after capturing the selected bindings.
                    && active.patches.iter().all(|patch| {
                        patch.profile == config.material_profile && patch.surface.is_current()
                    })
                {
                    cuts.insert(key, cut);
                }
            }
        }
        let namespace = self.assets.as_ref().filter(|_| !cuts.is_empty()).cloned();
        ReadyTerrainPages(Arc::new(PublishedPages {
            backend,
            namespace,
            features,
            attachments: self.ready_attachments(config),
            cuts,
        }))
    }
}

impl ReadyTerrainPages {
    pub(crate) fn select(
        &self,
        scene: &Scene,
        assets: &AssetServer,
        camera_position: glam::Vec3,
    ) -> Result<Option<Box<ResidentTerrainView>>, String> {
        let mut cuts = SmallVec::new();
        let same_namespace = self
            .0
            .namespace
            .as_ref()
            .is_some_and(|ns| ns.same_namespace(assets));
        self.0.features.visit(scene, assets, |input, source| {
            let ready = self
                .0
                .cuts
                .get(&(input.scene_id, input.owner))
                .filter(|ready| {
                    // Each entry contains exactly one complete cut, including all-hole surfaces.
                    let header = &ready.frame.instances[0];
                    same_namespace
                        && source == header.asset_identity
                        && input.instance == ready.instance
                        && input.matches_placement(header.origin_epoch, ready.placement)
                })
                .ok_or("terrain surface requires a current resident cut on this renderer")?;
            cuts.push(Arc::clone(ready));
            Ok(())
        })?;
        let attachments = self
            .0
            .attachments
            .select(scene, assets, camera_position, true)?;
        Ok(
            (!cuts.is_empty() || !attachments.frame.items.is_empty()).then(|| {
                Box::new(ResidentTerrainView {
                    backend: self.0.backend,
                    cuts,
                    attachments,
                })
            }),
        )
    }
}

pub(crate) struct ResidentTerrainView {
    pub(crate) backend: u64,
    cuts: SmallVec<[Arc<ReadyCut>; 1]>,
    attachments: super::attachments::SelectedAttachments,
}

impl ResidentTerrainView {
    pub(crate) fn frames(&self) -> impl Iterator<Item = &TerrainFrameSnapshot> {
        self.surface_frames()
            .chain(std::iter::once(&self.attachments.frame))
    }

    pub(crate) fn surface_frames(&self) -> impl Iterator<Item = &TerrainFrameSnapshot> {
        self.cuts.iter().map(|cut| &cut.frame)
    }

    pub(crate) fn attachment_frame(&self) -> &TerrainFrameSnapshot {
        &self.attachments.frame
    }

    pub(crate) fn visible_objects(&self) -> &[crate::terrain_content::TerrainContentVisibleObject] {
        &self.attachments.visible
    }

    pub(crate) fn merge_assets(&self, into: ExtractedAssets) -> Result<ExtractedAssets, String> {
        into.include_ready(self.cuts.iter().map(|cut| &cut.assets))
    }
}
