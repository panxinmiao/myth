//! Resident attachments are selected without driving either streamer.
use super::{SurfaceFeatures, TerrainFrameSnapshot, TerrainRenderConfig, TerrainRenderRuntime};
use crate::terrain_content::{
    ReadyContentStream, TerrainContentRenderConfig, TerrainContentRenderStats,
    TerrainContentVisibleObject,
};
use crate::terrain_linear::ReadyLinearStream;
use myth_assets::AssetServer;
use myth_assets::terrain::TerrainOwnerInput;
use myth_core::NodeHandle;
use myth_scene::Scene;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

type StreamKey = (u32, NodeHandle, String);

type SourceInput<'a> = (
    u64,
    &'a Arc<myth_assets::terrain::TerrainSource>,
    &'a myth_terrain::ContentRef,
    &'a TerrainOwnerInput,
);

/// The live streamer and frozen extractor share the (owner, reference id) order
/// that decides which objects fit in the camera's global draw budget.
pub(crate) fn requested_streams<'a>(
    owners: impl IntoIterator<Item = &'a TerrainOwnerInput>,
    assets: &AssetServer,
    kind: &str,
    error: &mut Option<String>,
) -> BTreeMap<StreamKey, SourceInput<'a>> {
    let mut wanted = BTreeMap::new();
    for owner in owners {
        let Some((identity, source)) = owner.current_source_with_identity(assets) else {
            *error = Some("terrain attachment source is unavailable".into());
            continue;
        };
        for reference in &source.root.content_refs {
            if reference.kind == kind {
                wanted.insert(
                    (owner.scene_id, owner.owner, reference.id.clone()),
                    (identity, source, reference, owner),
                );
            }
        }
    }
    wanted
}

pub(crate) struct ReadyAttachments {
    linear: BTreeMap<StreamKey, ReadyLinearStream>,
    content: BTreeMap<StreamKey, ReadyContentStream>,
    config: TerrainContentRenderConfig,
    features: SurfaceFeatures,
}

#[derive(Default)]
pub(crate) struct SelectedAttachments {
    pub(crate) frame: TerrainFrameSnapshot,
    pub(crate) visible: Vec<TerrainContentVisibleObject>,
    leases: Vec<Arc<()>>,
}

impl ReadyAttachments {
    pub(super) fn publish(runtime: &TerrainRenderRuntime, config: &TerrainRenderConfig) -> Self {
        let features = SurfaceFeatures::from(config);
        Self {
            linear: if features.enabled {
                runtime.linear.publish(&config.linear)
            } else {
                BTreeMap::new()
            },
            content: if features.enabled {
                runtime.content.publish(&config.content)
            } else {
                BTreeMap::new()
            },
            config: config.content.clone(),
            features,
        }
    }

    pub(crate) fn select(
        &self,
        scene: &Scene,
        assets: &AssetServer,
        camera_position: glam::Vec3,
        for_packet: bool,
    ) -> Result<SelectedAttachments, String> {
        let mut selected = SelectedAttachments::default();
        if !self.features.enabled || (!self.features.content && !self.features.linear) {
            return Ok(selected);
        }
        let mut unique = BTreeSet::new();
        let duplicates: BTreeSet<_> = scene
            .terrain_instances
            .values()
            .filter_map(|instance| {
                (!unique.insert(instance.instance_id)).then_some(instance.instance_id)
            })
            .collect();
        let owners: Vec<_> = scene
            .terrain_instances
            .iter()
            .filter(|(owner, instance)| {
                !duplicates.contains(&instance.instance_id)
                    && scene.node(*owner).is_some_and(|node| node.visible)
            })
            .filter_map(|(owner, _)| TerrainOwnerInput::capture(scene, owner, assets))
            .collect();
        let mut missing = None;
        if self.features.content {
            let mut stats = TerrainContentRenderStats::default();
            for (key, (_, _, _, owner)) in requested_streams(
                &owners,
                assets,
                myth_terrain::content::CONTENT_REF_KIND,
                &mut missing,
            ) {
                let ready = self
                    .content
                    .get(&key)
                    .ok_or("terrain attachments require ready content pages")?;
                ready.append(
                    owner,
                    assets,
                    &self.config,
                    camera_position,
                    &mut selected.frame,
                    for_packet.then_some(&mut selected.visible),
                    &mut stats,
                )?;
            }
        }
        if self.features.linear {
            for (key, (_, _, _, owner)) in requested_streams(
                &owners,
                assets,
                myth_terrain::linear_content::LINEAR_CONTENT_REF_KIND,
                &mut missing,
            ) {
                let ready = self
                    .linear
                    .get(&key)
                    .ok_or("terrain attachments require ready linear geometry")?;
                ready.append(
                    owner,
                    assets,
                    &mut selected.frame,
                    for_packet.then_some(&mut selected.leases),
                )?;
            }
        }
        if let Some(error) = missing {
            return Err(error);
        }
        Ok(selected)
    }
}

/// A renderer-borrowing batch shares its resident surface and stream snapshots.
#[derive(Clone)]
pub(crate) struct DetachedTerrain {
    pub(crate) surface: Option<TerrainFrameSnapshot>,
    pub(crate) attachments: Option<Arc<ReadyAttachments>>,
}

impl DetachedTerrain {
    pub(crate) fn surface_rows(&self) -> usize {
        self.surface.as_ref().map_or(0, |f| f.items.len())
    }

    pub(crate) fn select(
        self,
        scene: &Scene,
        assets: &AssetServer,
        camera: glam::Vec3,
    ) -> Result<Option<TerrainFrameSnapshot>, String> {
        let Some(ready) = self.attachments else {
            return Ok(self.surface);
        };
        let mut selected = ready.select(scene, assets, camera, false)?;
        let mut frame = self.surface.unwrap_or_default();
        frame.items.append(&mut selected.frame.items);
        if let Some(bounds) = selected.frame.caster_bounds {
            frame.caster_bounds =
                Some(
                    frame
                        .caster_bounds
                        .map_or(bounds, |old| myth_resources::BoundingBox {
                            min: old.min.min(bounds.min),
                            max: old.max.max(bounds.max),
                        }),
                );
        }
        Ok((!frame.instances.is_empty() || !frame.items.is_empty()).then_some(frame))
    }
}
