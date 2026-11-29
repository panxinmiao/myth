//! Sparse profiling-only census. No production extraction/draw loop work.
use super::asset_frame::RenderAssetSource;
use super::{
    core::RdgMeshCohortSnapshot,
    extracted::{ExtractedScene, ItemShaderFeatures, MaterialClassification},
    frame::RenderLists,
};
use myth_resources::{
    RenderableMaterialTrait,
    material::{MaterialSettings, MaterialType},
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::{Hash, Hasher};

pub(super) fn capture(
    scene: &ExtractedScene,
    lists: &RenderLists,
    assets: RenderAssetSource<'_>,
) -> RdgMeshCohortSnapshot {
    let mut out = RdgMeshCohortSnapshot {
        sampled: true,
        ..Default::default()
    };
    let mut geometries = FxHashSet::default();
    let mut materials = FxHashSet::default();
    let mut material_facts = FxHashMap::default();
    let mut geometry_facts = FxHashMap::default();
    let mut exact = FxHashMap::default();
    let mut optimistic = FxHashMap::default();
    for intent in lists.opaque.iter().chain(&lists.transparent) {
        let Some(source) = lists.extracted_source(intent.source) else {
            continue;
        };
        let Some(item) = scene.render_item(source.index()) else {
            continue;
        };
        out.visible_items += 1;
        geometries.insert((
            item.geometry,
            item.geometry_asset_identity,
            item.geometry_asset_version,
        ));
        materials.insert((
            item.material,
            item.material_asset_identity,
            item.material_asset_version,
        ));
        let facts = material_facts.entry(item.material).or_insert_with(|| {
            let (material, version, identity) =
                assets.materials().get_entry_with_identity(item.material)?;
            if version != item.material_asset_version || identity != item.material_asset_identity {
                return None;
            }
            let policy = if let Some((recipe, _)) = assets.recipe(item.material) {
                let pipeline = recipe.pipeline_snapshot();
                shader_policy(
                    pipeline.shader_name(),
                    pipeline.shader_defines().compute_hash(),
                    pipeline.settings(),
                )
            } else {
                let _publication = material.try_read_publication()?;
                if material.data.version() != item.material_version {
                    return None;
                }
                shader_policy(
                    material.data.shader_name(),
                    material.data.shader_defines().compute_hash(),
                    material.settings(),
                )
            };
            Some((matches!(&material.data, MaterialType::Custom(_)), policy))
        });
        let Some((custom, shader_policy)) = *facts else {
            out.unavailable_materials += 1;
            continue;
        };
        out.custom_items += u32::from(custom);
        let skinned = item.skeleton.is_some()
            || item
                .item_shader_features
                .contains(ItemShaderFeatures::HAS_SKINNING);
        let transparent = item.material_classification.intersects(
            MaterialClassification::TRANSPARENT | MaterialClassification::USES_TRANSMISSION,
        );
        out.skinned_items += u32::from(skinned);
        out.transparent_items += u32::from(transparent);
        if skinned || transparent {
            continue;
        }
        // Strict Direct extraction deliberately does not capture the GPU-only
        // index/layout facts. Resolve each exact retained geometry owner once
        // in this sparse census, rather than widening production extraction.
        let owner = (
            item.geometry,
            item.geometry_asset_identity,
            item.geometry_asset_version,
        );
        let geometry_facts = geometry_facts.entry(owner).or_insert_with(|| {
            let (geometry, version, identity) =
                assets.geometries().get_entry_with_identity(item.geometry)?;
            if identity != item.geometry_asset_identity || version != item.geometry_asset_version {
                return None;
            }
            let eligible = geometry.topology == wgpu::PrimitiveTopology::TriangleList
                && geometry
                    .index_attribute()
                    .is_some_and(|indices| indices.count != 0)
                && !geometry.attributes().is_empty()
                && !geometry.has_morph_targets()
                && geometry
                    .attributes()
                    .values()
                    .all(|attribute| attribute.step_mode != wgpu::VertexStepMode::Instance);
            Some((
                eligible,
                geometry.structure_version(),
                geometry.layout_version(),
            ))
        });
        let Some((true, structure_version, layout_version)) = *geometry_facts else {
            continue;
        };
        out.rigid_opaque_items += 1;
        let geometry = (
            item.geometry,
            item.geometry_asset_identity,
            item.geometry_asset_version,
            structure_version,
            layout_version,
        );
        *exact
            .entry((
                geometry,
                item.material,
                item.material_asset_identity,
                item.material_asset_version,
                item.material_version,
                item.material_index,
                item.item_variant_flags,
                item.item_shader_features,
            ))
            .or_insert(0u32) += 1;
        // Deliberately an upper bound: uniforms/textures/special overrides may
        // further split these groups. This never selects a rendering backend.
        *optimistic
            .entry((
                geometry,
                shader_policy,
                item.item_variant_flags,
                item.item_shader_features,
            ))
            .or_insert(0u32) += 1;
    }
    out.unique_geometries = geometries.len() as u32;
    out.unique_materials = materials.len() as u32;
    out.exact_cohorts = exact.len() as u32;
    out.optimistic_cohorts = optimistic.len() as u32;
    out.exact_repeated_items = exact.values().filter(|&&n| n > 1).sum();
    out.optimistic_repeated_items = optimistic.values().filter(|&&n| n > 1).sum();
    let mut sizes: Vec<u32> = optimistic.into_values().collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    for (slot, size) in out.largest_optimistic_cohorts.iter_mut().zip(sizes) {
        *slot = size;
    }
    out
}

fn shader_policy(name: &str, defines: u64, settings: MaterialSettings) -> u64 {
    let mut hash = rustc_hash::FxHasher::default();
    name.hash(&mut hash);
    defines.hash(&mut hash);
    (settings.alpha_mode as u8).hash(&mut hash);
    settings.blend_state.hash(&mut hash);
    settings.alpha_to_coverage.hash(&mut hash);
    settings.depth_test.hash(&mut hash);
    settings.depth_write.hash(&mut hash);
    (settings.side as u8).hash(&mut hash);
    hash.finish()
}
