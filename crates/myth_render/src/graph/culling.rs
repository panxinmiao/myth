//! CPU-only scene draw-intent collection.
//!
//! This module is the boundary between the extracted scene snapshot and the
//! post-DPE draw preparation path. It performs only view culling and consumes
//! classification facts captured by extraction. Live asset dictionaries,
//! physical resources, layouts, bind groups, and pipelines are deliberately
//! absent; later plan capture rejects any asset-generation drift fail-closed.

use glam::Vec3A;

use crate::core::view::ViewTarget;
use crate::graph::extracted::{ExtractedScene, ItemShaderFeatures, MaterialClassification};
use crate::graph::frame::{ExtractedSourceId, RenderIntent, RenderLists, ShadowRenderIntent};
use crate::graph::gpu_driven_policy::GpuDrivenFamilyMask;
use myth_scene::camera::RenderCamera;

/// Collect CPU-only main-view and per-shadow-view draw intents.
///
/// The caller must have populated [`RenderLists::active_views`]. Existing
/// intent lists are cleared while active views and shared light/global frame
/// metadata are preserved. Every active shadow view receives a queue entry,
/// including views with no surviving casters.
pub(crate) fn collect_draw_intents(
    extracted_scene: &ExtractedScene,
    render_lists: &mut RenderLists,
    camera: &RenderCamera,
    gpu_owns_opaque: bool,
    gpu_owns_shadows: bool,
) {
    collect_draw_intents_impl::<false>(
        extracted_scene,
        render_lists,
        camera,
        gpu_owns_opaque,
        gpu_owns_shadows,
        GpuDrivenFamilyMask::empty(),
        GpuDrivenFamilyMask::empty(),
    );
}

/// Collect only cohorts which were not assigned to GPU Scene by the current
/// committed dense-complement transaction. This is the M7.5 Auto path:
/// unsupported and low-reuse items remain CPU-owned without duplicating a
/// retained GPU cohort in Main, Prepass, Shadow2D, or ShadowCube.
pub(crate) fn collect_draw_intents_with_gpu_complement(
    extracted_scene: &ExtractedScene,
    render_lists: &mut RenderLists,
    camera: &RenderCamera,
    selected_families: GpuDrivenFamilyMask,
    complete_families: GpuDrivenFamilyMask,
    complete_main_item_domain: bool,
) {
    debug_assert!(!selected_families.is_empty());
    debug_assert!(complete_families.difference(selected_families).is_empty());
    debug_assert!(
        !complete_main_item_domain || complete_families.contains(GpuDrivenFamilyMask::MAIN_PREPASS)
    );
    debug_assert_eq!(
        render_lists.gpu_cpu_complement_families(),
        selected_families,
        "CPU complement must be published by the exact committed GPU recipe"
    );
    debug_assert!(!complete_main_item_domain || render_lists.gpu_cpu_main_complement_len() == 0);
    collect_draw_intents_impl::<true>(
        extracted_scene,
        render_lists,
        camera,
        false,
        false,
        selected_families,
        complete_families,
    );
}

/// Collect the outline group independently of Main's CPU/GPU split. This must
/// run before geometry/material topology capture so every selected source has
/// an exact immutable asset recipe, even when GPU Main owns the same mesh.
/// Blend/transmission surfaces are excluded by the same coverage contract as
/// the opaque depth prepass. `selected_nodes` contains expanded subtree nodes.
pub(crate) fn collect_outline_draw_intents(
    extracted_scene: &ExtractedScene,
    render_lists: &mut RenderLists,
    camera: &RenderCamera,
    selected_nodes: &[myth_scene::NodeHandle],
) {
    render_lists.outline.clear();
    if selected_nodes.is_empty() {
        return;
    }
    let selected: rustc_hash::FxHashSet<_> = selected_nodes.iter().copied().collect();
    let frustum =
        myth_scene::camera::Frustum::from_matrix(camera.unjittered_projection * camera.view_matrix);
    for (source_index, item) in extracted_scene.render_items.iter().enumerate() {
        if !selected.contains(&item.node_handle)
            || item.material_classification.intersects(
                MaterialClassification::TRANSPARENT | MaterialClassification::USES_TRANSMISSION,
            )
        {
            continue;
        }
        let aabb = item.world_aabb;
        // Morph/skinning/instanced vertex displacement is not bounded by the
        // ordinary object AABB. Keep it for raster clipping instead of making
        // an unsafe CPU rejection, and use the mask's unjittered projection.
        let deformed = item.geometry_has_morph_targets
            || item.geometry_has_instanced_attributes
            || item
                .item_shader_features
                .contains(ItemShaderFeatures::HAS_SKINNING);
        if !deformed && aabb.is_finite() && !frustum.intersects_aabb(&aabb) {
            continue;
        }
        let source = render_lists.intern_frame_source(ExtractedSourceId::from_index(source_index));
        render_lists.outline.push(RenderIntent {
            source,
            geometry_handle: item.geometry,
            material_handle: item.material,
            material_index: item.material_index,
            distance_sq: camera
                .position
                .distance_squared(Vec3A::from(item.world_matrix.w_axis.truncate())),
        });
    }
}

/// Full opaque coverage for BasicForward outlines, which has no sampled
/// scene-depth buffer and may submit every opaque mesh through GPU Main.
/// Call only while a nonempty outline is active, before asset topology capture.
pub(crate) fn collect_outline_occlusion_draw_intents(
    extracted_scene: &ExtractedScene,
    render_lists: &mut RenderLists,
    camera: &RenderCamera,
) {
    render_lists.outline_occlusion.clear();
    let frustum =
        myth_scene::camera::Frustum::from_matrix(camera.unjittered_projection * camera.view_matrix);
    for (source_index, item) in extracted_scene.render_items.iter().enumerate() {
        if item.material_classification.intersects(
            MaterialClassification::TRANSPARENT | MaterialClassification::USES_TRANSMISSION,
        ) {
            continue;
        }
        let aabb = item.world_aabb;
        // Morph/skinning/instanced vertex displacement is not bounded by the
        // ordinary object AABB. Keep it for raster clipping instead of making
        // an unsafe CPU rejection, and use the mask's unjittered projection.
        let deformed = item.geometry_has_morph_targets
            || item.geometry_has_instanced_attributes
            || item
                .item_shader_features
                .contains(ItemShaderFeatures::HAS_SKINNING);
        if !deformed && aabb.is_finite() && !frustum.intersects_aabb(&aabb) {
            continue;
        }
        let source = render_lists.intern_frame_source(ExtractedSourceId::from_index(source_index));
        render_lists.outline_occlusion.push(RenderIntent {
            source,
            geometry_handle: item.geometry,
            material_handle: item.material,
            material_index: item.material_index,
            distance_sq: camera
                .position
                .distance_squared(Vec3A::from(item.world_matrix.w_axis.truncate())),
        });
    }
}

fn collect_draw_intents_impl<const DENSE_GPU_COMPLEMENT: bool>(
    extracted_scene: &ExtractedScene,
    render_lists: &mut RenderLists,
    camera: &RenderCamera,
    gpu_owns_opaque: bool,
    gpu_owns_shadows: bool,
    selected_families: GpuDrivenFamilyMask,
    complete_families: GpuDrivenFamilyMask,
) {
    let camera_frustum = camera.frustum;
    let camera_pos = camera.position;

    // Main-camera intents. Pipeline-dependent ordering is intentionally left
    // to the post-DPE plan finalizer; these records contain only CPU facts.
    let gpu_main_selected =
        DENSE_GPU_COMPLEMENT && selected_families.contains(GpuDrivenFamilyMask::MAIN_PREPASS);
    let main_source_count = if gpu_main_selected {
        render_lists.gpu_cpu_main_complement_len()
    } else {
        extracted_scene.render_items.len()
    };
    for source_index in 0..main_source_count {
        let extracted_source = if gpu_main_selected {
            render_lists.gpu_cpu_main_complement(source_index)
        } else {
            ExtractedSourceId::from_index(source_index)
        };
        let item = &extracted_scene.render_items[extracted_source.index()];
        let use_transmission = item
            .material_classification
            .contains(MaterialClassification::USES_TRANSMISSION);
        let is_transparent = item
            .material_classification
            .contains(MaterialClassification::TRANSPARENT);
        render_lists.use_transmission |= use_transmission;

        // A selected GPU Scene batch owns the complete pre-frustum opaque
        // domain. Do not repeat CPU visibility, source interning, or intent
        // writes for objects that will be compacted by the Cull node.
        let gpu_owns_main = if DENSE_GPU_COMPLEMENT {
            false
        } else {
            gpu_owns_opaque
        };
        let enters_main = !(gpu_owns_main && !is_transparent && !use_transmission);
        if !enters_main {
            continue;
        }

        let aabb = item.world_aabb;
        if aabb.is_finite() && !camera_frustum.intersects_aabb(&aabb) {
            continue;
        }

        let item_pos = Vec3A::from(item.world_matrix.w_axis.truncate());
        let source = render_lists.intern_frame_source(extracted_source);
        let intent = RenderIntent {
            source,
            geometry_handle: item.geometry,
            material_handle: item.material,
            material_index: item.material_index,
            distance_sq: camera_pos.distance_squared(item_pos),
        };

        if is_transparent || use_transmission {
            render_lists.transparent_writes_depth |= item
                .material_classification
                .contains(MaterialClassification::DEPTH_WRITE);
            render_lists.insert_transparent(intent);
        } else {
            render_lists.insert_opaque(intent);
        }
    }

    // Shadow queues retain the exact active-view topology even when a view
    // has no casters, keeping an empty live plan distinct from no plan.
    if !DENSE_GPU_COMPLEMENT && gpu_owns_shadows {
        return;
    }

    for view_index in 0..render_lists.active_views.len() {
        let view = &render_lists.active_views[view_index];
        let ViewTarget::ShadowLight {
            light_id,
            layer_index,
        } = view.target
        else {
            continue;
        };
        let view_frustum = view.frustum;
        let gpu_shadow_family = if DENSE_GPU_COMPLEMENT {
            gpu_shadow_family_for_view(extracted_scene, view.light_buffer_index, light_id)
        } else {
            GpuDrivenFamilyMask::empty()
        };
        let gpu_owns_shadow_family =
            DENSE_GPU_COMPLEMENT && selected_families.contains(gpu_shadow_family);
        if DENSE_GPU_COMPLEMENT && complete_families.contains(gpu_shadow_family) {
            debug_assert_eq!(render_lists.gpu_cpu_shadow_complement_len(), 0);
        }

        let shadow_key = (light_id, layer_index);
        let mut queue = render_lists
            .shadow_queues
            .remove(&shadow_key)
            .unwrap_or_default();

        let shadow_source_count = if gpu_owns_shadow_family {
            render_lists.gpu_cpu_shadow_complement_len()
        } else {
            extracted_scene.render_items.len()
        };
        for source_index in 0..shadow_source_count {
            let extracted_source = if gpu_owns_shadow_family {
                render_lists.gpu_cpu_shadow_complement(source_index)
            } else {
                ExtractedSourceId::from_index(source_index)
            };
            let item = &extracted_scene.render_items[extracted_source.index()];
            if !item.cast_shadows {
                continue;
            }

            let aabb = item.world_aabb;
            if aabb.is_finite() && !view_frustum.intersects_aabb(&aabb) {
                continue;
            }

            let source = render_lists.intern_frame_source(extracted_source);
            queue.push(ShadowRenderIntent {
                source,
                geometry_handle: item.geometry,
                material_handle: item.material,
            });
        }
        assert!(
            render_lists
                .shadow_queues
                .insert(shadow_key, queue)
                .is_none(),
            "one active shadow view was inserted twice without ownership transfer"
        );
    }
}

/// Companions are always view-local CPU transparent draws. Ordinary GPU/culling
/// ownership and the outline and shadow source domains never include them.
pub(crate) fn collect_transparent_companion_intents(
    scene: &ExtractedScene,
    render_lists: &mut RenderLists,
    camera: &RenderCamera,
) {
    let base_count = scene.render_items.len();
    for (offset, item) in scene.transparent_companions.iter().enumerate() {
        let aabb = item.world_aabb;
        if aabb.is_finite() && !camera.frustum.intersects_aabb(&aabb) {
            continue;
        }
        let extracted = ExtractedSourceId::from_index(base_count + offset);
        let source = render_lists.intern_frame_source(extracted);
        render_lists.transparent_writes_depth |= item
            .material_classification
            .contains(MaterialClassification::DEPTH_WRITE);
        render_lists.insert_transparent(RenderIntent {
            source,
            geometry_handle: item.geometry,
            material_handle: item.material,
            material_index: item.material_index,
            distance_sq: camera.position.distance_squared(Vec3A::from(
                item.world_matrix.w_axis.truncate(),
            )),
        });
    }
}

/// Map one active shadow view onto its independently selectable GPU family.
/// A stale light/view join conservatively falls back to the 2D family, exactly
/// matching Composer's existing packed-family workload classification.
#[inline]
fn gpu_shadow_family_for_view(
    extracted_scene: &ExtractedScene,
    light_buffer_index: usize,
    light_id: u64,
) -> GpuDrivenFamilyMask {
    if extracted_scene
        .lights
        .get(light_buffer_index)
        .is_some_and(|light| light.id == light_id && light.uses_cube_shadow())
    {
        GpuDrivenFamilyMask::SHADOW_CUBE
    } else {
        GpuDrivenFamilyMask::SHADOW_2D
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn rect_area_shadow_views_use_the_cube_culling_family() {
        use crate::graph::extracted::{ExtractedLight, ExtractedScene};
        use crate::graph::gpu_driven_policy::GpuDrivenFamilyMask;
        use glam::Vec3;

        let mut scene = ExtractedScene::new();
        scene.lights.push(ExtractedLight {
            id: 42,
            color: Vec3::ONE,
            intensity: 1.0,
            distance_decay: 0.0,
            flags: 0,
            cast_shadows: true,
            kind: myth_scene::Light::new_rect_area(Vec3::ONE, 1.0, 2.0, 2.0, 10.0).kind,
            position: Vec3::ZERO,
            direction: Vec3::NEG_Z,
            area_half_width: Vec3::X,
            area_half_height: Vec3::Y,
            shadow: None,
        });
        assert_eq!(
            super::gpu_shadow_family_for_view(&scene, 0, 42),
            GpuDrivenFamilyMask::SHADOW_CUBE
        );
        assert_eq!(
            super::gpu_shadow_family_for_view(&scene, 0, 99),
            GpuDrivenFamilyMask::SHADOW_2D
        );
    }
}
