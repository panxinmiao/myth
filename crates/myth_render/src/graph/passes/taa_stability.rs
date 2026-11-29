//! Static TAA hashes the immutable world once, then adds each view's lighting and settings.
//! Only built-in physical triangle meshes with CPU-owned geometry and static images qualify.

use std::fmt::Debug;
use std::hash::{Hash, Hasher};

use myth_resources::material::{
    AlphaMode, CanonicalMaterialBindingStamp, MaterialType, PhysicalFeatures,
};
use myth_resources::texture::TextureSource;
use myth_resources::{RenderableMaterialTrait, TextureHandle};
use myth_scene::Scene;
use myth_scene::background::BackgroundMode;
use myth_scene::light::LightKind;
use rustc_hash::{FxHashSet, FxHasher};
use slotmap::Key;

use crate::graph::asset_frame::{ExtractedAssets, RenderAssetSource};
use crate::graph::extracted::{ExtractedLight, ExtractedScene, ItemShaderFeatures, SceneFeatures};
use crate::scene_input::ScenePassSettings;
use crate::settings::RendererSettings;

pub(crate) fn static_candidate(scene: &Scene) -> bool {
    let mutations = scene.render_mutations();
    if mutations.requires_full_rebuild
        || mutations.untracked_storage_mutation
        || !scene.skins.is_empty()
        || !scene.skeleton_pool.is_empty()
        || !scene.morph_weights.is_empty()
        || !scene.animation_mixers.is_empty()
        || !scene.world_marker_batches().is_empty()
        || !scene.helper_batches().is_empty()
    {
        return false;
    }
    #[cfg(feature = "3dgs")]
    if !scene.gaussian_instances.is_empty() {
        return false;
    }
    #[cfg(feature = "terrain")]
    if !scene.terrain_instances.is_empty() {
        return false;
    }
    true
}

/// Fingerprints the effective renderer settings and frozen input generations of a TAA view.
pub(crate) fn signature(
    assets: &ExtractedAssets,
    extracted: &ExtractedScene,
    settings: &RendererSettings,
    passes: &ScenePassSettings,
) -> Option<u64> {
    if !passes.taa_static_candidate
        || !extracted.transparent_companions.is_empty()
        || extracted.scene_variants.contains(SceneFeatures::USE_SSS)
    {
        return None;
    }
    let mesh = (*assets
        .static_mesh_signature
        .get_or_init(|| mesh_signature(assets, extracted)))?;
    let mut hash = FxHasher::default();
    mesh.hash(&mut hash);
    hash_debug(settings, &mut hash);
    bytemuck::bytes_of(&passes.sky).hash(&mut hash);
    passes.tone_mode.hash(&mut hash);
    bytemuck::bytes_of(&passes.tone_uniforms).hash(&mut hash);
    passes.tone_lut.hash(&mut hash);
    passes.bloom.hash(&mut hash);
    extracted.scene_id.hash(&mut hash);
    extracted.scene_defines.compute_hash().hash(&mut hash);
    extracted.scene_variants.bits().hash(&mut hash);
    extracted.lights.len().hash(&mut hash);
    for light in &extracted.lights {
        hash_light(light, &mut hash)?;
    }
    passes.ssao.as_ref().map(|ssao| ssao.stamp).hash(&mut hash);
    passes
        .ssgi
        .as_ref()
        .map(|ssgi| (ssgi.quality, ssgi.stamp))
        .hash(&mut hash);
    passes
        .ssr
        .as_ref()
        .map(|ssr| (ssr.quality, ssr.stamp))
        .hash(&mut hash);

    Some(hash.finish())
}

pub(crate) fn static_surface_stamp(
    material: &myth_resources::Material,
) -> Option<CanonicalMaterialBindingStamp> {
    let MaterialType::Physical(physical) = &material.data else {
        return None;
    };
    let allowed = PhysicalFeatures::IBL
        | PhysicalFeatures::SPECULAR
        | PhysicalFeatures::IOR
        | PhysicalFeatures::CLEARCOAT
        | PhysicalFeatures::SHEEN
        | PhysicalFeatures::IRIDESCENCE
        | PhysicalFeatures::ANISOTROPY
        | PhysicalFeatures::SSR;
    let settings = material.settings();
    if !allowed.contains(physical.features())
        || material.data.shader_name() != "entry/main/physical"
        || material.data.shader_template().is_some()
        || !matches!(settings.alpha_mode, AlphaMode::Opaque | AlphaMode::Mask)
        || !settings.depth_test
        || !settings.depth_write
    {
        return None;
    }
    material.data.canonical_binding_stamp()
}

fn mesh_signature(assets: &ExtractedAssets, extracted: &ExtractedScene) -> Option<u64> {
    let source = RenderAssetSource::Extracted(assets);
    let mut hash = FxHasher::default();
    let mut geometries = FxHashSet::default();
    let mut materials = FxHashSet::default();
    extracted.render_items.len().hash(&mut hash);
    for item in extracted.render_items.iter() {
        if item.skeleton.is_some()
            || item.geometry_has_morph_targets
            || item.geometry_has_instanced_attributes
            || item
                .item_shader_features
                .contains(ItemShaderFeatures::HAS_SKINNING)
            || !item.world_matrix.is_finite()
        {
            return None;
        }
        item.node_handle.hash(&mut hash);
        item.geometry.hash(&mut hash);
        item.material.hash(&mut hash);
        item.world_matrix
            .to_cols_array()
            .map(f32::to_bits)
            .hash(&mut hash);
        item.item_variant_flags.hash(&mut hash);
        item.item_shader_features.bits().hash(&mut hash);
        item.cast_shadows.hash(&mut hash);
        item.receive_shadows.hash(&mut hash);
        hash_floats(&item.world_aabb.min.to_array(), &mut hash)?;
        hash_floats(&item.world_aabb.max.to_array(), &mut hash)?;
        geometries.insert(item.geometry);
        materials.insert(item.material);
    }

    let mut geometries: Vec<_> = geometries.into_iter().collect();
    geometries.sort_unstable_by_key(|handle| handle.data().as_ffi());
    for handle in geometries {
        let (geometry, version, identity) = source.geometries().get_entry_with_identity(handle)?;
        if geometry.topology != wgpu::PrimitiveTopology::TriangleList
            || geometry.has_morph_targets()
            || !geometry.morph_attributes.is_empty()
            || geometry.morph_position_buffer.is_some()
            || geometry.morph_normal_buffer.is_some()
            || geometry.morph_tangent_buffer.is_some()
        {
            return None;
        }
        handle.hash(&mut hash);
        version.hash(&mut hash);
        identity.hash(&mut hash);
        geometry.uuid().hash(&mut hash);
        geometry.data_version().hash(&mut hash);
        geometry.structure_version().hash(&mut hash);
        geometry.layout_version().hash(&mut hash);
        geometry.draw_range.hash(&mut hash);
        let mut attributes: Vec<_> = geometry.attributes().iter().collect();
        attributes.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
        attributes.len().hash(&mut hash);
        for (name, attribute) in attributes {
            if attribute.step_mode != wgpu::VertexStepMode::Vertex
                || attribute.buffer.usage.contains(wgpu::BufferUsages::STORAGE)
            {
                return None;
            }
            let bytes = attribute.data.as_ref()?;
            name.hash(&mut hash);
            attribute.buffer.hash(&mut hash);
            attribute.format.hash(&mut hash);
            attribute.offset.hash(&mut hash);
            attribute.count.hash(&mut hash);
            attribute.stride.hash(&mut hash);
            bytes.len().hash(&mut hash);
        }
        if let Some(indices) = geometry.index_attribute() {
            if indices.buffer.usage.contains(wgpu::BufferUsages::STORAGE) {
                return None;
            }
            let bytes = indices.data.as_ref()?;
            true.hash(&mut hash);
            indices.buffer.hash(&mut hash);
            indices.format.hash(&mut hash);
            indices.count.hash(&mut hash);
            bytes.len().hash(&mut hash);
        } else {
            false.hash(&mut hash);
        }
    }

    let mut textures = FxHashSet::default();
    let mut materials: Vec<_> = materials.into_iter().collect();
    materials.sort_unstable_by_key(|handle| handle.data().as_ffi());
    for handle in materials {
        let sources = assets.hash_static_surface(handle, &mut hash)?;
        for &source in sources {
            require_asset_texture(source, &mut textures)?;
        }
    }

    hash_environment_and_background(extracted, &mut textures, &mut hash)?;
    let mut textures: Vec<_> = textures.into_iter().collect();
    textures.sort_unstable_by_key(|handle| handle.data().as_ffi());
    for handle in textures {
        let (texture, version, identity) = source.textures().get_entry_with_identity(handle)?;
        let (image, image_version, image_identity) =
            source.images().get_entry_with_identity(texture.image)?;
        // Publication freezes dynamic pixels into a different immutable allocation.
        // Only the original immutable image owner qualifies for stationary sampling.
        if !assets.static_image(texture.image) || image.data()?.is_empty() {
            return None;
        }
        handle.hash(&mut hash);
        version.hash(&mut hash);
        identity.hash(&mut hash);
        texture.uuid.hash(&mut hash);
        texture.image.hash(&mut hash);
        texture.view_dimension.hash(&mut hash);
        texture.sampler.hash(&mut hash);
        texture.generate_mipmaps.hash(&mut hash);
        hash_debug(&texture.color_space, &mut hash);
        image_version.hash(&mut hash);
        image_identity.hash(&mut hash);
        image.uuid.hash(&mut hash);
        image.width.hash(&mut hash);
        image.height.hash(&mut hash);
        image.depth.hash(&mut hash);
        image.mip_level_count.hash(&mut hash);
        hash_debug(&image.dimension, &mut hash);
        image.format.hash(&mut hash);
    }

    Some(hash.finish())
}

fn require_asset_texture(
    source: TextureSource,
    textures: &mut FxHashSet<TextureHandle>,
) -> Option<()> {
    let TextureSource::Asset(handle) = source else {
        return None;
    };
    textures.insert(handle);
    Some(())
}

fn hash_environment_and_background(
    extracted: &ExtractedScene,
    textures: &mut FxHashSet<TextureHandle>,
    hash: &mut FxHasher,
) -> Option<()> {
    let environment = &extracted.envvironment;
    hash_floats(&[environment.intensity, environment.rotation], hash)?;
    hash_floats(&environment.ambient.to_array(), hash)?;
    hash_debug(environment, hash);
    if let Some(source) = environment.source_env_map() {
        require_asset_texture(*source, textures)?;
    }
    let background = &extracted.background;
    match background {
        BackgroundMode::Procedural(_) => return None,
        BackgroundMode::Texture {
            source,
            rotation,
            intensity,
            ..
        } => {
            hash_floats(&[*rotation, *intensity], hash)?;
            require_asset_texture(*source, textures)?;
        }
        BackgroundMode::Color(color) => hash_floats(&color.to_array(), hash)?,
        BackgroundMode::Gradient { top, bottom } => {
            hash_floats(&top.to_array(), hash)?;
            hash_floats(&bottom.to_array(), hash)?;
        }
    }
    hash_debug(background, hash);
    Some(())
}

fn hash_light(light: &ExtractedLight, hash: &mut FxHasher) -> Option<()> {
    light.id.hash(hash);
    light.flags.hash(hash);
    light.cast_shadows.hash(hash);
    hash_floats(&light.color.to_array(), hash)?;
    hash_floats(&[light.intensity, light.distance_decay], hash)?;
    hash_floats(&light.position.to_array(), hash)?;
    hash_floats(&light.direction.to_array(), hash)?;
    hash_floats(&light.area_half_width.to_array(), hash)?;
    hash_floats(&light.area_half_height.to_array(), hash)?;
    match &light.kind {
        LightKind::Directional(_) => {}
        LightKind::Point(point) => hash_floats(&[point.range], hash)?,
        LightKind::Spot(spot) => {
            hash_floats(&[spot.range, spot.inner_cone, spot.outer_cone], hash)?;
        }
        LightKind::RectArea(area) => {
            hash_floats(&[area.width, area.height, area.range], hash)?;
        }
    }
    if let Some(shadow) = &light.shadow {
        hash_floats(
            &[
                shadow.bias,
                shadow.normal_bias,
                shadow.cascade_split_lambda,
                shadow.max_shadow_distance,
                shadow.light_radius,
                shadow.angular_radius,
                shadow.max_filter_radius,
            ],
            hash,
        )?;
    }
    hash_debug(&light.kind, hash);
    hash_debug(&light.shadow, hash);
    Some(())
}

fn hash_floats(values: &[f32], hash: &mut FxHasher) -> Option<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    for value in values {
        value.to_bits().hash(hash);
    }
    Some(())
}

fn hash_debug(value: &impl Debug, hash: &mut FxHasher) {
    // Used only for small configuration enums/records lacking Hash, never for
    // image bytes, geometry payloads or material publication internals.
    format!("{value:?}").hash(hash);
}

#[cfg(test)]
mod tests {
    use super::signature;
    use crate::graph::asset_frame::ExtractedAssets;
    use crate::graph::extracted::ExtractedScene;
    use crate::scene_input::ScenePassSettings;
    use crate::settings::{RenderPath, RendererSettings};
    use glam::{Affine3A, Vec3, Vec4};
    use myth_assets::AssetServer;
    use myth_resources::geometry::{Attribute, Geometry};
    use myth_resources::image::{ColorSpace, Image};
    use myth_resources::material::{Material, PhysicalMaterial, UnlitMaterial};
    use myth_resources::mesh::Mesh;
    use myth_resources::ssgi::SsgiQuality;
    use myth_resources::texture::Texture;
    use myth_resources::{GeometryHandle, ImageHandle, MaterialHandle, TextureHandle};
    use myth_scene::camera::Camera;
    use myth_scene::light::Light;
    use myth_scene::{NodeHandle, Scene};

    struct Fixture {
        assets: AssetServer,
        scene: Scene,
        extracted: ExtractedScene,
        material: MaterialHandle,
        geometry: GeometryHandle,
        texture: TextureHandle,
        image: ImageHandle,
        mesh: NodeHandle,
        light: NodeHandle,
        camera_node: NodeHandle,
    }

    impl Fixture {
        fn new() -> Self {
            let assets = AssetServer::new();
            let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
            let image = assets.images.add(Image::solid_color([255, 255, 255, 255]));
            let texture = assets.textures.add(Texture::new_2d(None, image));
            let physical = PhysicalMaterial::new(Vec4::ONE).with_map(texture);
            let material = assets.materials.add(Material::from(physical));
            let mut scene = Scene::new();
            let mesh = scene.add_mesh(Mesh::new(geometry, material));
            let light = scene.add_light(Light::new_point(Vec3::ONE, 10.0, 20.0));
            let camera_node = scene.create_node();
            let mut fixture = Self {
                assets,
                scene,
                extracted: ExtractedScene::new(),
                material,
                geometry,
                texture,
                image,
                mesh,
                light,
                camera_node,
            };
            fixture.refresh();
            fixture
        }

        fn refresh(&mut self) {
            let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
            camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
            self.extracted.extract_into(
                &mut self.scene,
                &camera.extract_render_camera(),
                &self.assets,
                0.0,
                32,
                false,
            );
        }

        fn selection(&self) -> Option<ExtractedAssets> {
            ExtractedAssets::capture(
                &self.assets,
                self.extracted.render_items.authored(),
                &[],
                None,
                &mut Default::default(),
            )
            .ok()
        }

        fn published_evidence(&self, published: &ScenePassSettings) -> Option<u64> {
            signature(
                &self.selection()?,
                &self.extracted,
                &RendererSettings::default(),
                published,
            )
        }

        fn capture_settings(&self) -> ScenePassSettings {
            ScenePassSettings::capture(&self.scene, &self.assets, RenderPath::HighFidelity)
        }

        fn evidence(&self) -> u64 {
            self.published_evidence(&self.capture_settings())
                .expect("ordinary physical mesh with resident static CPU assets must qualify")
        }
    }

    #[test]
    fn taa_static_evidence_uses_the_published_ssao_revision() {
        let mut fixture = Fixture::new();
        let off = fixture.capture_settings();
        fixture.scene.ssao.set_enabled(true);
        let a = fixture.capture_settings();
        let first = fixture.published_evidence(&a).unwrap();
        fixture.scene.ssao.set_radius(3.0);
        assert_eq!(fixture.published_evidence(&a).unwrap(), first);
        assert_ne!(fixture.evidence(), first);
        assert_ne!(fixture.published_evidence(&off).unwrap(), first);
    }

    #[test]
    fn taa_static_evidence_excludes_the_published_subsurface_pass() {
        let mut fixture = Fixture::new();
        let original = fixture.evidence();

        fixture.scene.ssss.set_enabled(true);
        assert_eq!(fixture.evidence(), original);

        let published = fixture.capture_settings();
        fixture.extracted.set_post_process_variants(&published);
        fixture.scene.ssss.set_enabled(false);
        assert!(fixture.published_evidence(&published).is_none());
    }

    #[test]
    fn taa_static_evidence_uses_the_published_ssgi_quality_and_revision() {
        let mut fixture = Fixture::new();
        let evidence = |fixture: &Fixture, published: &ScenePassSettings| {
            signature(
                &fixture.selection().unwrap(),
                &fixture.extracted,
                &RendererSettings::default(),
                published,
            )
            .unwrap()
        };
        let off = fixture.capture_settings();
        let disabled = evidence(&fixture, &off);
        fixture.scene.ssgi.set_enabled(true);
        let high = fixture.capture_settings();
        let first = evidence(&fixture, &high);
        assert_ne!(first, disabled);

        // Selecting Custom alone changes the quality label without writing the uniform buffer.
        fixture.scene.ssgi.set_quality(SsgiQuality::Custom);
        let custom = fixture.capture_settings();
        let second = evidence(&fixture, &custom);
        assert_ne!(second, first);
        fixture.scene.ssgi.set_intensity(3.0);
        assert_ne!(evidence(&fixture, &fixture.capture_settings()), second);

        assert_eq!(evidence(&fixture, &off), disabled);
        assert_eq!(evidence(&fixture, &high), first);
        assert_eq!(evidence(&fixture, &custom), second);
    }

    #[test]
    fn taa_static_evidence_excludes_frame_local_transparent_draws() {
        let mut fixture = Fixture::new();
        let material = Material::new_unlit(Vec4::ONE);
        material
            .as_unlit()
            .unwrap()
            .set_alpha_mode(myth_resources::AlphaMode::Blend);
        let material = fixture.assets.materials.add(material);
        let before = fixture.evidence();
        let (scene, _) = crate::graph::extracted::OwnedRenderScene::capture_retained(
            &fixture.scene.publish_frame(),
            &mut ExtractedScene::new(),
            &fixture.assets,
            0.0,
            None,
        )
        .unwrap();
        fixture.extracted.transparent_companions = scene.capture_transparent_companions(
            &fixture.assets,
            &[crate::TransparentCompanion {
                source: fixture.mesh,
                material,
            }],
        );
        assert_eq!(fixture.extracted.transparent_companions.len(), 1);
        assert!(
            fixture
                .published_evidence(&fixture.capture_settings())
                .is_none()
        );
        fixture.extracted.transparent_companions = Default::default();
        assert_eq!(fixture.evidence(), before);
    }

    #[test]
    fn taa_static_evidence_tracks_uniforms_outside_scene_and_storage_epochs() {
        let fixture = Fixture::new();
        let before = fixture.evidence();
        let scene_cursor = fixture.scene.render_mutations().cursor;
        let storage_epoch = fixture.assets.materials.global_version();
        let material = fixture.assets.materials.get(fixture.material).unwrap();
        material.as_physical().unwrap().set_emissive_intensity(12.0);

        assert_eq!(fixture.scene.render_mutations().cursor, scene_cursor);
        assert_eq!(fixture.assets.materials.global_version(), storage_epoch);
        assert_ne!(before, fixture.evidence());
        let after = fixture.evidence();
        assert_ne!(before, after);
        let _writer = material.publication_gate().write();
        assert!(
            fixture
                .published_evidence(&fixture.capture_settings())
                .is_none()
        );
    }

    #[test]
    fn frozen_material_keeps_static_coverage_while_video_is_excluded() {
        let mut fixture = Fixture::new();
        let published = fixture.capture_settings();
        let select = |fixture: &Fixture| {
            ExtractedAssets::capture(
                &fixture.assets,
                fixture.extracted.render_items.authored(),
                &[],
                None,
                &mut Default::default(),
            )
            .unwrap()
        };
        let evidence = |fixture: &Fixture, selected: &ExtractedAssets| {
            signature(
                selected,
                &fixture.extracted,
                &RendererSettings::default(),
                &published,
            )
        };
        let selected = select(&fixture);
        assert_eq!(evidence(&fixture, &selected).unwrap(), fixture.evidence());
        let material = fixture.assets.materials.get(fixture.material).unwrap();
        material.as_physical().unwrap().set_emissive_intensity(2.0);
        assert_ne!(
            evidence(&fixture, &selected),
            evidence(&fixture, &select(&fixture))
        );
        assert!(evidence(&fixture, &select(&fixture)).is_some());

        let video = fixture
            .assets
            .create_dynamic_texture("video", 1, 1, vec![255; 4], ColorSpace::Srgb, false)
            .unwrap();
        material.as_physical().unwrap().set_map(Some(video));
        fixture.refresh();
        assert!(evidence(&fixture, &select(&fixture)).is_none());
    }

    #[test]
    fn taa_static_evidence_distinguishes_lights_from_noop_camera_edits() {
        let mut fixture = Fixture::new();
        let before = fixture.evidence();
        let cursor = fixture.scene.render_mutations().cursor;
        // Camera controls may request this tracked mutable reference without
        // changing any rendered object. That must not block static sampling.
        assert!(fixture.scene.node_mut(fixture.camera_node).is_some());
        assert_ne!(fixture.scene.render_mutations().cursor, cursor);
        fixture.refresh();
        assert_eq!(before, fixture.evidence());

        let cursor = fixture.scene.render_mutations().cursor;
        fixture.scene.light_mut(fixture.light).unwrap().intensity = 50.0;
        assert_eq!(fixture.scene.render_mutations().cursor, cursor);
        fixture.refresh();
        assert_ne!(before, fixture.evidence());
    }

    #[test]
    fn taa_static_evidence_rejects_replaced_geometry_texture_and_image_entries() {
        let mut fixture = Fixture::new();
        let before_image = fixture.evidence();
        fixture
            .assets
            .images
            .update(fixture.image, Image::solid_color([200, 30, 10, 255]))
            .unwrap();
        assert_ne!(before_image, fixture.evidence());
        let before_texture = fixture.evidence();
        fixture
            .assets
            .textures
            .update(
                fixture.texture,
                Texture::new_2d(Some("replacement"), fixture.image),
            )
            .unwrap();
        assert_ne!(before_texture, fixture.evidence());
        let before_geometry = fixture.evidence();
        fixture
            .assets
            .geometries
            .update(fixture.geometry, Geometry::new_box(2.0, 1.0, 1.0))
            .unwrap();
        fixture.refresh();
        assert_ne!(before_geometry, fixture.evidence());
    }

    #[test]
    fn taa_static_evidence_fails_closed_for_dynamic_images_custom_materials_and_morphs() {
        let mut fixture = Fixture::new();
        let dynamic = fixture
            .assets
            .create_dynamic_texture("video", 1, 1, vec![255; 4], ColorSpace::Srgb, false)
            .unwrap();
        fixture
            .assets
            .materials
            .get(fixture.material)
            .unwrap()
            .as_physical()
            .unwrap()
            .set_map(Some(dynamic));
        assert!(
            fixture
                .published_evidence(&fixture.capture_settings())
                .is_none()
        );

        fixture
            .assets
            .materials
            .update(
                fixture.material,
                Material::new_custom(UnlitMaterial::new(Vec4::ONE)),
            )
            .unwrap();
        fixture.refresh();
        assert!(
            fixture
                .published_evidence(&fixture.capture_settings())
                .is_none()
        );

        fixture
            .assets
            .materials
            .update(fixture.material, Material::new_physical(Vec4::ONE))
            .unwrap();
        fixture.refresh();
        assert!(
            fixture
                .published_evidence(&fixture.capture_settings())
                .is_some()
        );
        fixture.scene.set_morph_weights(fixture.mesh, vec![1.0]);
        assert!(
            fixture
                .published_evidence(&fixture.capture_settings())
                .is_none()
        );
    }

    #[test]
    fn taa_static_evidence_includes_renderer_settings_and_rejects_instanced_geometry() {
        let mut fixture = Fixture::new();
        let before = fixture.evidence();
        let settings = RendererSettings {
            anisotropy_clamp: 8,
            ..RendererSettings::default()
        };
        let changed = signature(
            &fixture.selection().unwrap(),
            &fixture.extracted,
            &settings,
            &fixture.capture_settings(),
        )
        .expect("supported settings keep the CPU subset eligible");
        assert_ne!(before, changed);
        let mut geometry = Geometry::new_box(1.0, 1.0, 1.0);
        geometry.set_attribute(
            "instance_offset",
            Attribute::new_instanced(&[[0.0_f32; 3]], wgpu::VertexFormat::Float32x3),
        );
        fixture
            .assets
            .geometries
            .update(fixture.geometry, geometry)
            .unwrap();
        fixture.refresh();
        assert!(
            fixture
                .published_evidence(&fixture.capture_settings())
                .is_none()
        );
    }
}
