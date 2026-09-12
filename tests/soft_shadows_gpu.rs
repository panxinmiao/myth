//! Real-render regressions for per-light PCF/PCSS and approximate area shadows.
//! Run serially: `cargo test --test soft_shadows_gpu -- --test-threads=1 --nocapture`

use myth::prelude::*;
use myth::resources::image::{ImageDimension, PixelFormat};
use myth::resources::texture::TextureSampler;
use myth::resources::tone_mapping::ToneMappingMode;
use myth::scene::{ShadowConfig, ShadowFilter};

const SIZE: u32 = 192;

struct Study {
    engine: Engine,
    light: NodeHandle,
    receiver: NodeHandle,
    blocker: NodeHandle,
}

fn study(mut light: Light) -> Study {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::BasicForward,
            clustered_shading: ClusteredShadingMode::ForceOff,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(SIZE, SIZE, None)).expect("headless GPU required");
    let scene = engine.scene_manager.create_active();
    scene.set_background_color(0.0, 0.0, 0.0);
    scene.environment.set_ambient_light(Vec3::ZERO);
    let receiver = scene.spawn_plane(
        8.0,
        8.0,
        PhysicalMaterial::new(Vec4::splat(1.0)).with_roughness(1.0),
        &engine.assets,
    );
    scene.edit_node(receiver).set_shadows(false, true);
    let blocker = scene.spawn_box(
        0.90,
        0.90,
        0.10,
        PhysicalMaterial::new(Vec4::new(0.10, 0.10, 0.10, 1.0)).with_roughness(1.0),
        &engine.assets,
    );
    scene
        .edit_node(blocker)
        .set_position(-0.8, 0.8, 2.0)
        .set_shadows(true, false);
    light.cast_shadows = true;
    light.shadow = Some(ShadowConfig {
        map_size: 512,
        bias: 0.0001,
        normal_bias: 0.005,
        cascade_count: 1,
        max_shadow_distance: 15.0,
        max_filter_radius: 64.0,
        blocker_samples: 32,
        filter_samples: 64,
        ..Default::default()
    });
    let light = scene.add_light(light);
    scene.edit_node(light).set_position(-2.0, 2.0, 5.0);
    let mut camera = Camera::new_orthographic(5.0, 1.0, 0.1, 20.0);
    camera.set_aa_mode(AntiAliasingMode::None);
    let camera = scene.add_camera(camera);
    scene.edit_node(camera).set_position(0.0, 0.0, 8.0);
    scene.active_camera = Some(camera);
    Study {
        engine,
        light,
        receiver,
        blocker,
    }
}

impl Study {
    fn shadow(&mut self) -> &mut ShadowConfig {
        self.engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .light_mut(self.light)
            .unwrap()
            .shadow
            .as_mut()
            .unwrap()
    }

    fn capture(&mut self) -> Vec<u8> {
        self.engine.update(0.0);
        self.engine.render_active_scene();
        self.engine.readback_pixels().expect("shadow readback")
    }

    fn set_shadows(&mut self, enabled: bool) {
        self.engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .light_mut(self.light)
            .unwrap()
            .cast_shadows = enabled;
    }

    fn set_clustered(&mut self, enabled: bool) {
        let mut settings = self.engine.renderer.settings().clone();
        settings.clustered_shading = if enabled {
            ClusteredShadingMode::ForceOn
        } else {
            ClusteredShadingMode::ForceOff
        };
        self.engine.renderer.update_settings(settings);
    }

    fn set_area_size(&mut self, size: f32) {
        let light = self
            .engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .light_mut(self.light)
            .unwrap();
        if let LightKind::RectArea(area) = &mut light.kind {
            area.width = size;
            area.height = size;
        }
        // Keep emitted power broadly comparable; visibility is measured against
        // a fresh unshadowed reference at every size, not from raw brightness.
        light.intensity = 8.0 / (size * size);
    }
}

fn area_study() -> Study {
    study(Light::new_rect_area(Vec3::ONE, 8.0, 1.0, 1.0, 15.0))
}

fn same(a: &[u8], b: &[u8], label: &str) {
    let max_error = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y)).max().unwrap();
    assert!(max_error <= 1, "{label}: max byte error {max_error}");
}

fn shadow_pixels(lit: &[u8], shaded: &[u8]) -> usize {
    lit.chunks_exact(4)
        .zip(shaded.chunks_exact(4))
        .filter(|(a, b)| a[0] > 35 && u16::from(b[0]) + 12 < u16::from(a[0]))
        .count()
}

fn penumbra_pixels(lit: &[u8], shaded: &[u8]) -> usize {
    lit.chunks_exact(4)
        .zip(shaded.chunks_exact(4))
        .filter(|(a, b)| {
            a[0] > 35 && b[0] > a[0] / 4 && u16::from(b[0]) * 100 < u16::from(a[0]) * 93
        })
        .count()
}

fn penumbra(study: &mut Study) -> usize {
    study.set_shadows(false);
    let lit = study.capture();
    study.set_shadows(true);
    let shaded = study.capture();
    penumbra_pixels(&lit, &shaded)
}

#[test]
fn area_shadow_switches_and_clustered_path_preserve_visibility() {
    let mut scene = area_study();
    scene.shadow().filter = ShadowFilter::Pcss;
    scene.set_shadows(false);
    let lit = scene.capture();
    scene.set_shadows(true);
    let shaded = scene.capture();
    assert!(
        shadow_pixels(&lit, &shaded) > 100,
        "area main light must cast a visible shadow"
    );
    scene.set_clustered(true);
    same(&shaded, &scene.capture(), "clustered area PCSS parity");
    scene
        .engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(scene.blocker)
        .set_cast_shadows(false);
    same(&lit, &scene.capture(), "mesh cast_shadows=false");
    scene
        .engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(scene.blocker)
        .set_cast_shadows(true);
    same(&shaded, &scene.capture(), "caster restored");
    scene
        .engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(scene.receiver)
        .set_receive_shadows(false);
    same(&lit, &scene.capture(), "mesh receive_shadows=false");
    scene
        .engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(scene.receiver)
        .set_receive_shadows(true);
    same(&shaded, &scene.capture(), "receiver restored");
}

#[test]
fn area_pcss_penumbra_grows_with_emitter_size_and_separation() {
    let mut scene = area_study();
    scene.shadow().filter = ShadowFilter::Pcss;
    scene.set_area_size(0.15);
    let small = penumbra(&mut scene);
    scene.set_area_size(1.5);
    let large = penumbra(&mut scene);
    println!("Area size penumbra pixels: small={small}, large={large}");
    assert!(
        large > small * 2,
        "larger area source must broaden the transition"
    );

    scene.set_area_size(1.0);
    scene
        .engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(scene.blocker)
        .set_position(-0.8, 0.8, 0.3);
    let contact = penumbra(&mut scene);
    scene
        .engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(scene.blocker)
        .set_position(-0.8, 0.8, 2.0);
    let floating = penumbra(&mut scene);
    println!("Area separation penumbra pixels: near={contact}, far={floating}");
    assert!(
        floating > contact * 2,
        "receiver farther from blocker must have softer shadow"
    );
}

fn oblique_study(kind: &str, filter: ShadowFilter) -> Study {
    let light = match kind {
        "area" => Light::new_rect_area(Vec3::ONE, 20.0, 1.8, 1.8, 25.0),
        "point" => Light::new_point(Vec3::ONE, 40.0, 25.0),
        "spot" => Light::new_spot(Vec3::ONE, 40.0, 25.0, 0.6, 1.0),
        "directional" => Light::new_directional(Vec3::ONE, 2.0),
        _ => unreachable!(),
    };
    let mut scene = study(light);
    {
        let active = scene.engine.scene_manager.active_scene_mut().unwrap();
        let light = active.light_mut(scene.light).unwrap();
        light.shadow = Some(ShadowConfig {
            filter,
            map_size: 512,
            cascade_count: 2,
            max_shadow_distance: 15.0,
            ..Default::default()
        });
        active
            .edit_node(scene.light)
            .set_position(-3.6, 3.3, 5.5)
            .look_at(Vec3::ZERO);
        active.edit_node(scene.blocker).set_cast_shadows(false);
    }
    scene
}

fn save_capture(name: &str, pixels: &[u8]) {
    std::fs::create_dir_all("target/soft-shadows").unwrap();
    image::save_buffer_with_format(
        format!("target/soft-shadows/{name}.png"),
        pixels,
        SIZE,
        SIZE,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .unwrap();
}

#[test]
fn all_shadow_filters_do_not_shadow_their_own_oblique_receiver() {
    let mut failures = Vec::new();
    for kind in ["area", "point", "spot", "directional"] {
        for filter in [ShadowFilter::Pcf, ShadowFilter::Pcss] {
            for (pose, position) in [
                ("oblique", Vec3::new(-3.6, 3.3, 5.5)),
                ("grazing", Vec3::new(-6.0, 5.0, 1.5)),
            ] {
                let mut scene = oblique_study(kind, filter);
                scene
                    .engine
                    .scene_manager
                    .active_scene_mut()
                    .unwrap()
                    .edit_node(scene.light)
                    .set_position_vec(position)
                    .look_at(Vec3::ZERO);
                let receiver_not_casting = scene.capture();
                assert!(
                    receiver_not_casting
                        .chunks_exact(4)
                        .filter(|p| p[0] > 35)
                        .count()
                        > 1000,
                    "{kind}/{filter:?}/{pose}: receiver must actually be lit"
                );
                scene
                    .engine
                    .scene_manager
                    .active_scene_mut()
                    .unwrap()
                    .edit_node(scene.receiver)
                    .set_cast_shadows(true);
                let receiver_casting = scene.capture();
                let max_error = receiver_not_casting
                    .iter()
                    .zip(&receiver_casting)
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap();
                println!("{kind}/{filter:?}/{pose} receiver: max byte error {max_error}");
                if max_error > 1 {
                    save_capture(
                        &format!("{pose}-{kind}-{filter:?}-not-casting"),
                        &receiver_not_casting,
                    );
                    save_capture(
                        &format!("{pose}-{kind}-{filter:?}-casting"),
                        &receiver_casting,
                    );
                    failures.push(format!(
                        "{kind}/{filter:?}/{pose}: max byte error {max_error}"
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "default biases must avoid self-shadowing on a sloped plane: {failures:?}"
    );
}

#[test]
fn normal_mapped_receivers_use_geometry_for_all_shadow_filters() {
    for kind in ["area", "point", "spot", "directional"] {
        for use_phong in [false, true] {
            let mut scene = oblique_study(kind, ShadowFilter::Pcf);
            if use_phong {
                if matches!(kind, "point" | "spot") {
                    scene
                        .engine
                        .scene_manager
                        .active_scene_mut()
                        .unwrap()
                        .light_mut(scene.light)
                        .unwrap()
                        .intensity = 5.0;
                }
                let material = scene
                    .engine
                    .assets
                    .materials
                    .add(Material::new_phong(Vec4::ONE));
                scene
                    .engine
                    .scene_manager
                    .active_scene_mut()
                    .unwrap()
                    .mesh_mut(scene.receiver)
                    .unwrap()
                    .material = material;
            }
            let flat = scene.capture();
            // Four deliberately tilted tangent-space normals make it impossible
            // for the shading normal to accidentally approximate the real plane.
            let normals = Image::new(
                2,
                2,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(vec![
                    225, 100, 200, 255, 30, 155, 200, 255, 128, 235, 195, 255, 128, 20, 195, 255,
                ]),
            );
            let image = scene.engine.assets.images.add(normals);
            let mut texture = Texture::new_2d(Some("Shadow geometric-normal regression"), image);
            texture.color_space = ColorSpace::Linear;
            texture.sampler = TextureSampler::NEAREST_CLAMP;
            let texture = scene.engine.assets.textures.add(texture);
            let mut material = if use_phong {
                Material::new_phong(Vec4::ONE)
            } else {
                Material::new_physical(Vec4::ONE)
            };
            if let Some(physical) = material.as_physical_mut() {
                physical.set_normal_map(Some(texture));
                physical.set_roughness(1.0);
            }
            if let Some(phong) = material.as_phong_mut() {
                phong.set_normal_map(Some(texture));
            }
            let material = scene.engine.assets.materials.add(material);
            scene
                .engine
                .scene_manager
                .active_scene_mut()
                .unwrap()
                .mesh_mut(scene.receiver)
                .unwrap()
                .material = material;
            let normal_mapped = scene.capture();
            let changed = flat
                .iter()
                .zip(&normal_mapped)
                .filter(|(a, b)| a.abs_diff(**b) > 8)
                .count();
            assert!(
                changed > 1000,
                "{kind}/Phong={use_phong}: normal map must change actual surface shading (changed {changed} channels)"
            );
            for filter in [ShadowFilter::Pcf, ShadowFilter::Pcss] {
                scene.shadow().filter = filter;
                scene
                    .engine
                    .scene_manager
                    .active_scene_mut()
                    .unwrap()
                    .edit_node(scene.receiver)
                    .set_cast_shadows(false);
                let normal_mapped = scene.capture();
                scene
                    .engine
                    .scene_manager
                    .active_scene_mut()
                    .unwrap()
                    .edit_node(scene.receiver)
                    .set_cast_shadows(true);
                same(
                    &normal_mapped,
                    &scene.capture(),
                    &format!(
                        "{kind}/{filter:?}/Phong={use_phong}: mapped normals must not introduce self-shadowing"
                    ),
                );
            }
        }
    }
}

fn diagonal_edge(lit: &[u8], shaded: &[u8]) -> Vec<f32> {
    // The right edge of the rotated blocker's shadow is clear of its visible
    // geometry. Follow the 50% linear-light contour at subpixel precision.
    // Dividing by the unshadowed frame removes the point light's falloff.
    let visibility = |x: usize, y: usize| {
        let offset = (y * SIZE as usize + x) * 4;
        let linear = |value: u8| {
            let value = f32::from(value) / 255.0;
            if value <= 0.04045 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        };
        linear(shaded[offset]) / linear(lit[offset]).max(1e-6)
    };
    (84..100)
        .map(|y| {
            (SIZE as usize / 2..SIZE as usize - 2)
                .find_map(|x| {
                    let a = visibility(x, y);
                    let b = visibility(x + 1, y);
                    (a < 0.5 && b >= 0.5).then(|| x as f32 + (0.5 - a) / (b - a))
                })
                .unwrap_or_else(|| panic!("missing diagonal shadow edge on row {y}"))
        })
        .collect()
}

fn straight_edge_rms(edge: &[f32]) -> f32 {
    let mean_x = edge.iter().sum::<f32>() / edge.len() as f32;
    let mean_y = (edge.len() - 1) as f32 * 0.5;
    let slope = edge
        .iter()
        .enumerate()
        .map(|(y, x)| (y as f32 - mean_y) * (x - mean_x))
        .sum::<f32>()
        / (0..edge.len())
            .map(|y| (y as f32 - mean_y).powi(2))
            .sum::<f32>();
    (edge
        .iter()
        .enumerate()
        .map(|(y, x)| (x - mean_x - slope * (y as f32 - mean_y)).powi(2))
        .sum::<f32>()
        / edge.len() as f32)
        .sqrt()
}

#[test]
fn diagonal_shadow_edges_follow_a_high_resolution_reference() {
    for kind in ["area", "directional"] {
        let light = if kind == "area" {
            Light::new_rect_area(Vec3::ONE, 8.0, 1.0, 1.0, 15.0)
        } else {
            Light::new_directional(Vec3::ONE, 2.0)
        };
        let mut scene = study(light);
        // Measure visibility in linear light. BasicForward's per-material
        // neutral tone curve would move a 50% contour when the PCF width changes.
        let mut settings = scene.engine.renderer.settings().clone();
        settings.path = RenderPath::HighFidelity;
        scene.engine.renderer.update_settings(settings);
        scene.shadow().filter = if kind == "area" {
            ShadowFilter::Pcf
        } else {
            ShadowFilter::Pcss
        };
        scene.shadow().angular_radius = 0.001;
        // Deliberately magnify shadow texels. The sun uses twice the linear
        // resolution of each cube face, matching the gallery's light budgets.
        let map_size = if kind == "area" { 128 } else { 256 };
        scene.shadow().map_size = map_size;
        scene.shadow().cascade_count = 2;
        {
            let active = scene.engine.scene_manager.active_scene_mut().unwrap();
            active.tone_mapping.set_mode(ToneMappingMode::Linear);
            active.edit_node(scene.light).look_at(Vec3::ZERO);
            active
                .edit_node(scene.blocker)
                .set_rotation(Quat::from_rotation_z(0.35));
            let mut camera = Camera::new_orthographic(3.0, 1.0, 0.1, 20.0);
            camera.set_aa_mode(AntiAliasingMode::None);
            let camera = active.add_camera(camera);
            active.edit_node(camera).set_position(0.0, 0.0, 8.0);
            active.active_camera = Some(camera);
        }
        scene.set_shadows(false);
        let lit = scene.capture();
        scene.set_shadows(true);
        let normal = scene.capture();
        scene.shadow().map_size = map_size * 8;
        let reference = scene.capture();
        let edge = diagonal_edge(&lit, &normal);
        let reference_edge = diagonal_edge(&lit, &reference);
        let jitter = straight_edge_rms(&edge);
        let reference_jitter = straight_edge_rms(&reference_edge);
        let max_reference_error = edge
            .iter()
            .zip(&reference_edge)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "{kind}: diagonal edge RMS={jitter:.3}px, reference RMS={reference_jitter:.3}px, max reference error={max_reference_error:.3}px"
        );
        save_capture(&format!("diagonal-{kind}-normal"), &normal);
        save_capture(&format!("diagonal-{kind}-reference"), &reference);
        assert!(
            jitter < 0.35,
            "{kind}: straight shadow edge must not staircase"
        );
        assert!(
            max_reference_error < 1.0,
            "{kind}: edge contour must stay within one pixel of the high-resolution reference"
        );
    }
}

#[test]
fn punctual_pcf_default_and_pcss_modes_coexist() {
    let mut failed = Vec::new();
    for kind in ["spot", "directional", "point"] {
        let light = match kind {
            "directional" => Light::new_directional(Vec3::ONE, 1.0),
            "point" => Light::new_point(Vec3::ONE, 20.0, 15.0),
            _ => Light::new_spot(Vec3::ONE, 20.0, 15.0, 0.6, 1.0),
        };
        let mut scene = study(light);
        scene
            .engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .edit_node(scene.light)
            .look_at(Vec3::ZERO);
        let default_pcf = scene.capture();
        scene.shadow().filter = ShadowFilter::Pcf;
        scene.shadow().light_radius = 1.2;
        scene.shadow().angular_radius = 0.12;
        same(
            &default_pcf,
            &scene.capture(),
            "explicit PCF ignores PCSS source size",
        );
        scene.shadow().filter = ShadowFilter::Pcss;
        scene.shadow().light_radius = 0.0;
        scene.shadow().angular_radius = 0.0;
        same(
            &default_pcf,
            &scene.capture(),
            "zero PCSS source falls back to PCF",
        );
        scene.shadow().light_radius = 1.2;
        scene.shadow().angular_radius = 0.12;
        scene.set_shadows(false);
        let lit = scene.capture();
        scene.set_shadows(true);
        assert!(
            shadow_pixels(&lit, &default_pcf) > 20,
            "punctual PCF must cast a shadow"
        );
        scene.shadow().filter = ShadowFilter::Pcss;
        scene.shadow().light_radius = 0.02;
        scene.shadow().angular_radius = 0.001;
        let narrow_pcss = scene.capture();
        let narrow_width = penumbra_pixels(&lit, &narrow_pcss);
        scene.shadow().light_radius = 1.2;
        scene.shadow().angular_radius = 0.12;
        let pcss = scene.capture();
        let pcf_width = penumbra_pixels(&lit, &default_pcf);
        let pcss_width = penumbra_pixels(&lit, &pcss);
        println!(
            "{kind}: PCF={pcf_width}, narrow PCSS={narrow_width}, wide PCSS={pcss_width}, shadow pixels={}",
            shadow_pixels(&lit, &pcss)
        );
        if pcss_width <= narrow_width || shadow_pixels(&lit, &pcss) <= 20 {
            std::fs::create_dir_all("target/soft-shadows").unwrap();
            for (label, pixels) in [
                ("lit", &lit),
                ("pcf", &default_pcf),
                ("narrow-pcss", &narrow_pcss),
                ("pcss", &pcss),
            ] {
                image::save_buffer_with_format(
                    format!("target/soft-shadows/test-{kind}-{label}.png"),
                    pixels,
                    SIZE,
                    SIZE,
                    image::ColorType::Rgba8,
                    image::ImageFormat::Png,
                )
                .unwrap();
            }
            failed.push(kind);
        }

        // Distinct lights choose filters independently within one draw. Adding
        // a second, differently coloured PCF light also exercises mixed paths.
        let mut secondary = Light::new_spot(Vec3::new(0.2, 0.4, 1.0), 4.0, 15.0, 0.6, 1.0);
        secondary.cast_shadows = true;
        secondary.shadow = Some(ShadowConfig {
            map_size: 512,
            ..Default::default()
        });
        let active = scene.engine.scene_manager.active_scene_mut().unwrap();
        let secondary = active.add_light(secondary);
        active
            .edit_node(secondary)
            .set_position(2.0, -2.0, 5.0)
            .look_at(Vec3::ZERO);
        let mixed = scene.capture();
        scene.set_clustered(true);
        same(&mixed, &scene.capture(), "mixed PCF/PCSS clustered parity");
    }
    assert!(
        failed.is_empty(),
        "larger PCSS sources must visibly broaden punctual shadows: {failed:?}"
    );
}
