//! Authoring controls over existing Scene IO fields. Drawing never loads assets
//! or mutates a runtime scene; the caller commits a changed document once.

use std::collections::BTreeMap;
use std::ops::RangeInclusive;

use egui::Ui;
use myth::scene::{Light, Scene};
use myth_scene_io::{
    AntiAliasingDocument, AssetDocument, BackgroundDocument, BackgroundMappingDocument,
    CameraDocument, FxaaQualityDocument, LightDocument, LightKindDocument, Result, SceneIoError,
    SceneSettingsDocument, ShadowFilterDocument, SsaoDocument, SsgiDocument, SsgiQualityDocument,
    SsrDocument, SsrQualityDocument, TextureDocument, ToneMappingDocumentMode,
};

use crate::ui::display_name;

/// Guaranteed common counts for the editor's Rgba16Float/Rgba8Unorm color
/// attachments and Depth32Float depth. Higher adapter-specific counts must not
/// be offered until every active attachment format is checked by the renderer.
pub const EDITOR_MSAA_SAMPLES: &[u32] = &[1, 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvironmentImportTarget {
    Ibl,
    Background,
    Both,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnvironmentAction {
    ImportHdr(EnvironmentImportTarget),
    Choose(EnvironmentImportTarget),
    Locate(String),
    SaveToLibrary(String),
}

#[derive(Default, Debug)]
pub struct EnvironmentOutput {
    pub changed: bool,
    pub actions: Vec<EnvironmentAction>,
}

/// Apply an imported panoramic HDR to exactly the requested destinations.
/// Procedural sky owns IBL in the current renderer. Refuse an ineffective
/// single-target assignment without changing any setting.
pub fn apply_environment_texture(
    settings: &mut SceneSettingsDocument,
    texture_id: impl Into<String>,
    target: EnvironmentImportTarget,
) -> Result<()> {
    let texture_id = texture_id.into();
    if texture_id.trim().is_empty() {
        return Err(SceneIoError::Invalid(
            "Environment texture ID is empty".into(),
        ));
    }
    if target != EnvironmentImportTarget::Both
        && matches!(settings.background, BackgroundDocument::Procedural { .. })
    {
        return Err(SceneIoError::Invalid(
            "Procedural sky supplies both background and IBL. Change the background first, or apply the HDR to IBL and background together.".into(),
        ));
    }
    if matches!(
        target,
        EnvironmentImportTarget::Ibl | EnvironmentImportTarget::Both
    ) {
        settings.environment.texture = Some(texture_id.clone());
    }
    if matches!(
        target,
        EnvironmentImportTarget::Background | EnvironmentImportTarget::Both
    ) {
        settings.background = BackgroundDocument::Texture {
            texture: texture_id,
            rotation: settings.background_uniforms.rotation,
            intensity: settings.background_uniforms.intensity,
            mapping: BackgroundMappingDocument::Equirectangular,
        };
    }
    Ok(())
}

/// Ambient is a scene value, not an undeletable hidden light node.
pub fn clear_ambient(settings: &mut SceneSettingsDocument) {
    settings.environment.ambient = [0.0; 3];
}

/// Zero IBL intensity disables both texture and procedural-sky illumination,
/// retaining the source for later reuse and leaving ambient/background alone.
pub fn disable_ibl(settings: &mut SceneSettingsDocument) {
    settings.environment.intensity = 0.0;
}

#[derive(Clone, Copy, Debug)]
pub enum BackgroundEdit {
    TopColor([f32; 4]),
    BottomColor([f32; 4]),
    Intensity(f32),
    Rotation(f32),
}

/// Edit the value consumed by the GPU and synchronize only its corresponding
/// mode field. Other independently authored mode/uniform values are preserved.
#[allow(clippy::float_cmp)] // Exact authoring/dirty-state equality, not numerical convergence.
pub fn apply_background_edit(settings: &mut SceneSettingsDocument, edit: BackgroundEdit) -> bool {
    match (&mut settings.background, edit) {
        (
            BackgroundDocument::Color { color } | BackgroundDocument::Gradient { top: color, .. },
            BackgroundEdit::TopColor(value),
        ) => {
            let changed = *color != value || settings.background_uniforms.color_top != value;
            *color = value;
            settings.background_uniforms.color_top = value;
            changed
        }
        (BackgroundDocument::Gradient { bottom, .. }, BackgroundEdit::BottomColor(value)) => {
            let changed = *bottom != value || settings.background_uniforms.color_bottom != value;
            *bottom = value;
            settings.background_uniforms.color_bottom = value;
            changed
        }
        (BackgroundDocument::Texture { intensity, .. }, BackgroundEdit::Intensity(value)) => {
            let changed = intensity.to_bits() != value.to_bits()
                || settings.background_uniforms.intensity.to_bits() != value.to_bits();
            *intensity = value;
            settings.background_uniforms.intensity = value;
            changed
        }
        (BackgroundDocument::Texture { rotation, .. }, BackgroundEdit::Rotation(value)) => {
            let changed = rotation.to_bits() != value.to_bits()
                || settings.background_uniforms.rotation.to_bits() != value.to_bits();
            *rotation = value;
            settings.background_uniforms.rotation = value;
            changed
        }
        _ => false,
    }
}

#[allow(clippy::float_cmp)] // Zero ambient is an exact authored off state.
pub fn draw_environment(
    ui: &mut Ui,
    settings: &mut SceneSettingsDocument,
    assets: &BTreeMap<String, AssetDocument>,
) -> EnvironmentOutput {
    draw_environment_with_metadata(ui, settings, assets, &BTreeMap::new())
}

#[allow(clippy::float_cmp)]
pub fn draw_environment_with_metadata(
    ui: &mut Ui,
    settings: &mut SceneSettingsDocument,
    assets: &BTreeMap<String, AssetDocument>,
    metadata: &BTreeMap<String, serde_json::Value>,
) -> EnvironmentOutput {
    let mut out = EnvironmentOutput::default();
    egui::CollapsingHeader::new("Ambient light")
        .default_open(true)
        .show(ui, |ui| {
            ui.weak("Constant fill light, independent of scene lights and IBL.");
            out.changed |= color3(ui, "Ambient color", &mut settings.environment.ambient);
            if settings.environment.ambient == [0.0; 3] {
                ui.weak("Ambient: Off");
            }
            if ui
                .add_enabled(
                    settings.environment.ambient != [0.0; 3],
                    egui::Button::new("Clear ambient"),
                )
                .clicked()
            {
                clear_ambient(settings);
                out.changed = true;
            }
            egui::CollapsingHeader::new("Ambient HDR values").show(ui, |ui| {
                out.changed |= vector3(
                    ui,
                    "RGB",
                    &mut settings.environment.ambient,
                    0.01,
                    0.0..=1.0e6,
                );
            });
        });
    egui::CollapsingHeader::new("Image-based lighting (IBL)").default_open(true).show(ui, |ui| {
        let sky = matches!(settings.background, BackgroundDocument::Procedural { .. });
        let source = if sky { "Procedural sky" } else if settings.environment.texture.is_some() { "Environment texture" } else { "None" };
        ui.label(format!("Lighting source: {source}"));
        if settings.environment.intensity == 0.0 { ui.weak("IBL: Off (intensity is zero)"); }
        out.changed |= number(ui, "IBL intensity", &mut settings.environment.intensity, 0.05, 0.0..=1.0e6);
        out.changed |= degrees(ui, "IBL rotation", &mut settings.environment.rotation, -360.0..=360.0);
        ui.horizontal_wrapped(|ui| {
            if ui.add_enabled(settings.environment.intensity != 0.0, egui::Button::new("Disable IBL")).clicked() {
                disable_ibl(settings); out.changed = true;
            }
            if settings.environment.intensity == 0.0 && ui.button("Set IBL intensity to 1").clicked() {
                settings.environment.intensity = 1.0; out.changed = true;
            }
        });
        if sky {
            ui.weak("Procedural sky supplies IBL. Choose an environment for both below to replace the sky, or change Background first.");
        }
        ui.add_enabled_ui(!sky, |ui| {
            environment_card(ui, "IBL environment", settings.environment.texture.as_deref(), assets, metadata, EnvironmentImportTarget::Ibl, &mut out.actions);
        });
        if ui.add_enabled(settings.environment.texture.is_some(), egui::Button::new("Clear stored IBL map")).clicked() {
            settings.environment.texture = None; out.changed = true;
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("Choose for IBL + background...").clicked() { out.actions.push(EnvironmentAction::Choose(EnvironmentImportTarget::Both)); }
            if ui.button("Import for both...").clicked() { out.actions.push(EnvironmentAction::ImportHdr(EnvironmentImportTarget::Both)); }
        });
        egui::CollapsingHeader::new("Environment bake quality").show(ui, |ui| {
            out.changed |= resolution(ui, "Base cube size", &mut settings.environment.base_cube_size, &[64, 128, 256, 512, 1024, 2048]);
            out.changed |= resolution(ui, "Reflection map size", &mut settings.environment.pmrem_size, &[32, 64, 128, 256, 512, 1024]);
            ui.weak("Changing map size rebuilds the environment lighting cache.");
        });
    });
    egui::CollapsingHeader::new("Background").default_open(true).show(ui, |ui| {
        out.changed |= draw_background(ui, settings, assets, metadata, &mut out.actions);
        let sky = matches!(settings.background, BackgroundDocument::Procedural { .. });
        if !matches!(settings.background, BackgroundDocument::Texture { .. }) {
            ui.add_enabled_ui(!sky, |ui| {
                environment_card(ui, "Background environment", None, assets, metadata, EnvironmentImportTarget::Background, &mut out.actions);
            });
        } else if ui.button("Clear background environment").clicked() {
            settings.background = BackgroundDocument::Color { color: settings.background_uniforms.color_top };
            out.changed = true;
        }
        ui.weak("Image and color backgrounds do not add lighting. Procedural sky also supplies IBL.");
    });
    out
}

fn draw_background(
    ui: &mut Ui,
    settings: &mut SceneSettingsDocument,
    assets: &BTreeMap<String, AssetDocument>,
    metadata: &BTreeMap<String, serde_json::Value>,
    actions: &mut Vec<EnvironmentAction>,
) -> bool {
    let old_mode = match settings.background {
        BackgroundDocument::Color { .. } => 0,
        BackgroundDocument::Gradient { .. } => 1,
        BackgroundDocument::Texture { .. } => 2,
        BackgroundDocument::Procedural { .. } => 3,
    };
    let mut mode = old_mode;
    egui::ComboBox::from_id_salt("background-kind")
        .selected_text(["Solid color", "Gradient", "Texture", "Procedural sky"][mode])
        .show_ui(ui, |ui| {
            for (index, label) in ["Solid color", "Gradient", "Texture", "Procedural sky"]
                .into_iter()
                .enumerate()
            {
                ui.add_enabled_ui(index != 2 || old_mode != 3, |ui| {
                    ui.selectable_value(&mut mode, index, label);
                });
            }
        });
    if mode == 2 && old_mode != 2 {
        actions.push(EnvironmentAction::Choose(
            EnvironmentImportTarget::Background,
        ));
        mode = old_mode;
    }
    let mut changed = mode != old_mode;
    if changed {
        settings.background = match mode {
            0 => BackgroundDocument::Color {
                color: settings.background_uniforms.color_top,
            },
            1 => BackgroundDocument::Gradient {
                top: settings.background_uniforms.color_top,
                bottom: settings.background_uniforms.color_bottom,
            },
            2 => unreachable!("texture mode is chosen through the environment library"),
            _ => {
                let mut scene = Scene::new();
                scene
                    .background
                    .set_mode(myth::scene::BackgroundMode::Procedural(
                        myth::scene::ProceduralSkyParams::default(),
                    ));
                SceneSettingsDocument::capture(&scene, |_| {
                    unreachable!("default sky has no textures")
                })
                .expect("valid default sky")
                .background
            }
        };
    }
    let mut edits = Vec::new();
    match &mut settings.background {
        BackgroundDocument::Color { .. } => {
            let mut color = settings.background_uniforms.color_top;
            if color4(ui, "Background color", &mut color) {
                edits.push(BackgroundEdit::TopColor(color));
            }
        }
        BackgroundDocument::Gradient { .. } => {
            let mut top = settings.background_uniforms.color_top;
            let mut bottom = settings.background_uniforms.color_bottom;
            if color4(ui, "Top", &mut top) {
                edits.push(BackgroundEdit::TopColor(top));
            }
            if color4(ui, "Bottom", &mut bottom) {
                edits.push(BackgroundEdit::BottomColor(bottom));
            }
        }
        BackgroundDocument::Texture {
            texture, mapping, ..
        } => {
            environment_card(
                ui,
                "Background environment",
                Some(texture),
                assets,
                metadata,
                EnvironmentImportTarget::Background,
                actions,
            );
            let dimension = assets.get(texture).and_then(texture_dimension);
            let old = *mapping;
            egui::ComboBox::from_id_salt("background-mapping")
                .selected_text(format!("{mapping:?}"))
                .show_ui(ui, |ui| {
                    for (value, label, enabled) in [
                        (
                            BackgroundMappingDocument::Cube,
                            "Cubemap",
                            dimension == Some(wgpu::TextureViewDimension::Cube),
                        ),
                        (
                            BackgroundMappingDocument::Equirectangular,
                            "Panorama",
                            dimension == Some(wgpu::TextureViewDimension::D2),
                        ),
                        (
                            BackgroundMappingDocument::Planar,
                            "Screen backdrop",
                            dimension == Some(wgpu::TextureViewDimension::D2),
                        ),
                    ] {
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.selectable_value(mapping, value, label);
                        });
                    }
                });
            changed |= *mapping != old;
            let mut intensity = settings.background_uniforms.intensity;
            if number(
                ui,
                "Background intensity",
                &mut intensity,
                0.05,
                0.0..=1.0e6,
            ) {
                edits.push(BackgroundEdit::Intensity(intensity));
            }
            let mut rotation = settings.background_uniforms.rotation;
            if degrees(ui, "Background rotation", &mut rotation, -360.0..=360.0) {
                edits.push(BackgroundEdit::Rotation(rotation));
            }
        }
        BackgroundDocument::Procedural { sky } => {
            changed |= direction(ui, "Sun direction", &mut sky.sun_direction);
            changed |= direction(ui, "Moon direction", &mut sky.moon_direction);
            changed |= number(
                ui,
                "Sun intensity",
                &mut sky.sun_intensity,
                0.1,
                0.0..=1.0e6,
            );
            changed |= number(
                ui,
                "Moon intensity",
                &mut sky.moon_intensity,
                0.01,
                0.0..=1.0e6,
            );
            changed |= number(
                ui,
                "Star intensity",
                &mut sky.star_intensity,
                0.01,
                0.0..=1.0e6,
            );
            changed |= degrees(ui, "Star rotation", &mut sky.star_rotation, -360.0..=360.0);
            changed |= texture_choice(
                ui,
                "Moon albedo",
                &mut sky.moon_albedo_texture,
                assets,
                TexturePurpose::Image2D,
                true,
            );
            changed |= texture_choice(
                ui,
                "Star map",
                &mut sky.starbox_texture,
                assets,
                TexturePurpose::Environment,
                true,
            );
            if sky.starbox_texture.is_none() {
                ui.weak("No star map is assigned; star intensity and rotation are stored for later use.");
            }
            ui.weak("Day / Night SceneLogic may update sky directions and intensity during Play.");
            egui::CollapsingHeader::new("Atmosphere").show(ui, |ui| {
                changed |= vector3(
                    ui,
                    "Rayleigh scattering",
                    &mut sky.rayleigh_scattering,
                    0.000_001,
                    0.0..=1.0,
                );
                changed |= number(
                    ui,
                    "Rayleigh scale height",
                    &mut sky.rayleigh_scale_height,
                    10.0,
                    1.0..=1.0e7,
                );
                changed |= number(
                    ui,
                    "Mie scattering",
                    &mut sky.mie_scattering,
                    0.000_001,
                    0.0..=1.0,
                );
                changed |= number(
                    ui,
                    "Mie absorption",
                    &mut sky.mie_absorption,
                    0.000_001,
                    0.0..=1.0,
                );
                changed |= number(
                    ui,
                    "Mie scale height",
                    &mut sky.mie_scale_height,
                    10.0,
                    1.0..=1.0e7,
                );
                changed |= number(
                    ui,
                    "Mie anisotropy",
                    &mut sky.mie_anisotropy,
                    0.01,
                    -0.999..=0.999,
                );
                changed |= vector3(
                    ui,
                    "Ozone absorption",
                    &mut sky.ozone_absorption,
                    0.000_001,
                    0.0..=1.0,
                );
            });
        }
    }
    for edit in edits {
        changed |= apply_background_edit(settings, edit);
    }
    changed
}

pub fn draw_light(ui: &mut Ui, light: &mut LightDocument) -> bool {
    let mut changed = color3(ui, "Light color", &mut light.color);
    changed |= number(ui, "Intensity", &mut light.intensity, 0.1, 0.0..=1.0e9);
    let old_kind = match light.kind {
        LightKindDocument::Directional => 0,
        LightKindDocument::Point { .. } => 1,
        LightKindDocument::Spot { .. } => 2,
        LightKindDocument::RectArea { .. } => 3,
    };
    let mut kind = old_kind;
    egui::ComboBox::from_id_salt("light-type")
        .selected_text(["Directional", "Point", "Spot", "Rectangle"][kind])
        .show_ui(ui, |ui| {
            for (index, label) in ["Directional", "Point", "Spot", "Rectangle"]
                .into_iter()
                .enumerate()
            {
                ui.selectable_value(&mut kind, index, label);
            }
        });
    if kind != old_kind {
        light.kind = match kind {
            0 => LightKindDocument::Directional,
            1 => LightKindDocument::Point { range: 12.0 },
            2 => LightKindDocument::Spot {
                range: 12.0,
                inner_cone: 20.0_f32.to_radians(),
                outer_cone: 35.0_f32.to_radians(),
            },
            _ => LightKindDocument::RectArea {
                width: 2.0,
                height: 2.0,
                range: 12.0,
            },
        };
        changed = true;
    }
    match &mut light.kind {
        LightKindDocument::Directional => {
            ui.weak("Direction follows the object's rotation.");
        }
        LightKindDocument::Point { range } => {
            changed |= number(ui, "Range", range, 0.1, 0.0..=1.0e6);
        }
        LightKindDocument::Spot {
            range,
            inner_cone,
            outer_cone,
        } => {
            changed |= number(ui, "Range", range, 0.1, 0.0..=1.0e6);
            if degrees(ui, "Outer cone", outer_cone, 0.1..=89.9) {
                *inner_cone = inner_cone.min(*outer_cone);
                changed = true;
            }
            changed |= degrees(
                ui,
                "Inner cone",
                inner_cone,
                0.0..=outer_cone.to_degrees().max(0.0),
            );
        }
        LightKindDocument::RectArea {
            width,
            height,
            range,
        } => {
            changed |= number(ui, "Width", width, 0.05, 0.001..=1.0e6);
            changed |= number(ui, "Height", height, 0.05, 0.001..=1.0e6);
            changed |= number(ui, "Range", range, 0.1, 0.001..=1.0e6);
            ui.weak("The local XY panel emits toward -Z. Shadows use a central projection approximation.");
        }
    }
    if ui
        .checkbox(&mut light.cast_shadows, "Cast shadows")
        .changed()
    {
        if light.cast_shadows && light.shadow.is_none() {
            add_shadow_settings(light);
        }
        changed = true;
    }
    egui::CollapsingHeader::new("Shadow settings")
        .default_open(light.cast_shadows)
        .show(ui, |ui| {
            if light.shadow.is_none() {
                ui.weak("No shadow configuration is stored.");
                if ui.button("Add shadow settings").clicked() {
                    add_shadow_settings(light);
                    changed = true;
                }
            }
            let directional = matches!(light.kind, LightKindDocument::Directional);
            let area = matches!(light.kind, LightKindDocument::RectArea { .. });
            if let Some(shadow) = &mut light.shadow {
                if !light.cast_shadows {
                    ui.weak("Shadows are off; the settings below are retained.");
                }
                changed |= resolution(
                    ui,
                    "Shadow map size",
                    &mut shadow.map_size,
                    &[128, 256, 512, 1024, 2048, 4096],
                );
                changed |= number(ui, "Depth bias", &mut shadow.bias, 0.0001, -1.0e3..=1.0e3);
                changed |= number(
                    ui,
                    "Normal bias",
                    &mut shadow.normal_bias,
                    0.001,
                    -1.0e3..=1.0e3,
                );
                let old = shadow.filter;
                egui::ComboBox::from_id_salt("shadow-filter")
                    .selected_text(format!("{:?}", shadow.filter))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut shadow.filter, ShadowFilterDocument::Pcf, "PCF");
                        ui.selectable_value(
                            &mut shadow.filter,
                            ShadowFilterDocument::Pcss,
                            "PCSS soft shadows",
                        );
                    });
                changed |= shadow.filter != old;
                if directional {
                    changed |= integer(ui, "Cascades", &mut shadow.cascade_count, 1..=4);
                    changed |= number(
                        ui,
                        "Cascade split",
                        &mut shadow.cascade_split_lambda,
                        0.01,
                        0.0..=1.0,
                    );
                    changed |= number(
                        ui,
                        "Shadow distance",
                        &mut shadow.max_shadow_distance,
                        1.0,
                        0.01..=1.0e7,
                    );
                }
                if shadow.filter == ShadowFilterDocument::Pcss {
                    if directional {
                        changed |= degrees(
                            ui,
                            "Angular radius",
                            &mut shadow.angular_radius,
                            0.0..=28.64,
                        );
                    } else if !area {
                        changed |= number(
                            ui,
                            "Emitter radius",
                            &mut shadow.light_radius,
                            0.01,
                            0.0..=1.0e6,
                        );
                    }
                    changed |= integer(ui, "Blocker samples", &mut shadow.blocker_samples, 1..=64);
                    changed |= integer(ui, "Filter samples", &mut shadow.filter_samples, 1..=64);
                    changed |= number(
                        ui,
                        "Max filter radius (texels)",
                        &mut shadow.max_filter_radius,
                        0.5,
                        1.0..=64.0,
                    );
                }
            }
        });
    changed
}

fn add_shadow_settings(light: &mut LightDocument) {
    let source = if matches!(light.kind, LightKindDocument::RectArea { .. }) {
        Light::new_rect_area(glam::Vec3::ONE, 1.0, 1.0, 1.0, 10.0)
    } else {
        Light::new_directional(glam::Vec3::ONE, 1.0)
    };
    light.shadow = LightDocument::from_runtime(&source)
        .expect("default shadows are valid")
        .shadow;
}

pub fn draw_camera_aa(ui: &mut Ui, camera: &mut CameraDocument) -> bool {
    let aa = &mut camera.anti_aliasing;
    let old_mode = match aa {
        AntiAliasingDocument::None => 0,
        AntiAliasingDocument::Fxaa { .. } => 1,
        AntiAliasingDocument::Msaa { .. } => 2,
        AntiAliasingDocument::MsaaFxaa { .. } => 3,
        AntiAliasingDocument::Taa { .. } => 4,
        AntiAliasingDocument::TaaFxaa { .. } => 5,
    };
    let mut mode = old_mode;
    let names = ["None", "FXAA", "MSAA", "MSAA + FXAA", "TAA", "TAA + FXAA"];
    egui::ComboBox::from_id_salt("camera-aa")
        .selected_text(names[mode])
        .show_ui(ui, |ui| {
            for (index, name) in names.into_iter().enumerate() {
                ui.selectable_value(&mut mode, index, name);
            }
        });
    let mut changed = mode != old_mode;
    if changed {
        let samples = match aa {
            AntiAliasingDocument::Msaa { samples }
            | AntiAliasingDocument::MsaaFxaa { samples, .. } => *samples,
            _ => 4,
        };
        let quality = match aa {
            AntiAliasingDocument::Fxaa { quality }
            | AntiAliasingDocument::MsaaFxaa { quality, .. }
            | AntiAliasingDocument::TaaFxaa { quality, .. } => *quality,
            _ => FxaaQualityDocument::Medium,
        };
        let (feedback_weight, sharpen_intensity) = match aa {
            AntiAliasingDocument::Taa {
                feedback_weight,
                sharpen_intensity,
            }
            | AntiAliasingDocument::TaaFxaa {
                feedback_weight,
                sharpen_intensity,
                ..
            } => (*feedback_weight, *sharpen_intensity),
            _ => (0.9, 0.5),
        };
        *aa = match mode {
            0 => AntiAliasingDocument::None,
            1 => AntiAliasingDocument::Fxaa { quality },
            2 => AntiAliasingDocument::Msaa { samples },
            3 => AntiAliasingDocument::MsaaFxaa { samples, quality },
            4 => AntiAliasingDocument::Taa {
                feedback_weight,
                sharpen_intensity,
            },
            _ => AntiAliasingDocument::TaaFxaa {
                feedback_weight,
                sharpen_intensity,
                quality,
            },
        };
    }
    if let AntiAliasingDocument::Msaa { samples } | AntiAliasingDocument::MsaaFxaa { samples, .. } =
        aa
    {
        changed |= resolution(ui, "MSAA samples", samples, EDITOR_MSAA_SAMPLES);
        ui.weak("The editor offers 1x and 4x. Additional sample counts require renderer validation for every attachment format.");
        if !EDITOR_MSAA_SAMPLES.contains(samples) {
            ui.weak(format!(
                "Stored {samples}x is preserved. Choose 1x or 4x to use a supported editor setting."
            ));
        }
        ui.weak("MSAA above 1 sample disables SSGI and SSR for this view.");
    }
    if let AntiAliasingDocument::Fxaa { quality }
    | AntiAliasingDocument::MsaaFxaa { quality, .. }
    | AntiAliasingDocument::TaaFxaa { quality, .. } = aa
    {
        let old = *quality;
        egui::ComboBox::from_id_salt("fxaa-quality")
            .selected_text(format!("{quality:?}"))
            .show_ui(ui, |ui| {
                for (value, label) in [
                    (FxaaQualityDocument::Low, "Low"),
                    (FxaaQualityDocument::Medium, "Medium"),
                    (FxaaQualityDocument::High, "High"),
                ] {
                    ui.selectable_value(quality, value, label);
                }
            });
        changed |= old != *quality;
    }
    if let AntiAliasingDocument::Taa {
        feedback_weight,
        sharpen_intensity,
    }
    | AntiAliasingDocument::TaaFxaa {
        feedback_weight,
        sharpen_intensity,
        ..
    } = aa
    {
        changed |= number(ui, "History feedback", feedback_weight, 0.01, 0.0..=1.0);
        changed |= number(ui, "Sharpening", sharpen_intensity, 0.01, 0.0..=1.0);
    }
    ui.weak("AA belongs to this camera. FXAA and TAA require the High Fidelity render path.");
    changed
}

pub fn draw_postprocess(
    ui: &mut Ui,
    settings: &mut SceneSettingsDocument,
    assets: &BTreeMap<String, AssetDocument>,
) -> bool {
    let mut changed = false;
    ui.weak("Scene defaults shared by all cameras. These effects require the High Fidelity render path.");
    egui::CollapsingHeader::new("Exposure and tone mapping")
        .default_open(true)
        .show(ui, |ui| {
            let tone = &mut settings.tone_mapping;
            let old = tone.mode;
            egui::ComboBox::from_id_salt("tone-mapping")
                .selected_text(format!("{:?}", tone.mode))
                .show_ui(ui, |ui| {
                    for (value, label) in [
                        (ToneMappingDocumentMode::Linear, "Linear"),
                        (ToneMappingDocumentMode::Neutral, "Neutral"),
                        (ToneMappingDocumentMode::Reinhard, "Reinhard"),
                        (ToneMappingDocumentMode::Cineon, "Cineon"),
                        (ToneMappingDocumentMode::AcesFilmic, "ACES Filmic"),
                        (ToneMappingDocumentMode::AgxNone, "AgX"),
                        (ToneMappingDocumentMode::AgxPunchy, "AgX Punchy"),
                    ] {
                        ui.selectable_value(&mut tone.mode, value, label);
                    }
                });
            changed |= tone.mode != old;
            changed |= number(
                ui,
                "Exposure multiplier",
                &mut tone.exposure,
                0.05,
                0.0..=1.0e6,
            );
            changed |= number(ui, "Gamma compensation", &mut tone.gamma, 0.01, 0.01..=10.0);
            changed |= number(ui, "Contrast", &mut tone.contrast, 0.01, 0.0..=10.0);
            changed |= number(ui, "Saturation", &mut tone.saturation, 0.01, 0.0..=10.0);
            egui::CollapsingHeader::new("Color grading and lens effects").show(ui, |ui| {
                changed |= texture_choice(
                    ui,
                    "3D color LUT",
                    &mut tone.lut_texture,
                    assets,
                    TexturePurpose::Lut,
                    true,
                );
                ui.weak("Color grading accepts external .cube/.bin LUTs and native 3D textures.");
                changed |= number(
                    ui,
                    "LUT contribution",
                    &mut tone.lut_contribution,
                    0.01,
                    0.0..=1.0,
                );
                changed |= number(
                    ui,
                    "Chromatic aberration",
                    &mut tone.chromatic_aberration,
                    0.0001,
                    0.0..=1.0,
                );
                changed |= number(ui, "Film grain", &mut tone.film_grain, 0.001, 0.0..=1.0);
                changed |= number(
                    ui,
                    "Vignette intensity",
                    &mut tone.vignette_intensity,
                    0.01,
                    0.0..=1.0,
                );
                changed |= number(
                    ui,
                    "Vignette smoothness",
                    &mut tone.vignette_smoothness,
                    0.01,
                    0.001..=1.0,
                );
                changed |= color3(ui, "Vignette color", &mut tone.vignette_color);
            });
        });
    egui::CollapsingHeader::new("Bloom").show(ui, |ui| {
        let bloom = &mut settings.bloom;
        changed |= ui.checkbox(&mut bloom.enabled, "Enable bloom").changed();
        changed |= number(ui, "Strength", &mut bloom.strength, 0.01, 0.0..=100.0);
        changed |= number(ui, "Radius", &mut bloom.radius, 0.001, 0.0..=1.0);
        changed |= integer(ui, "Mip levels", &mut bloom.max_mip_levels, 1..=16);
        changed |= ui
            .checkbox(&mut bloom.karis_average, "Karis averaging")
            .changed();
    });
    egui::CollapsingHeader::new("Ambient occlusion (SSAO)").show(ui, |ui| {
        let ssao = &mut settings.ssao;
        changed |= ui.checkbox(&mut ssao.enabled, "Enable SSAO").changed();
        changed |= number(ui, "Radius", &mut ssao.radius, 0.01, 0.01..=100.0);
        changed |= number(ui, "Bias", &mut ssao.bias, 0.001, 0.0..=10.0);
        changed |= number(ui, "Intensity", &mut ssao.intensity, 0.05, 0.0..=100.0);
        let mut samples = ssao.sample_count;
        if integer(ui, "Samples", &mut samples, 1..=64) {
            set_ssao_samples(ssao, samples);
            changed = true;
        }
        ui.weak("Changing sample count regenerates the hemisphere kernel.");
    });
    egui::CollapsingHeader::new("Global illumination (SSGI)").show(ui, |ui| {
        changed |= draw_ssgi(ui, &mut settings.ssgi);
    });
    egui::CollapsingHeader::new("Reflections (SSR)").show(ui, |ui| {
        changed |= draw_ssr(ui, &mut settings.ssr);
    });
    egui::CollapsingHeader::new("Subsurface scattering (SSSS)").show(ui, |ui| {
        changed |= ui
            .checkbox(&mut settings.ssss_enabled, "Enable SSSS")
            .changed();
        ui.weak("Also requires a material with a subsurface profile and its SSS feature enabled.");
    });
    changed
}

/// Match the runtime setter: regenerate only the active prefix on a deliberate
/// sample-count change, preserving inactive authored kernel lanes.
pub fn set_ssao_samples(ssao: &mut SsaoDocument, count: u32) {
    let count = count.clamp(1, 64);
    if count == ssao.sample_count {
        return;
    }
    for (slot, sample) in ssao
        .samples
        .iter_mut()
        .zip(myth::resources::ssao::generate_ssao_kernel(count))
    {
        *slot = sample.to_array();
    }
    ssao.sample_count = count;
}

pub fn set_ssgi_quality(settings: &mut SsgiDocument, quality: SsgiQualityDocument) {
    if quality == settings.quality {
        return;
    }
    if quality == SsgiQualityDocument::Custom {
        settings.quality = quality;
        return;
    }
    let mut scene = Scene::new();
    scene.ssgi.set_quality(quality.into());
    let mut preset = SceneSettingsDocument::capture(&scene, |_| unreachable!())
        .expect("valid SSGI preset")
        .ssgi;
    preset.enabled = settings.enabled;
    *settings = preset;
}

pub fn set_ssr_quality(settings: &mut SsrDocument, quality: SsrQualityDocument) {
    if quality == settings.quality {
        return;
    }
    if quality == SsrQualityDocument::Custom {
        settings.quality = quality;
        return;
    }
    let mut scene = Scene::new();
    scene.ssr.set_quality(quality.into());
    let mut preset = SceneSettingsDocument::capture(&scene, |_| unreachable!())
        .expect("valid SSR preset")
        .ssr;
    preset.enabled = settings.enabled;
    *settings = preset;
}

fn draw_ssgi(ui: &mut Ui, s: &mut SsgiDocument) -> bool {
    ui.weak("Requires High Fidelity and a camera without multisampling (None, FXAA or TAA).");
    let mut changed = ui.checkbox(&mut s.enabled, "Enable SSGI").changed();
    let mut quality = s.quality;
    egui::ComboBox::from_id_salt("ssgi-quality")
        .selected_text(format!("{quality:?}"))
        .show_ui(ui, |ui| {
            for (value, label) in [
                (SsgiQualityDocument::Low, "Low"),
                (SsgiQualityDocument::Medium, "Medium"),
                (SsgiQualityDocument::High, "High"),
                (SsgiQualityDocument::Ultra, "Ultra"),
                (SsgiQualityDocument::Custom, "Custom"),
            ] {
                ui.selectable_value(&mut quality, value, label);
            }
        });
    if quality != s.quality {
        set_ssgi_quality(s, quality);
        changed = true;
    }
    let mut tuned = number(ui, "Intensity", &mut s.ray_params[0], 0.05, 0.0..=100.0);
    tuned |= number(
        ui,
        "Max ray distance",
        &mut s.ray_params[1],
        0.1,
        0.1..=1.0e6,
    );
    tuned |= number(ui, "Thickness", &mut s.ray_params[2], 0.01, 0.001..=100.0);
    tuned |= number(ui, "Ray stride", &mut s.ray_params[3], 0.01, 0.001..=100.0);
    tuned |= number(
        ui,
        "Environment fallback",
        &mut s.lighting_params[0],
        0.01,
        0.0..=1.0,
    );
    tuned |= integer(ui, "Max ray steps", &mut s.max_steps, 4..=64);
    tuned |= flag(ui, "Checkerboard tracing", &mut s.checkerboard_enabled);
    egui::CollapsingHeader::new("SSGI temporal filtering").show(ui, |ui| {
        tuned |= number(
            ui,
            "History alpha",
            &mut s.reprojection_params[0],
            0.01,
            0.01..=1.0,
        );
        tuned |= number(ui, "Clamp gamma", &mut s.clamp_gamma, 0.01, 0.0..=8.0);
        tuned |= number(
            ui,
            "Firefly luminance limit",
            &mut s.firefly_luma_limit,
            0.5,
            0.0..=1.0e6,
        );
        tuned |= integer(ui, "Denoise passes", &mut s.atrous_passes, 1..=4);
        tuned |= flag(
            ui,
            "Thickness heuristic",
            &mut s.thickness_heuristic_enabled,
        );
    });
    if tuned {
        s.quality = SsgiQualityDocument::Custom;
    }
    changed || tuned
}

fn draw_ssr(ui: &mut Ui, s: &mut SsrDocument) -> bool {
    ui.weak("Requires High Fidelity and a camera without multisampling (None, FXAA or TAA).");
    let mut changed = ui.checkbox(&mut s.enabled, "Enable SSR").changed();
    let mut quality = s.quality;
    egui::ComboBox::from_id_salt("ssr-quality")
        .selected_text(format!("{quality:?}"))
        .show_ui(ui, |ui| {
            for (value, label) in [
                (SsrQualityDocument::Low, "Low"),
                (SsrQualityDocument::Medium, "Medium"),
                (SsrQualityDocument::High, "High"),
                (SsrQualityDocument::Ultra, "Ultra"),
                (SsrQualityDocument::Custom, "Custom"),
            ] {
                ui.selectable_value(&mut quality, value, label);
            }
        });
    if quality != s.quality {
        set_ssr_quality(s, quality);
        changed = true;
    }
    let mut tuned = number(ui, "Intensity", &mut s.ray_params[0], 0.05, 0.0..=100.0);
    tuned |= number(
        ui,
        "Max ray distance",
        &mut s.ray_params[1],
        0.1,
        0.1..=1.0e6,
    );
    tuned |= number(ui, "Thickness", &mut s.ray_params[2], 0.01, 0.001..=100.0);
    tuned |= number(
        ui,
        "Trace start bias",
        &mut s.ray_params[3],
        0.001,
        0.001..=10.0,
    );
    tuned |= number(
        ui,
        "Roughness cutoff",
        &mut s.shading_params[0],
        0.01,
        0.05..=1.0,
    );
    tuned |= integer(ui, "Max ray steps", &mut s.max_steps, 1..=256);
    tuned |= flag(ui, "Half resolution", &mut s.half_resolution_enabled);
    egui::CollapsingHeader::new("SSR temporal filtering").show(ui, |ui| {
        tuned |= number(
            ui,
            "History alpha",
            &mut s.reprojection_params[0],
            0.01,
            0.01..=1.0,
        );
        tuned |= number(
            ui,
            "Variance gamma",
            &mut s.variance_gamma,
            0.01,
            0.0..=10.0,
        );
        tuned |= number(
            ui,
            "Firefly luminance limit",
            &mut s.firefly_luma_limit,
            0.5,
            0.0..=1.0e6,
        );
        tuned |= flag(ui, "Spatial filter", &mut s.spatial_filter_enabled);
        tuned |= integer(ui, "Spatial radius", &mut s.spatial_radius, 1..=4);
    });
    ui.weak("Reflective Physical materials must also enable their SSR feature.");
    if tuned {
        s.quality = SsrQualityDocument::Custom;
    }
    changed || tuned
}

#[derive(Clone, Copy)]
enum TexturePurpose {
    Environment,
    Image2D,
    Lut,
}

fn texture_dimension(asset: &AssetDocument) -> Option<wgpu::TextureViewDimension> {
    match asset {
        AssetDocument::Texture(TextureDocument::Lut { .. }) => Some(wgpu::TextureViewDimension::D3),
        AssetDocument::Texture(TextureDocument::Native { settings, .. }) => {
            Some(settings.view_dimension.into())
        }
        AssetDocument::Texture(_) => Some(wgpu::TextureViewDimension::D2),
        _ => None,
    }
}

fn texture_eligible(asset: &AssetDocument, purpose: TexturePurpose) -> bool {
    matches!(
        (purpose, texture_dimension(asset)),
        (
            TexturePurpose::Environment,
            Some(wgpu::TextureViewDimension::D2 | wgpu::TextureViewDimension::Cube)
        ) | (TexturePurpose::Lut, Some(wgpu::TextureViewDimension::D3))
            | (
                TexturePurpose::Image2D,
                Some(wgpu::TextureViewDimension::D2)
            )
    )
}

fn texture_name<'a>(id: &'a str, assets: &'a BTreeMap<String, AssetDocument>) -> &'a str {
    match assets.get(id) {
        Some(AssetDocument::Texture(
            TextureDocument::Image { uri, .. }
            | TextureDocument::Hdr { uri }
            | TextureDocument::Lut { uri }
            | TextureDocument::Gltf { uri, .. }
            | TextureDocument::Native { uri, .. },
        )) => uri.rsplit(['/', '\\']).next().unwrap_or(uri),
        _ => id,
    }
}

fn environment_card(
    ui: &mut Ui,
    label: &str,
    id: Option<&str>,
    assets: &BTreeMap<String, AssetDocument>,
    metadata: &BTreeMap<String, serde_json::Value>,
    target: EnvironmentImportTarget,
    actions: &mut Vec<EnvironmentAction>,
) {
    ui.push_id(label, |ui| {
        ui.group(|ui| {
            ui.strong(label);
            if let Some(id) = id {
                if let Some(binding) = crate::assets::library::environment::binding(metadata, id) {
                    display_name::label(ui, &binding.name).on_hover_text(id);
                    ui.weak(if binding.origin.is_some() {
                        "Project asset · from local library"
                    } else {
                        "Project asset"
                    });
                } else {
                    display_name::label(ui, texture_name(id, assets)).on_hover_text(id);
                    ui.weak("Scene resource · existing binding");
                    if ui.button("Save environment to library...").clicked() {
                        actions.push(EnvironmentAction::SaveToLibrary(id.into()));
                    }
                }
                if !assets.contains_key(id) {
                    ui.colored_label(egui::Color32::YELLOW, "Resource is missing");
                }
            } else {
                ui.weak("No environment selected");
            }
            ui.horizontal_wrapped(|ui| {
                if ui.button("Choose environment...").clicked() {
                    actions.push(EnvironmentAction::Choose(target));
                }
                if ui.button("Import environment...").clicked() {
                    actions.push(EnvironmentAction::ImportHdr(target));
                }
                if let Some(id) = id
                    && ui.button("Locate").clicked()
                {
                    actions.push(EnvironmentAction::Locate(id.into()));
                }
            });
        });
    });
}

fn texture_choice(
    ui: &mut Ui,
    label: &str,
    value: &mut Option<String>,
    assets: &BTreeMap<String, AssetDocument>,
    purpose: TexturePurpose,
    optional: bool,
) -> bool {
    ui.label(label);
    let previous = value.clone();
    let selected = value
        .as_deref()
        .map_or("None", |id| texture_name(id, assets))
        .to_owned();
    display_name::combo_box(ui, label, &selected, |ui| {
        if optional {
            ui.selectable_value(value, None, "None");
        }
        for (id, asset) in assets {
            if texture_eligible(asset, purpose) {
                display_name::selectable_value(
                    ui,
                    value,
                    Some(id.clone()),
                    id,
                    texture_name(id, assets),
                )
                .on_hover_text(id);
            }
        }
    });
    previous != *value
}

fn resolution(ui: &mut Ui, label: &str, value: &mut u32, choices: &[u32]) -> bool {
    let before = *value;
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        egui::ComboBox::from_id_salt(label)
            .selected_text(value.to_string())
            .show_ui(ui, |ui| {
                for &choice in choices {
                    ui.selectable_value(value, choice, choice.to_string());
                }
            });
    });
    before != *value
}

fn number(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    speed: f64,
    range: RangeInclusive<f32>,
) -> bool {
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .range(range)
                .speed(speed)
                .clamp_existing_to_range(false)
                .max_decimals(7),
        )
        .changed()
    })
    .inner
}

fn integer(ui: &mut Ui, label: &str, value: &mut u32, range: RangeInclusive<u32>) -> bool {
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .range(range)
                .speed(1)
                .clamp_existing_to_range(false),
        )
        .changed()
    })
    .inner
}

fn degrees(ui: &mut Ui, label: &str, radians: &mut f32, range: RangeInclusive<f32>) -> bool {
    let mut value = radians.to_degrees();
    if number(ui, &format!("{label} (degrees)"), &mut value, 0.5, range) {
        *radians = value.to_radians();
        true
    } else {
        false
    }
}

fn vector3(
    ui: &mut Ui,
    label: &str,
    value: &mut [f32; 3],
    speed: f64,
    range: RangeInclusive<f32>,
) -> bool {
    ui.label(label);
    ui.horizontal_wrapped(|ui| {
        let mut changed = false;
        for (axis, channel) in ["X", "Y", "Z"].into_iter().zip(value) {
            changed |= ui
                .add(
                    egui::DragValue::new(channel)
                        .prefix(format!("{axis} "))
                        .range(range.clone())
                        .speed(speed)
                        .clamp_existing_to_range(false)
                        .max_decimals(7),
                )
                .changed();
        }
        changed
    })
    .inner
}

fn direction(ui: &mut Ui, label: &str, value: &mut [f32; 3]) -> bool {
    let mut draft = *value;
    if vector3(ui, label, &mut draft, 0.01, -1.0..=1.0) {
        if let Some(normalized) = glam::Vec3::from_array(draft).try_normalize() {
            *value = normalized.to_array();
            return true;
        }
        ui.weak("Direction must be nonzero; the previous direction is retained.");
    }
    false
}

fn color3(ui: &mut Ui, label: &str, value: &mut [f32; 3]) -> bool {
    let mut rgba = [value[0], value[1], value[2], 1.0];
    let changed = color_popup(ui, label, &mut rgba, false);
    if changed {
        *value = [rgba[0], rgba[1], rgba[2]];
    }
    changed
}

fn color4(ui: &mut Ui, label: &str, value: &mut [f32; 4]) -> bool {
    color_popup(ui, label, value, true)
}

#[derive(Clone)]
struct ColorDraft {
    source: [u32; 4],
    hsva: egui::ecolor::Hsva,
}

impl ColorDraft {
    fn new(value: [f32; 4]) -> Self {
        let preview = value.map(|channel| channel.clamp(0.0, 1.0));
        Self {
            source: value.map(f32::to_bits),
            hsva: egui::ecolor::Hsva::from_rgba_unmultiplied(
                preview[0], preview[1], preview[2], preview[3],
            ),
        }
    }
}

/// egui's picker can report changed on an idle HSV/gamma roundtrip and clamps
/// HDR inputs when opened. Keep its draft separate; only explicit Apply writes
/// authoring data. The numeric HDR fields remain independent of this LDR picker.
fn color_popup(ui: &mut Ui, label: &str, value: &mut [f32; 4], alpha: bool) -> bool {
    let source = *value;
    let id = ui.make_persistent_id(("render-color-draft", label));
    let mut draft = ui
        .data(|data| data.get_temp::<ColorDraft>(id))
        .unwrap_or_else(|| ColorDraft::new(source));
    if draft.source != source.map(f32::to_bits) {
        draft = ColorDraft::new(source);
    }
    let swatch: egui::Color32 = ColorDraft::new(source).hsva.into();
    let button = ui
        .horizontal_wrapped(|ui| {
            ui.label(label);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(22.0, 18.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(3), swatch);
            ui.painter().rect_stroke(
                rect,
                egui::CornerRadius::same(3),
                ui.visuals().widgets.noninteractive.bg_stroke,
                egui::StrokeKind::Inside,
            );
            ui.button("Edit color")
        })
        .inner;
    if button.clicked() {
        // Opening another object's swatch also discards a same-colored object's
        // unfinished picker draft, even when its persistent field ID is shared.
        draft = ColorDraft::new(source);
    }
    let mut changed = false;
    egui::Popup::menu(&button)
        .id(id.with("popup"))
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.label(label);
            if source.iter().any(|channel| !(0.0..=1.0).contains(channel)) {
                ui.weak(
                "The stored HDR color is preserved. Applying this picker chooses a color in 0..1.",
            );
            }
            let mode = if alpha {
                egui::color_picker::Alpha::OnlyBlend
            } else {
                egui::color_picker::Alpha::Opaque
            };
            let _ = egui::color_picker::color_picker_hsva_2d(ui, &mut draft.hsva, mode);
            ui.horizontal(|ui| {
                if ui.button("Black").clicked() {
                    draft.hsva = egui::Color32::BLACK.into();
                }
                if ui.button("White").clicked() {
                    draft.hsva = egui::Color32::WHITE.into();
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Apply color").clicked() {
                    let next = draft.hsva.to_rgba_unmultiplied();
                    changed = source.map(f32::to_bits) != next.map(f32::to_bits);
                    if changed {
                        *value = next;
                    }
                    draft = ColorDraft::new(*value);
                    ui.close();
                }
                if ui.button("Cancel").clicked() {
                    draft = ColorDraft::new(source);
                    ui.close();
                }
            });
        });
    ui.data_mut(|data| data.insert_temp(id, draft));
    changed
}

fn flag(ui: &mut Ui, label: &str, value: &mut u32) -> bool {
    let mut draft = *value != 0;
    if ui.checkbox(&mut draft, label).changed() {
        *value = u32::from(draft);
        true
    } else {
        false
    }
}
