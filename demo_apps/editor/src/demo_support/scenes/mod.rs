//! Editable examples built with the very same rigs as the showcase viewers.
//!
//! Assets retain their external source paths. Camera, light, material, skinning,
//! animation startup, environment and post-processing become ordinary scene
//! document data. Dynamic examples use shared, registered showcase behaviors.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use myth::prelude::{NodeHandle, Scene};
use myth_scene_io::{AssetDocument, LoadedScene, Result, SceneDocument, TextureDocument};
use showcase::{orrery, portrait};

pub mod grove;
pub mod lantern;
pub mod lumen;
pub mod prism;

/// Fixed desktop presets exposed as separate, fully editable new scenes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShowcasePreset {
    PortraitCinematic,
    PortraitStudio,
    PortraitDaylight,
    OrreryCinematic,
    OrreryStudio,
    OrreryDaylight,
    PrismDay,
    PrismDusk,
    LanternNight,
    LanternDawn,
    GroveAwaken,
    GroveFormed,
    GrovePoints,
    LumenTide,
    LumenAfterglow,
    LumenUnlit,
    LumenNoBloom,
}

impl ShowcasePreset {
    pub const ALL: [Self; 17] = [
        Self::PortraitCinematic,
        Self::PortraitStudio,
        Self::PortraitDaylight,
        Self::OrreryCinematic,
        Self::OrreryStudio,
        Self::OrreryDaylight,
        Self::PrismDay,
        Self::PrismDusk,
        Self::LanternNight,
        Self::LanternDawn,
        Self::GroveAwaken,
        Self::GroveFormed,
        Self::GrovePoints,
        Self::LumenTide,
        Self::LumenAfterglow,
        Self::LumenUnlit,
        Self::LumenNoBloom,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PortraitCinematic => "Portrait / Cinematic",
            Self::PortraitStudio => "Portrait / Studio",
            Self::PortraitDaylight => "Portrait / Daylight",
            Self::OrreryCinematic => "Myth Orrery / Cinematic",
            Self::OrreryStudio => "Myth Orrery / Studio",
            Self::OrreryDaylight => "Myth Orrery / Daylight",
            Self::PrismDay => "Prism Folio / Day",
            Self::PrismDusk => "Prism Folio / Dusk",
            Self::LanternNight => "Lantern Court / Night",
            Self::LanternDawn => "Lantern Court / Dawn",
            Self::GroveAwaken => "Memory Grove / Awaken",
            Self::GroveFormed => "Memory Grove / Formed",
            Self::GrovePoints => "Memory Grove / Points",
            Self::LumenTide => "Lumen Tides / Tide",
            Self::LumenAfterglow => "Lumen Tides / Afterglow",
            Self::LumenUnlit => "Lumen Tides / Local lights off",
            Self::LumenNoBloom => "Lumen Tides / Bloom off",
        }
    }

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::PortraitCinematic => "portrait-cinematic",
            Self::PortraitStudio => "portrait-studio",
            Self::PortraitDaylight => "portrait-daylight",
            Self::OrreryCinematic => "orrery-cinematic",
            Self::OrreryStudio => "orrery-studio",
            Self::OrreryDaylight => "orrery-daylight",
            Self::PrismDay => "prism-day",
            Self::PrismDusk => "prism-dusk",
            Self::LanternNight => "lantern-night",
            Self::LanternDawn => "lantern-dawn",
            Self::GroveAwaken => "grove-awaken",
            Self::GroveFormed => "grove-formed",
            Self::GrovePoints => "grove-points",
            Self::LumenTide => "lumen-tide",
            Self::LumenAfterglow => "lumen-afterglow",
            Self::LumenUnlit => "lumen-unlit",
            Self::LumenNoBloom => "lumen-no-bloom",
        }
    }
}

/// Built-in examples are ordinary projects with separate scene variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShowcaseProject {
    Portrait,
    Orrery,
    Prism,
    Lantern,
    Grove,
    Lumen,
}

impl ShowcaseProject {
    pub const ALL: [Self; 6] = [
        Self::Portrait,
        Self::Orrery,
        Self::Prism,
        Self::Lantern,
        Self::Grove,
        Self::Lumen,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Portrait => "Portrait",
            Self::Orrery => "Myth Orrery",
            Self::Prism => "Prism Folio",
            Self::Lantern => "Lantern Court",
            Self::Grove => "Memory Grove",
            Self::Lumen => "Lumen Tides",
        }
    }

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Portrait => "portrait",
            Self::Orrery => "orrery",
            Self::Prism => "prism",
            Self::Lantern => "lantern",
            Self::Grove => "grove",
            Self::Lumen => "lumen",
        }
    }

    #[must_use]
    pub const fn presets(self) -> &'static [ShowcasePreset] {
        use ShowcasePreset::{
            GroveAwaken, GroveFormed, GrovePoints, LanternDawn, LanternNight, LumenAfterglow,
            LumenNoBloom, LumenTide, LumenUnlit, OrreryCinematic, OrreryDaylight, OrreryStudio,
            PortraitCinematic, PortraitDaylight, PortraitStudio, PrismDay, PrismDusk,
        };
        match self {
            Self::Portrait => &[PortraitCinematic, PortraitStudio, PortraitDaylight],
            Self::Orrery => &[OrreryCinematic, OrreryStudio, OrreryDaylight],
            Self::Prism => &[PrismDay, PrismDusk],
            Self::Lantern => &[LanternNight, LanternDawn],
            Self::Grove => &[GroveAwaken, GroveFormed, GrovePoints],
            Self::Lumen => &[LumenTide, LumenAfterglow, LumenUnlit, LumenNoBloom],
        }
    }
}

/// The checkout's normal showcase asset root. Callers can select another
/// directory containing the same files, without changing the working directory.
#[must_use]
pub fn bundled_asset_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assets")
}

/// Build an isolated, unsaved document with absolute external resource paths.
/// File save rebases those paths using the regular editor/scene IO workflow.
pub async fn build(asset_root: &Path, preset: ShowcasePreset) -> Result<SceneDocument> {
    let asset_root = std::path::absolute(asset_root)?;
    let mut document = build_preset(&asset_root, preset).await?;
    document.editor_metadata.insert(
        "myth.editor.showcase.v1".into(),
        serde_json::json!({"preset": preset.slug()}),
    );
    add_viewer_controls(&mut document, preset)?;
    Ok(document)
}

// Finish constructing the selected future before polling it, so the dispatcher's
// construction stack does not remain beneath the async scene-loading stack.
fn build_preset(
    asset_root: &Path,
    preset: ShowcasePreset,
) -> Pin<Box<dyn Future<Output = Result<SceneDocument>> + Send + '_>> {
    match preset {
        ShowcasePreset::PortraitCinematic => Box::pin(build_portrait(
            asset_root,
            portrait::VisualPreset::Cinematic,
        )),
        ShowcasePreset::PortraitStudio => {
            Box::pin(build_portrait(asset_root, portrait::VisualPreset::Studio))
        }
        ShowcasePreset::PortraitDaylight => {
            Box::pin(build_portrait(asset_root, portrait::VisualPreset::Daylight))
        }
        ShowcasePreset::OrreryCinematic => {
            Box::pin(build_orrery(asset_root, orrery::VisualPreset::Cinematic))
        }
        ShowcasePreset::OrreryStudio => {
            Box::pin(build_orrery(asset_root, orrery::VisualPreset::Studio))
        }
        ShowcasePreset::OrreryDaylight => {
            Box::pin(build_orrery(asset_root, orrery::VisualPreset::Daylight))
        }
        ShowcasePreset::PrismDay => {
            Box::pin(prism::build(asset_root, showcase::prism::VisualPreset::Day))
        }
        ShowcasePreset::PrismDusk => Box::pin(prism::build(
            asset_root,
            showcase::prism::VisualPreset::Dusk,
        )),
        ShowcasePreset::LanternNight => Box::pin(lantern::build(
            asset_root,
            showcase::lantern::VisualPreset::Night,
        )),
        ShowcasePreset::LanternDawn => Box::pin(lantern::build(
            asset_root,
            showcase::lantern::VisualPreset::Dawn,
        )),
        ShowcasePreset::GroveAwaken | ShowcasePreset::GroveFormed | ShowcasePreset::GrovePoints => {
            Box::pin(async move {
                let mut document = grove::build(asset_root).await?;
                if preset != ShowcasePreset::GroveAwaken {
                    grove::configure(
                        &mut document,
                        &showcase::editor_support::grove::GroveParams {
                            reveal: false,
                            points: preset == ShowcasePreset::GrovePoints,
                            ..Default::default()
                        },
                    )?;
                }
                Ok(document)
            })
        }
        ShowcasePreset::LumenTide => Box::pin(lumen::build(
            asset_root,
            showcase::lumen::VisualPreset::Tide,
            true,
            true,
        )),
        ShowcasePreset::LumenAfterglow => Box::pin(lumen::build(
            asset_root,
            showcase::lumen::VisualPreset::Afterglow,
            true,
            true,
        )),
        ShowcasePreset::LumenUnlit => Box::pin(lumen::build(
            asset_root,
            showcase::lumen::VisualPreset::Tide,
            false,
            true,
        )),
        ShowcasePreset::LumenNoBloom => Box::pin(lumen::build(
            asset_root,
            showcase::lumen::VisualPreset::Tide,
            true,
            false,
        )),
    }
}

/// Viewer interaction is authored using the same standard behavior that a user
/// can add to any camera. The low-level rig builders stay useful for render
/// comparisons; public editor templates include the complete playback controls.
fn add_viewer_controls(document: &mut SceneDocument, preset: ShowcasePreset) -> Result<()> {
    if matches!(
        preset,
        ShowcasePreset::LumenTide
            | ShowcasePreset::LumenAfterglow
            | ShowcasePreset::LumenUnlit
            | ShowcasePreset::LumenNoBloom
    ) {
        let source = document
            .nodes
            .iter()
            .find(|node| node.id == "showcase/camera")
            .ok_or_else(|| myth_scene_io::SceneIoError::Invalid("Lumen camera missing".into()))?
            .clone();
        for (dock, label) in [(1, "Aisle"), (2, "Upper gallery")] {
            let mut camera = source.clone();
            camera.id = format!("showcase/camera/dock/{dock}");
            camera.name = Some(format!("Lumen Tides / {label} camera"));
            camera.children.clear();
            let (position, target) = showcase::lumen::camera_dock(dock);
            let mut transform = myth::prelude::Transform::new();
            transform.position = position;
            transform.look_at(target, myth::prelude::Vec3::Y);
            camera.transform = myth_scene_io::TransformDocument::from_runtime(&transform)?;
            let runtime = camera.camera.as_ref().expect("source is a camera");
            let mut runtime = runtime.to_runtime()?;
            showcase::lumen::fit_depth_range(
                &mut runtime,
                position,
                (target - position).normalize(),
            );
            camera.camera = Some(myth_scene_io::CameraDocument::from_runtime(&runtime)?);
            document.roots.push(camera.id.clone());
            document.nodes.push(camera);
        }
    }
    let cameras: Vec<_> = document
        .nodes
        .iter()
        .filter(|node| node.camera.is_some() && node.id.starts_with("showcase/camera"))
        .map(|node| node.id.clone())
        .collect();
    for camera in cameras {
        let mut behavior = myth_scene_io::create_orbit_camera_behavior(document, &camera, None)?;
        behavior.id = format!("{camera}/orbit");
        let mut params = myth_scene_io::OrbitCameraParams::default();
        let target = match preset {
            ShowcasePreset::PortraitCinematic
            | ShowcasePreset::PortraitStudio
            | ShowcasePreset::PortraitDaylight => {
                params.min_distance = 0.1;
                params.max_distance = 20.0;
                params.min_polar_degrees = 54.0;
                params.max_polar_degrees = 126.0;
                portrait::CAMERA_TARGET
            }
            ShowcasePreset::OrreryCinematic
            | ShowcasePreset::OrreryStudio
            | ShowcasePreset::OrreryDaylight => {
                params.min_distance = 6.5;
                params.max_distance = 24.0;
                params.min_polar_degrees = 0.25_f32.to_degrees();
                params.max_polar_degrees = (std::f32::consts::FRAC_PI_2 + 0.15).to_degrees();
                params.pan_speed = 0.5;
                orrery::CAMERA_TARGET
            }
            ShowcasePreset::PrismDay | ShowcasePreset::PrismDusk => {
                let detail = camera.ends_with("/detail");
                params.min_distance = if detail { 5.5 } else { 9.0 };
                params.max_distance = if detail { 10.0 } else { 19.0 };
                params.min_polar_degrees = 0.12_f32.to_degrees();
                params.max_polar_degrees = 1.55_f32.to_degrees();
                params.limit_azimuth = true;
                params.min_azimuth_degrees = (-1.2_f32).to_degrees();
                params.max_azimuth_degrees = 1.2_f32.to_degrees();
                params.enable_pan = false;
                params.rotate_speed = 0.08;
                if detail {
                    showcase::prism::DETAIL_TARGET
                } else {
                    showcase::prism::CAMERA_TARGET
                }
            }
            ShowcasePreset::LanternNight | ShowcasePreset::LanternDawn => {
                let dock = if camera.ends_with("/1") {
                    1
                } else if camera.ends_with("/2") {
                    2
                } else {
                    0
                };
                params.min_distance = if dock == 0 { 13.0 } else { 8.0 };
                params.max_distance = 28.0;
                params.min_polar_degrees = 0.20_f32.to_degrees();
                params.max_polar_degrees = 1.53_f32.to_degrees();
                params.limit_azimuth = true;
                params.min_azimuth_degrees = (-0.22_f32).to_degrees();
                params.max_azimuth_degrees = 1.48_f32.to_degrees();
                params.enable_pan = false;
                params.rotate_speed = 0.08;
                showcase::lantern::camera_dock(dock).1
            }
            ShowcasePreset::GroveAwaken
            | ShowcasePreset::GroveFormed
            | ShowcasePreset::GrovePoints => {
                params.min_distance = 8.0;
                params.max_distance = 23.0;
                params.min_polar_degrees = 0.15_f32.to_degrees();
                params.max_polar_degrees = 1.53_f32.to_degrees();
                params.limit_azimuth = true;
                params.min_azimuth_degrees = (-1.3_f32).to_degrees();
                params.max_azimuth_degrees = 1.3_f32.to_degrees();
                params.enable_pan = false;
                params.rotate_speed = 0.10;
                showcase::grove::CAMERA_TARGET
            }
            ShowcasePreset::LumenTide
            | ShowcasePreset::LumenAfterglow
            | ShowcasePreset::LumenUnlit
            | ShowcasePreset::LumenNoBloom => {
                let dock = if camera.ends_with("/1") {
                    1
                } else if camera.ends_with("/2") {
                    2
                } else {
                    0
                };
                params.min_distance = 8.0;
                params.max_distance = 36.0;
                params.min_polar_degrees = 0.15_f32.to_degrees();
                params.max_polar_degrees = 1.48_f32.to_degrees();
                params.enable_pan = false;
                params.rotate_speed = 0.08;
                showcase::lumen::camera_dock(dock).1
            }
        };
        params.target = target.to_array();
        params.validate()?;
        behavior.params = serde_json::to_value(params)?;
        document.behaviors.push(behavior);
    }
    document.validate()
}

pub(super) fn uri(root: &Path, relative: &str) -> String {
    root.join(relative).to_string_lossy().replace('\\', "/")
}

pub(super) async fn import_model(root: &Path, relative: &str) -> Result<SceneDocument> {
    let mut document = SceneDocument::new();
    document
        .import_gltf(uri(root, relative), root, "showcase/model")
        .await?;
    Ok(document)
}

pub(super) async fn load_source(
    mut document: SceneDocument,
    root: &Path,
    model: &str,
) -> Result<LoadedScene> {
    let mut loaded = crate::scene::workflow::instantiate_document(&document, root).await?;
    crate::scene::workflow::resolve_inspector_assets(&mut document, &mut loaded)?;
    crate::assets::reimport::record_import(
        &mut document,
        "showcase/model",
        &root.join(model),
        root,
    )?;
    loaded.bindings.editor_metadata = document.editor_metadata;
    Ok(loaded)
}

pub(super) fn name_rig(loaded: &mut LoadedScene, camera: NodeHandle, lights: [NodeHandle; 3]) {
    loaded
        .bindings
        .nodes
        .insert("showcase/camera".into(), camera);
    for (handle, suffix) in lights.into_iter().zip(["key", "fill", "rim"]) {
        loaded
            .bindings
            .nodes
            .insert(format!("showcase/light/{suffix}"), handle);
        loaded.scene.set_name(handle, &format!("{suffix} light"));
    }
}

pub(super) fn enable_startup(loaded: &mut LoadedScene, action: Option<&str>) {
    if let Some(player) = loaded.bindings.animation.players.get_mut("showcase/model") {
        player.enabled = true;
        for (name, state) in &mut player.actions {
            state.enabled = action == Some(name.as_str());
            state.paused = false;
            state.start_time = 0.0;
        }
    }
}

pub async fn build_portrait(
    asset_root: &Path,
    preset: portrait::VisualPreset,
) -> Result<SceneDocument> {
    let root = std::path::absolute(asset_root)?;
    let mut document = import_model(&root, portrait::MODEL_FILE).await?;
    let mut config = portrait::build_presets(false)[&preset].clone();
    if let Some(filename) = config.hdr_filename {
        document.assets.insert(
            "showcase/environment".into(),
            AssetDocument::Texture(TextureDocument::Hdr {
                uri: uri(&root, &format!("envs/{filename}")),
            }),
        );
    }
    if let Some(filename) = config.lut_filename {
        document.assets.insert(
            "showcase/lut".into(),
            AssetDocument::Texture(TextureDocument::Lut {
                uri: uri(&root, &format!("luts/{filename}")),
            }),
        );
    }
    let mut loaded = load_source(document, &root, portrait::MODEL_FILE).await?;
    config.hdr_handle = loaded
        .bindings
        .assets
        .textures
        .get("showcase/environment")
        .copied();
    config.lut_handle = loaded.bindings.assets.textures.get("showcase/lut").copied();
    let rig = portrait::PortraitRig::new(&mut loaded.scene, 1280.0 / 720.0, false);
    rig.apply(&mut loaded.scene, &config);
    name_rig(&mut loaded, rig.camera, rig.lights);
    let profile = portrait::apply_skin_material(&loaded.scene, &loaded.assets)
        .map_err(myth_scene_io::SceneIoError::Invalid)?;
    let profile_data = loaded
        .assets
        .sss_registry
        .read()
        .get(profile)
        .ok_or_else(|| {
            myth_scene_io::SceneIoError::Asset("Portrait skin profile disappeared".into())
        })?;
    loaded
        .bindings
        .assets
        .sss_profiles
        .insert("showcase/skin".into(), profile);
    loaded.bindings.asset_documents.insert(
        "showcase/skin".into(),
        AssetDocument::SssProfile(myth_scene_io::SssProfileDocument::from_runtime(
            profile_data,
        )?),
    );
    let model = loaded.bindings.nodes["showcase/model"];
    let action = portrait::play_animation(&mut loaded.scene, model);
    enable_startup(&mut loaded, action.as_deref());
    mark_preset(
        &mut loaded,
        match preset {
            portrait::VisualPreset::Cinematic => ShowcasePreset::PortraitCinematic,
            portrait::VisualPreset::Studio => ShowcasePreset::PortraitStudio,
            portrait::VisualPreset::Daylight => ShowcasePreset::PortraitDaylight,
        },
    );
    loaded.scene.prepare_render();
    loaded.snapshot()
}

pub async fn build_orrery(
    asset_root: &Path,
    preset: orrery::VisualPreset,
) -> Result<SceneDocument> {
    let root = std::path::absolute(asset_root)?;
    let mut document = import_model(&root, orrery::MODEL_FILE).await?;
    document.assets.insert(
        "showcase/environment".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: uri(&root, orrery::ENV_FILE),
        }),
    );
    let mut loaded = load_source(document, &root, orrery::MODEL_FILE).await?;
    let environment = loaded.bindings.assets.textures["showcase/environment"];
    let rig = orrery::OrreryRig::new(&mut loaded.scene, environment, 1280.0 / 720.0, false);
    rig.apply(&mut loaded.scene, preset, false);
    name_rig(&mut loaded, rig.camera, rig.lights);
    loaded.scene.set_name(rig.camera, "Myth Orrery camera");
    let model = loaded.bindings.nodes["showcase/model"];
    let action = orrery::play_animation(&mut loaded.scene, model);
    enable_startup(&mut loaded, action.as_deref());
    mark_preset(
        &mut loaded,
        match preset {
            orrery::VisualPreset::Cinematic => ShowcasePreset::OrreryCinematic,
            orrery::VisualPreset::Studio => ShowcasePreset::OrreryStudio,
            orrery::VisualPreset::Daylight => ShowcasePreset::OrreryDaylight,
        },
    );
    loaded.scene.prepare_render();
    loaded.snapshot()
}

/// Render parity uses the desktop viewer's renderer-level anisotropy. This is
/// deliberately not embedded in SceneDocument, because it belongs to the host.
#[must_use]
pub fn reference_renderer_settings() -> myth::prelude::RendererSettings {
    myth::prelude::RendererSettings {
        anisotropy_clamp: portrait::DESKTOP_ANISOTROPY,
        ..Default::default()
    }
}

fn mark_preset(loaded: &mut LoadedScene, preset: ShowcasePreset) {
    loaded.bindings.editor_metadata.insert(
        "myth.editor.showcase.v1".into(),
        serde_json::json!({ "preset": preset.slug() }),
    );
}

/// Advance imported animation using the engine's ordinary scene update path.
/// No pointer input is injected; authored controllers keep their original view.
pub fn advance_reference(scene: &mut Scene, seconds: f32) {
    scene.update(&myth::resources::Input::default(), seconds);
    scene.prepare_render();
}
