//! Editable examples built with the very same rigs as the showcase viewers.
//!
//! Assets retain their external source paths. Camera, light, material, skinning,
//! animation startup, environment and post-processing become ordinary scene
//! document data; no showcase-specific runtime behavior is required to reopen.

use std::path::{Path, PathBuf};

use myth::prelude::{NodeHandle, Scene};
use myth_scene_io::{AssetDocument, LoadedScene, Result, SceneDocument, TextureDocument};
use showcase::{orrery, portrait};

/// Fixed desktop presets exposed as separate, fully editable new scenes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShowcasePreset {
    PortraitCinematic,
    PortraitStudio,
    PortraitDaylight,
    OrreryCinematic,
    OrreryStudio,
    OrreryDaylight,
}

impl ShowcasePreset {
    pub const ALL: [Self; 6] = [
        Self::PortraitCinematic,
        Self::PortraitStudio,
        Self::PortraitDaylight,
        Self::OrreryCinematic,
        Self::OrreryStudio,
        Self::OrreryDaylight,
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
    match preset {
        ShowcasePreset::PortraitCinematic => {
            build_portrait(&asset_root, portrait::VisualPreset::Cinematic).await
        }
        ShowcasePreset::PortraitStudio => {
            build_portrait(&asset_root, portrait::VisualPreset::Studio).await
        }
        ShowcasePreset::PortraitDaylight => {
            build_portrait(&asset_root, portrait::VisualPreset::Daylight).await
        }
        ShowcasePreset::OrreryCinematic => {
            build_orrery(&asset_root, orrery::VisualPreset::Cinematic).await
        }
        ShowcasePreset::OrreryStudio => {
            build_orrery(&asset_root, orrery::VisualPreset::Studio).await
        }
        ShowcasePreset::OrreryDaylight => {
            build_orrery(&asset_root, orrery::VisualPreset::Daylight).await
        }
    }
}

fn uri(root: &Path, relative: &str) -> String {
    root.join(relative).to_string_lossy().replace('\\', "/")
}

async fn import_model(root: &Path, relative: &str) -> Result<SceneDocument> {
    let mut document = SceneDocument::new();
    document
        .import_gltf(uri(root, relative), root, "showcase/model")
        .await?;
    Ok(document)
}

async fn load_source(mut document: SceneDocument, root: &Path, model: &str) -> Result<LoadedScene> {
    let mut loaded = crate::workflow::instantiate_document(&document, root).await?;
    crate::workflow::resolve_inspector_assets(&mut document, &mut loaded)?;
    crate::reimport::record_import(&mut document, "showcase/model", &root.join(model), root)?;
    loaded.bindings.editor_metadata = document.editor_metadata;
    Ok(loaded)
}

fn name_rig(loaded: &mut LoadedScene, camera: NodeHandle, lights: [NodeHandle; 3]) {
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

fn enable_startup(loaded: &mut LoadedScene, action: Option<&str>) {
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
/// The templates contain authored startup policies, not executable viewer input.
pub fn advance_reference(scene: &mut Scene, seconds: f32) {
    scene.update(&myth::resources::Input::default(), seconds);
    scene.prepare_render();
}
