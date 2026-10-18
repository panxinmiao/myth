//! Example-owned graphics controls. Settings affect the live scene, never the
//! source map. Native frame rate uses wall-clock intervals between updates;
//! simulation dt and reciprocal GPU time are deliberately not FPS sources.
use std::{
    any::Any,
    collections::VecDeque,
    path::PathBuf,
    time::{Duration, Instant},
};

use myth::prelude::*;
use myth_egui::{UiPass, UiPassNode, egui};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aa {
    None,
    Fxaa,
    Taa,
    TaaFxaa,
    Msaa4,
    Msaa4Fxaa,
}

impl Aa {
    fn supports_ssr_ssgi(self) -> bool {
        !matches!(self, Self::Msaa4 | Self::Msaa4Fxaa)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Off",
            Self::Fxaa => "FXAA",
            Self::Taa => "TAA",
            Self::TaaFxaa => "TAA + FXAA",
            Self::Msaa4 => "MSAA 4x",
            Self::Msaa4Fxaa => "MSAA 4x + FXAA",
        }
    }
    fn mode(self, sharpen: f32) -> myth::AntiAliasingMode {
        let taa = TaaSettings {
            feedback_weight: 0.93,
            sharpen_intensity: sharpen,
        };
        match self {
            Self::None => myth::AntiAliasingMode::None,
            Self::Fxaa => myth::AntiAliasingMode::fxaa(),
            Self::Taa => myth::AntiAliasingMode::TAA(taa),
            Self::TaaFxaa => myth::AntiAliasingMode::TAA_FXAA(taa, FxaaSettings::default()),
            Self::Msaa4 => myth::AntiAliasingMode::MSAA(4),
            Self::Msaa4Fxaa => myth::AntiAliasingMode::MSAA_FXAA(4, FxaaSettings::default()),
        }
    }
    fn from_mode(mode: myth::AntiAliasingMode) -> Self {
        match mode {
            myth::AntiAliasingMode::None => Self::None,
            myth::AntiAliasingMode::FXAA(_) => Self::Fxaa,
            myth::AntiAliasingMode::TAA(_) => Self::Taa,
            myth::AntiAliasingMode::TAA_FXAA(..) => Self::TaaFxaa,
            myth::AntiAliasingMode::MSAA(_) => Self::Msaa4,
            myth::AntiAliasingMode::MSAA_FXAA(..) => Self::Msaa4Fxaa,
        }
    }
    fn parse(value: &str) -> myth::Result<Self> {
        match value {
            "none" | "off" => Ok(Self::None),
            "fxaa" => Ok(Self::Fxaa),
            "taa" => Ok(Self::Taa),
            "taa_fxaa" | "taa-fxaa" => Ok(Self::TaaFxaa),
            "msaa4" => Ok(Self::Msaa4),
            "msaa4_fxaa" | "msaa4-fxaa" => Ok(Self::Msaa4Fxaa),
            _ => Err(myth::Error::General(format!("Unknown AA mode {value}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quality {
    Low,
    Medium,
    High,
    Ultra,
    Custom,
}

impl Quality {
    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
            Self::Custom => "Custom / authored",
        }
    }
    fn parse(value: &str) -> myth::Result<Self> {
        match value {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "ultra" => Ok(Self::Ultra),
            "custom" => Ok(Self::Custom),
            _ => Err(myth::Error::General(format!(
                "Unknown quality preset {value}"
            ))),
        }
    }
}

/// Complete portable settings file (`--graphics file.json`). Unknown keys and
/// unsafe allocation requests are errors rather than silently ignored options.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub schema_version: u32,
    pub quality: Quality,
    pub aa: Aa,
    pub taa_sharpen: f32,
    pub shadows: bool,
    pub shadow_map_size: u32,
    pub ssao: bool,
    pub ssao_samples: u32,
    pub ssr: bool,
    pub ssgi: bool,
    pub bloom: bool,
    pub haze: bool,
    pub vsync: bool,
    pub anisotropy: u16,
}

impl Settings {
    /// HF extraction deliberately excludes SSR and SSGI for multisampled
    /// frames. Keep the visible/configured state honest instead of letting
    /// scene flags request passes the renderer will silently omit.
    fn apply_aa_constraints(&mut self) -> bool {
        if !self.aa.supports_ssr_ssgi() && (self.ssr || self.ssgi) {
            self.ssr = false;
            self.ssgi = false;
            self.quality = Quality::Custom;
            true
        } else {
            false
        }
    }

    pub fn preset(&mut self, quality: Quality) {
        self.quality = quality;
        if quality == Quality::Custom {
            return;
        }
        match quality {
            Quality::Low => {
                self.aa = Aa::Fxaa;
                self.shadows = false;
                self.shadow_map_size = 1024;
                self.ssao = false;
                self.ssao_samples = 16;
                self.ssr = false;
                self.ssgi = false;
                self.bloom = false;
                self.haze = true;
                self.anisotropy = 4;
            }
            Quality::Medium => {
                self.aa = Aa::TaaFxaa;
                self.shadows = true;
                self.shadow_map_size = 1024;
                self.ssao = true;
                self.ssao_samples = 16;
                self.ssr = false;
                self.ssgi = false;
                self.bloom = true;
                self.haze = true;
                self.anisotropy = 8;
            }
            Quality::High => {
                self.aa = Aa::TaaFxaa;
                self.shadows = true;
                self.shadow_map_size = 2048;
                self.ssao = true;
                self.ssao_samples = 32;
                self.ssr = true;
                self.ssgi = false;
                self.bloom = true;
                self.haze = true;
                self.anisotropy = 16;
            }
            Quality::Ultra => {
                self.aa = Aa::TaaFxaa;
                self.shadows = true;
                self.shadow_map_size = 4096;
                self.ssao = true;
                self.ssao_samples = 64;
                self.ssr = true;
                self.ssgi = true;
                self.bloom = true;
                self.haze = true;
                self.anisotropy = 16;
            }
            Quality::Custom => {}
        }
        self.taa_sharpen = 0.2;
    }

    fn validate(&self) -> myth::Result<()> {
        if self.schema_version != 1
            || !self.taa_sharpen.is_finite()
            || !(0.0..=1.0).contains(&self.taa_sharpen)
            || ![512, 1024, 2048, 4096].contains(&self.shadow_map_size)
            || !(1..=64).contains(&self.ssao_samples)
            || ![1, 2, 4, 8, 16].contains(&self.anisotropy)
        {
            return Err(myth::Error::General("Invalid terrain graphics settings: expected schema 1, sharpen 0..1, shadow map 512/1024/2048/4096, SSAO samples 1..64, anisotropy 1/2/4/8/16".into()));
        }
        Ok(())
    }
}

#[derive(Default)]
struct Samples {
    values: VecDeque<f64>,
}
impl Samples {
    fn push(&mut self, seconds: f64, cap: usize) {
        if seconds.is_finite() && seconds > 0.0 {
            self.values.push_back(seconds);
        }
        while self.values.len() > cap {
            self.values.pop_front();
        }
    }
    fn snapshot(&self) -> Value {
        if self.values.is_empty() {
            return json!({"frames":0,"fps":null,"mean_frame_ms":null,"p95_frame_ms":null});
        }
        let sum: f64 = self.values.iter().sum();
        let mut sorted: Vec<_> = self.values.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let p95 = ((sorted.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        json!({"frames":sorted.len(),"fps":sorted.len() as f64/sum,
            "mean_frame_ms":sum*1000.0/sorted.len() as f64,"p95_frame_ms":sorted[p95]*1000.0,
            "sampled_wall_seconds":sum})
    }
}

pub struct Graphics {
    pub settings: Settings,
    pub panel_open: bool,
    ui: Option<UiPass>,
    output: PathBuf,
    export_path: Option<PathBuf>,
    applied: Option<(NodeHandle, Settings)>,
    authored_shadow_lights: Vec<(NodeHandle, bool, Option<myth::scene::ShadowConfig>)>,
    last_observed: Option<Instant>,
    previous_eligible: bool,
    warmup_until: Instant,
    warmup_frames: u32,
    rolling: Samples,
    measurement: Samples,
    measuring: bool,
    measurement_remaining: f64,
    measurement_generation: u64,
    measurement_settings: Option<Settings>,
    excluded_frames: u64,
    last_gpu_frame: Option<u64>,
    gpu_ms: Option<f64>,
    gpu_sample_lag: Option<u64>,
    error: Option<String>,
    player_status: String,
    pending_export: bool,
}

impl Graphics {
    /// Construct after the scene and its cameras have been installed. A missing
    /// window creates the identical settings adapter without a UI or FPS claim.
    pub fn new(
        engine: &mut Engine,
        window: Option<&dyn Window>,
        output: PathBuf,
    ) -> myth::Result<Self> {
        let scene = engine
            .scene_manager
            .active_scene()
            .ok_or_else(|| myth::Error::General("Graphics controls need an active scene".into()))?;
        let camera = scene
            .main_camera_bundle()
            .ok_or_else(|| myth::Error::General("Graphics controls need an active camera".into()))?
            .1;
        let authored_shadow_lights: Vec<_> = scene
            .lights
            .iter()
            .map(|(node, light)| (node, light.cast_shadows, light.shadow.clone()))
            .collect();
        let shadow_map_size = authored_shadow_lights
            .iter()
            .find(|(_, enabled, _)| *enabled)
            .map(|(_, _, config)| config.as_ref().map_or(2048, |v| v.map_size))
            .unwrap_or(2048);
        let mut settings = Settings {
            schema_version: 1,
            quality: Quality::Custom,
            aa: Aa::from_mode(camera.aa_mode),
            taa_sharpen: camera
                .aa_mode
                .taa_settings()
                .map_or(0.2, |s| s.sharpen_intensity),
            shadows: authored_shadow_lights
                .iter()
                .any(|(_, enabled, _)| *enabled),
            shadow_map_size,
            ssao: scene.ssao.enabled,
            ssao_samples: scene.ssao.sample_count(),
            ssr: scene.ssr.enabled,
            ssgi: scene.ssgi.enabled,
            bloom: scene.bloom.enabled,
            haze: true,
            vsync: engine.renderer.settings().vsync,
            anisotropy: engine.renderer.settings().anisotropy_clamp,
        };
        let args: Vec<String> = std::env::args().collect();
        // The settings file supplies a full baseline; individual CLI switches
        // override it, independent of argument ordering.
        let value = |name: &str| -> myth::Result<Option<&str>> {
            match args.iter().position(|arg| arg == name) {
                Some(index) => args
                    .get(index + 1)
                    .map(|s| Some(s.as_str()))
                    .ok_or_else(|| myth::Error::General(format!("Missing value for {name}"))),
                None => Ok(None),
            }
        };
        if let Some(path) = value("--graphics")? {
            settings = serde_json::from_slice(&std::fs::read(path)?).map_err(|e| {
                myth::Error::General(format!("Invalid graphics settings {path}: {e}"))
            })?;
        }
        if let Some(v) = value("--quality")? {
            settings.preset(Quality::parse(v)?);
        }
        if let Some(v) = value("--aa")? {
            settings.aa = Aa::parse(v)?;
            settings.quality = Quality::Custom;
        }
        for (flag, field) in [
            ("--no-shadows", &mut settings.shadows),
            ("--no-ssao", &mut settings.ssao),
            ("--no-ssr", &mut settings.ssr),
            ("--no-ssgi", &mut settings.ssgi),
            ("--no-bloom", &mut settings.bloom),
            ("--no-haze", &mut settings.haze),
        ] {
            if args.iter().any(|arg| arg == flag) {
                *field = false;
                settings.quality = Quality::Custom;
            }
        }
        if let Some(v) = value("--vsync")? {
            settings.vsync = match v {
                "on" | "true" => true,
                "off" | "false" => false,
                _ => return Err(myth::Error::General("--vsync expects on or off".into())),
            };
        }
        if settings.apply_aa_constraints() {
            println!(
                "Cedar Crossing: MSAA disables unsupported SSR and SSGI; SSAO, shadows and Bloom remain available"
            );
        }
        settings.validate()?;
        let ui = window.map(|window| {
            let context = engine.renderer.wgpu_ctx().expect("initialized renderer");
            let window = winit_window(window);
            UiPass::new(&context.device, context.surface_view_format, window)
        });
        #[cfg(feature = "rdg_bench_support")]
        engine.renderer.set_rdg_gpu_timing_sample_interval(8);
        let mut result = Self {
            settings,
            panel_open: args.iter().any(|v| v == "--graphics-panel"),
            ui,
            output,
            export_path: value("--graphics-export")?.map(PathBuf::from),
            applied: None,
            authored_shadow_lights,
            last_observed: None,
            previous_eligible: false,
            warmup_until: Instant::now() + Duration::from_secs(3),
            warmup_frames: 90,
            rolling: Samples::default(),
            measurement: Samples::default(),
            measuring: false,
            measurement_remaining: 10.0,
            measurement_generation: 0,
            measurement_settings: None,
            excluded_frames: 0,
            last_gpu_frame: None,
            gpu_ms: None,
            gpu_sample_lag: None,
            error: None,
            player_status: String::new(),
            pending_export: false,
        };
        result.apply(engine)?;
        if let Some(path) = &result.export_path {
            result.save_settings(path)?;
        }
        Ok(result)
    }

    /// The host gates player commands, fly movement, camera shortcuts and reset
    /// while this is true. Physics, animation and all streaming still advance.
    pub fn blocks_input(&self) -> bool {
        self.panel_open
    }

    /// Small status text replaces per-frame native window-title updates and
    /// does not require building the player's detailed diagnostic JSON.
    pub fn set_player_status(&mut self, status: &str) {
        if self.player_status != status {
            self.player_status.clear();
            self.player_status.push_str(status);
        }
    }

    /// `Showcase::create` is also used by headless diagnostics. Its native App
    /// wrapper can attach the window afterward without reloading settings or
    /// replacing the authored shadow policy.
    pub fn attach_window(&mut self, engine: &Engine, window: &dyn Window) {
        if self.ui.is_some() {
            return;
        }
        let context = engine.renderer.wgpu_ctx().expect("initialized renderer");
        self.ui = Some(UiPass::new(
            &context.device,
            context.surface_view_format,
            winit_window(window),
        ));
        self.restart_samples();
    }

    pub fn on_event(&mut self, window: &dyn Window, event: &dyn Any) -> bool {
        use winit::event::{ElementState, WindowEvent};
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let Some(ui) = self.ui.as_mut() else {
            return false;
        };
        let native = winit_window(window);
        if let WindowEvent::Resized(size) = event {
            ui.resize(size.width, size.height, native.scale_factor() as f32);
        }
        let _ = ui.handle_input(native, event);
        if matches!(
            event,
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. }
        ) {
            self.restart_samples();
        }
        if let WindowEvent::KeyboardInput { event, .. } = event {
            if event.state == ElementState::Pressed && !event.repeat {
                match event.physical_key {
                    winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::F1) => {
                        self.panel_open = !self.panel_open;
                        return true;
                    }
                    winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::Escape)
                        if self.panel_open =>
                    {
                        self.panel_open = false;
                        return true;
                    }
                    _ => {}
                }
            }
            // Myth must always see releases, including a key held when F1 was
            // opened. Otherwise closing the menu can leave movement stuck on.
            if event.state == ElementState::Released {
                return false;
            }
        }
        if matches!(
            event,
            WindowEvent::MouseInput {
                state: ElementState::Released,
                ..
            }
        ) {
            return false;
        }
        self.panel_open
            && matches!(
                event,
                WindowEvent::KeyboardInput { .. }
                    | WindowEvent::MouseInput { .. }
                    | WindowEvent::MouseWheel { .. }
                    | WindowEvent::CursorMoved { .. }
            )
    }

    pub fn update_ui(&mut self, window: &dyn Window) {
        let Some(ui) = self.ui.as_mut() else {
            return;
        };
        let input = ui.begin_frame(winit_window(window));
        let mut export = false;
        let mut benchmark = false;
        let mut reset = false;
        let (_,output)=input.run(|root| {
            let context=root.ctx();
            egui::Area::new(egui::Id::new("cedar_graphics_hud")).fixed_pos(egui::pos2(14.0,14.0)).interactable(false)
                .show(context,|ui| {egui::Frame::new().fill(egui::Color32::from_black_alpha(175)).inner_margin(8.0).show(ui,|ui| {
                    let stats=self.rolling.snapshot();
                    let text=match (stats["fps"].as_f64(),stats["mean_frame_ms"].as_f64()) {
                        (Some(fps),Some(ms))=>format!("{fps:.1} FPS  |  {ms:.2} ms"),_=>"FPS: warming up / excluded".into()};
                    ui.label(text);
                    ui.small(self.gpu_ms.map_or_else(||"GPU: unavailable".into(),|ms|format!("GPU: {ms:.2} ms (async timestamp)")));
                    if !self.player_status.is_empty() {ui.small(&self.player_status);}
                    if self.panel_open {ui.small("Settings input captured; world simulation continues");}
                    ui.small("F1: graphics / performance");
                });});
            if !self.panel_open {return;}
            let before=self.settings.clone();
            let mut open=true;
            egui::Window::new("Cedar Crossing - Graphics").open(&mut open).default_pos(egui::pos2(14.0,104.0))
                .default_width(330.0).max_height((context.content_rect().height()-124.0).max(200.0)).vscroll(true).resizable(false).show(context,|ui| {
                    ui.label("Player controls pause; world simulation continues.");
                    let old=self.settings.quality;
                    egui::ComboBox::from_label("Quality").selected_text(self.settings.quality.label()).show_ui(ui,|ui| {
                        for quality in [Quality::Low,Quality::Medium,Quality::High,Quality::Ultra,Quality::Custom] {
                            ui.selectable_value(&mut self.settings.quality,quality,quality.label()); }
                    });
                    let preset_changed=self.settings.quality!=old;
                    if preset_changed {self.settings.preset(self.settings.quality);}
                    let preset_state=self.settings.clone();
                    egui::ComboBox::from_label("Anti-aliasing").selected_text(self.settings.aa.label()).show_ui(ui,|ui| {
                        for mode in [Aa::None,Aa::Fxaa,Aa::Taa,Aa::TaaFxaa,Aa::Msaa4,Aa::Msaa4Fxaa] {
                            ui.selectable_value(&mut self.settings.aa,mode,mode.label()); }
                    });
                    self.settings.apply_aa_constraints();
                    ui.add_enabled(matches!(self.settings.aa,Aa::Taa|Aa::TaaFxaa),egui::Slider::new(&mut self.settings.taa_sharpen,0.0..=1.0).text("TAA sharpening"));
                    ui.checkbox(&mut self.settings.shadows,"Shadows");
                    egui::ComboBox::from_label("Shadow map").selected_text(self.settings.shadow_map_size.to_string()).show_ui(ui,|ui| {
                        for size in [512,1024,2048,4096] {ui.selectable_value(&mut self.settings.shadow_map_size,size,size.to_string());}
                    });
                    ui.checkbox(&mut self.settings.ssao,"SSAO");
                    egui::ComboBox::from_label("SSAO samples").selected_text(self.settings.ssao_samples.to_string()).show_ui(ui,|ui| {
                        for samples in [8,16,32,64] {ui.selectable_value(&mut self.settings.ssao_samples,samples,samples.to_string());}
                    });
                    let screen_space_supported=self.settings.aa.supports_ssr_ssgi();
                    ui.add_enabled(screen_space_supported,egui::Checkbox::new(&mut self.settings.ssr,"Screen-space reflections (SSR)"));
                    ui.add_enabled(screen_space_supported,egui::Checkbox::new(&mut self.settings.ssgi,"Screen-space indirect light (SSGI)"));
                    if !screen_space_supported {ui.small("MSAA disables SSR / SSGI in this renderer. Choose TAA / FXAA, then re-enable them if needed.");}
                    ui.checkbox(&mut self.settings.bloom,"Bloom");
                    ui.checkbox(&mut self.settings.haze,"Distance haze");
                    ui.checkbox(&mut self.settings.vsync,"VSync");
                    egui::ComboBox::from_label("Anisotropic filtering").selected_text(format!("{}x",self.settings.anisotropy)).show_ui(ui,|ui| {
                        for level in [1,2,4,8,16] {ui.selectable_value(&mut self.settings.anisotropy,level,format!("{level}x"));}
                    });
                    if self.settings!=preset_state || (!preset_changed && self.settings!=before) {self.settings.quality=Quality::Custom;}
                    ui.separator();
                    let stats=self.rolling.snapshot();
                    if let Some(ms)=stats["p95_frame_ms"].as_f64() {ui.label(format!("Rolling p95: {ms:.2} ms"));}
                    ui.small("Wall-clock frame rate includes presentation. GPU time is a separate encoder interval.");
                    if self.measuring {ui.label(format!("Measuring: {:.1}s of eligible frames remaining",self.measurement_remaining));}
                    benchmark|=ui.button("Measure 10 seconds").clicked();
                    export|=ui.button("Save settings + performance JSON").clicked();
                    reset|=ui.button("Reset frame samples").clicked();
                    if let Some(error)=&self.error {ui.colored_label(egui::Color32::LIGHT_RED,error);}
                    ui.small("For comparisons keep the same camera, viewport and streaming state. Settings changes start a fresh warmup.");
                });
            self.panel_open &= open;
        });
        self.ui
            .as_mut()
            .unwrap()
            .end_frame(winit_window(window), output);
        if benchmark {
            self.start_measurement();
        }
        if reset {
            self.restart_samples();
        }
        if export {
            // Apply runs after this UI pass. Export only after it has reset
            // obsolete samples and published every setting to the renderer.
            self.pending_export = true;
        }
    }

    /// Call after the host has selected its active player/fly camera. A setter
    /// is used only on changes: set_aa_mode marks a camera cut, so doing this
    /// unconditionally every frame would continuously discard temporal history.
    pub fn apply(&mut self, engine: &mut Engine) -> myth::Result<()> {
        self.settings.apply_aa_constraints();
        self.settings.validate()?;
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| myth::Error::General("Graphics controls lost their scene".into()))?;
        let camera = scene
            .active_camera
            .ok_or_else(|| myth::Error::General("Graphics controls lost their camera".into()))?;
        let camera_changed = self
            .applied
            .as_ref()
            .is_none_or(|(previous, _)| *previous != camera);
        let settings_changed = self
            .applied
            .as_ref()
            .is_none_or(|(_, previous)| *previous != self.settings);
        if !camera_changed && !settings_changed {
            self.flush_export(engine);
            return Ok(());
        }
        scene.edit_camera_bundle(camera, |_, camera| {
            camera.set_aa_mode(self.settings.aa.mode(self.settings.taa_sharpen))
        });
        if settings_changed {
            scene.ssao.set_enabled(self.settings.ssao);
            scene.ssao.set_sample_count(self.settings.ssao_samples);
            scene.ssr.set_enabled(self.settings.ssr);
            scene.ssgi.set_enabled(self.settings.ssgi);
            scene.bloom.set_enabled(self.settings.bloom);
            for (node, authored_enabled, authored_config) in &self.authored_shadow_lights {
                if let Some(light) = scene.light_mut(*node) {
                    light.cast_shadows = *authored_enabled && self.settings.shadows;
                    if *authored_enabled {
                        let mut config = authored_config.clone().unwrap_or_default();
                        config.map_size = self.settings.shadow_map_size;
                        light.shadow = Some(config);
                    }
                }
            }
            let mut renderer = engine.renderer.settings().clone();
            renderer.vsync = self.settings.vsync;
            renderer.anisotropy_clamp = self.settings.anisotropy;
            engine.renderer.update_settings(renderer);
        }
        self.applied = Some((camera, self.settings.clone()));
        self.restart_samples();
        self.flush_export(engine);
        Ok(())
    }

    fn flush_export(&mut self, engine: &Engine) {
        if !std::mem::take(&mut self.pending_export) {
            return;
        }
        self.error = self
            .export_snapshot(engine)
            .err()
            .map(|error| error.to_string());
        // Synchronous output IO belongs to the diagnostics action, not the
        // next frame-rate sample.
        self.previous_eligible = false;
        self.last_observed = None;
    }

    pub fn restart_samples(&mut self) {
        self.rolling = Samples::default();
        self.warmup_until = Instant::now() + Duration::from_secs(3);
        self.warmup_frames = 90;
        self.previous_eligible = false;
        self.last_observed = None;
        self.gpu_ms = None;
        self.gpu_sample_lag = None;
        if self.measuring {
            self.measurement = Samples::default();
            self.measurement_remaining = 10.0;
            self.measurement_settings = Some(self.settings.clone());
        }
    }

    pub fn start_measurement(&mut self) {
        self.measuring = true;
        self.measurement = Samples::default();
        self.measurement_remaining = 10.0;
        self.measurement_generation += 1;
        self.measurement_settings = Some(self.settings.clone());
        self.restart_samples();
    }

    pub fn measurement_active(&self) -> bool {
        self.measuring
    }

    /// Diagnostic drivers can aggregate independently completed GPU samples
    /// only while the native wall-clock collector accepts frame intervals.
    pub fn measurement_sampling(&self) -> bool {
        self.measuring && self.previous_eligible
    }

    pub fn measurement_result(&self) -> Value {
        self.measurement.snapshot()
    }

    /// A screenshot may be taken after measurement without making its readback
    /// or diagnostic IO part of the next eligible interval.
    pub fn exclude_next_interval(&mut self) {
        self.previous_eligible = false;
        self.last_observed = None;
    }

    /// Call once per native App update. `eligible` must be false for unsettled
    /// streams, readbacks, explicit GPU waits, replay/capture or a hidden window.
    /// The prior interval is sampled only if both endpoints are eligible.
    pub fn observe_native_frame(&mut self, engine: &Engine, eligible: bool) {
        let now = Instant::now();
        let duration = self
            .last_observed
            .replace(now)
            .map(|previous| now.duration_since(previous).as_secs_f64());
        if self.warmup_frames > 0 {
            self.warmup_frames -= 1;
        }
        let eligible = eligible && self.warmup_frames == 0 && now >= self.warmup_until;
        if eligible && self.previous_eligible {
            if let Some(seconds) = duration {
                self.rolling.push(seconds, 180);
                if self.measuring {
                    self.measurement.push(seconds, 30_000);
                    self.measurement_remaining = (self.measurement_remaining - seconds).max(0.0);
                    if self.measurement_remaining == 0.0 {
                        self.measuring = false;
                    }
                }
            }
        } else {
            self.excluded_frames += 1;
        }
        self.previous_eligible = eligible;
        #[cfg(feature = "rdg_bench_support")]
        if eligible {
            if let Some(timing) = engine.renderer.latest_rdg_gpu_timings() {
                if self.last_gpu_frame != Some(timing.renderer_frame()) {
                    self.last_gpu_frame = Some(timing.renderer_frame());
                    self.gpu_ms = Some(timing.gpu_total_ms());
                    self.gpu_sample_lag = Some(timing.sample_lag());
                }
            }
        }
        #[cfg(not(feature = "rdg_bench_support"))]
        let _ = engine;
    }

    pub fn snapshot(&self, engine: &Engine) -> Value {
        let scene = engine.scene_manager.active_scene();
        #[cfg(feature = "rdg_bench_support")]
        let gpu_sample = engine.renderer.latest_rdg_gpu_timings().map(|timing| {
            json!({"renderer_frame":timing.renderer_frame(),"sample_lag_frames":timing.sample_lag(),
                "gpu_total_ms":timing.gpu_total_ms(),"upload_prefix_ms":timing.upload_prefix_ms(),
                "dropped_samples":timing.dropped_samples(),"map_errors":timing.map_errors(),
                "passes":timing.passes().iter().map(|pass|json!({"name":pass.name(),"duration_ms":pass.duration_ms()})).collect::<Vec<_>>()})
        });
        #[cfg(not(feature = "rdg_bench_support"))]
        let gpu_sample: Option<Value> = None;
        let effective=scene.map(|scene| json!({"active_camera":format!("{:?}",scene.active_camera),
            "aa":scene.main_camera_bundle().map(|(_,c)|format!("{:?}",c.aa_mode)),"ssao":scene.ssao.enabled,
            "ssao_samples":scene.ssao.sample_count(),"ssr":scene.ssr.enabled,"ssgi":scene.ssgi.enabled,"bloom":scene.bloom.enabled,
            "shadow_lights":scene.lights.iter().map(|(node,light)|json!({"node":format!("{node:?}"),"enabled":light.cast_shadows,
                "map_size":light.shadow.as_ref().map(|config|config.map_size)})).collect::<Vec<_>>() }));
        json!({"settings":self.settings,"panel_open":self.panel_open,"player_status":self.player_status,"effective":effective,
            "aa_compatibility":{"ssr_ssgi_available":self.settings.aa.supports_ssr_ssgi(),
                "policy":"MSAA explicitly disables SSR/SSGI in visible settings and scene flags; single-sample AA permits manual re-enabling. SSAO, Bloom and shadows remain independent."},
            "renderer":{"vsync":engine.renderer.settings().vsync,"anisotropy":engine.renderer.settings().anisotropy_clamp,"size":engine.size()},
            "performance":self.performance_snapshot(),"gpu_sample":gpu_sample})
    }

    fn performance_snapshot(&self) -> Value {
        json!({"source":"Instant wall-clock intervals between native App updates; never clamped simulation dt",
        "rolling":self.rolling.snapshot(),"excluded_frames":self.excluded_frames,"gpu_total_ms":self.gpu_ms,
        "gpu_renderer_frame":self.last_gpu_frame,"gpu_sample_lag_frames":self.gpu_sample_lag,"gpu_scope":"asynchronous unified encoder timestamp; not presentation and not reciprocal FPS",
        "measurement":{"generation":self.measurement_generation,"active":self.measuring,"remaining_eligible_seconds":self.measurement_remaining,
            "settings":self.measurement_settings,"result":self.measurement.snapshot()},
        "exclusions":"3 seconds and 90 update frames after setting/camera changes; unsettled streams, readbacks, explicit waits, hidden window and adjacent intervals"})
    }

    fn save_settings(&self, path: &std::path::Path) -> myth::Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&self.settings)
                .map_err(|e| myth::Error::General(e.to_string()))?,
        )?;
        Ok(())
    }

    pub fn export_snapshot(&self, engine: &Engine) -> myth::Result<()> {
        std::fs::create_dir_all(&self.output)?;
        self.save_settings(&self.output.join("graphics-settings.json"))?;
        std::fs::write(
            self.output.join("graphics-performance.json"),
            serde_json::to_vec_pretty(&self.snapshot(engine))
                .map_err(|error| myth::Error::General(error.to_string()))?,
        )?;
        Ok(())
    }

    /// Render haze and native UI in the same frame graph. The UI runs after
    /// tone mapping, while the original depth haze remains HDR before it.
    pub fn render(
        &mut self,
        engine: &mut Engine,
        haze: Option<&myth::renderer::graph::core::TemplateFullscreenPass>,
    ) -> bool {
        use myth::renderer::graph::core::{
            GraphBlackboard, HookStage, RenderTargetOps, TextureDesc,
        };
        use myth::renderer::{HDR_TEXTURE_FORMAT, core::gpu::CommonSampler};
        let (width, height) = engine.size();
        let Some(mut composer) = engine.compose_frame() else {
            return false;
        };
        if self.settings.haze {
            if let Some(haze) = haze {
                let desc = TextureDesc::new_2d(
                    width.max(1),
                    height.max(1),
                    HDR_TEXTURE_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                );
                composer = composer.add_custom_pass(
                    HookStage::BeforePostProcess,
                    move |graph, blackboard| {
                        let color = blackboard.scene_color.expect("HF scene color");
                        let depth = blackboard.scene_depth.expect("HF sampleable depth");
                        let out = graph.add_pass("Cedar_Crossing_Haze", |builder| {
                            builder.read_texture(color);
                            builder.read_texture(depth);
                            let out = builder.create_texture("Cedar_Haze_HDR", desc);
                            let node = haze.build_node(
                                builder,
                                "Cedar aerial perspective",
                                out,
                                RenderTargetOps::DontCare,
                                Some("Cedar haze bindings"),
                                |bindings| {
                                    bindings.bind_texture(0, 0, color);
                                    bindings.bind_common_sampler(0, 1, CommonSampler::LinearClamp);
                                    bindings.bind_texture(0, 2, depth);
                                },
                            );
                            (node, out)
                        });
                        GraphBlackboard {
                            scene_color: Some(out),
                            ..blackboard
                        }
                    },
                );
            }
        }
        if let Some(ui) = self.ui.as_mut() {
            ui.resolve_textures(composer.device(), composer.resource_manager());
            composer =
                composer.add_custom_pass(HookStage::AfterPostProcess, move |graph, blackboard| {
                    let surface_out = graph.add_pass("Cedar_Graphics_UI", |builder| {
                        let target =
                            builder.mutate_texture(blackboard.surface_out, "Cedar_Surface_With_UI");
                        (
                            UiPassNode {
                                pass: ui,
                                target_tex: target,
                            },
                            target,
                        )
                    });
                    GraphBlackboard {
                        surface_out,
                        ..blackboard
                    }
                });
        }
        composer.render();
        true
    }
}

fn winit_window(window: &dyn Window) -> &winit::window::Window {
    window.as_any().downcast_ref().expect("winit window")
}
