//! Small native lighting selector. UI returns commands; scene edits stay in the app.

use std::any::Any;
use std::path::PathBuf;
use std::sync::Arc;

use myth::FrameComposer;
use myth::prelude::{Engine, Window};
use myth::renderer::graph::core::{GraphBlackboard, HookDepthRequirement, HookStage};
use myth_egui::{UiPass, UiPassNode, egui};

pub struct BistroUi {
    pass: UiPass,
    visible: bool,
    has_cjk_font: bool,
}

impl BistroUi {
    pub fn new(engine: &Engine, window: &dyn Window) -> Self {
        let context = engine.renderer.wgpu_ctx().expect("Bistro renderer ready");
        let pass = UiPass::new(
            &context.device,
            context.surface_view_format,
            native_window(window),
        );
        let has_cjk_font = configure_font(pass.context());
        Self {
            pass,
            visible: true,
            has_cjk_font,
        }
    }

    /// Forward platform input even while hidden, keeping pointer continuity
    /// current, but consume input only while the visible panel wants it.
    pub fn handle_event(&mut self, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<winit::event::WindowEvent>() else {
            return false;
        };
        let native = native_window(window);
        if matches!(
            event,
            winit::event::WindowEvent::Resized(_)
                | winit::event::WindowEvent::ScaleFactorChanged { .. }
        ) {
            let size = native.inner_size();
            self.pass
                .resize(size.width, size.height, native.scale_factor() as f32);
        }
        let consumed = self.pass.handle_input(native, event);
        self.visible && consumed
    }

    /// `current_scheme` is the app's authoritative index. A click returns a
    /// request rather than applying the lighting inside egui's layout passes.
    /// Call even when hidden so stale widget focus and input are discarded.
    pub fn update(
        &mut self,
        window: &dyn Window,
        current_scheme: usize,
        names: &[String; 2],
        aa_label: &str,
        _frame_dt: f32,
    ) -> Option<usize> {
        let native = native_window(window);
        let size = native.inner_size();
        self.pass
            .resize(size.width, size.height, native.scale_factor() as f32);
        let visible = self.visible;
        let cjk = self.has_cjk_font;
        let current = current_scheme.min(1);
        let input = self.pass.begin_frame(native);
        let (requested, output) = input.run(|root| {
            if !visible {
                return None;
            }
            let mut requested = None;
            let context = root.ctx();
            egui::Window::new("Bistro lighting")
                .id(egui::Id::new("bistro_lighting_selector"))
                .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(14.0, -14.0))
                .title_bar(false)
                .collapsible(false)
                .resizable(false)
                .movable(false)
                .default_width(252.0)
                .frame(
                    egui::Frame::window(&context.global_style())
                        .fill(egui::Color32::from_rgba_unmultiplied(12, 17, 23, 232)),
                )
                .show(context, |ui| {
                    ui.strong(if cjk {
                        "Bistro 灯光"
                    } else {
                        "Bistro lighting"
                    });
                    ui.add_space(5.0);
                    let labels = if cjk {
                        ["方案一", "方案二"]
                    } else {
                        ["Preset 1", "Preset 2"]
                    };
                    ui.horizontal(|ui| {
                        for (index, label) in labels.into_iter().enumerate() {
                            let response = ui.add_sized(
                                [118.0, 33.0],
                                egui::Button::new(label).selected(index == current),
                            );
                            if response.clicked() && index != current {
                                requested = Some(index);
                            }
                            if cjk || names[index].is_ascii() {
                                response.on_hover_text(&names[index]);
                            }
                        }
                    });
                    ui.add_space(3.0);
                    if cjk {
                        ui.label(format!("当前：{}", names[current]));
                    } else if names[current].is_ascii() {
                        ui.label(format!("Current: {}", names[current]));
                    }
                    ui.small(format!("AA: {aa_label}"));
                    ui.small(if cjk {
                        "1 / 2 切换  ·  H 隐藏"
                    } else {
                        "1 / 2 switch  ·  H hide"
                    });
                });
            requested
        });
        self.pass.end_frame(native, output);
        requested
    }

    pub fn toggle(&mut self) {
        self.visible = !self.visible;
        if !self.visible {
            self.pass.cancel_pointer_input();
        }
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    pub fn wants_pointer_input(&self) -> bool {
        self.visible && self.pass.wants_pointer_input()
    }

    pub fn wants_keyboard_input(&self) -> bool {
        self.visible && self.pass.wants_keyboard_input()
    }

    /// Overlay the native UI after tone mapping without entering clean TAA
    /// history. Hidden panels retain the ordinary scene-only composer path.
    pub fn render<'a>(&'a mut self, composer: FrameComposer<'a>) {
        if !self.visible {
            composer.render();
            return;
        }
        self.pass
            .resolve_textures(composer.device(), composer.resource_manager());
        let pass = &mut self.pass;
        composer
            .add_custom_pass_with_depth(
                HookStage::AfterPostProcess,
                HookDepthRequirement::None,
                move |graph, blackboard| {
                    let surface = graph.add_pass("Bistro_Lighting_UI", |builder| {
                        let target =
                            builder.mutate_texture(blackboard.surface_out, "Bistro_With_UI");
                        (
                            UiPassNode {
                                pass,
                                target_tex: target,
                            },
                            target,
                        )
                    });
                    GraphBlackboard {
                        surface_out: surface,
                        ..blackboard
                    }
                },
            )
            .render();
    }
}

fn native_window(window: &dyn Window) -> &winit::window::Window {
    window
        .as_any()
        .downcast_ref()
        .expect("Bistro native UI requires a winit window")
}

/// Use an optional shipped font first, then a configured or operating-system
/// fallback. System font bytes are read locally and never redistributed.
fn configure_font(context: &egui::Context) -> bool {
    let assets = PathBuf::from(showcase::runtime::ASSET_PATH);
    let mut candidates = vec![
        assets.join("fonts/NotoSansSC-Regular.ttf"),
        assets.join("fonts/NotoSansCJK-Regular.ttc"),
    ];
    if let Some(path) = std::env::var_os("MYTH_CJK_FONT") {
        candidates.push(PathBuf::from(path));
    }
    #[cfg(target_os = "windows")]
    if let Some(system) = std::env::var_os("WINDIR") {
        let fonts = PathBuf::from(system).join("Fonts");
        candidates.extend([fonts.join("msyh.ttc"), fonts.join("simhei.ttf")]);
    }
    #[cfg(target_os = "macos")]
    candidates.extend([
        PathBuf::from("/System/Library/Fonts/PingFang.ttc"),
        PathBuf::from("/System/Library/Fonts/STHeiti Light.ttc"),
        PathBuf::from("/System/Library/Fonts/Supplemental/Songti.ttc"),
    ]);
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    candidates.extend([
        PathBuf::from("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        PathBuf::from("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
    ]);
    let font = candidates.into_iter().find_map(|path| {
        let metadata = std::fs::metadata(&path).ok()?;
        if !metadata.is_file() || metadata.len() > 128 * 1024 * 1024 {
            return None;
        }
        let data = std::fs::read(&path).ok()?;
        log::debug!("Bistro CJK font: {}", path.display());
        Some(Arc::new(egui::FontData::from_owned(data)))
    });
    let Some(font) = font else {
        log::warn!("No Bistro CJK font found; lighting controls use English fallback labels");
        return false;
    };
    let mut definitions = egui::FontDefinitions::default();
    definitions.font_data.insert("bistro-cjk".into(), font);
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        definitions
            .families
            .entry(family)
            .or_default()
            .push("bistro-cjk".into());
    }
    context.set_fonts(definitions);
    true
}
