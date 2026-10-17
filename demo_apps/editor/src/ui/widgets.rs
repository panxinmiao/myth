//! Shared panel styling and small property widgets.

use egui::Color32;
use egui::RichText;
use egui::Ui;
use myth_scene_io::AssetDocument;
use myth_scene_io::GeometryDocument;
use myth_scene_io::MaterialDocument;
use myth_scene_io::TextureDocument;

pub(super) const ACCENT: Color32 = Color32::from_rgb(113, 189, 175);
pub(super) const MUTED: Color32 = Color32::from_rgb(143, 151, 160);

pub fn configure_style(ctx: &egui::Context) {
    super::fonts::configure(ctx);
    let mut style = (*ctx.global_style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = Color32::from_rgb(27, 30, 34);
    style.visuals.window_fill = Color32::from_rgb(33, 37, 42);
    style.visuals.extreme_bg_color = Color32::from_rgb(19, 22, 26);
    style.visuals.faint_bg_color = Color32::from_rgb(35, 39, 44);
    style.visuals.selection.bg_fill = Color32::from_rgb(40, 77, 73);
    style.visuals.selection.stroke = egui::Stroke::new(1.0_f32, Color32::from_rgb(195, 235, 227));
    style.visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(47, 55, 61);
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(9.0, 5.0);
    style.spacing.interact_size.y = 25.0;
    ctx.set_global_style(style);
}

pub(super) fn panel_heading(ui: &mut Ui, title: &str) {
    ui.add_space(3.0);
    ui.label(RichText::new(title).size(11.0).strong().color(MUTED));
    ui.separator();
}

pub(super) fn vec3_editor(ui: &mut Ui, label: &str, value: &mut [f32; 3], speed: f64) -> bool {
    ui.label(label);
    let mut changed = false;
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            let width = ((ui.available_width() - 18.0) / 3.0).max(35.0);
            for (i, (axis, color)) in [
                ("X ", Color32::from_rgb(220, 134, 130)),
                ("Y ", Color32::from_rgb(146, 195, 134)),
                ("Z ", Color32::from_rgb(138, 164, 223)),
            ]
            .into_iter()
            .enumerate()
            {
                ui.scope(|ui| {
                    ui.visuals_mut().override_text_color = Some(color);
                    changed |= ui
                        .add_sized(
                            [width, 24.0],
                            egui::DragValue::new(&mut value[i])
                                .speed(speed)
                                .prefix(axis)
                                .max_decimals(3),
                        )
                        .changed();
                });
            }
        });
    });
    changed
}

pub(super) fn number_editor(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    speed: f64,
    range: std::ops::RangeInclusive<f32>,
) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .speed(speed)
                .range(range)
                .clamp_existing_to_range(false)
                .max_decimals(3),
        )
        .changed()
    })
    .inner
}

pub(super) fn color3_editor(ui: &mut Ui, label: &str, color: &mut [f32; 3]) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut value = *color;
        let changed = ui.color_edit_button_rgb(&mut value).changed();
        if changed {
            *color = value;
        }
        changed
    })
    .inner
}

pub(super) fn color4_editor(ui: &mut Ui, label: &str, color: &mut [f32; 4]) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut value = *color;
        let changed = ui.color_edit_button_rgba_unmultiplied(&mut value).changed();
        if changed {
            *color = value;
        }
        changed
    })
    .inner
}

pub(super) fn asset_description(asset: &AssetDocument) -> (&'static str, String) {
    match asset {
        AssetDocument::Texture(texture) => match texture {
            TextureDocument::Native { uri, .. } => ("Texture", format!("Native · {uri}")),
            TextureDocument::Lut { uri } => ("Color LUT", uri.clone()),
            TextureDocument::Image { uri, .. } | TextureDocument::Hdr { uri } => {
                ("Texture", uri.clone())
            }
            TextureDocument::Gltf { uri, .. } => ("Texture", format!("glTF · {uri}")),
            TextureDocument::Checkerboard { size, squares } => (
                "Texture",
                format!("Checkerboard · {size}px / {squares} squares"),
            ),
        },
        AssetDocument::Geometry(geometry) => match geometry {
            GeometryDocument::Native { uri, .. } => ("Geometry", format!("Native · {uri}")),
            GeometryDocument::GltfPrimitive { uri, node_index } => {
                ("Geometry", format!("{uri} · primitive {node_index}"))
            }
            GeometryDocument::Box { .. } => ("Geometry", "Box recipe".into()),
            GeometryDocument::Sphere { .. } => ("Geometry", "Sphere recipe".into()),
            GeometryDocument::Plane { .. } => ("Geometry", "Plane recipe".into()),
        },
        AssetDocument::Material(material) => (
            "Material",
            match material {
                MaterialDocument::Physical(_) => "Physical · authored parameters".into(),
                MaterialDocument::Unlit(_) => "Unlit · authored parameters".into(),
                MaterialDocument::Phong(_) => "Phong · authored parameters".into(),
                MaterialDocument::Custom(material) => format!("Custom · {}", material.codec),
                MaterialDocument::Gltf { uri, .. } => uri.clone(),
            },
        ),
        AssetDocument::Gaussian(source) => (
            "Gaussian",
            match source {
                myth_scene_io::GaussianSourceDocument::Ply { uri }
                | myth_scene_io::GaussianSourceDocument::Native { uri }
                | myth_scene_io::GaussianSourceDocument::Mgs { uri } => uri.clone(),
            },
        ),
        AssetDocument::Terrain(source) => ("Terrain", source.uri.clone()),
        AssetDocument::SssProfile(_) => ("SSS profile", "Authored parameters".into()),
    }
}
