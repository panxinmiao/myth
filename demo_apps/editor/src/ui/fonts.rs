//! Optional system CJK fallback for scene names and assistant conversations.
//! No font file is copied into projects or redistributed with the editor.

use std::sync::{Arc, OnceLock};

pub(super) fn configure(ctx: &egui::Context) {
    static FALLBACK: OnceLock<Option<Arc<egui::FontData>>> = OnceLock::new();
    if let Some(font) = FALLBACK.get_or_init(load_fallback) {
        let mut definitions = egui::FontDefinitions::default();
        definitions
            .font_data
            .insert("myth-system-cjk".into(), font.clone());
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            definitions
                .families
                .entry(family)
                .or_default()
                .push("myth-system-cjk".into());
        }
        ctx.set_fonts(definitions);
    }
}

fn load_fallback() -> Option<Arc<egui::FontData>> {
    #[cfg(target_os = "windows")]
    let paths = {
        let fonts = std::path::PathBuf::from(std::env::var_os("WINDIR")?).join("Fonts");
        vec![fonts.join("msyh.ttc"), fonts.join("simhei.ttf")]
    };
    #[cfg(target_os = "macos")]
    let paths = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/PingFang.ttc",
        // Recent macOS versions keep PingFang in a versioned MobileAsset
        // directory instead. The bundled Heiti fonts have stable paths and
        // include Chinese glyphs in the default TTC face (index 0).
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ]
    .map(std::path::PathBuf::from);
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let paths = vec![std::path::PathBuf::from(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    )];
    let fallback = paths.into_iter().find_map(|path| {
        let metadata = std::fs::metadata(&path).ok()?;
        // Current PingFang collections can exceed 64 MiB.
        if !metadata.is_file() || metadata.len() > 128 * 1024 * 1024 {
            return None;
        }
        let bytes = std::fs::read(&path).ok()?;
        log::debug!("Loaded editor CJK fallback font: {}", path.display());
        Some(Arc::new(egui::FontData::from_owned(bytes)))
    });
    if fallback.is_none() {
        log::warn!("No system CJK font found; Chinese text may display as missing glyphs");
    }
    fallback
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    #[test]
    fn macos_system_fallback_renders_chinese_in_both_text_families() {
        let ctx = egui::Context::default();
        super::configure(&ctx);
        // Exercise egui's actual TTC parser and character map, not just the
        // existence of a font file. Neither default egui family contains CJK.
        let output = ctx.run_ui(egui::RawInput::default(), |ui| {
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                let font_id = egui::FontId::new(14.0, family);
                let mut text = "中文输入场景資產預覽".to_owned();
                assert!(
                    ui.fonts_mut(|fonts| fonts.has_glyphs(&font_id, &text)),
                    "macOS CJK fallback must cover simplified and traditional Chinese"
                );
                ui.add(egui::TextEdit::singleline(&mut text).font(font_id));
            }
        });
        assert!(!output.textures_delta.set.is_empty());
        assert!(
            !ctx.tessellate(output.shapes, output.pixels_per_point)
                .is_empty()
        );
    }
}
