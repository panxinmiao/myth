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
    let paths = vec![std::path::PathBuf::from(
        "/System/Library/Fonts/PingFang.ttc",
    )];
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let paths = vec![std::path::PathBuf::from(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    )];
    paths.into_iter().find_map(|path| {
        let metadata = std::fs::metadata(&path).ok()?;
        if !metadata.is_file() || metadata.len() > 64 * 1024 * 1024 {
            return None;
        }
        std::fs::read(path)
            .ok()
            .map(|bytes| Arc::new(egui::FontData::from_owned(bytes)))
    })
}
