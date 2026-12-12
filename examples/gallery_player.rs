//! Internal entry point for `cargo xtask build-gallery`. Individual examples
//! remain regular binaries, including their original `#[myth::main]` hooks.

#![allow(unexpected_cfgs)] // xtask passes --cfg only to this target.

#[cfg(myth_gallery_player)]
include!(env!("MYTH_GALLERY_REGISTRY"));

#[cfg(myth_gallery_player)]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() -> Result<(), wasm_bindgen::JsValue> {
    let window = web_sys::window().ok_or("Gallery requires a browser window")?;
    let params = web_sys::UrlSearchParams::new_with_str(&window.location().search()?)?;
    let id = params.get("example").ok_or("Missing Gallery example")?;
    let launch = lookup(&id).ok_or("This example is unavailable in the loaded Gallery player")?;
    launch();
    Ok(())
}

fn main() {
    #[cfg(not(myth_gallery_player))]
    eprintln!("Use cargo xtask build-gallery to build the shared web players.");
}
