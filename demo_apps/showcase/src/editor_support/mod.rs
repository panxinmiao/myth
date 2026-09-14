//! Serializable demo behaviors and renderer extensions shared by the editor and
//! independent project hosts. Viewer controls are expressed as authored data.

pub mod grove;
pub mod lantern;
pub mod lumen;
pub mod prism;

pub fn register(registries: &mut myth_scene_io::SceneRegistries) -> myth_scene_io::Result<()> {
    prism::register(registries)?;
    lantern::register(registries)?;
    grove::register(registries)?;
    lumen::register(registries)?;
    Ok(())
}
