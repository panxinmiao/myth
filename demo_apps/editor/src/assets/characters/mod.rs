//! Catalogued character and motion content. Purchased payloads are installed
//! separately from the editor code; scene authoring uses stable catalog IDs.

mod catalog;
pub mod usage;

pub use catalog::{
    CharacterCatalog, CharacterEntry, ContentFile, MotionEntry, ResolvedMotion, catalog, character,
    content_directories, motion, resolve_character, resolve_motion,
};

#[derive(Clone, Debug)]
pub enum CharacterCommand {
    Add {
        character_id: String,
        motion_id: Option<String>,
    },
    ApplyMotion {
        target: String,
        motion_id: String,
    },
}
