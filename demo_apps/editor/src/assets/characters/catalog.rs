use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use myth_scene_io::{Result, SceneIoError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterCatalog {
    pub version: u32,
    pub files: Vec<ContentFile>,
    pub characters: Vec<CharacterEntry>,
    pub motions: Vec<MotionEntry>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContentFile {
    pub file: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterEntry {
    pub id: String,
    pub name: String,
    pub description: String,
    pub file: String,
    pub profile: String,
    pub tags: Vec<String>,
    pub bounds: [[f32; 3]; 2],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MotionEntry {
    pub id: String,
    pub name: String,
    pub source_name: String,
    pub file: String,
    pub clip_index: usize,
    pub pack: String,
    pub root_motion: bool,
    pub category: String,
    pub tags: Vec<String>,
    pub description: String,
    pub duration_seconds: f32,
    pub default_loop: bool,
    pub root_displacement: [f32; 3],
}

pub fn catalog() -> &'static CharacterCatalog {
    static CATALOG: OnceLock<CharacterCatalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let catalog: CharacterCatalog =
            serde_json::from_str(include_str!("../../../assets/characters/catalog.json"))
                .expect("validated built-in character catalog");
        validate(&catalog).expect("valid built-in character catalog identities");
        catalog
    })
}

pub fn character(id: &str) -> Option<&'static CharacterEntry> {
    catalog().characters.iter().find(|entry| entry.id == id)
}

pub fn motion(id: &str) -> Option<&'static MotionEntry> {
    catalog().motions.iter().find(|entry| entry.id == id)
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Character library: {message}"))
}

fn validate(catalog: &CharacterCatalog) -> std::result::Result<(), String> {
    if catalog.version != 1 {
        return Err("Unsupported catalog version".into());
    }
    let mut files = BTreeSet::new();
    for source in &catalog.files {
        if source.file.is_empty()
            || source.file.contains(['/', '\\'])
            || source.file == "."
            || source.file == ".."
            || source.bytes == 0
            || source.sha256.len() != 64
            || !source.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            || !files.insert(source.file.as_str())
        {
            return Err("Invalid content file identity".into());
        }
    }
    let mut ids = BTreeSet::new();
    for entry in &catalog.characters {
        if entry.id.is_empty()
            || !ids.insert(entry.id.as_str())
            || !files.contains(entry.file.as_str())
            || entry.profile != "ual_standard_v1"
            || entry
                .bounds
                .iter()
                .flatten()
                .any(|value| !value.is_finite())
        {
            return Err("Invalid character identity or profile".into());
        }
    }
    for entry in &catalog.motions {
        if entry.id.is_empty()
            || !ids.insert(entry.id.as_str())
            || !files.contains(entry.file.as_str())
            || !entry.duration_seconds.is_finite()
            || entry.duration_seconds < 0.0
            || entry
                .root_displacement
                .iter()
                .any(|value| !value.is_finite())
            || (entry.root_motion && entry.default_loop)
        {
            return Err("Invalid motion identity or playback defaults".into());
        }
    }
    Ok(())
}

/// Run on a worker: validation hashes a bounded content file. UI discovery only
/// reads the embedded metadata and never scans or hashes directories per frame.
fn resolve_file(file: &str) -> Result<(PathBuf, String)> {
    let content = catalog()
        .files
        .iter()
        .find(|entry| entry.file == file)
        .ok_or_else(|| invalid("Unknown content file"))?;
    let mut roots = Vec::new();
    if let Some(root) = std::env::var_os("MYTH_EDITOR_CHARACTER_LIBRARY") {
        roots.push(PathBuf::from(root));
    } else {
        if let Ok(executable) = std::env::current_exe()
            && let Some(directory) = executable.parent()
        {
            roots.push(directory.join("assets/characters"));
        }
        roots.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/characters"));
    }
    let path = roots.into_iter().map(|root| root.join(file)).find(|path| path.is_file())
        .ok_or_else(|| invalid(format!("Character content pack is not installed ({file}). Install your licensed GLBs in assets/characters beside the editor, or set MYTH_EDITOR_CHARACTER_LIBRARY. See the character library guide.")))?;
    let mut source = std::fs::File::open(&path)?;
    if source.metadata()?.len() != content.bytes {
        return Err(invalid(format!(
            "{file} does not match the catalogued content pack (size)."
        )));
    }
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let length = source.read(&mut buffer)?;
        if length == 0 {
            break;
        }
        hash.update(&buffer[..length]);
    }
    if format!("{:x}", hash.finalize()) != content.sha256 {
        return Err(invalid(format!(
            "{file} does not match the catalogued content pack (SHA-256)."
        )));
    }
    Ok((std::path::absolute(path)?, content.sha256.clone()))
}

pub fn resolve_character(id: &str) -> Result<PathBuf> {
    let entry = character(id)
        .ok_or_else(|| invalid("Unknown character ID; choose one from the catalog"))?;
    resolve_file(&entry.file).map(|(path, _)| path)
}

#[derive(Clone, Debug)]
pub struct ResolvedMotion {
    pub path: PathBuf,
    pub clip_index: usize,
    pub name: String,
    pub root_motion: bool,
    pub source_revision: String,
    pub default_loop: bool,
}

pub fn resolve_motion(id: &str) -> Result<ResolvedMotion> {
    let entry =
        motion(id).ok_or_else(|| invalid("Unknown motion ID; choose one from the catalog"))?;
    let (path, source_revision) = resolve_file(&entry.file)?;
    Ok(ResolvedMotion {
        path,
        source_revision,
        clip_index: entry.clip_index,
        name: entry.source_name.clone(),
        root_motion: entry.root_motion,
        default_loop: entry.default_loop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn embedded_catalog_has_stable_paired_variants() {
        let catalog = catalog();
        validate(catalog).unwrap();
        assert_eq!(catalog.characters.len(), 2);
        assert_eq!(catalog.motions.len(), 172);
        for entry in &catalog.motions {
            let pair = catalog
                .motions
                .iter()
                .find(|other| {
                    other.pack == entry.pack
                        && other.source_name == entry.source_name
                        && other.root_motion != entry.root_motion
                })
                .unwrap();
            assert!((entry.duration_seconds - pair.duration_seconds).abs() < 0.001);
        }
    }
    #[test]
    fn arbitrary_paths_are_not_catalog_ids() {
        assert!(resolve_character("../../private").is_err());
        assert!(resolve_motion("E:/private.glb").is_err());
    }
}
