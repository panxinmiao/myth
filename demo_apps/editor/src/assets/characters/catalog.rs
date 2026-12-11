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

#[must_use]
pub fn character(id: &str) -> Option<&'static CharacterEntry> {
    catalog().characters.iter().find(|entry| entry.id == id)
}

#[must_use]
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

/// The environment override is authoritative, including when it points to an
/// unavailable folder. Do not silently substitute a different content pack.
pub fn content_directories() -> Vec<PathBuf> {
    content_roots(
        std::env::var_os("MYTH_EDITOR_CHARACTER_LIBRARY").map(PathBuf::from),
        std::env::current_exe().ok().as_deref(),
        Path::new(env!("CARGO_MANIFEST_DIR")),
    )
}

fn content_roots(
    override_root: Option<PathBuf>,
    executable: Option<&Path>,
    manifest: &Path,
) -> Vec<PathBuf> {
    if let Some(root) = override_root {
        return vec![root];
    }
    let mut roots = Vec::new();
    if let Some(directory) = executable.and_then(Path::parent) {
        // A packaged macOS executable lives in Contents/MacOS, while its
        // shipped resources belong in Contents/Resources. Recognize the bundle
        // layout without probing arbitrary parents or relying on the cwd.
        if directory.file_name().is_some_and(|name| name == "MacOS")
            && let Some(contents) = directory.parent()
            && contents.file_name().is_some_and(|name| name == "Contents")
            && contents
                .parent()
                .and_then(Path::extension)
                .is_some_and(|extension| extension == "app")
        {
            roots.push(contents.join("Resources/assets/characters"));
        }
        roots.push(directory.join("assets/characters"));
    }
    roots.push(manifest.join("assets/characters"));
    roots
}

/// Run on a worker: validation hashes a bounded content file. UI discovery only
/// reads the embedded metadata and never scans or hashes directories per frame.
fn resolve_file(file: &str) -> Result<(PathBuf, String)> {
    let content = catalog()
        .files
        .iter()
        .find(|entry| entry.file == file)
        .ok_or_else(|| invalid("Unknown content file"))?;
    resolve_content(content, &content_directories())
}

fn resolve_content(content: &ContentFile, roots: &[PathBuf]) -> Result<(PathBuf, String)> {
    let file = &content.file;
    let path = roots
        .iter()
        .map(|root| root.join(file))
        .find(|path| path.is_file())
        .ok_or_else(|| {
            let searched = roots
                .iter()
                .map(|root| root.display().to_string())
                .collect::<Vec<_>>()
                .join("\n");
            invalid(format!(
                "Character content pack is not installed: {file}. \
                The catalog is included with the editor, but its licensed GLB files must be installed separately.\n\
                Searched directories:\n{searched}\n\
                Copy the original GLBs into one of these directories, or set \
                MYTH_EDITOR_CHARACTER_LIBRARY to their folder before launching. \
                Then click Retry preview. See demo_apps/editor/docs/zh/character-library.md."
            ))
        })?;
    let mut source = std::fs::File::open(&path)?;
    if source.metadata()?.len() != content.bytes {
        return Err(invalid(format!(
            "{} does not match the catalogued content pack (size). Restore the original licensed GLB, then click Retry preview.",
            path.display()
        )));
    }
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let length = source.read(&mut buffer)?;
        if length == 0 {
            break;
        }
        hash.update(&buffer[..length]);
    }
    if format!("{:x}", hash.finalize()) != content.sha256 {
        return Err(invalid(format!(
            "{} does not match the catalogued content pack (SHA-256). Restore the original licensed GLB, then click Retry preview.",
            path.display()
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
    #[test]
    fn installing_content_after_a_missing_file_error_can_be_retried() {
        struct TestDirectory(PathBuf);
        impl Drop for TestDirectory {
            fn drop(&mut self) {
                assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
                assert!(
                    self.0
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with("myth-character-catalog-")
                );
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let directory = TestDirectory(
            std::env::temp_dir().join(format!("myth-character-catalog-{}", uuid::Uuid::new_v4())),
        );
        std::fs::create_dir(&directory.0).unwrap();
        let executable = directory
            .0
            .join("Myth Editor.app/Contents/MacOS/myth_editor");
        let manifest = directory.0.join("source/editor");
        let bundle = directory
            .0
            .join("Myth Editor.app/Contents/Resources/assets/characters");
        let portable = executable.parent().unwrap().join("assets/characters");
        let source = manifest.join("assets/characters");
        let override_root = directory.0.join("\u{89d2}\u{8272} Library");
        let content = ContentFile {
            file: "fixture.glb".into(),
            bytes: 4,
            sha256: "c74f919439792582aa4f0b188ec2a928675cdb3ba72797781ceb6dfaa86b313f".into(),
        };
        let roots = content_roots(None, Some(&executable), &manifest);
        assert!(resolve_content(&content, &roots).is_err());
        std::fs::create_dir_all(&bundle).unwrap();
        let bundle_file = bundle.join(&content.file);
        std::fs::write(&bundle_file, b"glTF").unwrap();
        // Read actual bytes through the same resolver used by resolve_file.
        // The old search misses a correctly installed macOS bundle resource.
        let resolved = resolve_content(&content, &roots).unwrap_or_else(|error| {
            panic!("installed app bundle content was not resolved: {error}")
        });
        assert_eq!(resolved.0, bundle_file);
        for fallback in [&portable, &source] {
            std::fs::create_dir_all(fallback).unwrap();
            std::fs::write(fallback.join(&content.file), b"bad").unwrap();
        }
        assert_eq!(resolve_content(&content, &roots).unwrap().0, bundle_file);
        // Portable then source installs remain usable when no bundle file exists.
        std::fs::remove_file(&bundle_file).unwrap();
        let portable_file = portable.join(&content.file);
        std::fs::write(&portable_file, b"glTF").unwrap();
        assert_eq!(resolve_content(&content, &roots).unwrap().0, portable_file);
        std::fs::remove_file(&portable_file).unwrap();
        let source_file = source.join(&content.file);
        std::fs::write(&source_file, b"glTF").unwrap();
        assert_eq!(resolve_content(&content, &roots).unwrap().0, source_file);
        // An unavailable explicit override may never borrow that working source pack.
        let overridden = content_roots(Some(override_root.clone()), Some(&executable), &manifest);
        assert!(resolve_content(&content, &overridden).is_err());
        std::fs::create_dir_all(&override_root).unwrap();
        let installed = override_root.join(&content.file);
        std::fs::write(&installed, b"glTF").unwrap();
        assert_eq!(resolve_content(&content, &overridden).unwrap().0, installed);
        std::fs::write(&installed, b"bad").unwrap();
        assert!(resolve_content(&content, &overridden).is_err());
        std::fs::write(&installed, b"fail").unwrap();
        assert!(resolve_content(&content, &overridden).is_err());
        std::fs::write(&installed, b"glTF").unwrap();
        assert_eq!(resolve_content(&content, &overridden).unwrap().0, installed);
    }
}
