//! Project-owned Rust behavior source files and their generated registration list.
//!
//! Creating source does not modify scene instances or run Cargo. Ordinary source
//! files belong to the user; only an unchanged generated list may be rewritten.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};

use myth_project::ProjectSession;
use myth_scene_io::{BehaviorCatalog, BehaviorOwnerPolicy};
use serde::{Deserialize, Serialize};

type Result<T> = std::result::Result<T, String>;

const MAP_FILE: &str = ".myth-behaviors.json";
const GENERATED_FILE: &str = "src/generated_behaviors.rs";
const MAX_MAP_BYTES: u64 = 1024 * 1024;
const LEGACY_MAIN: &str = "mod behaviors;\n\nfn main() -> myth_preview::Result<()> {\n    myth_preview::run(behaviors::registries()?)\n}\n";
const GENERATED_MAIN: &str = "mod behaviors;\nmod generated_behaviors;\n\nfn main() -> myth_preview::Result<()> {\n    let mut registries = behaviors::registries()?;\n    generated_behaviors::register(&mut registries.behaviors)?;\n    myth_preview::run(registries)\n}\n";
const DEMO_MAIN: &str = "mod behaviors;\n\nfn main() -> myth_preview::Result<()> {\n    behaviors::run(behaviors::registries()?)\n}\n";
const GENERATED_DEMO_MAIN: &str = "mod behaviors;\nmod generated_behaviors;\n\nfn main() -> myth_preview::Result<()> {\n    let mut registries = behaviors::registries()?;\n    generated_behaviors::register(&mut registries.behaviors)?;\n    behaviors::run(registries)\n}\n";
const INTEGRATION: &str = "Add `mod generated_behaviors;` to your binary module. After constructing your SceneRegistries and before launching the preview, call:\n\n    generated_behaviors::register(&mut registries.behaviors)?;\n\nKeep your existing preview entry point, including behaviors::run(registries) if it supplies custom renderer passes. The generated file is src/generated_behaviors.rs relative to the configured Cargo.toml. Your custom main.rs was preserved. If your binary is outside src/main.rs, reference the generated module with an appropriate #[path = \"...\"] attribute.";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NewBehaviorSpec {
    pub module: String,
    pub type_id: String,
    pub display_name: String,
    pub owner: BehaviorOwnerPolicy,
}

impl NewBehaviorSpec {
    pub fn validate(&self) -> Result<()> {
        let module = &self.module;
        if module.is_empty()
            || module.len() > 64
            || !module.as_bytes()[0].is_ascii_lowercase()
            || !module
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
            || rust_keyword(module)
            || windows_reserved(module)
        {
            return Err("Module must be a lowercase Rust identifier (letters, digits and underscores), starting with a letter, at most 64 characters, and not a keyword or reserved filename.".into());
        }
        if self.type_id.is_empty()
            || self.type_id.len() > 128
            || !self.type_id.as_bytes()[0].is_ascii_alphabetic()
            || !self
                .type_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        {
            return Err("Type ID must start with a letter and contain at most 128 letters, digits, dots, underscores or hyphens (for example project.camera_rig).".into());
        }
        if self.type_id.starts_with("myth.") {
            return Err("The myth. type ID prefix is reserved for engine behaviors.".into());
        }
        if self.display_name.trim().is_empty()
            || self.display_name.len() > 512
            || self.display_name.chars().any(char::is_control)
        {
            return Err("Display name must contain 1–512 bytes without control characters.".into());
        }
        if self.owner == BehaviorOwnerPolicy::Any {
            return Err("Choose either a Node behavior or a Scene behavior template.".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct CreatedBehavior {
    pub path: PathBuf,
    /// Instructions are returned only when a custom binary entry point requires
    /// manual registration. Its source is never rewritten speculatively.
    pub integration: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceMap {
    schema_version: u32,
    behaviors: Vec<NewBehaviorSpec>,
}

impl SourceMap {
    fn validate(&self) -> Result<()> {
        if self.schema_version != 1 || self.behaviors.len() > 4096 {
            return Err("Unsupported or oversized .myth-behaviors.json source map.".into());
        }
        let mut modules = BTreeSet::new();
        let mut types = BTreeSet::new();
        for spec in &self.behaviors {
            spec.validate()?;
            if !modules.insert(&spec.module) || !types.insert(&spec.type_id) {
                return Err("Duplicate behavior module or type ID in .myth-behaviors.json.".into());
            }
        }
        Ok(())
    }
}

/// Return the configured Cargo directory, requiring it to resolve inside the
/// project. Opening or inspecting code never executes it.
pub fn project_code(project: &ProjectSession) -> Result<PathBuf> {
    let settings = project
        .document()
        .rust
        .as_ref()
        .ok_or("Create or configure this project's Rust host first.")?;
    settings.validate().map_err(|error| error.to_string())?;
    let manifest = resolve_inside(project.root(), project.root(), &settings.manifest)?;
    if !manifest.is_file() {
        return Err(format!("Cargo manifest is missing: {}", manifest.display()));
    }
    manifest
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "Cargo manifest has no parent directory.".into())
}

pub fn create(
    project: &ProjectSession,
    spec: &NewBehaviorSpec,
    catalog: &BehaviorCatalog,
) -> Result<CreatedBehavior> {
    spec.validate()?;
    catalog.validate().map_err(|error| error.to_string())?;
    let code = project_code(project)?;
    if catalog
        .types
        .iter()
        .any(|entry| entry.type_id == spec.type_id)
    {
        return Err(format!(
            "Behavior type '{}' is already registered. Use Add Behavior to create another instance.",
            spec.type_id
        ));
    }
    let (mut map, map_bytes) = read_map(project.root(), &code)?;
    if map
        .behaviors
        .iter()
        .any(|entry| entry.type_id == spec.type_id)
    {
        return Err(format!(
            "Behavior type '{}' already has source in this project.",
            spec.type_id
        ));
    }
    if map
        .behaviors
        .iter()
        .any(|entry| entry.module == spec.module)
    {
        return Err(format!("Behavior module '{}' already exists.", spec.module));
    }
    let old_behaviors = resolve_inside(project.root(), &code, Path::new("src/behaviors.rs"))?;
    if spec.type_id == "project.spinner" && old_behaviors.is_file() {
        return Err("project.spinner belongs to the existing project template. Choose another type ID, or Build and add another Project Spinner instance.".into());
    }
    let generated_path = resolve_inside(project.root(), &code, Path::new(GENERATED_FILE))?;
    let old_generated = read_optional(&generated_path, MAX_MAP_BYTES)?;
    match (&map_bytes, &old_generated) {
        (None, None) => {}
        (Some(_), Some(bytes))
            if std::str::from_utf8(bytes)
                .is_ok_and(|text| text.replace("\r\n", "\n") == generated_source(&map)) => {}
        (Some(_), Some(_)) => {
            return Err("src/generated_behaviors.rs was edited outside the generator. Restore its generated contents or integrate a new module manually; your changes were preserved.".into());
        }
        _ => {
            return Err("The generated behavior list and .myth-behaviors.json source map are incomplete or conflict with existing files. Restore the matching pair before creating another type.".into());
        }
    }
    // A missing registered file is a project repair, not an invitation to replace
    // it or forget its registration when adding a different type.
    for existing in &map.behaviors {
        let source = resolve_inside(project.root(), &code, &source_relative(existing))?;
        if !source.is_file() {
            return Err(format!(
                "Existing behavior source is missing: {}",
                source.display()
            ));
        }
    }
    let path = resolve_inside(project.root(), &code, &source_relative(spec))?;
    let source_directory = path.parent().ok_or("Behavior source has no parent.")?;
    reject_case_alias(
        source_directory,
        path.file_name().and_then(|name| name.to_str()).unwrap(),
    )?;
    if path.try_exists().map_err(|error| error.to_string())? {
        return Err(format!(
            "Source already exists and will not be overwritten: {}",
            path.display()
        ));
    }
    let main_path = resolve_inside(project.root(), &code, Path::new("src/main.rs"))?;
    let main_bytes = read_optional(&main_path, MAX_MAP_BYTES)?;
    let known_main = main_bytes
        .as_deref()
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .map(|text| text.replace("\r\n", "\n"));
    let uses_main = configured_binary_uses_main(project, &code)?;
    let upgrade_main = if uses_main {
        match known_main.as_deref() {
            Some(LEGACY_MAIN) => Some(GENERATED_MAIN),
            Some(DEMO_MAIN) => Some(GENERATED_DEMO_MAIN),
            _ => None,
        }
    } else {
        None
    };
    let already_integrated = matches!(
        known_main.as_deref(),
        Some(GENERATED_MAIN | GENERATED_DEMO_MAIN)
    );
    let integration = if uses_main && (upgrade_main.is_some() || already_integrated) {
        None
    } else {
        Some(INTEGRATION.into())
    };
    map.behaviors.push(spec.clone());
    map.behaviors
        .sort_by(|left, right| left.module.cmp(&right.module));
    map.validate()?;
    let next_map = serde_json::to_vec_pretty(&map).map_err(|error| error.to_string())?;
    if next_map.len() as u64 > MAX_MAP_BYTES {
        return Err("Behavior source map exceeds 1 MiB.".into());
    }
    let mut changes = vec![
        FileChange {
            path: path.clone(),
            before: None,
            after: behavior_source(spec).into_bytes(),
        },
        FileChange {
            path: generated_path,
            before: old_generated,
            after: generated_source(&map).into_bytes(),
        },
        FileChange {
            path: code.join(MAP_FILE),
            before: map_bytes,
            after: next_map,
        },
    ];
    if let Some(upgraded_main) = upgrade_main {
        changes.push(FileChange {
            path: main_path,
            before: main_bytes,
            after: upgraded_main.as_bytes().to_vec(),
        });
    }
    let mut created_directories = Vec::new();
    let transaction = (|| {
        ensure_directory(project.root(), &code, "src", &mut created_directories)?;
        ensure_directory(
            project.root(),
            &code,
            "src/behaviors",
            &mut created_directories,
        )?;
        commit_changes(&changes)
    })();
    if transaction.is_err() {
        for directory in created_directories.iter().rev() {
            // Only empty directories created by this call are removed.
            let _ = fs::remove_dir(directory);
        }
    }
    transaction?;
    Ok(CreatedBehavior {
        path: ordinary_path(path),
        integration,
    })
}

/// Resolve authored source metadata, then the editor's source map. A legacy
/// spinner fallback keeps projects generated before source catalogs usable.
pub fn source_for(
    project: &ProjectSession,
    type_id: &str,
    catalog: &BehaviorCatalog,
) -> Result<PathBuf> {
    let code = project_code(project)?;
    let relative = if let Some(source) = catalog.sources.get(type_id) {
        source.validate().map_err(|error| error.to_string())?;
        source.path.clone()
    } else {
        let (map, _) = read_map(project.root(), &code)?;
        if let Some(spec) = map.behaviors.iter().find(|entry| entry.type_id == type_id) {
            source_relative(spec)
        } else if type_id == "project.spinner" {
            PathBuf::from("src/behaviors.rs")
        } else {
            return Err(format!(
                "Behavior '{type_id}' does not provide project source metadata. Open project code to inspect its registration."
            ));
        }
    };
    let path = resolve_inside(project.root(), &code, &relative)?;
    if !path.is_file() {
        return Err(format!("Behavior source is missing: {}", path.display()));
    }
    if path.extension().is_none_or(|extension| extension != "rs") {
        return Err("Behavior source must be a Rust .rs file.".into());
    }
    Ok(ordinary_path(path))
}

fn ordinary_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(text) = path.to_str() {
        if let Some(rest) = text.strip_prefix("\\\\?\\UNC\\") {
            return PathBuf::from(format!("\\\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix("\\\\?\\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn source_relative(spec: &NewBehaviorSpec) -> PathBuf {
    PathBuf::from(format!("src/behaviors/{}.rs", spec.module))
}

/// Only upgrade a known entry point when the configured Cargo target actually
/// uses it. Custom workspaces and inferred alternate targets need an explicit
/// user integration instead of rewriting an unrelated src/main.rs.
fn configured_binary_uses_main(project: &ProjectSession, code: &Path) -> Result<bool> {
    let settings = project
        .document()
        .rust
        .as_ref()
        .ok_or("Rust host is not configured.")?;
    let manifest_path = resolve_inside(project.root(), code, Path::new("Cargo.toml"))?;
    let bytes = read_optional(&manifest_path, MAX_MAP_BYTES)?
        .ok_or("Configured Cargo manifest is missing.")?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|error| format!("Cargo manifest is not UTF-8: {error}"))?;
    let manifest: toml::Value = toml::from_str(text)
        .map_err(|error| format!("Cannot inspect the configured Cargo binary: {error}"))?;
    let Some(package) = manifest.get("package").and_then(toml::Value::as_table) else {
        return Ok(false);
    };
    if package.get("name").and_then(toml::Value::as_str) != Some(settings.package.as_str()) {
        return Ok(false);
    }
    let entries = match manifest.get("bin") {
        Some(value) => value
            .as_array()
            .ok_or("Cargo bin targets must use [[bin]] tables.")?
            .as_slice(),
        None => &[],
    };
    let selected: Vec<_> = entries
        .iter()
        .filter(|entry| {
            entry.get("name").and_then(toml::Value::as_str) == Some(settings.bin.as_str())
        })
        .collect();
    if !selected.is_empty() {
        return Ok(selected.len() == 1
            && selected[0].get("path").and_then(toml::Value::as_str) == Some("src/main.rs"));
    }
    // An explicit target can override automatic discovery, including by path.
    // Keep this fallback narrow instead of duplicating Cargo's version-dependent
    // target inference rules for projects with manually declared binaries.
    Ok(entries.is_empty()
        && settings.bin == settings.package
        && package
            .get("autobins")
            .is_none_or(|value| value.as_bool() == Some(true)))
}

fn read_map(root: &Path, code: &Path) -> Result<(SourceMap, Option<Vec<u8>>)> {
    let path = resolve_inside(root, code, Path::new(MAP_FILE))?;
    let bytes = read_optional(&path, MAX_MAP_BYTES)?;
    let map = match &bytes {
        Some(bytes) => serde_json::from_slice::<SourceMap>(bytes)
            .map_err(|error| format!("Invalid .myth-behaviors.json: {error}"))?,
        None => SourceMap {
            schema_version: 1,
            behaviors: Vec::new(),
        },
    };
    map.validate()?;
    Ok((map, bytes))
}

fn generated_source(map: &SourceMap) -> String {
    let mut output = String::from(
        "// Generated by Myth Editor from .myth-behaviors.json. Do not edit this file.\n// Edit the individual src/behaviors/*.rs files instead.\n\n",
    );
    for spec in &map.behaviors {
        writeln!(
            output,
            "#[path = \"behaviors/{}.rs\"]\nmod {};",
            spec.module, spec.module
        )
        .unwrap();
    }
    output.push_str("\npub fn register(\n    registry: &mut myth_preview::scene_io::BehaviorRegistry,\n) -> myth_preview::scene_io::Result<()> {\n");
    for spec in &map.behaviors {
        writeln!(output, "    {}::register(registry)?;", spec.module).unwrap();
    }
    output.push_str("    Ok(())\n}\n");
    output
}

fn behavior_source(spec: &NewBehaviorSpec) -> String {
    let template = if spec.owner == BehaviorOwnerPolicy::Node {
        include_str!("templates/node_behavior.rs")
    } else {
        include_str!("templates/scene_behavior.rs")
    };
    let source = format!("src/behaviors/{}.rs", spec.module);
    let replacements = [
        ("__TYPE_ID__", format!("{:?}", spec.type_id)),
        ("__DISPLAY_NAME__", format!("{:?}", spec.display_name)),
        ("__SOURCE_PATH__", format!("{source:?}")),
    ];
    // Walk only the original template: user text containing a placeholder is
    // literal source data, never another interpolation pass.
    let mut output = String::new();
    let mut remaining = template;
    while let Some((position, marker, value)) = replacements
        .iter()
        .filter_map(|(marker, value)| {
            remaining
                .find(marker)
                .map(|position| (position, *marker, value))
        })
        .min_by_key(|(position, _, _)| *position)
    {
        output.push_str(&remaining[..position]);
        output.push_str(value);
        remaining = &remaining[position + marker.len()..];
    }
    output.push_str(remaining);
    output
}

fn rust_keyword(module: &str) -> bool {
    matches!(
        module,
        "as" | "break"
            | "const"
            | "continue"
            | "crate"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "async"
            | "await"
            | "dyn"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "gen"
            | "macro"
            | "override"
            | "priv"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
            | "try"
            | "union"
    )
}

fn windows_reserved(module: &str) -> bool {
    matches!(module, "con" | "prn" | "aux" | "nul")
        || module
            .strip_prefix("com")
            .or_else(|| module.strip_prefix("lpt"))
            .is_some_and(|suffix| suffix.len() == 1 && matches!(suffix.as_bytes()[0], b'1'..=b'9'))
}

fn resolve_inside(root: &Path, base: &Path, relative: &Path) -> Result<PathBuf> {
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let mut path = base.canonicalize().map_err(|error| error.to_string())?;
    if !path.starts_with(&root) {
        return Err("Behavior source directory resolves outside the project.".into());
    }
    let text = relative
        .to_str()
        .ok_or("Source path must be valid UTF-8.")?;
    if relative.as_os_str().is_empty() || text.contains(':') {
        return Err("Source path must be relative to the project Cargo directory.".into());
    }
    for component in relative.components() {
        let Component::Normal(name) = component else {
            return Err(
                "Source paths must be relative and cannot traverse parent directories.".into(),
            );
        };
        path.push(name);
        match fs::symlink_metadata(&path) {
            Ok(_) => {
                let resolved = path.canonicalize().map_err(|error| error.to_string())?;
                if !resolved.starts_with(&root) {
                    return Err(format!(
                        "Source path resolves outside the project: {}",
                        path.display()
                    ));
                }
                path = resolved;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok(path)
}

fn reject_case_alias(directory: &Path, name: &str) -> Result<()> {
    if !directory.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(directory).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        if entry
            .file_name()
            .to_string_lossy()
            .eq_ignore_ascii_case(name)
        {
            return Err(format!(
                "Behavior source '{}' already exists (including case-only filename aliases).",
                entry.path().display()
            ));
        }
    }
    Ok(())
}

fn read_optional(path: &Path, limit: u64) -> Result<Option<Vec<u8>>> {
    match fs::metadata(path) {
        Ok(metadata) => {
            if !metadata.is_file() || metadata.len() > limit {
                return Err(format!(
                    "Expected a regular file no larger than {limit} bytes: {}",
                    path.display()
                ));
            }
            fs::read(path).map(Some).map_err(|error| error.to_string())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

fn ensure_directory(
    root: &Path,
    code: &Path,
    relative: &str,
    created: &mut Vec<PathBuf>,
) -> Result<()> {
    let path = resolve_inside(root, code, Path::new(relative))?;
    if path.try_exists().map_err(|error| error.to_string())? {
        if !path.is_dir() {
            return Err(format!("Expected a source directory: {}", path.display()));
        }
    } else {
        fs::create_dir(&path).map_err(|error| error.to_string())?;
        created.push(path);
    }
    Ok(())
}

struct FileChange {
    path: PathBuf,
    before: Option<Vec<u8>>,
    after: Vec<u8>,
}

fn commit_changes(changes: &[FileChange]) -> Result<()> {
    // Preflight every original before touching files. Each individual write also
    // checks its original to avoid overwriting changes made during creation.
    for change in changes {
        if read_optional(&change.path, MAX_MAP_BYTES)? != change.before {
            return Err(format!(
                "Source changed while preparing creation: {}",
                change.path.display()
            ));
        }
    }
    let mut completed: Vec<&FileChange> = Vec::new();
    for change in changes {
        if let Err(error) = replace_checked(&change.path, change.before.as_deref(), &change.after) {
            let mut rollback_errors = Vec::new();
            for previous in completed.into_iter().rev() {
                let restored = if let Some(original) = &previous.before {
                    replace_checked(&previous.path, Some(&previous.after), original)
                } else if read_optional(&previous.path, MAX_MAP_BYTES)
                    .is_ok_and(|bytes| bytes.as_deref() == Some(&previous.after))
                {
                    fs::remove_file(&previous.path).map_err(|failure| failure.to_string())
                } else {
                    Err(format!(
                        "{} changed externally and was preserved",
                        previous.path.display()
                    ))
                };
                if let Err(failure) = restored {
                    rollback_errors.push(failure);
                }
            }
            return if rollback_errors.is_empty() {
                Err(error)
            } else {
                Err(format!(
                    "{error}. Some files could not be restored: {}",
                    rollback_errors.join("; ")
                ))
            };
        }
        completed.push(change);
    }
    Ok(())
}

fn replace_checked(path: &Path, expected: Option<&[u8]>, bytes: &[u8]) -> Result<()> {
    if read_optional(path, MAX_MAP_BYTES)?.as_deref() != expected {
        return Err(format!(
            "Source changed during creation: {}",
            path.display()
        ));
    }
    if expected.is_none() {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| format!("Cannot create {}: {error}", path.display()))?;
        let result = file.write_all(bytes).and_then(|()| file.sync_all());
        drop(file);
        if let Err(error) = result {
            let _ = fs::remove_file(path);
            return Err(format!("Cannot write {}: {error}", path.display()));
        }
        return Ok(());
    }
    let temporary = path.with_file_name(format!(".myth-behavior-{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| error.to_string())?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|error| error.to_string())?;
        drop(file);
        if read_optional(path, MAX_MAP_BYTES)?.as_deref() != expected {
            return Err(format!(
                "Source changed during creation: {}",
                path.display()
            ));
        }
        fs::rename(&temporary, path).map_err(|error| error.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_project::{ProjectDocument, ProjectRustSettings};
    use myth_scene_io::{BehaviorSource, BehaviorTypeDescriptor};

    struct Fixture {
        root: PathBuf,
        project: ProjectSession,
    }

    impl Fixture {
        fn new(main: Option<&str>) -> Self {
            let root = std::env::temp_dir()
                .join(format!("myth-behavior-sources-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(root.join("custom-code/src")).unwrap();
            fs::write(
                root.join("custom-code/Cargo.toml"),
                "[package]\nname=\"host\"\nversion=\"0.1.0\"\n",
            )
            .unwrap();
            if let Some(main) = main {
                fs::write(root.join("custom-code/src/main.rs"), main).unwrap();
            }
            fs::write(
                root.join("custom-code/src/behaviors.rs"),
                "// User-modified legacy behavior implementation.\n",
            )
            .unwrap();
            let mut document = ProjectDocument::new("Behavior source tests");
            document.rust = Some(ProjectRustSettings {
                manifest: "custom-code/Cargo.toml".into(),
                package: "host".into(),
                bin: "host".into(),
            });
            let project =
                ProjectSession::create(root.join("test.myth-project.json"), document).unwrap();
            Self { root, project }
        }

        fn code(&self) -> PathBuf {
            self.root.join("custom-code")
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn spec(module: &str, owner: BehaviorOwnerPolicy) -> NewBehaviorSpec {
        NewBehaviorSpec {
            module: module.into(),
            type_id: format!("project.{module}"),
            display_name: format!("Custom {module}"),
            owner,
        }
    }

    #[test]
    fn multiple_types_preserve_legacy_code_and_prior_custom_edits() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        let legacy = fs::read(fixture.code().join("src/behaviors.rs")).unwrap();
        let project_before = fixture.project.document().clone();
        let first = create(
            &fixture.project,
            &spec("camera_rig", BehaviorOwnerPolicy::Node),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        assert!(first.integration.is_none());
        let mut first_code = fs::read_to_string(&first.path).unwrap();
        assert!(first_code.contains("speed"));
        assert!(first_code.contains("BehaviorSource::new(\"src/behaviors/camera_rig.rs\")"));
        first_code.push_str("\n// User-authored follow-camera implementation goes here.\n");
        fs::write(&first.path, &first_code).unwrap();
        let second = create(
            &fixture.project,
            &spec("director", BehaviorOwnerPolicy::Scene),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        assert!(second.integration.is_none());
        assert!(
            fs::read_to_string(&second.path)
                .unwrap()
                .contains("elapsed: f64")
        );
        assert_eq!(fs::read_to_string(&first.path).unwrap(), first_code);
        assert_eq!(
            fs::read(fixture.code().join("src/behaviors.rs")).unwrap(),
            legacy
        );
        assert_eq!(
            fs::read_to_string(fixture.code().join("src/main.rs")).unwrap(),
            GENERATED_MAIN
        );
        let generated = fs::read_to_string(fixture.code().join(GENERATED_FILE)).unwrap();
        assert!(generated.contains("camera_rig::register(registry)?;"));
        assert!(generated.contains("director::register(registry)?;"));
        assert_eq!(fixture.project.document(), &project_before);
        assert_eq!(
            source_for(
                &fixture.project,
                "project.camera_rig",
                &BehaviorCatalog::default()
            )
            .unwrap(),
            first.path
        );
    }

    #[test]
    fn showcase_main_keeps_the_renderer_adapter_through_repeated_additions() {
        for main in [DEMO_MAIN.to_string(), DEMO_MAIN.replace('\n', "\r\n")] {
            let fixture = Fixture::new(Some(&main));
            let source = fs::read(fixture.code().join("src/behaviors.rs")).unwrap();
            for module in ["tour", "camera_tracking"] {
                let created = create(
                    &fixture.project,
                    &spec(module, BehaviorOwnerPolicy::Scene),
                    &BehaviorCatalog::default(),
                )
                .unwrap();
                assert!(created.integration.is_none());
                assert_eq!(
                    fs::read_to_string(fixture.code().join("src/main.rs")).unwrap(),
                    GENERATED_DEMO_MAIN
                );
                assert_eq!(
                    fs::read(fixture.code().join("src/behaviors.rs")).unwrap(),
                    source
                );
            }
        }
    }

    #[test]
    fn customized_showcase_entry_point_is_preserved_with_adapter_integration_hint() {
        let main = DEMO_MAIN.replace(
            "behaviors::run(behaviors::registries()?)",
            "// User-specific launch behavior\n    behaviors::run(behaviors::registries()?)",
        );
        let fixture = Fixture::new(Some(&main));
        let created = create(
            &fixture.project,
            &spec("tour", BehaviorOwnerPolicy::Scene),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        assert!(
            created
                .integration
                .unwrap()
                .contains("Keep your existing preview entry point")
        );
        assert_eq!(
            fs::read_to_string(fixture.code().join("src/main.rs")).unwrap(),
            main
        );
    }

    #[test]
    fn custom_main_and_nonstandard_binary_are_never_rewritten() {
        for main in [Some("fn main() { /* Custom initialization */ }\n"), None] {
            let fixture = Fixture::new(main);
            let created = create(
                &fixture.project,
                &spec("custom", BehaviorOwnerPolicy::Scene),
                &BehaviorCatalog::default(),
            )
            .unwrap();
            assert!(
                created
                    .integration
                    .as_deref()
                    .unwrap()
                    .contains("generated_behaviors::register")
            );
            assert_eq!(
                fs::read_to_string(fixture.code().join("src/main.rs"))
                    .ok()
                    .as_deref(),
                main
            );
            assert!(created.path.is_file());
            assert!(fixture.code().join(GENERATED_FILE).is_file());
        }
    }

    #[test]
    fn cargo_custom_target_keeps_an_unrelated_legacy_main_unchanged() {
        for manifest in [
            "[package]\nname='host'\nversion='0.1.0'\n[[bin]]\nname='host'\npath='src/custom.rs'\n",
            "[package]\nname='host'\nversion='0.1.0'\nautobins=false\n",
            "[package]\nname='different_package'\nversion='0.1.0'\n",
            "[package]\nname='host'\nversion='0.1.0'\n[[bin]]\nname='renamed'\npath='src/main.rs'\n",
            "[workspace]\nmembers=[]\n",
        ] {
            let fixture = Fixture::new(Some(LEGACY_MAIN));
            fs::write(fixture.code().join("Cargo.toml"), manifest).unwrap();
            let created = create(
                &fixture.project,
                &spec("custom", BehaviorOwnerPolicy::Scene),
                &BehaviorCatalog::default(),
            )
            .unwrap();
            assert!(created.integration.is_some(), "{manifest}");
            assert_eq!(
                fs::read_to_string(fixture.code().join("src/main.rs")).unwrap(),
                LEGACY_MAIN
            );
            assert!(created.path.is_file());
        }
    }

    #[test]
    fn explicit_selected_binary_may_upgrade_the_known_main() {
        let mut fixture = Fixture::new(Some(LEGACY_MAIN));
        fixture.project.document_mut().rust.as_mut().unwrap().bin = "preview".into();
        fs::write(fixture.code().join("Cargo.toml"), "[package]\nname='host'\nversion='0.1.0'\nautobins=false\n[[bin]]\nname='preview'\npath='src/main.rs'\n").unwrap();
        let created = create(
            &fixture.project,
            &spec("custom", BehaviorOwnerPolicy::Node),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        assert!(created.integration.is_none());
        assert_eq!(
            fs::read_to_string(fixture.code().join("src/main.rs")).unwrap(),
            GENERATED_MAIN
        );
    }

    #[test]
    fn inferred_different_binary_and_invalid_manifest_do_not_rewrite_main() {
        let mut fixture = Fixture::new(Some(LEGACY_MAIN));
        fixture.project.document_mut().rust.as_mut().unwrap().bin = "different".into();
        let created = create(
            &fixture.project,
            &spec("first", BehaviorOwnerPolicy::Node),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        assert!(created.integration.is_some());
        assert_eq!(
            fs::read_to_string(fixture.code().join("src/main.rs")).unwrap(),
            LEGACY_MAIN
        );
        let before = fs::read(fixture.code().join(GENERATED_FILE)).unwrap();
        fs::write(fixture.code().join("Cargo.toml"), "[package\nname='broken'").unwrap();
        assert!(
            create(
                &fixture.project,
                &spec("second", BehaviorOwnerPolicy::Node),
                &BehaviorCatalog::default(),
            )
            .unwrap_err()
            .contains("Cannot inspect")
        );
        assert!(!fixture.code().join("src/behaviors/second.rs").exists());
        assert_eq!(
            fs::read(fixture.code().join(GENERATED_FILE)).unwrap(),
            before
        );
    }

    #[test]
    fn legacy_crlf_main_can_upgrade_without_touching_behavior_code() {
        let fixture = Fixture::new(Some(&LEGACY_MAIN.replace('\n', "\r\n")));
        let result = create(
            &fixture.project,
            &spec("camera_rig", BehaviorOwnerPolicy::Node),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        assert!(result.integration.is_none());
        assert_eq!(
            fs::read_to_string(fixture.code().join("src/main.rs")).unwrap(),
            GENERATED_MAIN
        );
    }

    #[test]
    fn crlf_generated_registration_can_add_another_type() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        let first = create(
            &fixture.project,
            &spec("first", BehaviorOwnerPolicy::Node),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        let first_source = fs::read(&first.path).unwrap();
        let generated_path = fixture.code().join(GENERATED_FILE);
        let generated = fs::read_to_string(&generated_path).unwrap();
        // Git checkout and Windows editors may change line endings without
        // changing any generated declarations or registration calls.
        fs::write(&generated_path, generated.replace('\n', "\r\n")).unwrap();
        create(
            &fixture.project,
            &spec("second", BehaviorOwnerPolicy::Scene),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        let generated = fs::read_to_string(&generated_path).unwrap();
        assert!(generated.contains("first::register(registry)?;"));
        assert!(generated.contains("second::register(registry)?;"));
        assert_eq!(fs::read(first.path).unwrap(), first_source);
    }

    #[test]
    fn names_are_portable_and_user_strings_are_literal_rust_data() {
        for module in [
            "",
            "../escape",
            "Uppercase",
            "a-b",
            "9test",
            "mod",
            "self",
            "gen",
            "async",
            "con",
            "lpt9",
            "com1",
        ] {
            assert!(
                spec(module, BehaviorOwnerPolicy::Node).validate().is_err(),
                "{module}"
            );
        }
        let mut candidate = spec("camera_rig", BehaviorOwnerPolicy::Node);
        candidate.display_name = "镜头 \"close-up\" __SOURCE_PATH__".into();
        candidate.validate().unwrap();
        let source = behavior_source(&candidate);
        assert!(source.contains("镜头 \\\"close-up\\\" __SOURCE_PATH__"));
        assert!(source.contains("BehaviorSource::new(\"src/behaviors/camera_rig.rs\")"));
        candidate.type_id = "project.\"; panic!()".into();
        assert!(candidate.validate().is_err());
        candidate.type_id = "myth.existing".into();
        assert!(candidate.validate().is_err());
        candidate.type_id = "project.camera".into();
        candidate.owner = BehaviorOwnerPolicy::Any;
        assert!(candidate.validate().is_err());
    }

    #[test]
    fn catalog_types_map_types_and_existing_source_files_cannot_be_overwritten() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        let initial = spec("camera_rig", BehaviorOwnerPolicy::Node);
        let mut catalog = BehaviorCatalog::default();
        catalog
            .types
            .push(BehaviorTypeDescriptor::opaque(&initial.type_id, 1));
        assert!(create(&fixture.project, &initial, &catalog).is_err());
        assert!(!fixture.code().join(MAP_FILE).exists());
        create(&fixture.project, &initial, &BehaviorCatalog::default()).unwrap();
        let generated = fs::read(fixture.code().join(GENERATED_FILE)).unwrap();
        let mut duplicate = spec("different_module", BehaviorOwnerPolicy::Scene);
        duplicate.type_id.clone_from(&initial.type_id);
        assert!(create(&fixture.project, &duplicate, &BehaviorCatalog::default()).is_err());
        duplicate = spec("camera_rig", BehaviorOwnerPolicy::Scene);
        duplicate.type_id = "project.different_type".into();
        assert!(create(&fixture.project, &duplicate, &BehaviorCatalog::default()).is_err());
        fs::write(
            fixture.code().join("src/behaviors/Existing.rs"),
            "user code",
        )
        .unwrap();
        assert!(
            create(
                &fixture.project,
                &spec("existing", BehaviorOwnerPolicy::Node),
                &BehaviorCatalog::default()
            )
            .is_err()
        );
        assert_eq!(
            fs::read_to_string(fixture.code().join("src/behaviors/Existing.rs")).unwrap(),
            "user code"
        );
        assert_eq!(
            fs::read(fixture.code().join(GENERATED_FILE)).unwrap(),
            generated
        );
    }

    #[test]
    fn user_modified_generated_file_and_incomplete_maps_fail_before_creation() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        create(
            &fixture.project,
            &spec("first", BehaviorOwnerPolicy::Node),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        fs::write(fixture.code().join(GENERATED_FILE), "// User changes\n").unwrap();
        assert!(
            create(
                &fixture.project,
                &spec("second", BehaviorOwnerPolicy::Node),
                &BehaviorCatalog::default()
            )
            .unwrap_err()
            .contains("edited outside")
        );
        assert!(!fixture.code().join("src/behaviors/second.rs").exists());
        assert_eq!(
            fs::read_to_string(fixture.code().join(GENERATED_FILE)).unwrap(),
            "// User changes\n"
        );
        fs::remove_file(fixture.code().join(MAP_FILE)).unwrap();
        assert!(
            create(
                &fixture.project,
                &spec("second", BehaviorOwnerPolicy::Node),
                &BehaviorCatalog::default()
            )
            .unwrap_err()
            .contains("incomplete")
        );
        assert!(!fixture.code().join("src/behaviors/second.rs").exists());
    }

    #[test]
    fn later_write_failure_rolls_back_created_and_replaced_files() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        let existing = fixture.code().join("src/behaviors.rs");
        let before = fs::read(&existing).unwrap();
        let fresh = fixture.code().join("src/new.rs");
        let changes = vec![
            FileChange {
                path: existing.clone(),
                before: Some(before.clone()),
                after: b"updated".to_vec(),
            },
            FileChange {
                path: fresh.clone(),
                before: None,
                after: b"created".to_vec(),
            },
            FileChange {
                path: fixture.code().join("missing-parent/failure.rs"),
                before: None,
                after: b"cannot be written".to_vec(),
            },
        ];
        assert!(commit_changes(&changes).is_err());
        assert_eq!(fs::read(existing).unwrap(), before);
        assert!(!fresh.exists());
        assert!(
            fs::read_dir(fixture.code().join("src"))
                .unwrap()
                .all(|entry| !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".myth-behavior-"))
        );
    }

    #[test]
    fn catalog_source_wins_over_map_and_missing_metadata_has_legacy_fallback() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        create(
            &fixture.project,
            &spec("camera_rig", BehaviorOwnerPolicy::Node),
            &BehaviorCatalog::default(),
        )
        .unwrap();
        let replacement = fixture.code().join("src/alternative.rs");
        fs::write(&replacement, "// Moved custom source\n").unwrap();
        let mut catalog = BehaviorCatalog::default();
        catalog.sources.insert(
            "project.camera_rig".into(),
            BehaviorSource::new("src/alternative.rs"),
        );
        assert_eq!(
            source_for(&fixture.project, "project.camera_rig", &catalog)
                .unwrap()
                .canonicalize()
                .unwrap(),
            replacement.canonicalize().unwrap()
        );
        assert_eq!(
            source_for(&fixture.project, "project.spinner", &catalog)
                .unwrap()
                .canonicalize()
                .unwrap(),
            fixture
                .code()
                .join("src/behaviors.rs")
                .canonicalize()
                .unwrap()
        );
        catalog.sources.insert(
            "project.camera_rig".into(),
            BehaviorSource::new("../escape.rs"),
        );
        assert!(source_for(&fixture.project, "project.camera_rig", &catalog).is_err());
        catalog.sources.insert(
            "project.camera_rig".into(),
            BehaviorSource::new("src/missing.rs"),
        );
        assert!(source_for(&fixture.project, "project.camera_rig", &catalog).is_err());
    }

    #[test]
    fn configured_code_directory_and_relative_sources_must_stay_inside_project() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        assert_eq!(
            project_code(&fixture.project)
                .unwrap()
                .canonicalize()
                .unwrap(),
            fixture.code().canonicalize().unwrap()
        );
        for relative in ["../outside.rs", "/absolute.rs", "C:/outside.rs"] {
            assert!(
                resolve_inside(fixture.project.root(), &fixture.code(), Path::new(relative))
                    .is_err()
            );
        }
        let mut invalid = fixture.project.clone();
        invalid.document_mut().rust.as_mut().unwrap().manifest = "../outside/Cargo.toml".into();
        assert!(project_code(&invalid).is_err());
    }

    #[test]
    fn linked_source_directory_cannot_escape_project() {
        let fixture = Fixture::new(Some(LEGACY_MAIN));
        let outside = Fixture::new(None);
        let link = fixture.code().join("src/behaviors");
        #[cfg(windows)]
        let result = std::os::windows::fs::symlink_dir(&outside.root, &link);
        #[cfg(unix)]
        let result = std::os::unix::fs::symlink(&outside.root, &link);
        #[cfg(any(windows, unix))]
        if let Err(error) = result {
            if error.kind() == std::io::ErrorKind::PermissionDenied
                || error.raw_os_error() == Some(1314)
            {
                eprintln!("Skipping symlink creation: host privilege unavailable: {error}");
                return;
            }
            panic!("creating source symlink failed: {error}");
        }
        #[cfg(any(windows, unix))]
        {
            assert!(
                create(
                    &fixture.project,
                    &spec("escape", BehaviorOwnerPolicy::Node),
                    &BehaviorCatalog::default()
                )
                .is_err()
            );
            assert!(!outside.root.join("escape.rs").exists());
            assert!(!fixture.code().join(MAP_FILE).exists());
            let mut catalog = BehaviorCatalog::default();
            fs::write(outside.root.join("linked.rs"), "external source").unwrap();
            catalog.sources.insert(
                "project.linked".into(),
                BehaviorSource::new("src/behaviors/linked.rs"),
            );
            assert!(source_for(&fixture.project, "project.linked", &catalog).is_err());
        }
    }
}
