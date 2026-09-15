use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

use crate::{MAX_PROJECT_BYTES, PROJECT_MANIFEST_FILE, ProjectDocument, Result, invalid};

/// Resolve a project directory or an explicitly selected existing manifest.
///
/// A directory's standard manifest takes precedence. Without it, exactly one
/// top-level `*.myth-project.json` legacy manifest is accepted. This never
/// searches child directories, renames files, or changes their contents.
pub fn resolve_project_manifest(path: impl AsRef<Path>) -> Result<PathBuf> {
    let path = path.as_ref();
    if fs::symlink_metadata(path)?.is_dir() {
        let root = canonical_root(path)?;
        return find_manifest(&root)?.ok_or_else(|| {
            invalid(format!(
                "no project manifest found in {}; expected {PROJECT_MANIFEST_FILE} or one legacy *.myth-project.json file",
                root.display()
            ))
        });
    }
    let (path, _) = manifest_path(path)?;
    check_regular_file(&path, true)?;
    Ok(path)
}

pub(crate) fn find_manifest(root: &Path) -> Result<Option<PathBuf>> {
    let standard = root.join(PROJECT_MANIFEST_FILE);
    match fs::symlink_metadata(&standard) {
        Ok(_) => {
            check_regular_file(&standard, true)?;
            return Ok(Some(standard));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    let mut candidates = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.to_ascii_lowercase().ends_with(".myth-project.json"))
        {
            check_regular_file(&entry.path(), true)?;
            candidates.push(entry.path());
        }
    }
    candidates.sort();
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(candidates.pop()),
        _ => Err(invalid(format!(
            "multiple project manifests found in {}; open a manifest file explicitly: {}",
            root.display(),
            candidates
                .iter()
                .filter_map(|path| path.file_name())
                .map(|name| name.to_string_lossy())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// Create missing root components one at a time, validating the existing parent
/// before writing through it. In particular, do not create a project below a
/// link or reparse point simply because its final directory does not exist yet.
pub(crate) fn create_root(path: &Path) -> Result<PathBuf> {
    match fs::symlink_metadata(path) {
        Ok(_) => canonical_root(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parent = path
                .parent()
                .ok_or_else(|| invalid("project directory has no parent"))?;
            let name = path
                .file_name()
                .ok_or_else(|| invalid("project directory needs a name"))?;
            let parent = create_root(parent)?;
            let root = parent.join(name);
            match fs::create_dir(&root) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
            canonical_root(&root)
        }
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn ordinary_path(path: PathBuf) -> PathBuf {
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

fn is_link(metadata: &fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub(crate) fn canonical_root(path: &Path) -> Result<PathBuf> {
    let metadata = fs::symlink_metadata(path)?;
    if is_link(&metadata) || !metadata.is_dir() {
        return Err(invalid(
            "project root must be a regular directory, not a link",
        ));
    }
    Ok(ordinary_path(fs::canonicalize(path)?))
}

pub(crate) fn manifest_path(path: &Path) -> Result<(PathBuf, PathBuf)> {
    let absolute = std::path::absolute(path)?;
    let parent = absolute
        .parent()
        .ok_or_else(|| invalid("manifest has no parent directory"))?;
    let name = absolute
        .file_name()
        .ok_or_else(|| invalid("manifest needs a filename"))?;
    let root = canonical_root(parent)?;
    let path = root.join(name);
    check_regular_file(&path, false)?;
    Ok((path, root))
}

pub(crate) fn validate_relative_path(path: &Path) -> Result<&str> {
    let text = path
        .to_str()
        .ok_or_else(|| invalid("scene path must be UTF-8"))?;
    if text.is_empty() || text.len() > 4096 || path.is_absolute() || text.contains('\\') {
        return Err(invalid(format!(
            "scene path must be a portable relative path: {text}"
        )));
    }
    for part in text.split('/') {
        if part.is_empty()
            || matches!(part, "." | "..")
            || part.ends_with(['.', ' '])
            || part
                .chars()
                .any(|ch| ch.is_control() || ":*?\"<>|".contains(ch))
        {
            return Err(invalid(format!("invalid scene path component in {text}")));
        }
        // Device names are aliases on Windows, including when an extension exists.
        let stem = part.split('.').next().unwrap_or(part).to_ascii_uppercase();
        if matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || (stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && matches!(stem.as_bytes()[3], b'1'..=b'9'))
        {
            return Err(invalid(format!("reserved scene path component in {text}")));
        }
    }
    if path
        .components()
        .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(invalid(format!(
            "scene path may not escape its project: {text}"
        )));
    }
    Ok(text)
}

pub(crate) fn resolve(root: &Path, relative: &Path, require_exists: bool) -> Result<PathBuf> {
    validate_relative_path(relative)?;
    let current_root = canonical_root(root)?;
    if current_root != root {
        return Err(invalid("project root changed since the project was opened"));
    }
    let mut path = root.to_path_buf();
    let count = relative.components().count();
    for (index, component) in relative.components().enumerate() {
        path.push(component.as_os_str());
        match fs::symlink_metadata(&path) {
            Ok(metadata) => {
                if is_link(&metadata) {
                    return Err(invalid(format!(
                        "scene path contains a link or reparse point: {}",
                        path.display()
                    )));
                }
                let last = index + 1 == count;
                if (last && !metadata.is_file()) || (!last && !metadata.is_dir()) {
                    return Err(invalid(format!(
                        "scene path is not a regular {}: {}",
                        if last { "file" } else { "directory" },
                        path.display()
                    )));
                }
                let canonical = ordinary_path(fs::canonicalize(&path)?);
                if !canonical.starts_with(root) || canonical == root {
                    return Err(invalid(format!(
                        "scene path resolves outside its project: {}",
                        path.display()
                    )));
                }
                path = canonical;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && !require_exists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(path)
}

pub(crate) fn check_regular_file(path: &Path, require_exists: bool) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if is_link(&metadata) || !metadata.is_file() => Err(invalid(format!(
            "manifest must be a regular file, not a link or directory: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && !require_exists => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn read(path: &Path) -> Result<ProjectDocument> {
    check_regular_file(path, true)?;
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(invalid("project manifest exceeds the 1 MiB limit"));
    }
    Ok(serde_json::from_slice(&bytes)?)
}

pub(crate) fn write(path: &Path, document: &ProjectDocument) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(document)?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(invalid("project manifest exceeds the 1 MiB limit"));
    }
    check_regular_file(path, false)?;
    let parent = path
        .parent()
        .ok_or_else(|| invalid("manifest has no parent directory"))?;
    let temporary = parent.join(format!(".myth-project-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        check_regular_file(path, false)?;
        // Same-directory replacement keeps the previous manifest intact on failure.
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}
