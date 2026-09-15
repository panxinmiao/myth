use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{PROJECT_MANIFEST_FILE, ProjectDocument, Result, SceneId, file, invalid};

/// One manifest and its last successfully saved authoring state.
///
/// Edit a clone, save scene files first, then save and install the candidate
/// session. Failures leave the caller's current project and dirty baseline intact.
#[derive(Clone, Debug)]
pub struct ProjectSession {
    document: Arc<ProjectDocument>,
    saved: Option<Arc<ProjectDocument>>,
    path: PathBuf,
    root: PathBuf,
}

impl ProjectSession {
    /// Prepare a project directory using the standard manifest filename.
    ///
    /// Missing root directories are created, but the manifest is not written
    /// until [`Self::save`]. Existing unrelated contents are retained, and an
    /// existing standard or legacy manifest prevents creation. Tools create
    /// conventional content and code subdirectories when needed; this method
    /// does not copy assets or change scene resource paths.
    pub fn create_in_directory(root: impl AsRef<Path>, document: ProjectDocument) -> Result<Self> {
        document.validate()?;
        let root = file::create_root(&std::path::absolute(root.as_ref())?)?;
        if let Some(path) = file::find_manifest(&root)? {
            return Err(invalid(format!(
                "project manifest already exists: {}",
                path.display()
            )));
        }
        Self::create(root.join(PROJECT_MANIFEST_FILE), document)
    }

    /// Prepare a new project at a fixed manifest path. The root must exist;
    /// catalog scene files may be created before the first save.
    pub fn create(path: impl AsRef<Path>, document: ProjectDocument) -> Result<Self> {
        let (path, root) = file::manifest_path(path.as_ref())?;
        if path.try_exists()? {
            return Err(invalid(format!(
                "project manifest already exists: {}",
                path.display()
            )));
        }
        let session = Self {
            document: Arc::new(document),
            saved: None,
            path,
            root,
        };
        session.validate_for_save()?;
        Ok(session)
    }

    /// Open a project directory or an explicit legacy manifest file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = file::resolve_project_manifest(path)?;
        let (path, root) = file::manifest_path(&path)?;
        let document = Arc::new(file::read(&path)?);
        let session = Self {
            saved: Some(document.clone()),
            document,
            path,
            root,
        };
        session.validate()?;
        Ok(session)
    }

    #[must_use]
    pub fn document(&self) -> &ProjectDocument {
        &self.document
    }

    pub fn document_mut(&mut self) -> &mut ProjectDocument {
        Arc::make_mut(&mut self.document)
    }

    /// The manifest file location. Retained for existing file-based callers.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The resolved manifest file, even when the project was opened by directory.
    #[must_use]
    pub fn manifest_path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.saved.as_ref() != Some(&self.document)
    }

    /// Commit only to the original manifest location. Copying projects requires
    /// a separate explicit dependency and scene relocation workflow.
    pub fn save(&mut self) -> Result<()> {
        self.validate()?;
        file::write(&self.path, &self.document)?;
        self.saved = Some(self.document.clone());
        Ok(())
    }

    pub fn resolve_scene(&self, id: SceneId) -> Result<PathBuf> {
        let scene = self
            .document
            .scene(id)
            .ok_or_else(|| invalid(format!("unknown scene {id}")))?;
        self.resolve_scene_path(&scene.path, true)
    }

    pub fn resolve_scene_path(&self, relative: &Path, require_exists: bool) -> Result<PathBuf> {
        let path = file::resolve(&self.root, relative, require_exists)?;
        if path == self.path {
            return Err(invalid("a scene cannot use the project manifest file"));
        }
        Ok(path)
    }

    /// Convert an absolute project-contained destination into a portable catalog
    /// path, checking each existing ancestor before a caller writes the scene.
    pub fn relative_scene_path(&self, path: &Path) -> Result<PathBuf> {
        let absolute = file::ordinary_path(std::path::absolute(path)?);
        let relative = self.strip_root(&absolute)?;
        let relative = portable_path(&relative)?;
        self.resolve_scene_path(&relative, false)?;
        Ok(relative)
    }

    fn strip_root(&self, absolute: &Path) -> Result<PathBuf> {
        if let Ok(relative) = absolute.strip_prefix(&self.root) {
            return Ok(relative.to_path_buf());
        }
        #[cfg(windows)]
        {
            // File dialogs may spell a drive or directory with different case.
            // Canonicalize only that root prefix, preserving the scene's raw
            // components so a symlink below the root cannot be hidden by it.
            let root_count = self.root.components().count();
            let candidate_root: PathBuf = absolute.components().take(root_count).collect();
            if let Ok(actual) = file::canonical_root(&candidate_root)
                && actual == self.root
            {
                return Ok(absolute.components().skip(root_count).collect());
            }
        }
        Err(invalid(format!(
            "scene must be inside project directory {}",
            self.root.display()
        )))
    }

    /// Full validation for opening or committing the catalog. Scene entries must
    /// already exist, ensuring a saved manifest never points at pending writes.
    pub fn validate(&self) -> Result<()> {
        self.validate_paths(true)
    }

    /// Preflight before creating scene files. Missing paths are allowed, but
    /// document errors, aliases and unsafe existing ancestors are still rejected.
    pub fn validate_for_save(&self) -> Result<()> {
        self.validate_paths(false)
    }

    fn validate_paths(&self, require_exists: bool) -> Result<()> {
        self.document.validate()?;
        if file::canonical_root(&self.root)? != self.root {
            return Err(invalid("project root changed since the project was opened"));
        }
        file::check_regular_file(&self.path, false)?;
        let mut files = HashSet::new();
        #[cfg(any(unix, windows))]
        let mut identities = std::collections::HashMap::new();
        #[cfg(any(unix, windows))]
        check_file_identity(&self.path, &mut identities)?;
        for scene in &self.document.scenes {
            let resolved = self.resolve_scene_path(&scene.path, require_exists)?;
            if !files.insert(resolved.clone()) {
                return Err(invalid(format!(
                    "scene entries resolve to the same file: {}",
                    resolved.display()
                )));
            }
            #[cfg(any(unix, windows))]
            check_file_identity(&resolved, &mut identities)?;
        }
        Ok(())
    }
}

#[cfg(any(unix, windows))]
fn check_file_identity(
    path: &Path,
    identities: &mut std::collections::HashMap<u64, Vec<PathBuf>>,
) -> Result<()> {
    use std::hash::{Hash, Hasher};

    let handle = match same_file::Handle::from_path(path) {
        Ok(handle) => handle,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    handle.hash(&mut hash);
    let candidates = identities.entry(hash.finish()).or_default();
    // Keep paths instead of open handles to avoid exhausting file descriptor
    // limits for large catalogs; only matching hashes need another file open.
    for candidate in candidates.iter() {
        if handle == same_file::Handle::from_path(candidate)? {
            return Err(invalid(format!(
                "project entries alias the same file: {} and {}",
                candidate.display(),
                path.display()
            )));
        }
    }
    candidates.push(path.to_path_buf());
    Ok(())
}

fn portable_path(path: &Path) -> Result<PathBuf> {
    let text = path
        .to_str()
        .ok_or_else(|| invalid("scene path must be UTF-8"))?;
    let text = if cfg!(windows) {
        text.replace('\\', "/")
    } else {
        text.to_owned()
    };
    let path = PathBuf::from(text);
    file::validate_relative_path(&path)?;
    Ok(path)
}
