//! Standard project-directory scaffolding owned by the editor toolchain.

use std::io::Write;
use std::path::{Path, PathBuf};

use myth_project::{ProjectDocument, ProjectError, ProjectSession, Result};

const STAGING_PREFIX: &str = ".myth-project-create-";

/// Owns an isolated, same-parent project build until its directory is published.
/// Dropping an unfinished build removes only this original temporary directory.
pub struct StagedProject {
    root: PathBuf,
    target: PathBuf,
    identity: Option<same_file::Handle>,
    retain: bool,
}

impl StagedProject {
    /// Prepare the destination without writing project contents into it. A newly
    /// created target may remain empty after failure and can be reused directly.
    pub fn create(root: &Path, document: ProjectDocument) -> Result<(ProjectSession, Self)> {
        document.validate()?;
        let target = ProjectSession::create_in_directory(root, document.clone())?;
        require_empty_directory(target.root())?;
        let parent = target.root().parent().ok_or_else(|| {
            ProjectError::Invalid("A project directory needs a parent directory.".into())
        })?;
        let root = parent.join(format!("{STAGING_PREFIX}{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root)?;
        let identity = match same_file::Handle::from_path(&root) {
            Ok(identity) => identity,
            Err(error) => {
                let _ = std::fs::remove_dir(&root);
                return Err(error.into());
            }
        };
        let staging = Self {
            root,
            target: target.root().to_path_buf(),
            identity: Some(identity),
            retain: false,
        };
        let project = create(&staging.root, document)?;
        Ok((project, staging))
    }

    /// Publish a complete project. If the destination changed or rename fails,
    /// keep the completed build and report its location instead of deleting it.
    pub fn publish(mut self) -> Result<PathBuf> {
        if !self.owns_directory() {
            return Err(ProjectError::Invalid(
                "Temporary project directory changed; publication was cancelled.".into(),
            ));
        }
        // Only promise recovery of a completed build after checking its saved
        // catalog. Invalid unfinished output follows the usual Drop cleanup.
        ProjectSession::open(&self.root)?;
        self.retain = true;
        let result = (|| -> Result<()> {
            match std::fs::symlink_metadata(&self.target) {
                Ok(_) => {
                    require_empty_directory(&self.target)?;
                    // remove_dir can remove only an empty directory. Files added
                    // after the check prevent publication rather than being lost.
                    std::fs::remove_dir(&self.target)?;
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            // Release the directory handle before renaming on Windows.
            drop(self.identity.take());
            std::fs::rename(&self.root, &self.target)?;
            Ok(())
        })();
        result.map_err(|error| {
            ProjectError::Invalid(format!(
                "Project publication did not complete: {error}. The completed project remains in {}. Open that directory to recover it, or move it to a new empty destination. Existing destination files were not removed.",
                self.root.display(),
            ))
        })?;
        Ok(self.target.clone())
    }

    fn owns_directory(&self) -> bool {
        self.identity.as_ref().is_some_and(|identity| {
            regular_directory(&self.root).is_ok()
                && same_file::Handle::from_path(&self.root)
                    .is_ok_and(|current| &current == identity)
        })
    }
}

impl Drop for StagedProject {
    fn drop(&mut self) {
        if self.retain || !self.owns_directory() {
            return;
        }
        drop(self.identity.take());
        if let Err(error) = std::fs::remove_dir_all(&self.root) {
            log::warn!(
                "Could not remove temporary project directory {}: {error}",
                self.root.display()
            );
        }
    }
}

fn regular_directory(path: &Path) -> Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    let linked = metadata.file_type().is_symlink();
    #[cfg(windows)]
    let linked = {
        use std::os::windows::fs::MetadataExt;
        linked || metadata.file_attributes() & 0x400 != 0
    };
    if linked || !metadata.is_dir() {
        return Err(ProjectError::Invalid(format!(
            "Project destination must be a regular directory: {}",
            path.display(),
        )));
    }
    Ok(())
}

fn require_empty_directory(path: &Path) -> Result<()> {
    regular_directory(path)?;
    if std::fs::read_dir(path)?.next().transpose()?.is_some() {
        return Err(ProjectError::Invalid(
            "Create project needs a new or empty directory. Use Open project for existing projects."
                .into(),
        ));
    }
    Ok(())
}

/// Prepare a new project in a new or empty directory. The manifest is published
/// only after the caller has successfully saved its initial scenes.
pub fn create(root: &Path, document: ProjectDocument) -> Result<ProjectSession> {
    document.validate()?;
    let project = ProjectSession::create_in_directory(root, document)?;
    require_empty_directory(project.root())?;
    for directory in [
        myth_project::SCENES_DIRECTORY,
        myth_project::ASSETS_DIRECTORY,
    ] {
        std::fs::create_dir(project.root().join(directory))?;
    }
    for (name, contents) in [
        ("README.md", include_str!("templates/project_readme.md")),
        (".gitignore", "/.myth-editor/\n/code/target/\n"),
    ] {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(project.root().join(name))?;
        file.write_all(contents.as_bytes())?;
    }
    Ok(project)
}
