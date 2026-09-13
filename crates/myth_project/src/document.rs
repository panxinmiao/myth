use std::{collections::HashSet, fmt, path::PathBuf, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uuid::Uuid;

use crate::{Result, invalid};

pub const PROJECT_SCHEMA_VERSION: u32 = 1;
const MAX_SCENES: usize = 4096;
const MAX_NAME_BYTES: usize = 512;

macro_rules! persistent_id {
    ($name:ident) => {
        /// Persistent identity, independent of a display name or runtime handle.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(Uuid);

        impl $name {
            #[must_use]
            pub fn new() -> Self {
                Self(Uuid::new_v4())
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(formatter)
            }
        }

        impl FromStr for $name {
            type Err = uuid::Error;

            fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
                Uuid::parse_str(text).map(Self)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                serializer.collect_str(self)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(
                deserializer: D,
            ) -> std::result::Result<Self, D::Error> {
                String::deserialize(deserializer)?
                    .parse()
                    .map_err(serde::de::Error::custom)
            }
        }
    };
}

persistent_id!(ProjectId);
persistent_id!(SceneId);

/// Shared output settings; navigation camera overrides belong to the editor.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectRendererSettings {
    pub anisotropy_clamp: u16,
}

impl Default for ProjectRendererSettings {
    fn default() -> Self {
        Self {
            anisotropy_clamp: 4,
        }
    }
}

impl ProjectRendererSettings {
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.anisotropy_clamp, 1 | 2 | 4 | 8 | 16) {
            return Err(invalid("anisotropy_clamp must be 1, 2, 4, 8, or 16"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectScene {
    pub id: SceneId,
    pub name: String,
    /// Portable, forward-slash separated path relative to the manifest directory.
    pub path: PathBuf,
}

impl ProjectScene {
    #[must_use]
    pub fn new(name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            id: SceneId::new(),
            name: name.into(),
            path: path.into(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectDocument {
    pub schema_version: u32,
    pub project_id: ProjectId,
    pub name: String,
    pub startup_scene: Option<SceneId>,
    pub scenes: Vec<ProjectScene>,
    #[serde(default)]
    pub renderer: ProjectRendererSettings,
    /// Project-owned Rust executable implementing the Myth preview protocol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rust: Option<ProjectRustSettings>,
}

/// Portable build configuration. The editor invokes Cargo directly, never a shell.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectRustSettings {
    pub manifest: PathBuf,
    pub package: String,
    pub bin: String,
}

impl ProjectRustSettings {
    pub fn validate(&self) -> Result<()> {
        crate::file::validate_relative_path(&self.manifest)?;
        if self
            .manifest
            .file_name()
            .is_none_or(|name| name != "Cargo.toml")
        {
            return Err(invalid(
                "Rust manifest must name a Cargo.toml inside the project",
            ));
        }
        for name in [&self.package, &self.bin] {
            if name.is_empty()
                || name.len() > 128
                || !name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
            {
                return Err(invalid(
                    "Rust package and binary names must contain letters, digits, '-' or '_'",
                ));
            }
        }
        Ok(())
    }
}

impl ProjectDocument {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            project_id: ProjectId::new(),
            name: name.into(),
            startup_scene: None,
            scenes: Vec::new(),
            renderer: ProjectRendererSettings::default(),
            rust: None,
        }
    }

    #[must_use]
    pub fn scene(&self, id: SceneId) -> Option<&ProjectScene> {
        self.scenes.iter().find(|scene| scene.id == id)
    }

    pub fn scene_mut(&mut self, id: SceneId) -> Option<&mut ProjectScene> {
        self.scenes.iter_mut().find(|scene| scene.id == id)
    }

    /// Validate document structure without accessing the filesystem.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PROJECT_SCHEMA_VERSION {
            return Err(invalid(format!(
                "unsupported schema version {}; expected {PROJECT_SCHEMA_VERSION}",
                self.schema_version
            )));
        }
        if self.project_id.0.is_nil() {
            return Err(invalid("project_id must not be the nil UUID"));
        }
        validate_name(&self.name, "project")?;
        self.renderer.validate()?;
        if let Some(rust) = &self.rust {
            rust.validate()?;
        }
        if self.scenes.len() > MAX_SCENES {
            return Err(invalid(format!(
                "scene catalog exceeds {MAX_SCENES} entries"
            )));
        }
        let mut ids = HashSet::new();
        let mut paths = HashSet::new();
        for scene in &self.scenes {
            validate_name(&scene.name, "scene")?;
            if scene.id.0.is_nil() || !ids.insert(scene.id) {
                return Err(invalid(format!("nil or duplicate scene ID {}", scene.id)));
            }
            let path = crate::file::validate_relative_path(&scene.path)?;
            // Case-only file aliases are not portable between supported hosts.
            if !paths.insert(path.to_lowercase()) {
                return Err(invalid(format!("duplicate scene path {path}")));
            }
        }
        if let Some(startup) = self.startup_scene
            && !ids.contains(&startup)
        {
            return Err(invalid(format!(
                "startup scene {startup} is absent from the catalog"
            )));
        }
        if !self.scenes.is_empty() && self.startup_scene.is_none() {
            return Err(invalid("a non-empty project must select a startup scene"));
        }
        Ok(())
    }
}

fn validate_name(name: &str, kind: &str) -> Result<()> {
    if name.trim().is_empty() || name.len() > MAX_NAME_BYTES || name.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{kind} name must contain 1–{MAX_NAME_BYTES} bytes and no control characters"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod rust_project_tests {
    use super::*;

    #[test]
    fn rust_build_configuration_is_optional_and_portable() {
        let document = ProjectDocument::new("Legacy project");
        let json = serde_json::to_value(&document).unwrap();
        assert!(json.get("rust").is_none());
        assert!(
            serde_json::from_value::<ProjectDocument>(json)
                .unwrap()
                .rust
                .is_none()
        );
        let mut settings = ProjectRustSettings {
            manifest: "code/Cargo.toml".into(),
            package: "project-host".into(),
            bin: "project-host".into(),
        };
        settings.validate().unwrap();
        settings.manifest = "../Cargo.toml".into();
        assert!(settings.validate().is_err());
        settings.manifest = "code/Cargo.toml".into();
        settings.bin = "host --release".into();
        assert!(settings.validate().is_err());
    }
}
