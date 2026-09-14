//! Portable authoring metadata. A catalog describes forms, never executable code.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    BehaviorAssetKind, BehaviorDocument, BehaviorOwner, BehaviorPhase, Result, SceneIoError,
};

pub const BEHAVIOR_CATALOG_VERSION: u32 = 1;

/// Location of a behavior implementation, relative to its Cargo manifest.
/// This is navigation metadata only; catalogs never execute or read source files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorSource {
    /// Portable UTF-8 path using forward slashes, for example `src/behaviors/orbit.rs`.
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
}

impl BehaviorSource {
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            line: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let Some(path) = self.path.to_str() else {
            return Err(invalid("behavior source path must be UTF-8"));
        };
        if path.is_empty()
            || path.len() > 4096
            || path.chars().any(char::is_control)
            || path.contains(['\\', ':', '<', '>', '"', '|', '?', '*'])
            || path.split('/').any(|part| {
                part.is_empty()
                    || matches!(part, "." | "..")
                    || part.ends_with(['.', ' '])
                    || is_windows_device_name(part)
            })
            || Path::new(path).extension().is_none_or(|ext| ext != "rs")
        {
            return Err(invalid(
                "behavior source must be a portable relative .rs path using forward slashes",
            ));
        }
        if self.line == Some(0) {
            return Err(invalid("behavior source line must be positive"));
        }
        Ok(())
    }
}

fn is_windows_device_name(component: &str) -> bool {
    let stem = component.split('.').next().unwrap_or_default();
    let stem = stem.to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || stem
            .strip_prefix("COM")
            .is_some_and(is_windows_device_digit)
        || stem
            .strip_prefix("LPT")
            .is_some_and(is_windows_device_digit)
}

fn is_windows_device_digit(suffix: &str) -> bool {
    matches!(
        suffix,
        "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
    )
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviorOwnerPolicy {
    Scene,
    Node,
    #[default]
    Any,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum BehaviorFieldKind {
    Bool,
    Float {
        min: Option<f64>,
        max: Option<f64>,
        step: f64,
    },
    Int {
        min: Option<i64>,
        max: Option<i64>,
    },
    String,
    Enum {
        variants: Vec<String>,
    },
    Vec3,
    Color3,
    Color4,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorFieldDescriptor {
    pub name: String,
    pub label: String,
    pub description: String,
    pub kind: BehaviorFieldKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorNodeField {
    pub name: String,
    pub label: String,
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorAssetField {
    pub name: String,
    pub label: String,
    pub required: bool,
    pub kind: BehaviorAssetKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorTypeDescriptor {
    pub type_id: String,
    pub version: u32,
    pub name: String,
    pub description: String,
    pub owner: BehaviorOwnerPolicy,
    pub default_phase: BehaviorPhase,
    pub defaults: Value,
    pub default_state: Option<Value>,
    pub fields: Vec<BehaviorFieldDescriptor>,
    pub node_refs: Vec<BehaviorNodeField>,
    pub asset_refs: Vec<BehaviorAssetField>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorCatalog {
    pub schema_version: u32,
    pub types: Vec<BehaviorTypeDescriptor>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sources: BTreeMap<String, BehaviorSource>,
}

impl Default for BehaviorCatalog {
    fn default() -> Self {
        Self {
            schema_version: BEHAVIOR_CATALOG_VERSION,
            types: Vec::new(),
            sources: BTreeMap::new(),
        }
    }
}

impl BehaviorCatalog {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != BEHAVIOR_CATALOG_VERSION || self.types.len() > 4096 {
            return Err(invalid(
                "unsupported catalog version or excessive type count",
            ));
        }
        let mut ids = BTreeSet::new();
        for descriptor in &self.types {
            if !ids.insert(&descriptor.type_id) {
                return Err(invalid("duplicate catalog type ID"));
            }
            descriptor.validate()?;
        }
        for (type_id, source) in &self.sources {
            if !ids.contains(type_id) {
                return Err(invalid(format!(
                    "source points to unknown behavior type '{type_id}'"
                )));
            }
            source.validate()?;
        }
        Ok(())
    }
}

impl BehaviorTypeDescriptor {
    /// Compatibility description for codecs registered without authoring forms.
    #[must_use]
    pub fn opaque(type_id: impl Into<String>, version: u32) -> Self {
        let type_id = type_id.into();
        Self {
            name: type_id.clone(),
            type_id,
            version,
            description: String::new(),
            owner: BehaviorOwnerPolicy::Any,
            default_phase: BehaviorPhase::BeforeAnimation,
            defaults: serde_json::json!({}),
            default_state: None,
            fields: Vec::new(),
            node_refs: Vec::new(),
            asset_refs: Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        valid_name(&self.type_id)?;
        valid_name(&self.name)?;
        if self.version == 0
            || self.fields.len() + self.node_refs.len() + self.asset_refs.len() > 1024
            || self.description.len() > 64 * 1024
        {
            return Err(invalid("invalid descriptor version, size or field budget"));
        }
        let seed = BehaviorDocument::new(&self.type_id, self.version, self.defaults.clone());
        seed.validate()?;
        if self.default_state.as_ref().is_some_and(Value::is_null) {
            return Err(invalid("null default state must use None"));
        }
        let mut state_check = seed;
        state_check.state.clone_from(&self.default_state);
        state_check.validate()?;
        if !self.fields.is_empty() && !self.defaults.is_object() {
            return Err(invalid("described params must be an object"));
        }
        let mut names = BTreeSet::new();
        for field in &self.fields {
            valid_name(&field.name)?;
            valid_name(&field.label)?;
            if !names.insert(&field.name) || field.description.len() > 64 * 1024 {
                return Err(invalid("duplicate parameter or excessive description"));
            }
            validate_kind(&field.kind)?;
            validate_field(
                &field.kind,
                self.defaults.get(&field.name).ok_or_else(|| {
                    invalid(format!("missing default parameter '{}'", field.name))
                })?,
            )?;
        }
        let mut names = BTreeSet::new();
        for field in &self.node_refs {
            valid_name(&field.name)?;
            valid_name(&field.label)?;
            if !names.insert(&field.name) {
                return Err(invalid("duplicate node reference field"));
            }
        }
        let mut names = BTreeSet::new();
        for field in &self.asset_refs {
            valid_name(&field.name)?;
            valid_name(&field.label)?;
            if !names.insert(&field.name) {
                return Err(invalid("duplicate asset reference field"));
            }
        }
        Ok(())
    }

    /// Prepare an instance. Required references may be filled by the authoring UI
    /// before validate_document; this method never executes application code.
    pub fn create_document(&self, owner: BehaviorOwner) -> Result<BehaviorDocument> {
        self.validate()?;
        self.validate_owner(&owner)?;
        let mut document =
            BehaviorDocument::new(&self.type_id, self.version, self.defaults.clone());
        document.owner = owner;
        document.phase = self.default_phase;
        document.state.clone_from(&self.default_state);
        Ok(document)
    }

    pub fn validate_document(&self, document: &BehaviorDocument) -> Result<()> {
        self.validate()?;
        document.validate()?;
        if document.type_id != self.type_id || document.version != self.version {
            return Err(invalid("instance type/version does not match descriptor"));
        }
        self.validate_owner(&document.owner)?;
        for field in &self.fields {
            validate_field(
                &field.kind,
                document
                    .params
                    .get(&field.name)
                    .ok_or_else(|| invalid(format!("missing parameter '{}'", field.name)))?,
            )?;
        }
        for field in &self.node_refs {
            if field.required && !document.node_refs.contains_key(&field.name) {
                return Err(invalid(format!("missing node reference '{}'", field.name)));
            }
        }
        for field in &self.asset_refs {
            match document.asset_refs.get(&field.name) {
                Some(reference) if reference.kind != field.kind => {
                    return Err(invalid(format!("wrong asset kind for '{}'", field.name)));
                }
                None if field.required => {
                    return Err(invalid(format!("missing asset reference '{}'", field.name)));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn validate_owner(&self, owner: &BehaviorOwner) -> Result<()> {
        if matches!(
            (self.owner, owner),
            (BehaviorOwnerPolicy::Scene, BehaviorOwner::Node(_))
                | (BehaviorOwnerPolicy::Node, BehaviorOwner::Scene)
        ) {
            return Err(invalid("behavior does not support this owner kind"));
        }
        Ok(())
    }
}

fn valid_name(value: &str) -> Result<()> {
    if value.trim().is_empty() || value.len() > 1024 || value.chars().any(char::is_control) {
        return Err(invalid("invalid descriptor name"));
    }
    Ok(())
}

fn validate_kind(kind: &BehaviorFieldKind) -> Result<()> {
    match kind {
        BehaviorFieldKind::Float { min, max, step } => {
            if !step.is_finite()
                || *step <= 0.0
                || min.is_some_and(|v| !v.is_finite())
                || max.is_some_and(|v| !v.is_finite())
                || min.zip(*max).is_some_and(|(min, max)| min > max)
            {
                return Err(invalid("invalid float field bounds or step"));
            }
        }
        BehaviorFieldKind::Int { min, max }
            if min.zip(*max).is_some_and(|(min, max)| min > max) =>
        {
            return Err(invalid("invalid integer field bounds"));
        }
        BehaviorFieldKind::Enum { variants } => {
            let mut names = BTreeSet::new();
            if variants.is_empty() || variants.len() > 1024 {
                return Err(invalid("enum must contain 1..=1024 options"));
            }
            for variant in variants {
                valid_name(variant)?;
                if !names.insert(variant) {
                    return Err(invalid("duplicate enum option"));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_field(kind: &BehaviorFieldKind, value: &Value) -> Result<()> {
    let valid = match kind {
        BehaviorFieldKind::Bool => value.is_boolean(),
        BehaviorFieldKind::Float { min, max, .. } => value.as_f64().is_some_and(|v| {
            v.is_finite() && min.is_none_or(|min| v >= min) && max.is_none_or(|max| v <= max)
        }),
        BehaviorFieldKind::Int { min, max } => value
            .as_i64()
            .is_some_and(|v| min.is_none_or(|min| v >= min) && max.is_none_or(|max| v <= max)),
        BehaviorFieldKind::String => value.as_str().is_some_and(|v| v.len() <= 1024 * 1024),
        BehaviorFieldKind::Enum { variants } => value
            .as_str()
            .is_some_and(|v| variants.iter().any(|variant| variant == v)),
        BehaviorFieldKind::Vec3 | BehaviorFieldKind::Color3 | BehaviorFieldKind::Color4 => {
            value.as_array().is_some_and(|values| {
                values.len()
                    == if matches!(kind, BehaviorFieldKind::Color4) {
                        4
                    } else {
                        3
                    }
                    && values
                        .iter()
                        .all(|v| v.as_f64().is_some_and(f64::is_finite))
            })
        }
    };
    if valid {
        Ok(())
    } else {
        Err(invalid(
            "parameter does not match its declared kind or bounds",
        ))
    }
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("behavior catalog: {message}"))
}
