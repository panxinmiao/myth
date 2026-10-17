//! Independently versioned, CPU-only surface-content assets. One manifest is
//! one content kind; grass, rocks and trees may have different cells/budgets.
//! Integer addresses never pass through an absolute floating-point position.
mod cook;
pub use cook::*;

use crate::{Error, MAX_ADDRESS, Result, TileBounds, error::invalid, parse_digest, sha256_hex};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::Arc};
use uuid::Uuid;

pub const CONTENT_VERSION: u32 = 1;
pub const CONTENT_REF_KIND: &str = "myth.surface-content";
pub const MAX_CONTENT_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_CONTENT_PAGE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_CONTENT_INSTANCES_PER_PAGE: usize = 16_384;
pub const MAX_CONTENT_PAGES: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentCellKey {
    #[serde(with = "crate::decimal_i64")]
    pub x: i64,
    #[serde(with = "crate::decimal_i64")]
    pub z: i64,
}
impl ContentCellKey {
    pub fn bounds(self, span: u32) -> Result<TileBounds> {
        if span == 0 || span > 256 || !span.is_power_of_two() {
            return Err(invalid(
                "content cell span must be a power of two in 1..=256",
            ));
        }
        let axis = |n: i64| -> Result<(i64, i64)> {
            let lo = i128::from(n) * i128::from(span);
            let hi = lo + i128::from(span);
            if lo < -i128::from(MAX_ADDRESS) || hi > i128::from(MAX_ADDRESS) {
                return Err(invalid("content cell address outside terrain domain"));
            }
            Ok((lo as i64, hi as i64))
        };
        let horizontal = axis(self.x)?;
        let depth = axis(self.z)?;
        Ok(TileBounds {
            min_x: horizontal.0,
            min_z: depth.0,
            max_x_exclusive: horizontal.1,
            max_z_exclusive: depth.1,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentKind {
    Grass,
    Rock,
    Tree,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentPrototype {
    pub id: u32,
    pub kind: ContentKind,
    /// Authoring resource; runtime Scene bindings resolve this slot explicitly.
    pub resource_uri: String,
    pub binding_slot: String,
    pub interactive: bool,
    pub load_distance_m: f64,
}
impl ContentPrototype {
    fn validate(&self) -> Result<()> {
        if self.resource_uri.is_empty()
            || self.resource_uri.len() > 16_384
            || self.binding_slot.is_empty()
            || self.binding_slot.len() > 256
            || !self.load_distance_m.is_finite()
            || !(0.0..=100_000.0).contains(&self.load_distance_m)
            || self.load_distance_m == 0.0
        {
            return Err(invalid("invalid content prototype"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentRecipe {
    /// Canonical UUID. A namespace is one independently saved content set.
    pub namespace: String,
    pub version: u32,
    #[serde(with = "crate::decimal_u64")]
    pub seed: u64,
}
impl ContentRecipe {
    pub fn validate(&self) -> Result<()> {
        canonical_uuid(&self.namespace)?;
        if self.version == 0 {
            return Err(invalid("content recipe version must be positive"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentPageRef {
    pub cell: ContentCellKey,
    pub uri: String,
    pub sha256: String,
    #[serde(with = "crate::decimal_u64")]
    pub bytes: u64,
    pub instance_count: u32,
    pub input_digest: String,
    pub surface_digest: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentManifest {
    pub version: u32,
    pub dataset_id: String,
    pub terrain_grid_id: String,
    pub kind: ContentKind,
    pub cell_span: u32,
    pub cell_size_m: [f64; 2],
    pub recipe: ContentRecipe,
    /// Identity compatibility digest, excluding editable cell distribution.
    pub recipe_hash: String,
    pub prototypes: Vec<ContentPrototype>,
    pub pages: Vec<ContentPageRef>,
}
impl ContentManifest {
    pub fn validate(&self) -> Result<()> {
        if self.version != CONTENT_VERSION {
            return Err(Error::Unsupported("content manifest version".into()));
        }
        canonical_uuid(&self.dataset_id)?;
        canonical_uuid(&self.terrain_grid_id)?;
        self.recipe.validate()?;
        parse_digest(&self.recipe_hash)?;
        ContentCellKey { x: 0, z: 0 }.bounds(self.cell_span)?;
        if self
            .cell_size_m
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0 || *v > 1_000_000.0)
            || self.prototypes.is_empty()
            || self.prototypes.len() > 256
            || self.pages.len() > MAX_CONTENT_PAGES
        {
            return Err(invalid("content manifest profile"));
        }
        let mut prev = None;
        let mut slots = BTreeSet::new();
        for prototype in &self.prototypes {
            prototype.validate()?;
            if prototype.kind != self.kind
                || prev.is_some_and(|id| id >= prototype.id)
                || !slots.insert(&prototype.binding_slot)
            {
                return Err(invalid(
                    "content prototypes must have unique ordered IDs and binding slots of one kind",
                ));
            }
            prev = Some(prototype.id);
        }
        let mut prev = None;
        for page in &self.pages {
            page.cell.bounds(self.cell_span)?;
            if prev.is_some_and(|key| key >= page.cell)
                || page.uri.is_empty()
                || page.uri.len() > 16_384
                || page.bytes == 0
                || page.bytes > MAX_CONTENT_PAGE_BYTES as u64
                || page.instance_count as usize > MAX_CONTENT_INSTANCES_PER_PAGE
            {
                return Err(invalid(
                    "content page directory is invalid, unordered or exceeds limits",
                ));
            }
            parse_digest(&page.sha256)?;
            parse_digest(&page.input_digest)?;
            parse_digest(&page.surface_digest)?;
            prev = Some(page.cell);
        }
        Ok(())
    }
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        bounded(bytes, MAX_CONTENT_MANIFEST_BYTES)?;
        let value: Self = serde_json::from_slice(bytes)?;
        value.validate()?;
        Ok(value)
    }
    pub fn to_json(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)?;
        bounded(&bytes, MAX_CONTENT_MANIFEST_BYTES)?;
        Ok(bytes)
    }
    pub fn bounds(&self) -> Result<TileBounds> {
        let first = self
            .pages
            .first()
            .ok_or_else(|| invalid("empty content has no spatial reference bounds"))?
            .cell
            .bounds(self.cell_span)?;
        self.pages.iter().skip(1).try_fold(first, |a, p| {
            let b = p.cell.bounds(self.cell_span)?;
            Ok(TileBounds {
                min_x: a.min_x.min(b.min_x),
                min_z: a.min_z.min(b.min_z),
                max_x_exclusive: a.max_x_exclusive.max(b.max_x_exclusive),
                max_z_exclusive: a.max_z_exclusive.max(b.max_z_exclusive),
            })
        })
    }
    pub fn content_ref(&self, uri: String) -> Result<crate::ContentRef> {
        Ok(crate::ContentRef {
            id: self.recipe.namespace.clone(),
            kind: CONTENT_REF_KIND.into(),
            version: CONTENT_VERSION,
            required: true,
            uri,
            sha256: sha256_hex(&self.to_json()?),
            bounds_base_cells: self.bounds()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentInstance {
    pub object_id: String,
    pub prototype_id: u32,
    #[serde(with = "decimal_i64_pair")]
    pub position_base_cell: [i64; 2],
    /// XZ are in [0, cell metric); Y is the baked height plus authored offset.
    pub offset_m: [f64; 3],
    pub normal: [f32; 3],
    pub yaw_radians: f32,
    pub scale: f32,
    pub authored: bool,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentPage {
    pub version: u32,
    pub cell: ContentCellKey,
    pub input_digest: String,
    pub instances: Vec<ContentInstance>,
}
impl ContentPage {
    pub fn validate(&self, manifest: &ContentManifest) -> Result<()> {
        if self.version != CONTENT_VERSION {
            return Err(Error::Unsupported("content page version".into()));
        }
        parse_digest(&self.input_digest)?;
        let bounds = self.cell.bounds(manifest.cell_span)?;
        if self.instances.len() > MAX_CONTENT_INSTANCES_PER_PAGE {
            return Err(Error::BudgetExceeded("content page instances".into()));
        }
        let mut prev: Option<&str> = None;
        for instance in &self.instances {
            parse_digest(&instance.object_id)?;
            let normal_len: f32 = instance.normal.iter().map(|v| v * v).sum();
            if prev.is_some_and(|id| id >= instance.object_id.as_str())
                || !bounds.contains(
                    instance.position_base_cell[0],
                    instance.position_base_cell[1],
                )
                || manifest
                    .prototypes
                    .binary_search_by_key(&instance.prototype_id, |p| p.id)
                    .is_err()
                || instance.offset_m.iter().any(|v| !v.is_finite())
                || !(0.0..manifest.cell_size_m[0]).contains(&instance.offset_m[0])
                || !(0.0..manifest.cell_size_m[1]).contains(&instance.offset_m[2])
                || instance.offset_m[1].abs() > MAX_ADDRESS as f64
                || instance.normal.iter().any(|v| !v.is_finite())
                || (normal_len - 1.0).abs() > 0.001
                || instance.normal[1] <= 0.0
                || !instance.yaw_radians.is_finite()
                || !instance.scale.is_finite()
                || !(0.0001..=10_000.0).contains(&instance.scale)
            {
                return Err(invalid(
                    "content instance identity, placement or prototype is invalid",
                ));
            }
            prev = Some(&instance.object_id);
        }
        Ok(())
    }
    pub fn from_json(
        bytes: &[u8],
        manifest: &ContentManifest,
        reference: &ContentPageRef,
    ) -> Result<Self> {
        bounded(bytes, MAX_CONTENT_PAGE_BYTES)?;
        if bytes.len() as u64 != reference.bytes || sha256_hex(bytes) != reference.sha256 {
            return Err(invalid("content page size or hash mismatch"));
        }
        let page: Self = serde_json::from_slice(bytes)?;
        page.validate(manifest)?;
        if page.cell != reference.cell
            || page.input_digest != reference.input_digest
            || page.instances.len() != reference.instance_count as usize
        {
            return Err(invalid("content page directory mismatch"));
        }
        Ok(page)
    }
    pub fn to_json(&self, manifest: &ContentManifest) -> Result<Vec<u8>> {
        self.validate(manifest)?;
        let bytes = serde_json::to_vec(self)?;
        bounded(&bytes, MAX_CONTENT_PAGE_BYTES)?;
        Ok(bytes)
    }
}

/// Application-owned state handed to renderers without an application dependency.
#[derive(Clone, Debug)]
pub struct ContentSuppressionSnapshot {
    pub instance_id: Uuid,
    pub dataset_id: String,
    pub namespace: Uuid,
    pub recipe_version: u32,
    pub recipe_hash: String,
    pub suppressed_ids: Arc<BTreeSet<String>>,
}
impl ContentSuppressionSnapshot {
    #[must_use]
    pub fn matches_manifest(&self, instance_id: Uuid, manifest: &ContentManifest) -> bool {
        self.instance_id == instance_id
            && self.dataset_id == manifest.dataset_id
            && self.namespace.to_string() == manifest.recipe.namespace
            && self.recipe_version == manifest.recipe.version
            && self.recipe_hash == manifest.recipe_hash
    }
    #[must_use]
    pub fn matches_linear_manifest(
        &self,
        instance_id: Uuid,
        manifest: &crate::linear_content::LinearManifest,
    ) -> bool {
        self.instance_id == instance_id
            && self.dataset_id == manifest.dataset_id
            && self.namespace.to_string() == manifest.namespace
            && self.recipe_version == manifest.version
            && self.recipe_hash == manifest.source_sha256
    }
}

fn canonical_uuid(value: &str) -> Result<()> {
    let id = Uuid::parse_str(value).map_err(|_| invalid("content identity must be a UUID"))?;
    if id.is_nil() || id.to_string() != value {
        return Err(invalid("content UUID must be non-nil and canonical"));
    }
    Ok(())
}
fn bounded(bytes: &[u8], max: usize) -> Result<()> {
    if bytes.len() > max {
        Err(Error::BudgetExceeded("content serialized bytes".into()))
    } else {
        Ok(())
    }
}
pub(crate) mod decimal_i64_pair {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(value: &[i64; 2], serializer: S) -> Result<S::Ok, S::Error> {
        [value[0].to_string(), value[1].to_string()].serialize(serializer)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[i64; 2], D::Error> {
        let strings = <[String; 2]>::deserialize(deserializer)?;
        let mut values = [0; 2];
        for i in 0..2 {
            values[i] = strings[i]
                .parse::<i64>()
                .map_err(serde::de::Error::custom)?;
            if values[i].to_string() != strings[i] {
                return Err(serde::de::Error::custom("noncanonical content address"));
            }
        }
        Ok(values)
    }
}
