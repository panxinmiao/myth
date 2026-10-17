//! Portable terrain references. Streaming pages and generated nodes never enter these DTOs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{AssetId, Result, SceneIoError};

/// A terrain root URI and the exact immutable revision expected by the scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainSourceDocument {
    pub uri: String,
    pub expected_revision: String,
}

impl TerrainSourceDocument {
    pub(crate) fn validate(&self) -> Result<()> {
        validate_uuid(&self.expected_revision, "terrain expected revision")
    }
}

/// Persisted authored instance. Large tile addresses are decimal strings on wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainDocument {
    pub asset: AssetId,
    pub instance_id: String,
    #[serde(with = "tile_address")]
    pub anchor_tile: [i64; 2],
    pub anchor_offset_m: [f64; 3],
    pub material_bindings: BTreeMap<String, AssetId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub content_bindings: BTreeMap<String, TerrainContentPrototypeDocument>,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainContentPrototypeDocument {
    pub geometry: AssetId,
    pub material: AssetId,
}

fn validate_uuid(value: &str, field: &str) -> Result<()> {
    if uuid::Uuid::parse_str(value).is_ok_and(|id| !id.is_nil() && id.to_string() == value) {
        Ok(())
    } else {
        Err(SceneIoError::Invalid(format!(
            "{field} must be a canonical non-nil UUID"
        )))
    }
}

impl TerrainDocument {
    #[cfg(feature = "terrain")]
    pub(crate) fn validate_material_slots(
        &self,
        terrain: &myth_resources::TerrainAsset,
    ) -> Result<()> {
        let slots: std::collections::BTreeSet<_> = terrain
            .root
            .layers
            .iter()
            .map(|layer| layer.material_slot.as_str())
            .collect();
        if slots.len() != self.material_bindings.len()
            || !slots
                .iter()
                .all(|slot| self.material_bindings.contains_key(*slot))
        {
            return Err(SceneIoError::Invalid(
                "terrain material bindings must match the source's declared material slots".into(),
            ));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        crate::document::validate_id(&self.asset)?;
        validate_uuid(&self.instance_id, "terrain instance identity")?;
        if !self.anchor_offset_m.iter().all(|value| value.is_finite()) {
            return Err(SceneIoError::Invalid(
                "terrain anchor must be finite".into(),
            ));
        }
        for (slot, asset) in &self.material_bindings {
            crate::document::validate_id(slot)?;
            crate::document::validate_id(asset)?;
        }
        for (slot, binding) in &self.content_bindings {
            crate::document::validate_id(slot)?;
            crate::document::validate_id(&binding.geometry)?;
            crate::document::validate_id(&binding.material)?;
        }
        Ok(())
    }

    #[cfg(feature = "terrain")]
    pub fn from_runtime(
        instance: &myth_scene::TerrainInstance,
        asset: AssetId,
        mut material_id: impl FnMut(myth_resources::MaterialHandle) -> Result<AssetId>,
        mut geometry_id: impl FnMut(myth_resources::GeometryHandle) -> Result<AssetId>,
    ) -> Result<Self> {
        let document = Self {
            asset,
            instance_id: instance.instance_id.to_string(),
            anchor_tile: instance.anchor_tile,
            anchor_offset_m: instance.anchor_offset_m,
            material_bindings: instance
                .material_bindings
                .iter()
                .map(|(slot, handle)| Ok((slot.clone(), material_id(*handle)?)))
                .collect::<Result<_>>()?,
            content_bindings: instance
                .content_bindings
                .iter()
                .map(|(slot, binding)| {
                    Ok((
                        slot.clone(),
                        TerrainContentPrototypeDocument {
                            geometry: geometry_id(binding.geometry)?,
                            material: material_id(binding.material)?,
                        },
                    ))
                })
                .collect::<Result<_>>()?,
            cast_shadows: instance.cast_shadows,
            receive_shadows: instance.receive_shadows,
        };
        document.validate()?;
        Ok(document)
    }

    #[cfg(feature = "terrain")]
    pub fn to_runtime(
        &self,
        asset: myth_resources::TerrainHandle,
        mut material: impl FnMut(&str) -> Result<myth_resources::MaterialHandle>,
        mut geometry: impl FnMut(&str) -> Result<myth_resources::GeometryHandle>,
    ) -> Result<myth_scene::TerrainInstance> {
        self.validate()?;
        Ok(myth_scene::TerrainInstance {
            asset,
            instance_id: uuid::Uuid::parse_str(&self.instance_id)
                .map_err(|error| SceneIoError::Invalid(error.to_string()))?,
            anchor_tile: self.anchor_tile,
            anchor_offset_m: self.anchor_offset_m,
            material_bindings: self
                .material_bindings
                .iter()
                .map(|(slot, id)| Ok((slot.clone(), material(id)?)))
                .collect::<Result<_>>()?,
            content_bindings: self
                .content_bindings
                .iter()
                .map(|(slot, binding)| {
                    Ok((
                        slot.clone(),
                        myth_scene::TerrainContentPrototypeBinding {
                            geometry: geometry(&binding.geometry)?,
                            material: material(&binding.material)?,
                        },
                    ))
                })
                .collect::<Result<_>>()?,
            cast_shadows: self.cast_shadows,
            receive_shadows: self.receive_shadows,
        })
    }
}

mod tile_address {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(value: &[i64; 2], serializer: S) -> Result<S::Ok, S::Error> {
        value.map(|item| item.to_string()).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[i64; 2], D::Error> {
        let strings = <[String; 2]>::deserialize(deserializer)?;
        let parse = |value: &str| {
            let parsed = value.parse::<i64>().map_err(serde::de::Error::custom)?;
            if parsed.to_string() != value {
                return Err(serde::de::Error::custom(
                    "noncanonical terrain tile address",
                ));
            }
            Ok(parsed)
        };
        Ok([parse(&strings[0])?, parse(&strings[1])?])
    }
}
