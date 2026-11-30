use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use glam::{Affine3A, Quat, Vec3};
use myth_core::Transform;
use serde::{Deserialize, Serialize};

use crate::{
    AssetDocument, AssetId, CameraDocument, LightDocument, LoadedScene, NodeId, Result,
    SceneIoError, SceneSettingsDocument, validate_assets,
};

pub const SCENE_FORMAT: &str = "myth-scene";
pub const SCENE_VERSION: u32 = 12;

/// Check wire-format feature introductions before an old document's version is
/// upgraded. Both inline and file-description readers use the same contract.
pub(crate) fn validate_asset_source_versions(
    value: &serde_json::Value,
    original_version: u64,
) -> Result<()> {
    if original_version < 12 {
        let has_affine_override = value
            .get("nodes")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|nodes| {
                nodes
                    .iter()
                    .any(|node| node.get("local_affine_override").is_some())
            });
        if has_affine_override {
            return Err(SceneIoError::Invalid(
                "local affine overrides require scene version 12".into(),
            ));
        }
        let mut actions = value
            .get("animation")
            .and_then(|animation| animation.get("players"))
            .and_then(serde_json::Value::as_object)
            .into_iter()
            .flat_map(serde_json::Map::values)
            .filter_map(|player| player.get("actions").and_then(serde_json::Value::as_object))
            .flat_map(serde_json::Map::values);
        if actions.any(|action| {
            ["playback_policy", "loop_limit", "event_layer"]
                .into_iter()
                .any(|field| action.get(field).is_some())
        }) {
            return Err(SceneIoError::Invalid(
                "animation playback settings require scene version 12".into(),
            ));
        }
    }
    if original_version < 11
        && value
            .get("nodes")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|nodes| {
                nodes.iter().any(|node| {
                    node.get("terrain")
                        .and_then(|terrain| terrain.get("content_bindings"))
                        .is_some()
                })
            })
    {
        return Err(SceneIoError::Invalid(
            "terrain content bindings require scene version 11".into(),
        ));
    }
    if original_version < 10 && value.get("world_origin").is_some() {
        return Err(SceneIoError::Invalid(
            "world_origin requires scene version 10".into(),
        ));
    }
    if original_version < 9
        && value
            .get("nodes")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|nodes| {
                nodes
                    .iter()
                    .any(|node| node.get("terrain").is_some_and(|v| !v.is_null()))
            })
    {
        return Err(SceneIoError::Invalid(
            "terrain instances require scene version 9".into(),
        ));
    }
    if original_version < 8
        && let Some(animation) = value.get("animation")
        && (animation
            .get("sequences")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|v| !v.is_empty())
            || animation
                .get("active_sequence")
                .is_some_and(|v| !v.is_null()))
    {
        return Err(SceneIoError::Invalid(
            "animation sequences require scene version 8".into(),
        ));
    }
    let Some(assets) = value.get("assets").and_then(serde_json::Value::as_object) else {
        return Ok(());
    };
    for asset in assets.values() {
        let kind = asset.get("kind").and_then(serde_json::Value::as_str);
        let source = asset
            .get("data")
            .and_then(|data| data.get("type"))
            .and_then(serde_json::Value::as_str);
        let unsupported = match (kind, source) {
            (Some("terrain"), _) if original_version < 9 => {
                Some("terrain assets require scene version 9")
            }
            (Some("gaussian"), Some("native")) if matches!(original_version, 1..=6) => {
                Some("native Gaussian resources require scene version 7")
            }
            (Some("texture"), Some("lut")) if matches!(original_version, 1..=4) => {
                Some("external LUT textures require scene version 5")
            }
            (Some("geometry" | "texture"), Some("native")) if matches!(original_version, 1 | 2) => {
                Some("native resource files require scene version 3")
            }
            _ => None,
        };
        if let Some(message) = unsupported {
            return Err(SceneIoError::Invalid(message.into()));
        }
    }
    Ok(())
}

/// Legacy entries have no instance identity. Their position is the only stable
/// discriminator (identical type/config instances were legal). Upgrade once to
/// deterministic scene-local IDs; every subsequent save writes those IDs.
pub(crate) fn upgrade_legacy_behaviors(value: &mut serde_json::Value) -> Result<()> {
    if let Some(behaviors) = value
        .get_mut("behaviors")
        .and_then(serde_json::Value::as_array_mut)
    {
        for (index, behavior) in behaviors.iter_mut().enumerate() {
            let Some(fields) = behavior.as_object_mut() else {
                continue;
            };
            if ["id", "owner", "enabled", "phase"]
                .iter()
                .any(|key| fields.contains_key(*key))
            {
                return Err(SceneIoError::Invalid(
                    "behavior identities, owners and execution settings require scene version 6"
                        .into(),
                ));
            }
            fields.insert(
                "id".into(),
                serde_json::json!(format!("legacy/behavior/{index}")),
            );
            fields.insert("owner".into(), serde_json::json!("scene"));
            fields.insert("enabled".into(), serde_json::json!(true));
            fields.insert("phase".into(), serde_json::json!("before_animation"));
        }
    }
    Ok(())
}

/// Local authored TRS. Quaternions use XYZW order, angles elsewhere use radians
/// unless a field explicitly names degrees. Matrices and dirty state are rebuilt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransformDocument {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for TransformDocument {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}

impl TransformDocument {
    pub fn validate(&self) -> Result<()> {
        if !self
            .translation
            .iter()
            .chain(&self.rotation)
            .chain(&self.scale)
            .all(|v| v.is_finite())
        {
            return Err(SceneIoError::Invalid(
                "transform contains non-finite values".into(),
            ));
        }
        let length: f64 = self.rotation.iter().map(|&v| f64::from(v).powi(2)).sum();
        if (length - 1.0).abs() > 0.001 {
            return Err(SceneIoError::Invalid(
                "rotation must be a unit XYZW quaternion".into(),
            ));
        }
        Ok(())
    }

    pub fn from_runtime(value: &Transform) -> Result<Self> {
        let result = Self {
            translation: value.position.to_array(),
            rotation: value.rotation.to_array(),
            scale: value.scale.to_array(),
        };
        result.validate()?;
        Ok(result)
    }

    pub fn to_runtime(&self) -> Result<Transform> {
        self.validate()?;
        let mut transform = Transform::new();
        transform.position = Vec3::from_array(self.translation);
        transform.rotation = Quat::from_array(self.rotation);
        transform.scale = Vec3::from_array(self.scale);
        Ok(transform)
    }
}

/// Shared geometry/material references with per-instance rendering properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshDocument {
    pub geometry: AssetId,
    pub material: AssetId,
    pub name: String,
    pub visible: bool,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
    pub render_order: i32,
}

impl MeshDocument {
    pub fn new(geometry: impl Into<String>, material: impl Into<String>) -> Self {
        Self {
            geometry: geometry.into(),
            material: material.into(),
            name: String::new(),
            visible: true,
            cast_shadows: true,
            receive_shadows: true,
            render_order: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeDocument {
    pub id: NodeId,
    pub name: Option<String>,
    pub transform: TransformDocument,
    /// Exact local affine override in column-major order (three basis columns
    /// followed by translation). The authored TRS remains available when cleared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_affine_override: Option<[f32; 12]>,
    pub visible: bool,
    /// Ordered children. A node has exactly one parent or appears in `roots`.
    pub children: Vec<NodeId>,
    pub mesh: Option<MeshDocument>,
    pub camera: Option<CameraDocument>,
    pub light: Option<LightDocument>,
    pub split_primitive: bool,
    #[cfg(feature = "3dgs")]
    pub gaussian: Option<crate::GaussianDocument>,
    /// Retain enough information to reject, never silently omit, feature data.
    #[cfg(not(feature = "3dgs"))]
    pub gaussian: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<crate::TerrainDocument>,
}

impl NodeDocument {
    pub fn new(id: impl Into<NodeId>) -> Self {
        Self {
            id: id.into(),
            name: None,
            transform: TransformDocument::default(),
            local_affine_override: None,
            visible: true,
            children: Vec::new(),
            mesh: None,
            camera: None,
            light: None,
            gaussian: None,
            terrain: None,
            split_primitive: false,
        }
    }

    pub(crate) fn capture_transform(&mut self, transform: &Transform) -> Result<()> {
        self.transform = TransformDocument::from_runtime(transform)?;
        self.local_affine_override = transform.local_affine_override().and_then(|_| {
            // Resolve any pending TRS edit without mutating the running scene.
            let mut evaluated = *transform;
            evaluated.update_local_matrix();
            evaluated
                .local_affine_override()
                .map(|affine| affine.to_cols_array())
        });
        Ok(())
    }
}

/// Portable authored scene. References are resolved relative to the scene file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneDocument {
    pub format: String,
    pub version: u32,
    pub assets: BTreeMap<AssetId, AssetDocument>,
    pub nodes: Vec<NodeDocument>,
    pub roots: Vec<NodeId>,
    pub active_camera: Option<NodeId>,
    pub settings: SceneSettingsDocument,
    #[serde(
        default,
        skip_serializing_if = "crate::WorldOriginDocument::is_default"
    )]
    pub world_origin: crate::WorldOriginDocument,
    #[serde(default)]
    pub animation: crate::AnimationDocument,
    #[serde(default)]
    pub behaviors: Vec<crate::BehaviorDocument>,
    #[serde(default)]
    pub world_markers: Vec<crate::WorldMarkerBatchDocument>,
    /// Optional application-owned authoring provenance. Scene IO preserves this
    /// opaque data across runtime snapshots; applications own its schema and
    /// must store any paths independently of the scene's asset URI base.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub editor_metadata: BTreeMap<String, serde_json::Value>,
}

impl Default for SceneDocument {
    fn default() -> Self {
        Self {
            format: SCENE_FORMAT.into(),
            version: SCENE_VERSION,
            assets: BTreeMap::new(),
            nodes: Vec::new(),
            roots: Vec::new(),
            active_camera: None,
            settings: SceneSettingsDocument::default(),
            world_origin: crate::WorldOriginDocument::default(),
            animation: crate::AnimationDocument::default(),
            behaviors: Vec::new(),
            world_markers: Vec::new(),
            editor_metadata: BTreeMap::new(),
        }
    }
}

impl SceneDocument {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_json(json: &str) -> Result<Self> {
        // serde maps otherwise accept duplicate keys with last-value wins,
        // potentially dropping an asset or authored property before validation.
        serde_json::from_str::<UniqueObjectKeys>(json)?;
        let mut value: serde_json::Value = serde_json::from_str(json)?;
        let original_version = value.get("version").and_then(serde_json::Value::as_u64);
        if let Some(version) = original_version {
            validate_asset_source_versions(&value, version)?;
        }
        // Version 1 had no dynamic components. Its authored values can be
        // upgraded without loading assets or changing any logical identity.
        if value.get("version").and_then(serde_json::Value::as_u64) == Some(1) {
            if ["animation", "behaviors", "world_markers"]
                .iter()
                .any(|key| value.get(key).is_some())
            {
                return Err(SceneIoError::Invalid(
                    "version 1 cannot contain version 2 components".into(),
                ));
            }
            if let Some(assets) = value.get("assets").and_then(serde_json::Value::as_object) {
                for asset in assets.values() {
                    if asset.get("kind").and_then(serde_json::Value::as_str) == Some("sss_profile")
                    {
                        return Err(SceneIoError::Invalid(
                            "SSS profile assets require scene version 2".into(),
                        ));
                    }
                    if asset.get("kind").and_then(serde_json::Value::as_str) != Some("material") {
                        continue;
                    }
                    let mut material = asset.get("data");
                    while let Some(current) = material {
                        let kind = current.get("type").and_then(serde_json::Value::as_str);
                        if kind == Some("custom")
                            || (kind == Some("physical")
                                && current.get("data").is_some_and(|data| {
                                    data.get("sss_profile").is_some()
                                        || data.get("ssr_id").is_some()
                                }))
                        {
                            return Err(SceneIoError::Invalid(
                                "extended materials require scene version 2".into(),
                            ));
                        }
                        material = if kind == Some("gltf") {
                            current.get("data").and_then(|data| data.get("overrides"))
                        } else {
                            None
                        };
                    }
                }
            }
            value["version"] = serde_json::json!(SCENE_VERSION);
        }
        if matches!(original_version, Some(2..=11)) {
            value["version"] = serde_json::json!(SCENE_VERSION);
        }
        if matches!(original_version, Some(1..=5)) {
            upgrade_legacy_behaviors(&mut value)?;
        }
        let document: Self = serde_json::from_value(value)?;
        document.validate()?;
        Ok(document)
    }

    /// Stable key ordering and preserved hierarchy order make files diffable.
    pub fn to_json(&self) -> Result<String> {
        self.validate()?;
        Ok(format!("{}\n", serde_json::to_string_pretty(self)?))
    }

    /// Validate all references before starting any I/O. Iterative traversal also
    /// handles deep scene hierarchies without consuming the process call stack.
    pub fn validate(&self) -> Result<()> {
        if self.format != SCENE_FORMAT || self.version != SCENE_VERSION {
            return Err(SceneIoError::Unsupported(format!(
                "format {} version {}",
                self.format, self.version
            )));
        }
        validate_assets(&self.assets)?;
        self.world_origin.to_runtime()?;
        let mut index = BTreeMap::new();
        let mut terrain_identities = BTreeSet::new();
        for node in &self.nodes {
            validate_id(&node.id)?;
            if index.insert(node.id.as_str(), node).is_some() {
                return Err(SceneIoError::Invalid(format!(
                    "duplicate node ID {}",
                    node.id
                )));
            }
            node.transform.validate()?;
            if node
                .local_affine_override
                .iter()
                .flatten()
                .any(|value| !value.is_finite())
            {
                return Err(SceneIoError::Invalid(format!(
                    "non-finite local affine override on node '{}'",
                    node.id
                )));
            }
            if let Some(terrain) = &node.terrain {
                if !cfg!(feature = "terrain") {
                    return Err(SceneIoError::Unsupported(
                        "terrain nodes require the 'terrain' feature".into(),
                    ));
                }
                terrain.validate()?;
                if !terrain_identities.insert(terrain.instance_id.as_str()) {
                    return Err(SceneIoError::Invalid(
                        "duplicate terrain instance identity".into(),
                    ));
                }
                self.require_asset(&terrain.asset, "terrain")?;
                for material in terrain.material_bindings.values() {
                    self.require_asset(material, "material")?;
                }
                for binding in terrain.content_bindings.values() {
                    self.require_asset(&binding.geometry, "geometry")?;
                    self.require_asset(&binding.material, "material")?;
                }
            }
            if let Some(mesh) = &node.mesh {
                self.require_asset(&mesh.geometry, "geometry")?;
                self.require_asset(&mesh.material, "material")?;
            }
            if let Some(camera) = &node.camera {
                camera.validate()?;
            }
            if let Some(light) = &node.light {
                light.validate()?;
            }
            #[cfg(feature = "3dgs")]
            if let Some(gaussian) = &node.gaussian {
                gaussian.validate()?;
                self.require_asset(&gaussian.asset, "gaussian")?;
            }
            #[cfg(not(feature = "3dgs"))]
            if node.gaussian.is_some() {
                return Err(SceneIoError::Unsupported(
                    "Gaussian nodes require the 3dgs feature".into(),
                ));
            }
        }
        let mut parents = BTreeMap::new();
        for node in &self.nodes {
            for child in &node.children {
                if !index.contains_key(child.as_str()) {
                    return Err(SceneIoError::Invalid(format!(
                        "missing child {child} on {}",
                        node.id
                    )));
                }
                if parents.insert(child.as_str(), node.id.as_str()).is_some() {
                    return Err(SceneIoError::Invalid(format!(
                        "node {child} has multiple parent entries"
                    )));
                }
            }
        }
        let mut roots = BTreeSet::new();
        for root in &self.roots {
            if !index.contains_key(root.as_str())
                || parents.contains_key(root.as_str())
                || !roots.insert(root.as_str())
            {
                return Err(SceneIoError::Invalid(format!(
                    "invalid or duplicate root {root}"
                )));
            }
        }
        let mut queue: VecDeque<&str> = self.roots.iter().map(String::as_str).collect();
        let mut visited = 0;
        while let Some(id) = queue.pop_front() {
            visited += 1;
            queue.extend(index[id].children.iter().map(String::as_str));
        }
        if visited != self.nodes.len() {
            return Err(SceneIoError::Invalid(
                "hierarchy contains a cycle or nodes missing from roots".into(),
            ));
        }
        for node in &self.nodes {
            if node.terrain.is_none() {
                continue;
            }
            let mut ancestor = Some(node.id.as_str());
            while let Some(id) = ancestor {
                let ancestor_node = index[id];
                let transform = &ancestor_node.transform;
                if transform.scale != [1.0; 3]
                    || transform.rotation[..3] != [0.0; 3]
                    || transform.rotation[3].abs() != 1.0
                {
                    return Err(SceneIoError::Unsupported(
                        "terrain instances require translation-only ancestor transforms".into(),
                    ));
                }
                // Terrain placement and queries accumulate the authored TRS
                // translation directly, before world matrix propagation.
                if ancestor_node.local_affine_override.is_some_and(|matrix| {
                    Affine3A::from_cols_array(&matrix)
                        != Affine3A::from_translation(Vec3::from_array(transform.translation))
                }) {
                    return Err(SceneIoError::Unsupported(format!(
                        "terrain placement requires the local affine override on '{id}' to match its authored translation"
                    )));
                }
                ancestor = parents.get(id).copied();
            }
        }
        if let Some(id) = &self.active_camera
            && index
                .get(id.as_str())
                .is_none_or(|node| node.camera.is_none())
        {
            return Err(SceneIoError::Invalid(format!(
                "active camera {id} is not a camera node"
            )));
        }
        self.settings.validate()?;
        for id in self.settings.texture_references() {
            self.require_asset(id, "texture")?;
        }
        self.validate_settings_texture_dimensions()?;
        self.animation.validate(&self.nodes)?;
        let mut behavior_ids = BTreeSet::new();
        for behavior in &self.behaviors {
            if !behavior_ids.insert(&behavior.id) {
                return Err(SceneIoError::Invalid(format!(
                    "duplicate behavior instance ID '{}'",
                    behavior.id
                )));
            }
            behavior.validate_references(&self.nodes, &self.assets)?;
        }
        for batch in &self.world_markers {
            batch.validate()?;
            if let Some(id) = &batch.atlas {
                self.require_texture_dimension(
                    id,
                    "world-marker atlas",
                    &[wgpu::TextureViewDimension::D2],
                )?;
            }
        }
        Ok(())
    }

    fn validate_settings_texture_dimensions(&self) -> Result<()> {
        use wgpu::TextureViewDimension::{Cube, D2, D3};
        if let Some(id) = &self.settings.environment.texture {
            self.require_texture_dimension(id, "IBL environment", &[D2, Cube])?;
        }
        if let Some(id) = &self.settings.tone_mapping.lut_texture {
            self.require_texture_dimension(id, "color grading LUT", &[D3])?;
        }
        match &self.settings.background {
            crate::BackgroundDocument::Texture {
                texture, mapping, ..
            } => {
                let dimensions: &[_] = match mapping {
                    crate::BackgroundMappingDocument::Cube => &[Cube],
                    crate::BackgroundMappingDocument::Equirectangular
                    | crate::BackgroundMappingDocument::Planar => &[D2],
                };
                self.require_texture_dimension(texture, "background", dimensions)?;
            }
            crate::BackgroundDocument::Procedural { sky } => {
                if let Some(id) = &sky.moon_albedo_texture {
                    self.require_texture_dimension(id, "moon albedo", &[D2])?;
                }
                if let Some(id) = &sky.starbox_texture {
                    self.require_texture_dimension(id, "star background", &[D2, Cube])?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn require_texture_dimension(
        &self,
        id: &str,
        purpose: &str,
        allowed: &[wgpu::TextureViewDimension],
    ) -> Result<()> {
        self.require_asset(id, "texture")?;
        let AssetDocument::Texture(texture) = &self.assets[id] else {
            unreachable!("texture kind checked above");
        };
        if !allowed.contains(&texture.view_dimension()) {
            return Err(SceneIoError::Invalid(format!(
                "{purpose} requires texture view {allowed:?}; '{id}' has {:?} view",
                texture.view_dimension()
            )));
        }
        Ok(())
    }

    fn require_asset(&self, id: &str, kind: &str) -> Result<()> {
        let matches = matches!(
            (self.assets.get(id), kind),
            (Some(AssetDocument::Geometry(_)), "geometry")
                | (Some(AssetDocument::Material(_)), "material")
                | (Some(AssetDocument::Texture(_)), "texture")
                | (Some(AssetDocument::Gaussian(_)), "gaussian")
                | (Some(AssetDocument::Terrain(_)), "terrain")
        );
        if matches {
            Ok(())
        } else {
            Err(SceneIoError::Invalid(format!(
                "missing or wrong-kind {kind} asset {id}"
            )))
        }
    }

    /// Build an isolated runtime scene. The caller can install it only after
    /// success, so failed loads leave an existing active scene untouched.
    pub async fn instantiate(&self, asset_base: impl AsRef<Path>) -> Result<LoadedScene> {
        self.instantiate_with_registries(asset_base, &crate::SceneRegistries::default())
            .await
    }

    /// Restore registered material and behavior types supplied by the host.
    pub async fn instantiate_with_registries(
        &self,
        asset_base: impl AsRef<Path>,
        registries: &crate::SceneRegistries,
    ) -> Result<LoadedScene> {
        LoadedScene::instantiate(self, asset_base.as_ref(), registries).await
    }

    /// Load an editable scene while retaining unavailable behavior implementations
    /// as data. Strict runtime loading remains instantiate_with_registries.
    pub async fn instantiate_for_editing(
        &self,
        asset_base: impl AsRef<Path>,
        registries: &crate::SceneRegistries,
    ) -> Result<LoadedScene> {
        LoadedScene::instantiate_with_policy(
            self,
            asset_base.as_ref(),
            registries,
            crate::BehaviorLoadPolicy::PreserveUnknown,
        )
        .await
    }
}

/// A lightweight first pass: inspect object keys, discard values, then let the
/// typed decoder check the actual schema. serde_json retains its depth limit.
pub(crate) struct UniqueObjectKeys;

impl<'de> Deserialize<'de> for UniqueObjectKeys {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = UniqueObjectKeys;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON without duplicate object keys")
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueObjectKeys)
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueObjectKeys)
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueObjectKeys)
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueObjectKeys)
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueObjectKeys)
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueObjectKeys)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<UniqueObjectKeys>()?.is_some() {}
                Ok(UniqueObjectKeys)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate JSON key {key}"
                        )));
                    }
                    map.next_value::<UniqueObjectKeys>()?;
                }
                Ok(UniqueObjectKeys)
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

pub(crate) fn validate_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > 1024 || id.chars().any(char::is_control) {
        Err(SceneIoError::Invalid(
            "IDs must contain 1..=1024 bytes without control characters".into(),
        ))
    } else {
        Ok(())
    }
}
