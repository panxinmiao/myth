//! Application-registered behavior persistence.
//!
//! Documents contain stable codec identities, JSON data and declared logical
//! references. Only code already registered by the application can create logic;
//! documents cannot load native code or serialize arbitrary closures.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use myth_assets::AssetServer;
use myth_core::NodeHandle;
use myth_resources::{GaussianAssetHandle, GeometryHandle, MaterialHandle, TextureHandle};
use myth_scene::{Scene, SceneLogic};
use serde::ser::{
    SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use crate::{AssetDocument, AssetId, NodeDocument, NodeId, ResolvedAssets, Result, SceneIoError};

/// Expected runtime type of a declared behavior asset reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviorAssetKind {
    Geometry,
    Material,
    Texture,
    Gaussian,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorAssetReference {
    pub asset: AssetId,
    pub kind: BehaviorAssetKind,
}

/// Logical ownership; runtime node handles never appear in a scene file.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviorOwner {
    #[default]
    Scene,
    Node(NodeId),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviorPhase {
    #[default]
    BeforeAnimation,
    AfterAnimation,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BehaviorLoadPolicy {
    #[default]
    Strict,
    /// Retain unavailable implementations as data while editing. Their factories
    /// are never invoked; this does not grant permission to execute catalog metadata.
    PreserveUnknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BehaviorDiagnostic {
    pub id: String,
    pub type_id: String,
    pub message: String,
}

/// One executable behavior's data, in scene execution order.
///
/// `type_id` is a stable application name, not a Rust type name or `TypeId`.
/// The registered codec must admit the exact positive `version` before loading.
/// `params` describes authored configuration; `state` optionally resumes mutable
/// state such as elapsed time. Handle references belong in the named maps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorDocument {
    pub id: String,
    pub owner: BehaviorOwner,
    pub enabled: bool,
    pub phase: BehaviorPhase,
    pub type_id: String,
    pub version: u32,
    pub params: Value,
    pub state: Option<Value>,
    pub node_refs: BTreeMap<String, NodeId>,
    pub asset_refs: BTreeMap<String, BehaviorAssetReference>,
}

/// Captured by an application's codec from a live, typed logic instance.
#[derive(Debug, Clone, PartialEq)]
pub struct BehaviorPayload {
    pub params: Value,
    pub state: Option<Value>,
    pub node_refs: BTreeMap<String, NodeId>,
    pub asset_refs: BTreeMap<String, BehaviorAssetReference>,
}

impl BehaviorPayload {
    /// Serialize configuration while rejecting nonfinite floats, including
    /// values nested in maps, options and sequences. `serde_json::to_value`
    /// alone converts nonfinite floats into null and should not be used here.
    pub fn from_params<T: Serialize + ?Sized>(params: &T) -> Result<Self> {
        Ok(Self {
            params: behavior_json_value(params)?,
            state: None,
            node_refs: BTreeMap::new(),
            asset_refs: BTreeMap::new(),
        })
    }

    pub fn with_state<T: Serialize + ?Sized>(mut self, state: &T) -> Result<Self> {
        let state = behavior_json_value(state)?;
        // JSON null is the wire representation of absent optional state.
        self.state = (!state.is_null()).then_some(state);
        Ok(self)
    }
}

fn valid_id(id: &str, label: &str) -> Result<()> {
    if id.trim().is_empty() || id.len() > 1024 || id.chars().any(char::is_control) {
        return Err(SceneIoError::Invalid(format!(
            "{label} must contain 1..=1024 bytes without control characters"
        )));
    }
    Ok(())
}

fn validate_json(value: &Value) -> Result<()> {
    let mut pending = vec![(value, 0usize)];
    while let Some((value, depth)) = pending.pop() {
        if depth > 64 {
            return Err(SceneIoError::Invalid(
                "behavior JSON exceeds 64 nesting levels".into(),
            ));
        }
        match value {
            Value::Array(values) => pending.extend(values.iter().map(|value| (value, depth + 1))),
            Value::Object(values) => {
                pending.extend(values.values().map(|value| (value, depth + 1)));
            }
            _ => {}
        }
    }
    Ok(())
}

impl BehaviorDocument {
    #[must_use]
    pub fn new(type_id: impl Into<String>, version: u32, params: Value) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            owner: BehaviorOwner::Scene,
            enabled: true,
            phase: BehaviorPhase::BeforeAnimation,
            type_id: type_id.into(),
            version,
            params,
            state: None,
            node_refs: BTreeMap::new(),
            asset_refs: BTreeMap::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        valid_id(&self.id, "behavior instance ID")?;
        if let BehaviorOwner::Node(id) = &self.owner {
            valid_id(id, "behavior owner node ID")?;
        }
        valid_id(&self.type_id, "behavior type ID")?;
        if self.version == 0 {
            return Err(SceneIoError::Invalid(
                "behavior codec version must be positive".into(),
            ));
        }
        validate_json(&self.params)?;
        if let Some(state) = &self.state {
            if state.is_null() {
                return Err(SceneIoError::Invalid(
                    "behavior null state must use None so save/load is unambiguous".into(),
                ));
            }
            validate_json(state)?;
        }
        for (name, id) in &self.node_refs {
            valid_id(name, "behavior node reference name")?;
            valid_id(id, "behavior node ID")?;
        }
        for (name, reference) in &self.asset_refs {
            valid_id(name, "behavior asset reference name")?;
            valid_id(&reference.asset, "behavior asset ID")?;
        }
        Ok(())
    }

    /// Structural reference validation requires no executable registry and no
    /// resource loading. Codecs separately validate their parameter schemas.
    pub fn validate_references(
        &self,
        nodes: &[NodeDocument],
        assets: &BTreeMap<AssetId, AssetDocument>,
    ) -> Result<()> {
        self.validate()?;
        let ids: BTreeSet<_> = nodes.iter().map(|node| node.id.as_str()).collect();
        if let BehaviorOwner::Node(id) = &self.owner
            && !ids.contains(id.as_str())
        {
            return Err(SceneIoError::Invalid(format!(
                "behavior '{}' owner points to missing node '{id}'",
                self.id
            )));
        }
        for (name, id) in &self.node_refs {
            if !ids.contains(id.as_str()) {
                return Err(SceneIoError::Invalid(format!(
                    "behavior '{}' reference '{name}' points to missing node '{id}'",
                    self.type_id
                )));
            }
        }
        for (name, reference) in &self.asset_refs {
            let matches = matches!(
                (assets.get(&reference.asset), reference.kind),
                (
                    Some(AssetDocument::Geometry(_)),
                    BehaviorAssetKind::Geometry
                ) | (
                    Some(AssetDocument::Material(_)),
                    BehaviorAssetKind::Material
                ) | (Some(AssetDocument::Texture(_)), BehaviorAssetKind::Texture)
                    | (
                        Some(AssetDocument::Gaussian(_)),
                        BehaviorAssetKind::Gaussian
                    )
            );
            if !matches {
                return Err(SceneIoError::Invalid(format!(
                    "behavior '{}' reference '{name}' points to missing or wrong-kind asset '{}'",
                    self.type_id, reference.asset
                )));
            }
        }
        Ok(())
    }
}

/// A codec is application code, never an executable payload read from JSON.
///
/// Validate configuration/state schemas in `validate`, before asset I/O.
/// `capture` must read the current logic instance, not a remembered document.
/// Use [`BehaviorPayload::from_params`] and [`BehaviorPayload::with_state`] to
/// avoid silently turning nonfinite application floats into JSON nulls.
pub trait BehaviorCodec: Send + Sync + 'static {
    type Logic: SceneLogic;

    fn descriptor(&self) -> Option<crate::BehaviorTypeDescriptor> {
        None
    }

    /// Explicit, opt-in codec migration. Ordinary loading requires an exact
    /// registered version and never guesses at application schema changes.
    fn migrate(&self, _document: &BehaviorDocument, _to_version: u32) -> Result<BehaviorDocument> {
        Err(SceneIoError::Unsupported(
            "behavior codec does not provide migration".into(),
        ))
    }

    fn validate(&self, document: &BehaviorDocument) -> Result<()>;
    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<Self::Logic>;
    fn capture(
        &self,
        logic: &Self::Logic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload>;
}

trait ErasedCodec: Send + Sync {
    fn migrate(&self, document: &BehaviorDocument, to_version: u32) -> Result<BehaviorDocument>;
    fn validate(&self, document: &BehaviorDocument) -> Result<()>;
    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<Box<dyn SceneLogic>>;
    fn capture(
        &self,
        logic: &dyn SceneLogic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload>;
}

struct TypedCodec<C>(C);

impl<C: BehaviorCodec> ErasedCodec for TypedCodec<C> {
    fn migrate(&self, document: &BehaviorDocument, to_version: u32) -> Result<BehaviorDocument> {
        self.0.migrate(document, to_version)
    }
    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        self.0.validate(document)
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<Box<dyn SceneLogic>> {
        self.0
            .restore(document, context)
            .map(|logic| Box::new(logic) as Box<dyn SceneLogic>)
    }

    fn capture(
        &self,
        logic: &dyn SceneLogic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        let any: &dyn Any = logic;
        let logic = any
            .downcast_ref::<C::Logic>()
            .ok_or_else(|| SceneIoError::Invalid("behavior registry Rust type mismatch".into()))?;
        self.0.capture(logic, context)
    }
}

#[derive(Clone)]
struct CodecEntry {
    version: u32,
    descriptor: crate::BehaviorTypeDescriptor,
    source: Option<crate::BehaviorSource>,
    codec: Arc<dyn ErasedCodec>,
}

/// Cloneable codec catalog. Cloning shares registered codec implementations;
/// registering another type later changes only that catalog clone.
///
/// One stable ID and one Rust logic type have exactly one current codec version.
/// Version migration is explicit application work; mismatched versions fail.
#[derive(Clone, Default)]
pub struct BehaviorRegistry {
    entries: BTreeMap<String, CodecEntry>,
    rust_types: HashMap<TypeId, String>,
}

impl fmt::Debug for BehaviorRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_map()
            .entries(self.entries.iter().map(|(id, entry)| (id, entry.version)))
            .finish()
    }
}

impl BehaviorRegistry {
    pub fn register<C: BehaviorCodec>(
        &mut self,
        type_id: impl Into<String>,
        version: u32,
        codec: C,
    ) -> Result<()> {
        let type_id = type_id.into();
        let mut descriptor = codec
            .descriptor()
            .unwrap_or_else(|| crate::BehaviorTypeDescriptor::opaque(&type_id, version));
        descriptor.type_id.clone_from(&type_id);
        descriptor.version = version;
        self.register_with_descriptor(type_id, version, codec, descriptor)
    }

    pub fn register_with_descriptor<C: BehaviorCodec>(
        &mut self,
        type_id: impl Into<String>,
        version: u32,
        codec: C,
        descriptor: crate::BehaviorTypeDescriptor,
    ) -> Result<()> {
        let type_id = type_id.into();
        descriptor.validate()?;
        if descriptor.type_id != type_id || descriptor.version != version {
            return Err(SceneIoError::Invalid(
                "behavior registration descriptor identity mismatch".into(),
            ));
        }
        valid_id(&type_id, "behavior type ID")?;
        if version == 0 {
            return Err(SceneIoError::Invalid(
                "behavior codec version must be positive".into(),
            ));
        }
        let rust_type = TypeId::of::<C::Logic>();
        if self.entries.contains_key(&type_id) || self.rust_types.contains_key(&rust_type) {
            return Err(SceneIoError::Invalid(format!(
                "duplicate behavior type ID or Rust logic registration: '{type_id}'"
            )));
        }
        self.rust_types.insert(rust_type, type_id.clone());
        self.entries.insert(
            type_id,
            CodecEntry {
                version,
                descriptor,
                source: None,
                codec: Arc::new(TypedCodec(codec)),
            },
        );
        Ok(())
    }

    /// Attach optional source navigation metadata to an already registered type.
    /// The path is relative to the project's Cargo manifest and is not opened here.
    pub fn set_source(&mut self, type_id: &str, source: crate::BehaviorSource) -> Result<()> {
        source.validate()?;
        let entry = self.entries.get_mut(type_id).ok_or_else(|| {
            SceneIoError::Invalid(format!(
                "cannot bind source to unregistered behavior type '{type_id}'"
            ))
        })?;
        entry.source = Some(source);
        Ok(())
    }

    #[must_use]
    pub fn catalog(&self) -> crate::BehaviorCatalog {
        crate::BehaviorCatalog {
            schema_version: crate::BEHAVIOR_CATALOG_VERSION,
            types: self
                .entries
                .values()
                .map(|entry| entry.descriptor.clone())
                .collect(),
            sources: self
                .entries
                .iter()
                .filter_map(|(type_id, entry)| {
                    entry.source.clone().map(|source| (type_id.clone(), source))
                })
                .collect(),
        }
    }

    #[must_use]
    pub fn is_registered(&self, type_id: &str, version: u32) -> bool {
        self.entries
            .get(type_id)
            .is_some_and(|entry| entry.version == version)
    }

    pub fn migrate_document(&self, document: &BehaviorDocument) -> Result<BehaviorDocument> {
        let entry = self.entries.get(&document.type_id).ok_or_else(|| {
            SceneIoError::Unsupported(format!("unregistered behavior type '{}'", document.type_id))
        })?;
        let migrated = if document.version == entry.version {
            document.clone()
        } else {
            entry.codec.migrate(document, entry.version)?
        };
        if migrated.id != document.id
            || migrated.type_id != document.type_id
            || migrated.version != entry.version
        {
            return Err(SceneIoError::Invalid(
                "behavior migration changed identity or returned the wrong version".into(),
            ));
        }
        migrated.validate()?;
        entry.descriptor.validate_document(&migrated)?;
        entry.codec.validate(&migrated)?;
        Ok(migrated)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn entry(&self, document: &BehaviorDocument) -> Result<&CodecEntry> {
        let entry = self.entries.get(&document.type_id).ok_or_else(|| {
            SceneIoError::Unsupported(format!("unregistered behavior type '{}'", document.type_id))
        })?;
        if entry.version != document.version {
            return Err(SceneIoError::Unsupported(format!(
                "behavior '{}' version {} is not registered (current version {})",
                document.type_id, document.version, entry.version
            )));
        }
        Ok(entry)
    }

    /// Admit every codec identity and schema before any external asset I/O.
    pub fn validate(&self, documents: &[BehaviorDocument]) -> Result<()> {
        self.validate_with_policy(documents, BehaviorLoadPolicy::Strict)
            .map(|_| ())
    }

    pub fn validate_with_policy(
        &self,
        documents: &[BehaviorDocument],
        policy: BehaviorLoadPolicy,
    ) -> Result<Vec<BehaviorDiagnostic>> {
        let mut diagnostics = Vec::new();
        let mut ids = BTreeSet::new();
        for document in documents {
            document.validate()?;
            if !ids.insert(&document.id) {
                return Err(SceneIoError::Invalid(format!(
                    "duplicate behavior instance ID '{}'",
                    document.id
                )));
            }
            match self.entry(document) {
                Ok(entry) => {
                    entry.descriptor.validate_document(document)?;
                    entry.codec.validate(document)?;
                }
                Err(error) if policy == BehaviorLoadPolicy::PreserveUnknown => {
                    diagnostics.push(BehaviorDiagnostic {
                        id: document.id.clone(),
                        type_id: document.type_id.clone(),
                        message: error.to_string(),
                    });
                }
                Err(error) => return Err(error),
            }
        }
        Ok(diagnostics)
    }

    /// Stage all factories before appending. Restore never invokes a start or
    /// update callback, including disabled behaviors.
    pub fn restore(
        &self,
        documents: &[BehaviorDocument],
        scene: &mut Scene,
        nodes: &BTreeMap<NodeId, NodeHandle>,
        assets: &ResolvedAssets,
        server: &AssetServer,
    ) -> Result<()> {
        self.restore_with_policy(
            documents,
            scene,
            nodes,
            assets,
            server,
            BehaviorLoadPolicy::Strict,
        )
        .map(|_| ())
    }

    pub fn restore_with_policy(
        &self,
        documents: &[BehaviorDocument],
        scene: &mut Scene,
        nodes: &BTreeMap<NodeId, NodeHandle>,
        assets: &ResolvedAssets,
        server: &AssetServer,
        policy: BehaviorLoadPolicy,
    ) -> Result<Vec<BehaviorDiagnostic>> {
        let diagnostics = self.validate_with_policy(documents, policy)?;
        let existing: BTreeSet<_> = scene
            .behavior_instances()
            .map(|instance| instance.metadata().id.as_str())
            .collect();
        for document in documents {
            if existing.contains(document.id.as_str()) {
                return Err(SceneIoError::Invalid(format!(
                    "behavior instance '{}' already exists",
                    document.id
                )));
            }
            BehaviorLoadContext {
                document,
                scene,
                nodes,
                assets,
                server,
            }
            .validate_references()?;
        }
        let mut instances = Vec::new();
        for document in documents {
            let Ok(entry) = self.entry(document) else {
                continue;
            };
            let context = BehaviorLoadContext {
                document,
                scene,
                nodes,
                assets,
                server,
            };
            let owner = match &document.owner {
                BehaviorOwner::Scene => myth_scene::BehaviorOwner::Scene,
                BehaviorOwner::Node(_) => myth_scene::BehaviorOwner::Node(context.owner_node()?),
            };
            let metadata = myth_scene::BehaviorMetadata {
                id: document.id.clone(),
                type_id: Some(document.type_id.clone()),
                owner,
                enabled: document.enabled,
                phase: match document.phase {
                    BehaviorPhase::BeforeAnimation => myth_scene::BehaviorPhase::BeforeAnimation,
                    BehaviorPhase::AfterAnimation => myth_scene::BehaviorPhase::AfterAnimation,
                },
            };
            instances.push((metadata, entry.codec.restore(document, &context)?));
        }
        for (metadata, logic) in instances {
            scene
                .add_boxed_behavior(metadata, logic)
                .map_err(|error| SceneIoError::Invalid(error.to_string()))?;
        }
        Ok(diagnostics)
    }

    /// Read every current logic instance through its registered typed codec.
    /// Unregistered logic, including arbitrary `on_update` closures, is an error.
    pub fn capture(
        &self,
        scene: &Scene,
        nodes: &BTreeMap<NodeId, NodeHandle>,
        assets: &ResolvedAssets,
        server: &AssetServer,
    ) -> Result<Vec<BehaviorDocument>> {
        let mut documents = Vec::with_capacity(scene.behavior_instances().len());
        for (index, instance) in scene.behavior_instances().enumerate() {
            let logic = instance.logic();
            let metadata = instance.metadata();
            let context = BehaviorCaptureContext {
                scene,
                nodes,
                assets,
                server,
                owner: match metadata.owner {
                    myth_scene::BehaviorOwner::Scene => None,
                    myth_scene::BehaviorOwner::Node(handle) => Some(handle),
                },
            };
            let any: &dyn Any = logic;
            let type_id = self.rust_types.get(&any.type_id()).ok_or_else(|| {
                SceneIoError::Unsupported(format!(
                    "scene callback or logic at index {index} has no registered behavior codec"
                ))
            })?;
            if metadata
                .type_id
                .as_ref()
                .is_some_and(|registered| registered != type_id)
            {
                return Err(SceneIoError::Invalid(
                    "behavior runtime metadata and codec type disagree".into(),
                ));
            }
            let entry = &self.entries[type_id];
            let payload = entry.codec.capture(logic, &context)?;
            let document = BehaviorDocument {
                id: metadata.id.clone(),
                owner: match metadata.owner {
                    myth_scene::BehaviorOwner::Scene => BehaviorOwner::Scene,
                    myth_scene::BehaviorOwner::Node(handle) => {
                        BehaviorOwner::Node(context.node_id(handle)?)
                    }
                },
                enabled: metadata.enabled,
                phase: match metadata.phase {
                    myth_scene::BehaviorPhase::BeforeAnimation => BehaviorPhase::BeforeAnimation,
                    myth_scene::BehaviorPhase::AfterAnimation => BehaviorPhase::AfterAnimation,
                },
                type_id: type_id.clone(),
                version: entry.version,
                params: payload.params,
                state: payload.state,
                node_refs: payload.node_refs,
                asset_refs: payload.asset_refs,
            };
            document.validate()?;
            entry.descriptor.validate_document(&document)?;
            entry.codec.validate(&document)?;
            BehaviorLoadContext {
                document: &document,
                scene,
                nodes,
                assets,
                server,
            }
            .validate_references()?;
            documents.push(document);
        }
        Ok(documents)
    }
}

/// Named document references resolved to the new scene's runtime handles.
pub struct BehaviorLoadContext<'a> {
    document: &'a BehaviorDocument,
    scene: &'a Scene,
    nodes: &'a BTreeMap<NodeId, NodeHandle>,
    assets: &'a ResolvedAssets,
    server: &'a AssetServer,
}

impl BehaviorLoadContext<'_> {
    #[must_use]
    pub fn scene(&self) -> &Scene {
        self.scene
    }

    pub fn owner_node(&self) -> Result<NodeHandle> {
        let BehaviorOwner::Node(id) = &self.document.owner else {
            return Err(SceneIoError::Invalid(
                "behavior requires a node owner".into(),
            ));
        };
        self.nodes
            .get(id)
            .copied()
            .filter(|handle| self.scene.node(*handle).is_some())
            .ok_or_else(|| SceneIoError::Invalid(format!("behavior owner node '{id}' is missing")))
    }

    #[must_use]
    pub fn asset_server(&self) -> &AssetServer {
        self.server
    }

    pub fn node(&self, name: &str) -> Result<NodeHandle> {
        let id = self.document.node_refs.get(name).ok_or_else(|| {
            SceneIoError::Invalid(format!("missing behavior node reference '{name}'"))
        })?;
        self.nodes
            .get(id)
            .copied()
            .filter(|handle| self.scene.node(*handle).is_some())
            .ok_or_else(|| {
                SceneIoError::Invalid(format!(
                    "behavior node '{id}' is not present in this runtime scene"
                ))
            })
    }

    fn asset_id(&self, name: &str, kind: BehaviorAssetKind) -> Result<&str> {
        let reference = self.document.asset_refs.get(name).ok_or_else(|| {
            SceneIoError::Invalid(format!("missing behavior asset reference '{name}'"))
        })?;
        if reference.kind != kind {
            return Err(SceneIoError::Invalid(format!(
                "wrong asset kind for behavior reference '{name}'"
            )));
        }
        Ok(&reference.asset)
    }

    pub fn geometry(&self, name: &str) -> Result<GeometryHandle> {
        let id = self.asset_id(name, BehaviorAssetKind::Geometry)?;
        self.assets
            .geometries
            .get(id)
            .copied()
            .filter(|handle| self.server.geometries.get(*handle).is_some())
            .ok_or_else(|| missing_asset(id))
    }

    pub fn material(&self, name: &str) -> Result<MaterialHandle> {
        let id = self.asset_id(name, BehaviorAssetKind::Material)?;
        self.assets
            .materials
            .get(id)
            .copied()
            .filter(|handle| self.server.materials.get(*handle).is_some())
            .ok_or_else(|| missing_asset(id))
    }

    pub fn texture(&self, name: &str) -> Result<TextureHandle> {
        let id = self.asset_id(name, BehaviorAssetKind::Texture)?;
        self.assets
            .textures
            .get(id)
            .copied()
            .filter(|handle| self.server.textures.get(*handle).is_some())
            .ok_or_else(|| missing_asset(id))
    }

    pub fn gaussian(&self, name: &str) -> Result<GaussianAssetHandle> {
        let id = self.asset_id(name, BehaviorAssetKind::Gaussian)?;
        #[cfg(feature = "3dgs")]
        {
            self.assets
                .gaussians
                .get(id)
                .copied()
                .filter(|handle| self.server.gaussian_assets.get(*handle).is_some())
                .ok_or_else(|| missing_asset(id))
        }
        #[cfg(not(feature = "3dgs"))]
        {
            let _ = id;
            Err(SceneIoError::Unsupported(
                "Gaussian behavior references require the '3dgs' feature".into(),
            ))
        }
    }

    fn validate_references(&self) -> Result<()> {
        if matches!(self.document.owner, BehaviorOwner::Node(_)) {
            self.owner_node()?;
        }
        for name in self.document.node_refs.keys() {
            self.node(name)?;
        }
        for (name, reference) in &self.document.asset_refs {
            match reference.kind {
                BehaviorAssetKind::Geometry => {
                    self.geometry(name)?;
                }
                BehaviorAssetKind::Material => {
                    self.material(name)?;
                }
                BehaviorAssetKind::Texture => {
                    self.texture(name)?;
                }
                BehaviorAssetKind::Gaussian => {
                    self.gaussian(name)?;
                }
            }
        }
        Ok(())
    }
}

fn missing_asset(id: &str) -> SceneIoError {
    SceneIoError::Invalid(format!(
        "behavior asset '{id}' is missing from this runtime resource storage"
    ))
}

/// Resolve a live logic's actual handles back to persistent logical references.
pub struct BehaviorCaptureContext<'a> {
    owner: Option<NodeHandle>,
    scene: &'a Scene,
    nodes: &'a BTreeMap<NodeId, NodeHandle>,
    assets: &'a ResolvedAssets,
    server: &'a AssetServer,
}

impl BehaviorCaptureContext<'_> {
    pub fn owner_node(&self) -> Result<NodeHandle> {
        self.owner
            .filter(|handle| self.scene.node(*handle).is_some())
            .ok_or_else(|| SceneIoError::Invalid("behavior requires a live node owner".into()))
    }
    #[must_use]
    pub fn scene(&self) -> &Scene {
        self.scene
    }

    #[must_use]
    pub fn asset_server(&self) -> &AssetServer {
        self.server
    }

    pub fn node_id(&self, handle: NodeHandle) -> Result<NodeId> {
        if self.scene.node(handle).is_none() {
            return Err(SceneIoError::Invalid(
                "behavior refers to a removed node".into(),
            ));
        }
        let mut ids = self
            .nodes
            .iter()
            .filter_map(|(id, value)| (*value == handle).then_some(id));
        let id = ids.next().ok_or_else(|| {
            SceneIoError::Unsupported("behavior node has no persistent ID".into())
        })?;
        if ids.next().is_some() {
            return Err(SceneIoError::Invalid(
                "behavior node has multiple persistent IDs".into(),
            ));
        }
        Ok(id.clone())
    }

    pub fn geometry(&self, handle: GeometryHandle) -> Result<BehaviorAssetReference> {
        if self.server.geometries.get(handle).is_none() {
            return Err(SceneIoError::Invalid(
                "behavior geometry was removed".into(),
            ));
        }
        portable_asset(self.assets.geometry_id(handle), BehaviorAssetKind::Geometry)
    }

    pub fn material(&self, handle: MaterialHandle) -> Result<BehaviorAssetReference> {
        if self.server.materials.get(handle).is_none() {
            return Err(SceneIoError::Invalid(
                "behavior material was removed".into(),
            ));
        }
        portable_asset(self.assets.material_id(handle), BehaviorAssetKind::Material)
    }

    pub fn texture(&self, handle: TextureHandle) -> Result<BehaviorAssetReference> {
        if self.server.textures.get(handle).is_none() {
            return Err(SceneIoError::Invalid("behavior texture was removed".into()));
        }
        portable_asset(self.assets.texture_id(handle), BehaviorAssetKind::Texture)
    }

    pub fn gaussian(&self, handle: GaussianAssetHandle) -> Result<BehaviorAssetReference> {
        #[cfg(feature = "3dgs")]
        {
            if self.server.gaussian_assets.get(handle).is_none() {
                return Err(SceneIoError::Invalid(
                    "behavior Gaussian asset was removed".into(),
                ));
            }
            portable_asset(self.assets.gaussian_id(handle), BehaviorAssetKind::Gaussian)
        }
        #[cfg(not(feature = "3dgs"))]
        {
            let _ = handle;
            Err(SceneIoError::Unsupported(
                "Gaussian behavior references require the '3dgs' feature".into(),
            ))
        }
    }
}

fn portable_asset(id: Option<&AssetId>, kind: BehaviorAssetKind) -> Result<BehaviorAssetReference> {
    let asset = id.cloned().ok_or_else(|| {
        SceneIoError::Unsupported(format!(
            "behavior {kind:?} handle has no registered portable source"
        ))
    })?;
    Ok(BehaviorAssetReference { asset, kind })
}

/// JSON conversion for codec configuration/state, rejecting nonfinite numbers
/// before Serde JSON can replace them with `null`.
pub fn behavior_json_value<T: Serialize + ?Sized>(value: &T) -> Result<Value> {
    let value = serde_json::to_value(FiniteValue(value))?;
    validate_json(&value)?;
    Ok(value)
}

struct FiniteValue<'a, T: ?Sized>(&'a T);

impl<T: Serialize + ?Sized> Serialize for FiniteValue<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.serialize(FiniteSerializer(serializer))
    }
}

struct FiniteSerializer<S>(S);
struct FiniteCompound<S>(S);

macro_rules! scalar_serializer {
    ($($method:ident($ty:ty)),* $(,)?) => { $(
        fn $method(self, value: $ty) -> std::result::Result<Self::Ok, Self::Error> { self.0.$method(value) }
    )* };
}

impl<S: Serializer> Serializer for FiniteSerializer<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    type SerializeSeq = FiniteCompound<S::SerializeSeq>;
    type SerializeTuple = FiniteCompound<S::SerializeTuple>;
    type SerializeTupleStruct = FiniteCompound<S::SerializeTupleStruct>;
    type SerializeTupleVariant = FiniteCompound<S::SerializeTupleVariant>;
    type SerializeMap = FiniteCompound<S::SerializeMap>;
    type SerializeStruct = FiniteCompound<S::SerializeStruct>;
    type SerializeStructVariant = FiniteCompound<S::SerializeStructVariant>;

    scalar_serializer!(
        serialize_bool(bool),
        serialize_i8(i8),
        serialize_i16(i16),
        serialize_i32(i32),
        serialize_i64(i64),
        serialize_i128(i128),
        serialize_u8(u8),
        serialize_u16(u16),
        serialize_u32(u32),
        serialize_u64(u64),
        serialize_u128(u128),
        serialize_char(char),
        serialize_str(&str),
        serialize_bytes(&[u8])
    );

    fn serialize_f32(self, value: f32) -> std::result::Result<Self::Ok, Self::Error> {
        if !value.is_finite() {
            return Err(serde::ser::Error::custom("nonfinite behavior float"));
        }
        self.0.serialize_f32(value)
    }
    fn serialize_f64(self, value: f64) -> std::result::Result<Self::Ok, Self::Error> {
        if !value.is_finite() {
            return Err(serde::ser::Error::custom("nonfinite behavior float"));
        }
        self.0.serialize_f64(value)
    }
    fn serialize_none(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_none()
    }
    fn serialize_some<T: Serialize + ?Sized>(
        self,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_some(&FiniteValue(value))
    }
    fn serialize_unit(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_unit()
    }
    fn serialize_unit_struct(
        self,
        name: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_unit_struct(name)
    }
    fn serialize_unit_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_unit_variant(name, index, variant)
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_newtype_struct(name, &FiniteValue(value))
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0
            .serialize_newtype_variant(name, index, variant, &FiniteValue(value))
    }
    fn serialize_seq(
        self,
        len: Option<usize>,
    ) -> std::result::Result<Self::SerializeSeq, Self::Error> {
        self.0.serialize_seq(len).map(FiniteCompound)
    }
    fn serialize_tuple(self, len: usize) -> std::result::Result<Self::SerializeTuple, Self::Error> {
        self.0.serialize_tuple(len).map(FiniteCompound)
    }
    fn serialize_tuple_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleStruct, Self::Error> {
        self.0.serialize_tuple_struct(name, len).map(FiniteCompound)
    }
    fn serialize_tuple_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleVariant, Self::Error> {
        self.0
            .serialize_tuple_variant(name, index, variant, len)
            .map(FiniteCompound)
    }
    fn serialize_map(
        self,
        len: Option<usize>,
    ) -> std::result::Result<Self::SerializeMap, Self::Error> {
        self.0.serialize_map(len).map(FiniteCompound)
    }
    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStruct, Self::Error> {
        self.0.serialize_struct(name, len).map(FiniteCompound)
    }
    fn serialize_struct_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStructVariant, Self::Error> {
        self.0
            .serialize_struct_variant(name, index, variant, len)
            .map(FiniteCompound)
    }
    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! compound_serializer {
    ($trait:ident, $method:ident) => {
        impl<S: $trait> $trait for FiniteCompound<S> {
            type Ok = S::Ok;
            type Error = S::Error;
            fn $method<T: Serialize + ?Sized>(
                &mut self,
                value: &T,
            ) -> std::result::Result<(), Self::Error> {
                self.0.$method(&FiniteValue(value))
            }
            fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
                self.0.end()
            }
        }
    };
}
compound_serializer!(SerializeSeq, serialize_element);
compound_serializer!(SerializeTuple, serialize_element);
compound_serializer!(SerializeTupleStruct, serialize_field);
compound_serializer!(SerializeTupleVariant, serialize_field);

impl<S: SerializeMap> SerializeMap for FiniteCompound<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    fn serialize_key<T: Serialize + ?Sized>(
        &mut self,
        key: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_key(&FiniteValue(key))
    }
    fn serialize_value<T: Serialize + ?Sized>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_value(&FiniteValue(value))
    }
    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

macro_rules! struct_serializer {
    ($trait:ident) => {
        impl<S: $trait> $trait for FiniteCompound<S> {
            type Ok = S::Ok;
            type Error = S::Error;
            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> std::result::Result<(), Self::Error> {
                self.0.serialize_field(key, &FiniteValue(value))
            }
            fn skip_field(&mut self, key: &'static str) -> std::result::Result<(), Self::Error> {
                self.0.skip_field(key)
            }
            fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
                self.0.end()
            }
        }
    };
}
struct_serializer!(SerializeStruct);
struct_serializer!(SerializeStructVariant);
