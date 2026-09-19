use std::collections::BTreeMap;

use myth_scene_io::{BehaviorPhase, LightKindDocument, SceneDocument, TransformDocument};
use serde::{Deserialize, Serialize};

use super::visual_settings::{
    BackgroundParameters, BloomParameters, SceneSettingsSummary, ToneMappingParameters,
};

pub const AUTHORING_API_VERSION: u32 = 1;
pub const MAX_OPERATIONS: usize = 128;
pub const MAX_QUERY_LIMIT: u16 = 100;

/// IDs refer to an existing document object; aliases refer to an earlier create
/// operation in the same request. Aliases never resolve by display name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum EntityRef {
    Id { id: String },
    Alias { alias: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    Empty,
    Box,
    Sphere,
    Plane,
    Camera,
    DirectionalLight,
    PointLight,
    SpotLight,
    RectAreaLight,
}

/// Only these standard parameters change. Texture bindings, provenance and
/// advanced properties are retained; changing the material type is rejected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum StandardMaterialParameters {
    Physical {
        color: [f32; 4],
        roughness: f32,
        metalness: f32,
    },
    Phong {
        color: [f32; 4],
        specular: [f32; 3],
        shininess: f32,
    },
    Unlit {
        color: [f32; 4],
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightParameters {
    /// Linear RGB; nonnegative values, including HDR values, are accepted.
    pub color: [f32; 3],
    pub intensity: f32,
    /// Distances use scene units and spot cone angles use radians.
    pub kind: LightKindDocument,
    pub cast_shadows: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraProjection {
    Perspective,
    Orthographic,
}

/// Lens-only update; existing anti-aliasing and debug settings are retained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraParameters {
    pub projection: CameraProjection,
    pub fov_radians: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: Option<f32>,
    pub ortho_size: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum OwnerRef {
    Scene,
    Node { node: EntityRef },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviorOrder {
    Earlier,
    Later,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrsChannel {
    Translation,
    Rotation,
    Scale,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum TrsKeyValue {
    Translation { value: [f32; 3] },
    Rotation { value: [f32; 4] },
    Scale { value: [f32; 3] },
}

pub use crate::previs::proxies::ProxyKind as ProxyType;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShotActionReference {
    pub player: EntityRef,
    /// Exact action key within this player; never a clip display name.
    pub action: String,
}

/// Complete Shot metadata replacement. Camera lenses and animation curves
/// remain scene data; frame times sample each selected clip at frame / fps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShotParameters {
    pub name: String,
    pub camera: EntityRef,
    pub actions: Vec<ShotActionReference>,
    /// Scene-time sequence; mutually exclusive with legacy clip audition actions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    pub start_frame: u32,
    pub end_frame: u32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum EditOperation {
    /// Fit an authored primitive subtree, changing only the camera pose.
    FrameSubject {
        camera: EntityRef,
        subject: EntityRef,
        settings: crate::previs::framing::FramingParameters,
    },
    /// One named root plus editable primitive parts; aliases bind the root.
    CreateProxy {
        alias: String,
        kind: ProxyType,
        name: String,
        position: [f32; 3],
    },
    CreateShot {
        alias: String,
        parameters: ShotParameters,
    },
    UpdateShot {
        shot: EntityRef,
        parameters: ShotParameters,
    },
    DeleteShot {
        shot: EntityRef,
    },
    CreateNode {
        alias: String,
        kind: NodeKind,
        name: String,
        parent: Option<EntityRef>,
    },
    /// Replaces local TRS explicitly. Rotation is a unit XYZW quaternion.
    SetTransform {
        node: EntityRef,
        local: TransformDocument,
    },
    RenameNode {
        node: EntityRef,
        name: String,
    },
    /// Delete a subtree and its node-owned behaviors. Shared assets remain;
    /// remaining animation, skin or external behavior references block deletion.
    DeleteNode {
        node: EntityRef,
    },
    CreateMaterial {
        alias: String,
        name: String,
        parameters: StandardMaterialParameters,
    },
    SetMaterial {
        material: EntityRef,
        parameters: StandardMaterialParameters,
    },
    AssignMaterial {
        node: EntityRef,
        material: EntityRef,
    },
    /// Bind or clear an existing texture; importing source files is a separate
    /// host operation. Color/data slots require matching texture color space.
    AssignTexture {
        material: EntityRef,
        slot: super::texture_bindings::MaterialTextureSlot,
        #[serde(deserialize_with = "required_nullable_texture_id")]
        texture_id: Option<String>,
    },
    /// Copy the mesh's complete material and rebind only this mesh. Textures
    /// remain shared, and glTF source/overrides and advanced fields are retained.
    MakeMaterialUnique {
        node: EntityRef,
        alias: String,
    },
    SetLight {
        node: EntityRef,
        parameters: LightParameters,
    },
    SetCamera {
        node: EntityRef,
        parameters: CameraParameters,
    },
    /// Changes only the authored scene camera, not editor navigation preferences.
    SetCameraAa {
        node: EntityRef,
        #[serde(deserialize_with = "super::visual_settings::deserialize_camera_aa")]
        anti_aliasing: myth_scene_io::AntiAliasingDocument,
    },
    /// Linear ambient RGB and IBL multiplier/rotation; source and bake sizes stay.
    SetEnvironmentLighting {
        ambient: [f32; 3],
        intensity: f32,
        rotation_radians: f32,
    },
    /// Select or clear an existing 2D texture ID. This never imports a file.
    SetIblTexture {
        #[serde(deserialize_with = "required_nullable_texture_id")]
        texture_id: Option<String>,
    },
    SetBackground {
        background: BackgroundParameters,
    },
    SetToneMapping {
        parameters: ToneMappingParameters,
    },
    SetBloom {
        parameters: BloomParameters,
    },
    SetActiveCamera {
        node: EntityRef,
    },
    /// Aim a camera's local -Z axis at a world-space point. Translated parents
    /// are supported; rotated/scaled parent chains are explicitly rejected.
    CameraLookAt {
        node: EntityRef,
        target_world: [f32; 3],
        up_world: [f32; 3],
    },
    AttachBehavior {
        alias: String,
        type_id: String,
        version: u32,
        owner: OwnerRef,
        /// Missing params use descriptor defaults; supplied params are complete.
        params: Option<serde_json::Value>,
        node_refs: BTreeMap<String, EntityRef>,
        asset_refs: BTreeMap<String, EntityRef>,
        enabled: bool,
        phase: Option<BehaviorPhase>,
    },
    /// Complete editable configuration; identity, codec version and initial
    /// state are retained. Requires an exact current type descriptor.
    UpdateBehavior {
        behavior: EntityRef,
        owner: OwnerRef,
        params: serde_json::Value,
        node_refs: BTreeMap<String, EntityRef>,
        asset_refs: BTreeMap<String, EntityRef>,
        enabled: bool,
        phase: BehaviorPhase,
    },
    DuplicateBehavior {
        behavior: EntityRef,
        alias: String,
    },
    RemoveBehavior {
        behavior: EntityRef,
    },
    ReorderBehavior {
        behavior: EntityRef,
        direction: BehaviorOrder,
    },
    /// Creates a single-node clip/action with an initial key at zero.
    CreateTrsClip {
        alias: String,
        node: EntityRef,
        name: String,
        channels: Vec<TrsChannel>,
    },
    /// The property identifies a unique TRS track. Multi-track ambiguity and
    /// clips shared by multiple actions are rejected instead of guessed.
    UpsertTrsKey {
        clip: EntityRef,
        time: f32,
        key: TrsKeyValue,
    },
    /// Record a node's current local pose after operations such as look-at.
    /// This avoids requiring a client to calculate camera quaternions.
    RecordTrsKey {
        clip: EntityRef,
        node: EntityRef,
        time: f32,
        channels: Vec<TrsChannel>,
    },
}

// A missing field must not accidentally clear an IBL binding. Explicit null
// expresses clearing; the public schema therefore keeps this field required.
fn required_nullable_texture_id<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<String>::deserialize(deserializer)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditRequest {
    pub base_revision: u64,
    pub label: String,
    pub operations: Vec<EditOperation>,
    /// Optional strict existing-entity boundary for a local revision. No scene
    /// settings, assets, players, hierarchy, metadata or new entities may change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<EditScope>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditScope {
    pub node_ids: Vec<String>,
    pub clip_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditSummary {
    pub operation: String,
    pub targets: Vec<String>,
    pub description: String,
}

/// Trusted in-process candidate, deliberately not deserializable from a tool.
/// Construct it through `prepare`; never accept a replacement document from
/// an external client as if it had passed the typed authoring checks.
#[derive(Debug, Clone)]
pub struct PreparedEdit {
    pub base_revision: u64,
    pub label: String,
    pub document: SceneDocument,
    pub summary: Vec<EditSummary>,
    pub created_ids: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryKind {
    Shots,
    Nodes,
    Assets,
    Textures,
    SceneSettings,
    Animations,
    Behaviors,
}

fn default_limit() -> u16 {
    25
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryRequest {
    pub kind: QueryKind,
    #[serde(default)]
    pub after_id: Option<String>,
    #[serde(default = "default_limit")]
    pub limit: u16,
    #[serde(default)]
    pub ids: Vec<String>,
    #[serde(default)]
    pub search: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryPage {
    pub kind: QueryKind,
    pub total_matches: usize,
    pub next_after_id: Option<String>,
    pub items: Vec<QueryItem>,
}

/// Responses intentionally omit dense geometry, key arrays, behavior state,
/// opaque metadata and source code. Use stable IDs for follow-up requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum QueryItem {
    Shot {
        shot: crate::previs::document::Shot,
        /// Empty when current camera/action references can be sampled.
        reference_diagnostics: Vec<String>,
    },
    Node {
        id: String,
        name: Option<String>,
        parent: Option<String>,
        children: usize,
        local: TransformDocument,
        visible: bool,
        components: Vec<String>,
        material: Option<String>,
        /// This node is an authored whole-object selection root.
        select_as_unit: bool,
        /// Own lock; inherited protection is described by the source IDs.
        locked: bool,
        /// Outermost whole-object root in the default scene selection scope.
        group_root: Option<String>,
        /// Own or ancestor lock preventing edits to this node.
        effective_lock_source: Option<String>,
        /// A protecting lock, including a descendant affected by a parent transform.
        transform_lock_source: Option<String>,
    },
    Asset {
        id: String,
        name: Option<String>,
        asset_kind: String,
        material_users: Option<usize>,
    },
    Texture {
        id: String,
        name: Option<String>,
        source_kind: String,
        dimension: String,
        color_space: Option<myth_scene_io::TextureColorSpace>,
        /// Uses supported by the current authoring tools, not all engine uses.
        allowed_uses: Vec<String>,
    },
    SceneSettings {
        id: String,
        settings: Box<SceneSettingsSummary>,
    },
    Animation {
        id: String,
        name: String,
        duration: f32,
        tracks: usize,
        keys: usize,
        actions: usize,
    },
    Behavior {
        id: String,
        type_id: String,
        version: u32,
        owner: myth_scene_io::BehaviorOwner,
        enabled: bool,
        phase: BehaviorPhase,
    },
}

impl QueryItem {
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Shot { shot, .. } => &shot.id,
            Self::Node { id, .. }
            | Self::Asset { id, .. }
            | Self::Texture { id, .. }
            | Self::SceneSettings { id, .. }
            | Self::Animation { id, .. }
            | Self::Behavior { id, .. } => id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityCatalog {
    pub api_version: u32,
    pub description: String,
    pub limits: BTreeMap<String, usize>,
    pub conventions: Vec<String>,
    pub limitations: Vec<String>,
    pub edit_request_schema: serde_json::Value,
    pub query_request_schema: serde_json::Value,
}
