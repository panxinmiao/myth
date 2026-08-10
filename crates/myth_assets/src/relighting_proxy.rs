//! Fail-closed verification for authored Gaussian relighting proxies.
//!
//! The source pass authenticates the exact facts which the generic glTF
//! decoder cannot retain (extension payloads, accessor values, and primitive
//! provenance). The decoded pass then proves that the published Prefab and
//! Engine resources still describe that same neutral proxy. A receipt is
//! issued only after both passes succeed.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::mem::size_of;

use myth_resources::Mesh;
use myth_resources::material::{
    MaterialSettings, MaterialType, PhysicalFeatures, PhysicalUniforms,
};
use serde_json::Value;
use wgpu::{IndexFormat, PrimitiveTopology, VertexFormat};

use crate::{AssetServer, Prefab};

/// Stable verification profile required by Package relighting schema `0.11`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GaussianRelightingProxyVerificationProfile {
    /// Exact neutral metallic-roughness proxy used only as a modulation source.
    NeutralProxyModulationV1,
}

impl GaussianRelightingProxyVerificationProfile {
    /// Stable contract spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NeutralProxyModulationV1 => "neutral-proxy-modulation-v1",
        }
    }
}

/// Successful source-and-decoded verification of one relighting proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GaussianRelightingProxyVerificationReceipt {
    profile: GaussianRelightingProxyVerificationProfile,
    reachable_primitive_instance_count: u32,
    verified_vertex_count: u64,
    material_count: u32,
}

impl GaussianRelightingProxyVerificationReceipt {
    /// Exact neutral-proxy profile which was proven.
    #[must_use]
    pub const fn profile(self) -> GaussianRelightingProxyVerificationProfile {
        self.profile
    }

    /// Number of selected-scene primitive instances verified independently.
    #[must_use]
    pub const fn reachable_primitive_instance_count(self) -> u32 {
        self.reachable_primitive_instance_count
    }

    /// Aggregate POSITION vertex count across the verified instances.
    #[must_use]
    pub const fn verified_vertex_count(self) -> u64 {
        self.verified_vertex_count
    }

    /// Number of distinct decoded Physical materials used by those instances.
    #[must_use]
    pub const fn material_count(self) -> u32 {
        self.material_count
    }
}

/// Stable machine-readable verification failure family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GaussianRelightingProxyVerificationErrorCode {
    InvalidDocument,
    UnsupportedFeature,
    InvalidGeometry,
    InvalidMaterial,
    DecodedMismatch,
    LimitExceeded,
}

impl GaussianRelightingProxyVerificationErrorCode {
    /// Stable diagnostic spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidDocument => "invalid-document",
            Self::UnsupportedFeature => "unsupported-feature",
            Self::InvalidGeometry => "invalid-geometry",
            Self::InvalidMaterial => "invalid-material",
            Self::DecodedMismatch => "decoded-mismatch",
            Self::LimitExceeded => "limit-exceeded",
        }
    }
}

/// Typed, pointer-addressed failure from either verification phase.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianRelightingProxyVerificationError {
    code: GaussianRelightingProxyVerificationErrorCode,
    pointer: String,
    message: String,
}

impl GaussianRelightingProxyVerificationError {
    fn new(
        code: GaussianRelightingProxyVerificationErrorCode,
        pointer: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            pointer: pointer.into(),
            message: message.into(),
        }
    }

    /// Stable error family.
    #[must_use]
    pub const fn code(&self) -> GaussianRelightingProxyVerificationErrorCode {
        self.code
    }

    /// JSON pointer for source facts, or `/decoded/...` for Engine facts.
    #[must_use]
    pub fn pointer(&self) -> &str {
        &self.pointer
    }

    /// Human-readable explanation without host paths.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for GaussianRelightingProxyVerificationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} at {}: {}",
            self.code.as_str(),
            self.pointer,
            self.message
        )
    }
}

impl std::error::Error for GaussianRelightingProxyVerificationError {}

/// Maximum authenticated GLB transport accepted by the current profile.
pub const GAUSSIAN_RELIGHTING_PROXY_MAX_SOURCE_BYTES: u64 =
    MAX_JSON_BYTES + MAX_BINARY_BYTES + GLB_TRANSPORT_OVERHEAD_BYTES;

const MAX_JSON_BYTES: u64 = 8 * 1024 * 1024;
const MAX_BINARY_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DECODED_ACCESSOR_BYTES: u64 = 128 * 1024 * 1024;
const MAX_VERTEX_ELEMENTS: u64 = 2_000_000;
const MAX_INDEX_ELEMENTS: u64 = 6_000_000;
const MAX_NODES: u64 = 8_192;
const MAX_MESHES: u64 = 2_048;
const MAX_PRIMITIVES: u64 = 8_192;
const MAX_PRIMITIVE_INSTANCES: u64 = 8_192;
const MAX_MATERIALS: u64 = 4_096;
const MAX_ACCESSORS: u64 = 32_768;
const MAX_BUFFER_VIEWS: u64 = 32_768;
const MAX_CHILD_EDGES: u64 = MAX_NODES - 1;
const MAX_GRAPH_DEPTH: u32 = 256;
const MAX_SCENES: u64 = 16;
const MAX_SCENE_ROOTS: u64 = 256;
const MAX_SCENE_ROOT_REFERENCES: u64 = 1_024;
const MAX_NAME_BYTES: u64 = 256;
const MAX_ENGINE_NAME_ALLOCATION_BYTES: u64 = 16 * 1024 * 1024;
const MATERIAL_TOLERANCE: f32 = 1.0e-5;
const NORMAL_LENGTH_MIN: f32 = 0.98;
const NORMAL_LENGTH_MAX: f32 = 1.02;
const MIN_ABS_NODE_SCALE: f32 = 1.0e-6;
const MIN_ABS_NODE_DETERMINANT: f32 = 1.0e-8;
const ROTATION_LENGTH_TOLERANCE: f32 = 1.0e-4;
const TRANSFORM_COMPONENT_TOLERANCE: f32 = 1.0e-5;
const GLB_HEADER_BYTES: usize = 12;
const GLB_CHUNK_HEADER_BYTES: usize = 8;
const GLB_TRANSPORT_OVERHEAD_BYTES: u64 = (GLB_HEADER_BYTES + 2 * GLB_CHUNK_HEADER_BYTES) as u64;
const GLB_JSON_CHUNK_TYPE: u32 = 0x4e4f_534a;
const GLB_BINARY_CHUNK_TYPE: u32 = 0x004e_4942;

#[derive(Clone, Debug)]
struct ExpectedNode {
    node_index: usize,
    primitives: Vec<ExpectedPrimitive>,
}

#[derive(Clone, Copy, Debug)]
struct ExpectedPrimitive {
    vertex_count: u32,
    draw_count: u32,
    indexed: bool,
}

#[derive(Clone, Copy, Debug)]
struct ExpectedTransform {
    translation: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
}

/// Bounded source proof retained between raw parsing and Engine decode.
///
/// This type never retains source bytes or arbitrary source strings.
#[derive(Clone, Debug)]
pub struct GaussianRelightingProxyVerificationPlan {
    embedded_binary_bytes: u64,
    scene_count: u64,
    node_count: u64,
    mesh_count: u64,
    primitive_count: u64,
    source_material_count: u64,
    selected_roots: Vec<usize>,
    source_children: Vec<Vec<usize>>,
    source_transforms: Vec<ExpectedTransform>,
    source_primitive_counts: Vec<usize>,
    expected_split_children: Vec<Vec<usize>>,
    expected_nodes: Vec<ExpectedNode>,
    reachable_primitive_instance_count: u32,
    verified_vertex_count: u64,
    verified_material_count: u32,
    expected_decoded_node_count: usize,
}

impl GaussianRelightingProxyVerificationPlan {
    /// Verifies a complete immutable GLB snapshot before generic decoding.
    pub fn from_glb_bytes(bytes: &[u8]) -> Result<Self, GaussianRelightingProxyVerificationError> {
        let preflight = preflight_glb(bytes)?;
        let raw: Value = serde_json::from_slice(preflight.json)
            .map_err(|error| invalid_document("/", format!("invalid GLB JSON chunk: {error}")))?;
        reject_extension_payloads(&raw, "")?;
        validate_extension_declarations(&raw)?;

        let gltf = gltf::Gltf::from_slice(bytes).map_err(|error| {
            invalid_document("/", format!("invalid glTF 2.0 document: {error}"))
        })?;
        let blob = gltf.blob.as_deref().ok_or_else(|| {
            invalid_document(
                "/buffers/0",
                "self-contained GLB has no embedded BIN payload",
            )
        })?;
        if u64_from_usize(blob.len(), "/buffers/0", "embedded BIN length")?
            != preflight.binary_bytes
        {
            return Err(decoded_mismatch(
                "/buffers/0",
                "glTF parser exposed a different BIN length than authenticated preflight",
            ));
        }

        validate_document_budget(&gltf)?;
        let graph = validate_graph_and_scenes(&gltf)?;
        validate_static_untextured_document(&gltf)?;

        let material_json = raw
            .get("materials")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let selected = reachable_nodes(&gltf, &graph.selected_roots)?;
        let source_children = gltf
            .nodes()
            .map(|node| node.children().map(|child| child.index()).collect())
            .collect::<Vec<Vec<usize>>>();
        let source_transforms = gltf
            .nodes()
            .map(|node| validate_source_transform(&node))
            .collect::<Result<Vec<_>, _>>()?;
        let source_primitive_counts = gltf
            .nodes()
            .map(|node| node.mesh().map_or(0, |mesh| mesh.primitives().count()))
            .collect::<Vec<_>>();
        let mut next_split_index = source_primitive_counts.len();
        let mut expected_split_children = Vec::with_capacity(source_primitive_counts.len());
        for &primitive_count in &source_primitive_counts {
            if primitive_count <= 1 {
                expected_split_children.push(Vec::new());
                continue;
            }
            let start = next_split_index;
            next_split_index = next_split_index
                .checked_add(primitive_count)
                .ok_or_else(|| limit("/nodes", "decoded split-node index overflowed usize"))?;
            expected_split_children.push((start..next_split_index).collect());
        }
        let mut expected_nodes = Vec::new();
        let mut instance_count = 0_u64;
        let mut verified_vertex_count = 0_u64;
        let mut verified_materials = HashSet::new();
        let mut decoded_extra_nodes = 0_usize;
        let mut decoded_accessor_bytes = 0_u64;
        let mut vertex_elements = 0_u64;
        let mut index_elements = 0_u64;

        for node in gltf.nodes() {
            if !selected.contains(&node.index()) {
                continue;
            }
            let Some(mesh) = node.mesh() else {
                continue;
            };
            let mut expected_primitives = Vec::new();
            for (primitive_index, primitive) in mesh.primitives().enumerate() {
                let pointer = format!("/meshes/{}/primitives/{primitive_index}", mesh.index());
                let facts = validate_source_primitive(
                    &primitive,
                    blob,
                    material_json,
                    &pointer,
                    &mut decoded_accessor_bytes,
                    &mut vertex_elements,
                    &mut index_elements,
                )?;
                instance_count =
                    checked_add(instance_count, 1, &pointer, "primitive instance count")?;
                verified_vertex_count = checked_add(
                    verified_vertex_count,
                    u64::from(facts.vertex_count),
                    &pointer,
                    "verified vertex count",
                )?;
                verified_materials.insert(facts.material_index);
                expected_primitives.push(ExpectedPrimitive {
                    vertex_count: facts.vertex_count,
                    draw_count: facts.draw_count,
                    indexed: facts.indexed,
                });
            }
            if expected_primitives.len() > 1 {
                decoded_extra_nodes = decoded_extra_nodes
                    .checked_add(expected_primitives.len())
                    .ok_or_else(|| limit("/nodes", "decoded node count overflowed usize"))?;
            }
            if !expected_primitives.is_empty() {
                expected_nodes.push(ExpectedNode {
                    node_index: node.index(),
                    primitives: expected_primitives,
                });
            }
        }

        enforce_limit(
            "/nodes",
            "primitive instance count",
            instance_count,
            MAX_PRIMITIVE_INSTANCES,
        )?;
        enforce_limit(
            "/accessors",
            "decoded accessor bytes",
            decoded_accessor_bytes,
            MAX_DECODED_ACCESSOR_BYTES,
        )?;
        enforce_limit(
            "/accessors",
            "POSITION element count",
            vertex_elements,
            MAX_VERTEX_ELEMENTS,
        )?;
        enforce_limit(
            "/accessors",
            "index element count",
            index_elements,
            MAX_INDEX_ELEMENTS,
        )?;
        if instance_count == 0 {
            return Err(invalid_geometry(
                "/scenes",
                "selected scene contains no relighting proxy primitive",
            ));
        }

        let node_count = iterator_count(gltf.nodes(), "/nodes", "node count")?;
        let expected_decoded_node_count = usize::try_from(node_count)
            .ok()
            .and_then(|count| count.checked_add(decoded_extra_nodes))
            .ok_or_else(|| limit("/nodes", "decoded node count overflowed usize"))?;
        Ok(Self {
            embedded_binary_bytes: preflight.binary_bytes,
            scene_count: iterator_count(gltf.scenes(), "/scenes", "scene count")?,
            node_count,
            mesh_count: iterator_count(gltf.meshes(), "/meshes", "mesh count")?,
            primitive_count: gltf.meshes().try_fold(0_u64, |total, mesh| {
                checked_add(
                    total,
                    u64_from_usize(mesh.primitives().count(), "/meshes", "primitive count")?,
                    "/meshes",
                    "primitive count",
                )
            })?,
            source_material_count: iterator_count(
                gltf.materials(),
                "/materials",
                "material count",
            )?,
            selected_roots: graph.selected_roots,
            source_children,
            source_transforms,
            source_primitive_counts,
            expected_split_children,
            expected_nodes,
            reachable_primitive_instance_count: u32::try_from(instance_count)
                .map_err(|_| limit("/nodes", "primitive instance count exceeds u32"))?,
            verified_vertex_count,
            verified_material_count: u32::try_from(verified_materials.len())
                .map_err(|_| limit("/materials", "verified material count exceeds u32"))?,
            expected_decoded_node_count,
        })
    }

    /// Proves the generic Engine decode retained the exact executable profile.
    pub fn verify_decoded(
        &self,
        prefab: &Prefab,
        assets: &AssetServer,
    ) -> Result<GaussianRelightingProxyVerificationReceipt, GaussianRelightingProxyVerificationError>
    {
        if prefab.root_indices != self.selected_roots {
            return Err(decoded_mismatch(
                "/decoded/rootIndices",
                "decoded Prefab roots differ from the authenticated selected scene",
            ));
        }
        if prefab.nodes.len() != self.expected_decoded_node_count {
            return Err(decoded_mismatch(
                "/decoded/nodes",
                format!(
                    "decoded Prefab has {} nodes; expected {}",
                    prefab.nodes.len(),
                    self.expected_decoded_node_count
                ),
            ));
        }
        for (
            node_index,
            (((expected_children, expected_transform), &primitive_count), expected_split_children),
        ) in self
            .source_children
            .iter()
            .zip(&self.source_transforms)
            .zip(&self.source_primitive_counts)
            .zip(&self.expected_split_children)
            .enumerate()
        {
            let decoded = &prefab.nodes[node_index];
            if decoded.is_split_primitive
                || decoded.children_indices.get(..expected_children.len())
                    != Some(expected_children.as_slice())
                || !decoded_transform_matches(&decoded.transform, *expected_transform)
            {
                return Err(decoded_mismatch(
                    format!("/decoded/nodes/{node_index}"),
                    "decoded source-node transform or child edges differ from the authenticated forest",
                ));
            }
            let split_children = &decoded.children_indices[expected_children.len()..];
            let expected_split_count = if primitive_count > 1 {
                primitive_count
            } else {
                0
            };
            if split_children.len() != expected_split_count
                || split_children != expected_split_children
                || split_children.iter().any(|&child_index| {
                    prefab.nodes.get(child_index).is_none_or(|child| {
                        !child.is_split_primitive
                            || child.mesh.is_none()
                            || !child.children_indices.is_empty()
                            || !decoded_transform_is_exact_identity(&child.transform)
                    })
                })
            {
                return Err(decoded_mismatch(
                    format!("/decoded/nodes/{node_index}/children"),
                    "decoded split-primitive children differ from source primitive order",
                ));
            }
        }
        if !prefab.skeletons.is_empty() || !prefab.animations.is_empty() {
            return Err(decoded_mismatch(
                "/decoded",
                "decoded Prefab unexpectedly contains skeletons or animations",
            ));
        }
        if prefab.nodes.iter().any(|node| {
            node.skin_index.is_some()
                || node.morph_weights.is_some()
                || node
                    .mesh
                    .as_ref()
                    .is_some_and(|mesh| !mesh.morph_target_influences().is_empty())
        }) {
            return Err(decoded_mismatch(
                "/decoded/nodes",
                "decoded Prefab unexpectedly contains skin or morph state",
            ));
        }

        let mut observed_instances = 0_u32;
        let mut observed_vertices = 0_u64;
        let mut observed_materials = HashSet::new();
        for expected_node in &self.expected_nodes {
            let meshes = decoded_node_primitive_meshes(
                prefab,
                expected_node.node_index,
                expected_node.primitives.len(),
            )?;
            for (primitive_index, (expected, mesh)) in
                expected_node.primitives.iter().zip(meshes).enumerate()
            {
                let pointer = format!(
                    "/decoded/nodes/{}/primitives/{primitive_index}",
                    expected_node.node_index
                );
                verify_decoded_primitive(*expected, mesh, assets, &pointer)?;
                observed_instances = observed_instances.checked_add(1).ok_or_else(|| {
                    limit("/decoded/nodes", "decoded primitive count overflowed u32")
                })?;
                observed_vertices = observed_vertices
                    .checked_add(u64::from(expected.vertex_count))
                    .ok_or_else(|| {
                        limit("/decoded/nodes", "decoded vertex count overflowed u64")
                    })?;
                observed_materials.insert(mesh.material);
            }
        }
        let total_meshes = prefab
            .nodes
            .iter()
            .filter(|node| node.mesh.is_some())
            .count();
        if total_meshes != usize::try_from(observed_instances).unwrap_or(usize::MAX)
            || observed_instances != self.reachable_primitive_instance_count
            || observed_vertices != self.verified_vertex_count
            || observed_materials.len()
                != usize::try_from(self.verified_material_count).unwrap_or(usize::MAX)
        {
            return Err(decoded_mismatch(
                "/decoded",
                "decoded primitive, vertex, or material closure differs from the source proof",
            ));
        }
        Ok(GaussianRelightingProxyVerificationReceipt {
            profile: GaussianRelightingProxyVerificationProfile::NeutralProxyModulationV1,
            reachable_primitive_instance_count: observed_instances,
            verified_vertex_count: observed_vertices,
            material_count: self.verified_material_count,
        })
    }

    #[must_use]
    pub const fn embedded_binary_bytes(&self) -> u64 {
        self.embedded_binary_bytes
    }

    #[must_use]
    pub const fn scene_count(&self) -> u64 {
        self.scene_count
    }

    #[must_use]
    pub const fn node_count(&self) -> u64 {
        self.node_count
    }

    #[must_use]
    pub const fn mesh_count(&self) -> u64 {
        self.mesh_count
    }

    #[must_use]
    pub const fn primitive_count(&self) -> u64 {
        self.primitive_count
    }

    #[must_use]
    pub const fn source_material_count(&self) -> u64 {
        self.source_material_count
    }
}

struct GlbPreflight<'a> {
    json: &'a [u8],
    binary_bytes: u64,
}

fn preflight_glb(
    bytes: &[u8],
) -> Result<GlbPreflight<'_>, GaussianRelightingProxyVerificationError> {
    let source_bytes = u64_from_usize(bytes.len(), "/", "source byte length")?;
    if source_bytes == 0 || source_bytes > GAUSSIAN_RELIGHTING_PROXY_MAX_SOURCE_BYTES {
        return Err(limit(
            "/",
            format!(
                "source has {source_bytes} bytes; expected 1..={GAUSSIAN_RELIGHTING_PROXY_MAX_SOURCE_BYTES}"
            ),
        ));
    }
    if bytes.len() < GLB_HEADER_BYTES + 2 * GLB_CHUNK_HEADER_BYTES {
        return Err(invalid_document(
            "/",
            "GLB is too short for one JSON and one BIN chunk",
        ));
    }
    if bytes.get(..4) != Some(b"glTF") {
        return Err(invalid_document("/", "missing GLB magic header"));
    }
    if read_glb_u32(bytes, 4, "version")? != 2 {
        return Err(invalid_document("/asset/version", "GLB version must be 2"));
    }
    let declared = usize::try_from(read_glb_u32(bytes, 8, "declared length")?)
        .map_err(|_| limit("/", "declared GLB length exceeds usize"))?;
    if declared != bytes.len() {
        return Err(invalid_document(
            "/",
            "declared GLB length differs from authenticated source length",
        ));
    }
    let json_bytes = usize::try_from(read_glb_u32(bytes, 12, "JSON length")?)
        .map_err(|_| limit("/", "JSON chunk length exceeds usize"))?;
    if read_glb_u32(bytes, 16, "first chunk type")? != GLB_JSON_CHUNK_TYPE {
        return Err(invalid_document("/", "first GLB chunk must be JSON"));
    }
    if json_bytes == 0 || json_bytes as u64 > MAX_JSON_BYTES || !json_bytes.is_multiple_of(4) {
        return Err(limit(
            "/",
            format!("JSON chunk must be aligned and have 1..={MAX_JSON_BYTES} bytes"),
        ));
    }
    let json_start = GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES;
    let json_end = json_start
        .checked_add(json_bytes)
        .ok_or_else(|| limit("/", "JSON chunk range overflowed usize"))?;
    let binary_header = json_end;
    let binary_bytes = usize::try_from(read_glb_u32(bytes, binary_header, "BIN length")?)
        .map_err(|_| limit("/", "BIN chunk length exceeds usize"))?;
    if read_glb_u32(bytes, binary_header + 4, "second chunk type")? != GLB_BINARY_CHUNK_TYPE {
        return Err(invalid_document("/", "second GLB chunk must be BIN"));
    }
    if binary_bytes == 0
        || binary_bytes as u64 > MAX_BINARY_BYTES
        || !binary_bytes.is_multiple_of(4)
    {
        return Err(limit(
            "/buffers/0",
            format!("BIN chunk must be aligned and have 1..={MAX_BINARY_BYTES} bytes"),
        ));
    }
    let binary_end = binary_header
        .checked_add(GLB_CHUNK_HEADER_BYTES)
        .and_then(|offset| offset.checked_add(binary_bytes))
        .ok_or_else(|| limit("/", "BIN chunk range overflowed usize"))?;
    if binary_end != bytes.len() {
        return Err(invalid_document(
            "/",
            "GLB must contain exactly one JSON and one BIN chunk",
        ));
    }
    let json = bytes
        .get(json_start..json_end)
        .ok_or_else(|| invalid_document("/", "GLB JSON chunk is truncated"))?;
    Ok(GlbPreflight {
        json,
        binary_bytes: binary_bytes as u64,
    })
}

fn read_glb_u32(
    bytes: &[u8],
    offset: usize,
    label: &str,
) -> Result<u32, GaussianRelightingProxyVerificationError> {
    let end = offset
        .checked_add(size_of::<u32>())
        .ok_or_else(|| limit("/", format!("GLB {label} offset overflowed usize")))?;
    let encoded = bytes
        .get(offset..end)
        .ok_or_else(|| invalid_document("/", format!("GLB is truncated before {label}")))?;
    let mut value = [0_u8; 4];
    value.copy_from_slice(encoded);
    Ok(u32::from_le_bytes(value))
}

fn reject_extension_payloads(
    value: &Value,
    pointer: &str,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    match value {
        Value::Object(object) => {
            if object.contains_key("extensions") {
                return Err(unsupported(
                    format!("{pointer}/extensions"),
                    "neutral proxy profile admits no extension member",
                ));
            }
            for (key, child) in object {
                reject_extension_payloads(child, &json_pointer_child(pointer, key))?;
            }
        }
        Value::Array(array) => {
            for (index, child) in array.iter().enumerate() {
                reject_extension_payloads(child, &format!("{pointer}/{index}"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn json_pointer_child(pointer: &str, token: &str) -> String {
    let escaped = token.replace('~', "~0").replace('/', "~1");
    format!("{pointer}/{escaped}")
}

fn validate_extension_declarations(
    raw: &Value,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    for key in ["extensionsUsed", "extensionsRequired"] {
        if raw.get(key).is_some() {
            return Err(unsupported(
                format!("/{key}"),
                "neutral proxy profile admits no glTF extension declarations",
            ));
        }
    }
    Ok(())
}

fn validate_document_budget(
    gltf: &gltf::Gltf,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let buffers = gltf.buffers().collect::<Vec<_>>();
    if buffers.len() != 1 || !matches!(buffers[0].source(), gltf::buffer::Source::Bin) {
        return Err(invalid_document(
            "/buffers",
            "neutral proxy requires exactly one embedded GLB buffer",
        ));
    }
    let blob_bytes = u64_from_usize(
        gltf.blob.as_ref().map_or(0, Vec::len),
        "/buffers/0",
        "embedded BIN length",
    )?;
    let declared = u64_from_usize(
        buffers[0].length(),
        "/buffers/0/byteLength",
        "buffer length",
    )?;
    if declared > blob_bytes {
        return Err(invalid_document(
            "/buffers/0/byteLength",
            "declared buffer length exceeds embedded BIN length",
        ));
    }
    enforce_iterator_limit(gltf.nodes(), "/nodes", "node count", MAX_NODES)?;
    enforce_iterator_limit(gltf.meshes(), "/meshes", "mesh count", MAX_MESHES)?;
    let primitive_count = gltf.meshes().try_fold(0_u64, |total, mesh| {
        checked_add(
            total,
            u64_from_usize(mesh.primitives().count(), "/meshes", "primitive count")?,
            "/meshes",
            "primitive count",
        )
    })?;
    enforce_limit(
        "/meshes",
        "primitive count",
        primitive_count,
        MAX_PRIMITIVES,
    )?;
    enforce_iterator_limit(
        gltf.materials(),
        "/materials",
        "material count",
        MAX_MATERIALS,
    )?;
    enforce_iterator_limit(
        gltf.accessors(),
        "/accessors",
        "accessor count",
        MAX_ACCESSORS,
    )?;
    enforce_iterator_limit(
        gltf.views(),
        "/bufferViews",
        "buffer-view count",
        MAX_BUFFER_VIEWS,
    )
}

fn validate_static_untextured_document(
    gltf: &gltf::Gltf,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    if gltf.textures().next().is_some() || gltf.images().next().is_some() {
        return Err(unsupported(
            "/textures",
            "neutral proxy must not contain textures or images",
        ));
    }
    if gltf.animations().next().is_some() {
        return Err(unsupported("/animations", "neutral proxy must be static"));
    }
    if gltf.skins().next().is_some() {
        return Err(unsupported(
            "/skins",
            "neutral proxy must not contain skins",
        ));
    }
    for accessor in gltf.accessors() {
        if accessor.sparse().is_some() {
            return Err(unsupported(
                format!("/accessors/{}/sparse", accessor.index()),
                "neutral proxy profile admits no sparse accessor anywhere in the document",
            ));
        }
    }
    for mesh in gltf.meshes() {
        if mesh.weights().is_some() {
            return Err(unsupported(
                format!("/meshes/{}/weights", mesh.index()),
                "neutral proxy must not contain mesh morph weights",
            ));
        }
        for (primitive_index, primitive) in mesh.primitives().enumerate() {
            validate_source_primitive_shape(
                &primitive,
                &format!("/meshes/{}/primitives/{primitive_index}", mesh.index()),
            )?;
        }
    }
    for node in gltf.nodes() {
        if node.skin().is_some() || node.weights().is_some() {
            return Err(unsupported(
                format!("/nodes/{}", node.index()),
                "neutral proxy must not contain skin or morph bindings",
            ));
        }
    }
    Ok(())
}

struct ValidatedGraph {
    selected_roots: Vec<usize>,
}

fn validate_graph_and_scenes(
    gltf: &gltf::Gltf,
) -> Result<ValidatedGraph, GaussianRelightingProxyVerificationError> {
    let node_count = gltf.nodes().count();
    if node_count == 0 {
        return Err(invalid_document("/nodes", "neutral proxy requires nodes"));
    }
    let mut parents = vec![None; node_count];
    let mut children = vec![Vec::new(); node_count];
    let mut child_edges = 0_u64;
    let mut node_name_bytes = vec![0_u64; node_count];
    for node in gltf.nodes() {
        let index = node.index();
        let name_bytes = node
            .name()
            .map_or_else(|| "Node_".len() + decimal_digits(index), str::len);
        let name_bytes = u64_from_usize(name_bytes, "/nodes", "node name length")?;
        enforce_limit(
            &format!("/nodes/{index}/name"),
            "name bytes",
            name_bytes,
            MAX_NAME_BYTES,
        )?;
        node_name_bytes[index] = name_bytes;
        let mut local = HashSet::new();
        for child in node.children() {
            let child_index = child.index();
            if child_index == index || !local.insert(child_index) {
                return Err(invalid_document(
                    format!("/nodes/{index}/children"),
                    "node graph contains a self-loop or duplicate edge",
                ));
            }
            let parent = parents.get_mut(child_index).ok_or_else(|| {
                invalid_document(
                    format!("/nodes/{index}/children"),
                    "child index is outside the node table",
                )
            })?;
            if parent.replace(index).is_some() {
                return Err(invalid_document(
                    format!("/nodes/{child_index}"),
                    "node graph is not a strict forest",
                ));
            }
            children[index].push(child_index);
            child_edges = checked_add(
                child_edges,
                1,
                &format!("/nodes/{index}/children"),
                "child edge count",
            )?;
        }
    }
    enforce_limit("/nodes", "child edge count", child_edges, MAX_CHILD_EDGES)?;
    let roots = parents
        .iter()
        .enumerate()
        .filter_map(|(index, parent)| parent.is_none().then_some(index))
        .collect::<Vec<_>>();
    enforce_limit(
        "/nodes",
        "node graph root count",
        roots.len() as u64,
        MAX_SCENE_ROOTS,
    )?;

    let mut pending = VecDeque::new();
    let mut depths = vec![0_u32; node_count];
    let mut order = Vec::with_capacity(node_count);
    for &root in &roots {
        depths[root] = 1;
        pending.push_back(root);
    }
    while let Some(index) = pending.pop_front() {
        order.push(index);
        for &child in &children[index] {
            let depth = depths[index]
                .checked_add(1)
                .ok_or_else(|| limit("/nodes", "node graph depth overflowed u32"))?;
            if depth > MAX_GRAPH_DEPTH {
                return Err(limit(
                    format!("/nodes/{child}"),
                    format!("node graph depth exceeds {MAX_GRAPH_DEPTH}"),
                ));
            }
            depths[child] = depth;
            pending.push_back(child);
        }
    }
    if order.len() != node_count {
        return Err(invalid_document("/nodes", "node graph contains a cycle"));
    }

    let scenes = iterator_count(gltf.scenes(), "/scenes", "scene count")?;
    if scenes == 0 {
        return Err(invalid_document(
            "/scenes",
            "neutral proxy requires a scene",
        ));
    }
    enforce_limit("/scenes", "scene count", scenes, MAX_SCENES)?;
    let selected_index = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .expect("validated nonempty scene collection")
        .index();
    let mut selected_roots = None;
    let mut total_references = 0_u64;
    for scene in gltf.scenes() {
        let mut scene_roots = HashSet::new();
        let mut ordered_roots = Vec::new();
        for node in scene.nodes() {
            let index = node.index();
            if !scene_roots.insert(index) || parents[index].is_some() {
                return Err(invalid_document(
                    format!("/scenes/{}/nodes", scene.index()),
                    "scene roots must be distinct node-forest roots",
                ));
            }
            ordered_roots.push(index);
            total_references =
                checked_add(total_references, 1, "/scenes", "scene root reference count")?;
        }
        enforce_limit(
            &format!("/scenes/{}/nodes", scene.index()),
            "roots in one scene",
            scene_roots.len() as u64,
            MAX_SCENE_ROOTS,
        )?;
        if scene.index() == selected_index {
            selected_roots = Some((scene_roots, ordered_roots));
        }
    }
    enforce_limit(
        "/scenes",
        "scene root reference count",
        total_references,
        MAX_SCENE_ROOT_REFERENCES,
    )?;
    let (selected_set, selected_order) =
        selected_roots.ok_or_else(|| invalid_document("/scene", "selected scene was not found"))?;
    if selected_set.len() != roots.len() || roots.iter().any(|root| !selected_set.contains(root)) {
        return Err(invalid_document(
            format!("/scenes/{selected_index}/nodes"),
            "selected scene roots must close over the complete node forest",
        ));
    }
    validate_engine_name_budget(gltf, &parents, &order, &node_name_bytes)?;
    Ok(ValidatedGraph {
        selected_roots: selected_order,
    })
}

fn validate_source_transform(
    node: &gltf::Node<'_>,
) -> Result<ExpectedTransform, GaussianRelightingProxyVerificationError> {
    let pointer = format!("/nodes/{}/transform", node.index());
    let matrix = glam::Mat4::from_cols_array_2d(&node.transform().matrix());
    if !matrix.is_finite() || matrix.determinant().abs() < MIN_ABS_NODE_DETERMINANT {
        return Err(invalid_geometry(
            &pointer,
            format!(
                "node transform must be finite and invertible with |determinant| >= {MIN_ABS_NODE_DETERMINANT}"
            ),
        ));
    }
    let (translation, rotation, scale) = node.transform().decomposed();
    if translation
        .iter()
        .chain(rotation.iter())
        .chain(scale.iter())
        .any(|value| !value.is_finite())
        || scale.iter().any(|value| value.abs() < MIN_ABS_NODE_SCALE)
    {
        return Err(invalid_geometry(
            &pointer,
            format!("node TRS must be finite with every |scale| >= {MIN_ABS_NODE_SCALE}"),
        ));
    }
    let rotation_length = rotation
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    if (rotation_length - 1.0).abs() > ROTATION_LENGTH_TOLERANCE {
        return Err(invalid_geometry(
            &pointer,
            "node rotation quaternion must have unit length",
        ));
    }
    let reconstructed = glam::Mat4::from_scale_rotation_translation(
        glam::Vec3::from_array(scale),
        glam::Quat::from_array(rotation),
        glam::Vec3::from_array(translation),
    );
    if matrix
        .to_cols_array()
        .into_iter()
        .zip(reconstructed.to_cols_array())
        .any(|(actual, expected)| (actual - expected).abs() > TRANSFORM_COMPONENT_TOLERANCE)
    {
        return Err(invalid_geometry(
            &pointer,
            "node matrix must be exactly representable by the Engine TRS transform model",
        ));
    }
    Ok(ExpectedTransform {
        translation,
        rotation,
        scale,
    })
}

fn decoded_transform_matches(decoded: &myth_core::Transform, expected: ExpectedTransform) -> bool {
    array_near_with_tolerance(
        decoded.position.to_array(),
        expected.translation,
        MATERIAL_TOLERANCE,
    ) && array_near_with_tolerance(
        decoded.rotation.to_array(),
        expected.rotation,
        MATERIAL_TOLERANCE,
    ) && array_near_with_tolerance(decoded.scale.to_array(), expected.scale, MATERIAL_TOLERANCE)
}

fn decoded_transform_is_exact_identity(transform: &myth_core::Transform) -> bool {
    transform.position == glam::Vec3::ZERO
        && transform.rotation == glam::Quat::IDENTITY
        && transform.scale == glam::Vec3::ONE
        && transform.local_matrix == glam::Affine3A::IDENTITY
        && transform.world_matrix == glam::Affine3A::IDENTITY
        && transform.previous_world_matrix == glam::Affine3A::IDENTITY
}

fn validate_engine_name_budget(
    gltf: &gltf::Gltf,
    parents: &[Option<usize>],
    order: &[usize],
    node_name_bytes: &[u64],
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let mut total = 0_u64;
    let mut path_bytes = vec![0_u64; node_name_bytes.len()];
    for &bytes in node_name_bytes {
        add_string_allocations(&mut total, bytes, 2)?;
    }
    for &index in order {
        let own = string_allocation_bytes(node_name_bytes[index])?;
        path_bytes[index] = parents[index].map_or(own, |parent| {
            path_bytes[parent].checked_add(own).unwrap_or(u64::MAX)
        });
        total = total
            .checked_add(path_bytes[index])
            .ok_or_else(|| limit("/nodes", "Engine path-name budget overflowed u64"))?;
    }
    for mesh in gltf.meshes() {
        if let Some(name) = mesh.name() {
            let bytes = u64_from_usize(name.len(), "/meshes", "mesh name length")?;
            enforce_limit(
                &format!("/meshes/{}/name", mesh.index()),
                "name bytes",
                bytes,
                MAX_NAME_BYTES,
            )?;
            add_string_allocations(&mut total, bytes, 1)?;
        }
    }
    for node in gltf.nodes() {
        let Some(mesh) = node.mesh() else {
            continue;
        };
        let primitive_count = mesh.primitives().count();
        if primitive_count > 1 {
            let count = primitive_count as u64;
            let parent_name = node_name_bytes[node.index()];
            add_string_allocations(&mut total, parent_name, 1)?;
            let fixed = parent_name
                .checked_add(1)
                .ok_or_else(|| limit("/nodes", "split-node name budget overflowed u64"))?;
            let split = string_allocation_bytes(fixed)?
                .checked_mul(count)
                .and_then(|value| value.checked_add(decimal_digit_sum(count)))
                .ok_or_else(|| limit("/nodes", "split-node name budget overflowed u64"))?;
            total = total
                .checked_add(split.checked_mul(3).unwrap_or(u64::MAX))
                .and_then(|value| value.checked_add(path_bytes[node.index()].checked_mul(count)?))
                .ok_or_else(|| limit("/nodes", "split-node path budget overflowed u64"))?;
        }
    }
    enforce_limit(
        "/nodes",
        "Engine name allocation bytes",
        total,
        MAX_ENGINE_NAME_ALLOCATION_BYTES,
    )
}

fn reachable_nodes(
    gltf: &gltf::Gltf,
    roots: &[usize],
) -> Result<HashSet<usize>, GaussianRelightingProxyVerificationError> {
    let nodes = gltf.nodes().collect::<Vec<_>>();
    let mut reachable = HashSet::new();
    let mut pending = roots.to_vec();
    while let Some(index) = pending.pop() {
        if !reachable.insert(index) {
            continue;
        }
        let node = nodes.get(index).ok_or_else(|| {
            invalid_document("/scenes", "selected scene references an absent node")
        })?;
        pending.extend(node.children().map(|child| child.index()));
    }
    Ok(reachable)
}

struct SourcePrimitiveFacts {
    vertex_count: u32,
    draw_count: u32,
    material_index: usize,
    indexed: bool,
}

fn validate_source_primitive_shape(
    primitive: &gltf::Primitive<'_>,
    pointer: &str,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    if primitive.mode() != gltf::mesh::Mode::Triangles {
        return Err(invalid_geometry(
            format!("{pointer}/mode"),
            "neutral proxy primitive mode must be TRIANGLES",
        ));
    }
    if primitive.morph_targets().next().is_some() {
        return Err(unsupported(
            format!("{pointer}/targets"),
            "neutral proxy must not contain morph targets",
        ));
    }
    for (semantic, accessor) in primitive.attributes() {
        if accessor.sparse().is_some() {
            return Err(unsupported(
                format!("{pointer}/attributes"),
                "neutral proxy profile does not admit sparse accessors",
            ));
        }
        if !matches!(
            semantic,
            gltf::Semantic::Positions | gltf::Semantic::Normals
        ) {
            return Err(unsupported(
                format!("{pointer}/attributes"),
                format!("neutral proxy does not admit {semantic:?}"),
            ));
        }
    }
    let positions = primitive.get(&gltf::Semantic::Positions).ok_or_else(|| {
        invalid_geometry(format!("{pointer}/attributes/POSITION"), "missing POSITION")
    })?;
    let normals = primitive.get(&gltf::Semantic::Normals).ok_or_else(|| {
        invalid_geometry(format!("{pointer}/attributes/NORMAL"), "missing NORMAL")
    })?;
    for (name, accessor) in [("POSITION", &positions), ("NORMAL", &normals)] {
        if accessor.data_type() != gltf::accessor::DataType::F32
            || accessor.dimensions() != gltf::accessor::Dimensions::Vec3
            || accessor.normalized()
        {
            return Err(invalid_geometry(
                format!("{pointer}/attributes/{name}"),
                "neutral proxy POSITION and NORMAL must be non-normalized FLOAT VEC3 accessors",
            ));
        }
    }
    if positions.count() < 3 || positions.count() != normals.count() {
        return Err(invalid_geometry(
            format!("{pointer}/attributes"),
            "POSITION and NORMAL counts must match and be at least three",
        ));
    }
    let draw_count = if let Some(indices) = primitive.indices() {
        if indices.sparse().is_some() {
            return Err(unsupported(
                format!("{pointer}/indices"),
                "neutral proxy profile does not admit sparse accessors",
            ));
        }
        indices.count()
    } else {
        positions.count()
    };
    if draw_count < 3 || draw_count % 3 != 0 {
        return Err(invalid_geometry(
            pointer,
            "TRIANGLES draw count must be a positive multiple of three",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_source_primitive(
    primitive: &gltf::Primitive<'_>,
    blob: &[u8],
    material_json: &[Value],
    pointer: &str,
    decoded_accessor_bytes: &mut u64,
    vertex_elements: &mut u64,
    index_elements: &mut u64,
) -> Result<SourcePrimitiveFacts, GaussianRelightingProxyVerificationError> {
    validate_source_primitive_shape(primitive, pointer)?;
    for (semantic, accessor) in primitive.attributes() {
        add_decoded_accessor_bytes(decoded_accessor_bytes, &accessor, &semantic, pointer)?;
    }
    let positions = primitive.get(&gltf::Semantic::Positions).ok_or_else(|| {
        invalid_geometry(format!("{pointer}/attributes/POSITION"), "missing POSITION")
    })?;
    let vertex_count = u32::try_from(positions.count()).map_err(|_| {
        limit(
            format!("{pointer}/attributes/POSITION"),
            "vertex count exceeds u32",
        )
    })?;
    *vertex_elements = checked_add(
        *vertex_elements,
        u64::from(vertex_count),
        pointer,
        "POSITION element count",
    )?;

    let reader = primitive.reader(|buffer| (buffer.index() == 0).then_some(blob));
    let source_positions = reader.read_positions().ok_or_else(|| {
        invalid_geometry(
            format!("{pointer}/attributes/POSITION"),
            "POSITION accessor cannot be fully decoded",
        )
    })?;
    for (index, value) in source_positions.enumerate() {
        if value.iter().any(|component| !component.is_finite()) {
            return Err(invalid_geometry(
                format!("{pointer}/attributes/POSITION/{index}"),
                "POSITION must be finite",
            ));
        }
    }
    let source_normals = reader.read_normals().ok_or_else(|| {
        invalid_geometry(
            format!("{pointer}/attributes/NORMAL"),
            "NORMAL accessor cannot be fully decoded",
        )
    })?;
    for (index, value) in source_normals.enumerate() {
        if value.iter().any(|component| !component.is_finite()) {
            return Err(invalid_geometry(
                format!("{pointer}/attributes/NORMAL/{index}"),
                "NORMAL must be finite",
            ));
        }
        let length = value
            .iter()
            .map(|component| component * component)
            .sum::<f32>()
            .sqrt();
        if !(NORMAL_LENGTH_MIN..=NORMAL_LENGTH_MAX).contains(&length) {
            return Err(invalid_geometry(
                format!("{pointer}/attributes/NORMAL/{index}"),
                format!(
                    "NORMAL length {length} is outside [{NORMAL_LENGTH_MIN}, {NORMAL_LENGTH_MAX}]"
                ),
            ));
        }
    }

    let draw_count = if let Some(indices) = primitive.indices() {
        let count = u32::try_from(indices.count()).map_err(|_| {
            limit(
                format!("{pointer}/indices"),
                "index element count exceeds u32",
            )
        })?;
        *index_elements = checked_add(
            *index_elements,
            u64::from(count),
            &format!("{pointer}/indices"),
            "index element count",
        )?;
        add_decoded_element_bytes(decoded_accessor_bytes, indices.count(), 4, pointer)?;
        let values = reader.read_indices().ok_or_else(|| {
            invalid_geometry(
                format!("{pointer}/indices"),
                "index accessor cannot be fully decoded",
            )
        })?;
        for (index, value) in values.into_u32().enumerate() {
            if value >= vertex_count {
                return Err(invalid_geometry(
                    format!("{pointer}/indices/{index}"),
                    "index is outside the POSITION accessor",
                ));
            }
        }
        count
    } else {
        vertex_count
    };
    let material_index = primitive.material().index().ok_or_else(|| {
        invalid_material(
            format!("{pointer}/material"),
            "primitive must explicitly reference a Physical material",
        )
    })?;
    validate_source_material(
        &primitive.material(),
        material_json.get(material_index),
        material_index,
    )?;
    Ok(SourcePrimitiveFacts {
        vertex_count,
        draw_count,
        material_index,
        indexed: primitive.indices().is_some(),
    })
}

fn validate_source_material(
    material: &gltf::Material<'_>,
    raw: Option<&Value>,
    index: usize,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let pointer = format!("/materials/{index}");
    let raw = raw.ok_or_else(|| {
        invalid_document(&pointer, "material index is absent from raw material table")
    })?;
    if !raw.is_object() {
        return Err(invalid_document(&pointer, "material must be an object"));
    }
    if material.alpha_mode() != gltf::material::AlphaMode::Opaque || material.double_sided() {
        return Err(invalid_material(
            &pointer,
            "neutral material must be OPAQUE and doubleSided=false",
        ));
    }
    let pbr = material.pbr_metallic_roughness();
    if !array_near(pbr.base_color_factor(), [0.5, 0.5, 0.5, 1.0])
        || !near(pbr.metallic_factor(), 0.0)
        || !near(pbr.roughness_factor(), 1.0)
        || !array_near(material.emissive_factor(), [0.0, 0.0, 0.0])
    {
        return Err(invalid_material(
            &pointer,
            "neutral material requires linear baseColor [0.5,0.5,0.5,1], metallic 0, roughness 1, and emissive 0",
        ));
    }
    if pbr.base_color_texture().is_some()
        || pbr.metallic_roughness_texture().is_some()
        || material.normal_texture().is_some()
        || material.occlusion_texture().is_some()
        || material.emissive_texture().is_some()
    {
        return Err(invalid_material(
            &pointer,
            "neutral material must not reference textures",
        ));
    }
    Ok(())
}

fn decoded_node_primitive_meshes<'a>(
    prefab: &'a Prefab,
    node_index: usize,
    primitive_count: usize,
) -> Result<Vec<&'a Mesh>, GaussianRelightingProxyVerificationError> {
    let node = prefab.nodes.get(node_index).ok_or_else(|| {
        decoded_mismatch(
            format!("/decoded/nodes/{node_index}"),
            "Engine decode omitted a source node",
        )
    })?;
    let decoded = match primitive_count {
        0 => Vec::new(),
        1 => vec![node.mesh.as_ref().ok_or_else(|| {
            decoded_mismatch(
                format!("/decoded/nodes/{node_index}/mesh"),
                "Engine decode omitted a single primitive mesh",
            )
        })?],
        _ => node
            .children_indices
            .iter()
            .rev()
            .take(primitive_count)
            .rev()
            .filter_map(|&child_index| prefab.nodes.get(child_index))
            .map(|child| {
                if !child.is_split_primitive {
                    return Err(decoded_mismatch(
                        format!("/decoded/nodes/{node_index}/children"),
                        "primitive-order child is not marked as a split primitive",
                    ));
                }
                child.mesh.as_ref().ok_or_else(|| {
                    decoded_mismatch(
                        format!("/decoded/nodes/{node_index}/children"),
                        "split primitive node has no mesh",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    if decoded.len() != primitive_count {
        return Err(decoded_mismatch(
            format!("/decoded/nodes/{node_index}"),
            format!(
                "Engine decode produced {} primitive meshes; expected {primitive_count}",
                decoded.len()
            ),
        ));
    }
    Ok(decoded)
}

fn verify_decoded_primitive(
    expected: ExpectedPrimitive,
    mesh: &Mesh,
    assets: &AssetServer,
    pointer: &str,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let geometry = assets.geometries.get(mesh.geometry).ok_or_else(|| {
        decoded_mismatch(
            format!("{pointer}/geometry"),
            "decoded geometry is not retained",
        )
    })?;
    let position = geometry.get_attribute("position").ok_or_else(|| {
        decoded_mismatch(
            format!("{pointer}/geometry/position"),
            "decoded POSITION is absent",
        )
    })?;
    let normal = geometry.get_attribute("normal").ok_or_else(|| {
        decoded_mismatch(
            format!("{pointer}/geometry/normal"),
            "decoded NORMAL is absent",
        )
    })?;
    if geometry.topology != PrimitiveTopology::TriangleList
        || position.count != expected.vertex_count
        || normal.count != expected.vertex_count
        || geometry.morph_target_count() != 0
        || geometry
            .attributes()
            .keys()
            .any(|name| !matches!(name.as_str(), "position" | "normal"))
    {
        return Err(decoded_mismatch(
            format!("{pointer}/geometry"),
            "decoded geometry does not retain the strict neutral primitive profile",
        ));
    }
    verify_decoded_vec3_attribute(position, false, &format!("{pointer}/geometry/position"))?;
    verify_decoded_vec3_attribute(normal, true, &format!("{pointer}/geometry/normal"))?;
    let draw_count = match (expected.indexed, geometry.index_attribute()) {
        (true, Some(indices)) => {
            verify_decoded_indices(indices, expected.vertex_count, pointer)?;
            indices.count
        }
        (false, None) if geometry.draw_range.start == 0 && geometry.draw_range.end == u32::MAX => {
            position.count
        }
        (false, None) => geometry
            .draw_range
            .end
            .saturating_sub(geometry.draw_range.start),
        _ => {
            return Err(decoded_mismatch(
                format!("{pointer}/geometry/indices"),
                "decoded indexed/non-indexed state differs from the source proof",
            ));
        }
    };
    if draw_count != expected.draw_count {
        return Err(decoded_mismatch(
            format!("{pointer}/geometry/drawRange"),
            "decoded effective draw count differs from the source proof",
        ));
    }

    let material = assets.materials.get(mesh.material).ok_or_else(|| {
        decoded_mismatch(
            format!("{pointer}/material"),
            "decoded material is not retained",
        )
    })?;
    let MaterialType::Physical(physical) = &material.data else {
        return Err(decoded_mismatch(
            format!("{pointer}/material"),
            "decoded material is not Physical",
        ));
    };
    if material.settings() != MaterialSettings::default() {
        return Err(decoded_mismatch(
            format!("{pointer}/material/settings"),
            "decoded material settings are not opaque, single-sided defaults",
        ));
    }
    let uniforms = physical.uniforms();
    let expected_uniforms = PhysicalUniforms {
        color: glam::Vec4::new(0.5, 0.5, 0.5, 1.0),
        ..PhysicalUniforms::default()
    };
    if *uniforms != expected_uniforms {
        return Err(decoded_mismatch(
            format!("{pointer}/material/uniforms"),
            "decoded Physical uniforms are not exact neutral defaults",
        ));
    }
    drop(uniforms);
    if physical.features() != PhysicalFeatures::default() {
        return Err(decoded_mismatch(
            format!("{pointer}/material/features"),
            "decoded Physical feature set is not the standard neutral baseline",
        ));
    }
    let mut texture_count = 0_u32;
    material.visit_textures(&mut |_| texture_count = texture_count.saturating_add(1));
    if texture_count != 0 {
        return Err(decoded_mismatch(
            format!("{pointer}/material/textures"),
            "decoded neutral material unexpectedly references textures",
        ));
    }
    Ok(())
}

fn verify_decoded_indices(
    indices: &myth_resources::geometry::IndexAttribute,
    vertex_count: u32,
    pointer: &str,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    if indices.format != IndexFormat::Uint32 {
        return Err(decoded_mismatch(
            format!("{pointer}/geometry/indices"),
            "generic glTF decode did not retain canonical Uint32 indices",
        ));
    }
    let data = indices.data.as_deref().ok_or_else(|| {
        decoded_mismatch(
            format!("{pointer}/geometry/indices"),
            "decoded indices have no retained CPU bytes",
        )
    })?;
    let expected_bytes = usize::try_from(indices.count)
        .ok()
        .and_then(|count| count.checked_mul(size_of::<u32>()))
        .ok_or_else(|| {
            decoded_mismatch(
                format!("{pointer}/geometry/indices"),
                "decoded index byte length overflowed usize",
            )
        })?;
    if data.len() != expected_bytes {
        return Err(decoded_mismatch(
            format!("{pointer}/geometry/indices"),
            "decoded index byte length differs from its declared count",
        ));
    }
    for (index, encoded) in data.chunks_exact(size_of::<u32>()).enumerate() {
        let value = u32::from_le_bytes(
            encoded
                .try_into()
                .expect("validated decoded index chunk has four bytes"),
        );
        if value >= vertex_count {
            return Err(decoded_mismatch(
                format!("{pointer}/geometry/indices/{index}"),
                "decoded index is outside the POSITION attribute",
            ));
        }
    }
    Ok(())
}

fn verify_decoded_vec3_attribute(
    attribute: &myth_resources::geometry::Attribute,
    require_unit_normal: bool,
    pointer: &str,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    if attribute.step_mode != wgpu::VertexStepMode::Vertex {
        return Err(decoded_mismatch(
            pointer,
            "decoded attribute is not per-vertex",
        ));
    }
    let data = attribute
        .data
        .as_deref()
        .ok_or_else(|| decoded_mismatch(pointer, "decoded attribute has no retained CPU bytes"))?;
    if attribute.format != VertexFormat::Float32x3 {
        return Err(decoded_mismatch(
            pointer,
            "decoded POSITION/NORMAL is not FLOAT VEC3",
        ));
    }
    let item_bytes = 12;
    let stride = usize::try_from(attribute.stride)
        .map_err(|_| decoded_mismatch(pointer, "decoded attribute stride exceeds usize"))?;
    let offset = usize::try_from(attribute.offset)
        .map_err(|_| decoded_mismatch(pointer, "decoded attribute offset exceeds usize"))?;
    if stride < item_bytes {
        return Err(decoded_mismatch(
            pointer,
            "decoded attribute stride is shorter than its vertex format",
        ));
    }
    for index in 0..attribute.count {
        let start = usize::try_from(index)
            .ok()
            .and_then(|index| index.checked_mul(stride))
            .and_then(|relative| offset.checked_add(relative))
            .ok_or_else(|| decoded_mismatch(pointer, "decoded attribute range overflowed usize"))?;
        let end = start
            .checked_add(item_bytes)
            .ok_or_else(|| decoded_mismatch(pointer, "decoded attribute range overflowed usize"))?;
        let encoded = data.get(start..end).ok_or_else(|| {
            decoded_mismatch(
                format!("{pointer}/{index}"),
                "decoded attribute element is outside retained CPU bytes",
            )
        })?;
        let value = decode_vertex_vec3(encoded);
        if value.iter().any(|component| !component.is_finite()) {
            return Err(decoded_mismatch(
                format!("{pointer}/{index}"),
                "decoded attribute value is not finite",
            ));
        }
        if require_unit_normal {
            let length = value
                .iter()
                .map(|component| component * component)
                .sum::<f32>()
                .sqrt();
            if !(NORMAL_LENGTH_MIN..=NORMAL_LENGTH_MAX).contains(&length) {
                return Err(decoded_mismatch(
                    format!("{pointer}/{index}"),
                    "decoded NORMAL is outside the admitted unit-length interval",
                ));
            }
        }
    }
    Ok(())
}

fn decode_vertex_vec3(encoded: &[u8]) -> [f32; 3] {
    std::array::from_fn(|component| {
        let offset = component * 4;
        f32::from_le_bytes(
            encoded[offset..offset + 4]
                .try_into()
                .expect("validated FLOAT VEC3 component has four bytes"),
        )
    })
}

fn add_decoded_accessor_bytes(
    total: &mut u64,
    accessor: &gltf::Accessor<'_>,
    semantic: &gltf::Semantic,
    pointer: &str,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let engine_bytes = match semantic {
        gltf::Semantic::Positions | gltf::Semantic::Normals => 12,
        gltf::Semantic::TexCoords(_) => 8,
        gltf::Semantic::Tangents => 16,
        gltf::Semantic::Colors(_) => 16,
        gltf::Semantic::Joints(_) => 8,
        gltf::Semantic::Weights(_) => 16,
    };
    add_decoded_element_bytes(
        total,
        accessor.count(),
        accessor.size().max(engine_bytes),
        pointer,
    )
}

fn add_decoded_element_bytes(
    total: &mut u64,
    count: usize,
    element_bytes: usize,
    pointer: &str,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let bytes = u64_from_usize(count, pointer, "accessor element count")?
        .checked_mul(u64_from_usize(
            element_bytes,
            pointer,
            "accessor element size",
        )?)
        .ok_or_else(|| limit(pointer, "decoded accessor byte count overflowed u64"))?;
    *total = total
        .checked_add(bytes)
        .ok_or_else(|| limit(pointer, "decoded accessor byte aggregate overflowed u64"))?;
    Ok(())
}

fn array_near<const N: usize>(actual: [f32; N], expected: [f32; N]) -> bool {
    array_near_with_tolerance(actual, expected, MATERIAL_TOLERANCE)
}

fn array_near_with_tolerance<const N: usize>(
    actual: [f32; N],
    expected: [f32; N],
    tolerance: f32,
) -> bool {
    actual
        .into_iter()
        .zip(expected)
        .all(|(actual, expected)| actual.is_finite() && (actual - expected).abs() <= tolerance)
}

fn near(actual: f32, expected: f32) -> bool {
    actual.is_finite() && (actual - expected).abs() <= MATERIAL_TOLERANCE
}

fn enforce_iterator_limit<T>(
    iterator: impl Iterator<Item = T>,
    pointer: &str,
    label: &str,
    maximum: u64,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let count = iterator_count(iterator, pointer, label)?;
    enforce_limit(pointer, label, count, maximum)
}

fn iterator_count<T>(
    iterator: impl Iterator<Item = T>,
    pointer: &str,
    label: &str,
) -> Result<u64, GaussianRelightingProxyVerificationError> {
    u64_from_usize(iterator.count(), pointer, label)
}

fn checked_add(
    left: u64,
    right: u64,
    pointer: &str,
    label: &str,
) -> Result<u64, GaussianRelightingProxyVerificationError> {
    left.checked_add(right)
        .ok_or_else(|| limit(pointer, format!("{label} overflowed u64")))
}

fn u64_from_usize(
    value: usize,
    pointer: &str,
    label: &str,
) -> Result<u64, GaussianRelightingProxyVerificationError> {
    u64::try_from(value).map_err(|_| limit(pointer, format!("{label} exceeds u64")))
}

fn enforce_limit(
    pointer: &str,
    label: &str,
    value: u64,
    maximum: u64,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    if value > maximum {
        return Err(limit(
            pointer,
            format!("{label} {value} exceeds maximum {maximum}"),
        ));
    }
    Ok(())
}

fn string_allocation_bytes(bytes: u64) -> Result<u64, GaussianRelightingProxyVerificationError> {
    bytes
        .checked_add(size_of::<String>() as u64)
        .ok_or_else(|| limit("/nodes", "Engine String allocation size overflowed u64"))
}

fn add_string_allocations(
    total: &mut u64,
    bytes: u64,
    copies: u64,
) -> Result<(), GaussianRelightingProxyVerificationError> {
    let allocation = string_allocation_bytes(bytes)?
        .checked_mul(copies)
        .ok_or_else(|| {
            limit(
                "/nodes",
                "Engine String allocation aggregate overflowed u64",
            )
        })?;
    *total = total
        .checked_add(allocation)
        .ok_or_else(|| limit("/nodes", "Engine name allocation budget overflowed u64"))?;
    Ok(())
}

fn decimal_digits(mut value: usize) -> usize {
    let mut digits = 1;
    while value >= 10 {
        value /= 10;
        digits += 1;
    }
    digits
}

fn decimal_digit_sum(count: u64) -> u64 {
    let mut start = 0_u64;
    let mut limit = 10_u64;
    let mut digits = 1_u64;
    let mut total = 0_u64;
    while start < count {
        let end = count.min(limit);
        total = total.saturating_add(end.saturating_sub(start).saturating_mul(digits));
        start = end;
        limit = limit.saturating_mul(10);
        digits = digits.saturating_add(1);
    }
    total
}

fn invalid_document(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> GaussianRelightingProxyVerificationError {
    GaussianRelightingProxyVerificationError::new(
        GaussianRelightingProxyVerificationErrorCode::InvalidDocument,
        pointer,
        message,
    )
}

fn unsupported(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> GaussianRelightingProxyVerificationError {
    GaussianRelightingProxyVerificationError::new(
        GaussianRelightingProxyVerificationErrorCode::UnsupportedFeature,
        pointer,
        message,
    )
}

fn invalid_geometry(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> GaussianRelightingProxyVerificationError {
    GaussianRelightingProxyVerificationError::new(
        GaussianRelightingProxyVerificationErrorCode::InvalidGeometry,
        pointer,
        message,
    )
}

fn invalid_material(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> GaussianRelightingProxyVerificationError {
    GaussianRelightingProxyVerificationError::new(
        GaussianRelightingProxyVerificationErrorCode::InvalidMaterial,
        pointer,
        message,
    )
}

fn decoded_mismatch(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> GaussianRelightingProxyVerificationError {
    GaussianRelightingProxyVerificationError::new(
        GaussianRelightingProxyVerificationErrorCode::DecodedMismatch,
        pointer,
        message,
    )
}

fn limit(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> GaussianRelightingProxyVerificationError {
    GaussianRelightingProxyVerificationError::new(
        GaussianRelightingProxyVerificationErrorCode::LimitExceeded,
        pointer,
        message,
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn neutral_fixture(
        node_count: usize,
        primitive_count: usize,
        normal_length: f32,
        material: Option<Value>,
    ) -> (Value, Vec<u8>) {
        let mut binary = Vec::new();
        for value in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        for _ in 0..3 {
            for value in [0.0_f32, 0.0, normal_length] {
                binary.extend_from_slice(&value.to_le_bytes());
            }
        }
        let primitives = (0..primitive_count)
            .map(|_| {
                let mut primitive = serde_json::json!({
                    "attributes": {"POSITION": 0, "NORMAL": 1},
                    "mode": 4
                });
                if material.is_some() {
                    primitive["material"] = Value::from(0);
                }
                primitive
            })
            .collect::<Vec<_>>();
        let nodes = (0..node_count)
            .map(|_| serde_json::json!({"mesh": 0}))
            .collect::<Vec<_>>();
        let roots = (0..node_count).map(Value::from).collect::<Vec<_>>();
        let mut document = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": binary.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36, "target": 34962}
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                },
                {
                    "bufferView": 1,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3"
                }
            ],
            "meshes": [{"primitives": primitives}],
            "nodes": nodes,
            "scenes": [{"nodes": roots}],
            "scene": 0
        });
        if let Some(material) = material {
            document["materials"] = Value::Array(vec![material]);
        }
        (document, binary)
    }

    fn neutral_material() -> Value {
        serde_json::json!({
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.5, 0.5, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0
            },
            "emissiveFactor": [0.0, 0.0, 0.0],
            "alphaMode": "OPAQUE",
            "doubleSided": false
        })
    }

    fn encode_glb(mut document: Value, mut binary: Vec<u8>) -> Vec<u8> {
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        document["buffers"][0]["byteLength"] = Value::from(binary.len());
        let mut json = serde_json::to_vec(&document).unwrap();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&u32::try_from(total).unwrap().to_le_bytes());
        glb.extend_from_slice(&u32::try_from(json.len()).unwrap().to_le_bytes());
        glb.extend_from_slice(&GLB_JSON_CHUNK_TYPE.to_le_bytes());
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&u32::try_from(binary.len()).unwrap().to_le_bytes());
        glb.extend_from_slice(&GLB_BINARY_CHUNK_TYPE.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }

    fn valid_glb(node_count: usize, primitive_count: usize, normal_length: f32) -> Vec<u8> {
        let (document, binary) = neutral_fixture(
            node_count,
            primitive_count,
            normal_length,
            Some(neutral_material()),
        );
        encode_glb(document, binary)
    }

    #[test]
    fn source_and_decoded_receipt_counts_every_primitive_instance() {
        let bytes = valid_glb(2, 2, 1.0);
        let plan = GaussianRelightingProxyVerificationPlan::from_glb_bytes(&bytes).unwrap();
        let assets = AssetServer::new();
        let prefab =
            crate::loaders::GltfLoader::load_from_bytes_sync(bytes, Arc::new(assets.clone()))
                .unwrap();
        let receipt = plan.verify_decoded(&prefab, &assets).unwrap();
        assert_eq!(
            receipt.profile(),
            GaussianRelightingProxyVerificationProfile::NeutralProxyModulationV1
        );
        assert_eq!(receipt.reachable_primitive_instance_count(), 4);
        assert_eq!(receipt.verified_vertex_count(), 12);
        assert_eq!(receipt.material_count(), 1);
    }

    #[test]
    fn normal_length_interval_is_closed_and_checked_per_element() {
        for accepted in [0.98, 1.0, 1.02] {
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&valid_glb(1, 1, accepted))
                .unwrap();
        }
        for rejected in [0.979, 1.021, f32::NAN, f32::INFINITY] {
            let error =
                GaussianRelightingProxyVerificationPlan::from_glb_bytes(&valid_glb(1, 1, rejected))
                    .unwrap_err();
            assert_eq!(
                error.code(),
                GaussianRelightingProxyVerificationErrorCode::InvalidGeometry
            );
        }
    }

    #[test]
    fn materialless_non_neutral_and_extension_payloads_fail_closed() {
        let (document, binary) = neutral_fixture(1, 1, 1.0, None);
        let error =
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err();
        assert_eq!(
            error.code(),
            GaussianRelightingProxyVerificationErrorCode::InvalidMaterial
        );

        let mut non_neutral = neutral_material();
        non_neutral["pbrMetallicRoughness"]["roughnessFactor"] = Value::from(0.5);
        let (document, binary) = neutral_fixture(1, 1, 1.0, Some(non_neutral));
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::InvalidMaterial
        );

        let mut extended = neutral_material();
        extended["extensions"] = serde_json::json!({"KHR_materials_clearcoat": {}});
        let (mut document, binary) = neutral_fixture(1, 1, 1.0, Some(extended));
        document["extensionsUsed"] = serde_json::json!(["KHR_materials_clearcoat"]);
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::UnsupportedFeature
        );
    }

    #[test]
    fn whole_document_shape_and_node_transform_fail_before_generic_decode() {
        let (mut document, binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        document["meshes"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "primitives": [{
                    "attributes": {"POSITION": 0, "NORMAL": 1},
                    "material": 0,
                    "mode": 1
                }]
            }));
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::InvalidGeometry
        );

        let (mut document, binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        document["nodes"][0]["scale"] = serde_json::json!([1.0, 0.0, 1.0]);
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::InvalidGeometry
        );

        let (mut document, binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        document["nodes"][0]
            .as_object_mut()
            .unwrap()
            .remove("scale");
        document["nodes"][0]["matrix"] = serde_json::json!([
            1.0, 0.0, 0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
        ]);
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::InvalidGeometry
        );

        let (mut document, mut binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        let index_offset = binary.len();
        for index in [0_u16, 1, 2] {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        document["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "buffer": 0,
                "byteOffset": index_offset,
                "byteLength": 6,
                "target": 34963
            }));
        document["accessors"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "bufferView": 2,
                "componentType": 5123,
                "count": 3,
                "type": "SCALAR"
            }));
        document["meshes"][0]["primitives"][0]["indices"] = Value::from(2);
        let bytes = encode_glb(document, binary);
        let plan = GaussianRelightingProxyVerificationPlan::from_glb_bytes(&bytes).unwrap();
        let assets = AssetServer::new();
        let prefab =
            crate::loaders::GltfLoader::load_from_bytes_sync(bytes, Arc::new(assets.clone()))
                .unwrap();
        plan.verify_decoded(&prefab, &assets).unwrap();
    }

    #[test]
    fn quantization_declarations_and_incomplete_triangle_draws_fail_closed() {
        let (mut document, binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        document["extensionsUsed"] = serde_json::json!(["KHR_mesh_quantization"]);
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::UnsupportedFeature
        );

        let (mut document, mut binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        let sparse_index_offset = binary.len();
        binary.push(0);
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        let sparse_value_offset = binary.len();
        for value in [0.0_f32, 0.0, 0.0] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        document["bufferViews"].as_array_mut().unwrap().extend([
            serde_json::json!({
                "buffer": 0,
                "byteOffset": sparse_index_offset,
                "byteLength": 1
            }),
            serde_json::json!({
                "buffer": 0,
                "byteOffset": sparse_value_offset,
                "byteLength": 12
            }),
        ]);
        document["accessors"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "sparse": {
                    "count": 1,
                    "indices": {"bufferView": 2, "componentType": 5121},
                    "values": {"bufferView": 3}
                }
            }));
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::UnsupportedFeature,
            "an unreferenced sparse accessor is still outside the whole-document profile"
        );

        let (mut document, mut binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        let sparse_index_offset = binary.len();
        binary.push(0);
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        let sparse_value_offset = binary.len();
        for value in [0.0_f32, 0.0, 0.0] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        document["bufferViews"].as_array_mut().unwrap().extend([
            serde_json::json!({
                "buffer": 0,
                "byteOffset": sparse_index_offset,
                "byteLength": 1
            }),
            serde_json::json!({
                "buffer": 0,
                "byteOffset": sparse_value_offset,
                "byteLength": 12
            }),
        ]);
        document["accessors"][0]["sparse"] = serde_json::json!({
            "count": 1,
            "indices": {"bufferView": 2, "componentType": 5121},
            "values": {"bufferView": 3}
        });
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::UnsupportedFeature
        );

        let (mut document, _) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        let mut binary = Vec::new();
        for value in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        for _ in 0..4 {
            for value in [0.0_f32, 0.0, 1.0] {
                binary.extend_from_slice(&value.to_le_bytes());
            }
        }
        document["bufferViews"][0]["byteLength"] = Value::from(48);
        document["bufferViews"][1]["byteOffset"] = Value::from(48);
        document["bufferViews"][1]["byteLength"] = Value::from(48);
        document["accessors"][0]["count"] = Value::from(4);
        document["accessors"][1]["count"] = Value::from(4);
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::InvalidGeometry
        );

        let (mut document, mut binary) = neutral_fixture(1, 1, 1.0, Some(neutral_material()));
        let index_offset = binary.len();
        for index in [0_u16, 1, 2, 0] {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        document["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "buffer": 0,
                "byteOffset": index_offset,
                "byteLength": 8,
                "target": 34963
            }));
        document["accessors"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "bufferView": 2,
                "componentType": 5123,
                "count": 4,
                "type": "SCALAR"
            }));
        document["meshes"][0]["primitives"][0]["indices"] = Value::from(2);
        assert_eq!(
            GaussianRelightingProxyVerificationPlan::from_glb_bytes(&encode_glb(document, binary))
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::InvalidGeometry
        );
    }

    #[test]
    fn decoded_material_and_node_mapping_are_reverified() {
        let bytes = valid_glb(1, 2, 1.0);
        let plan = GaussianRelightingProxyVerificationPlan::from_glb_bytes(&bytes).unwrap();
        let assets = AssetServer::new();
        let prefab =
            crate::loaders::GltfLoader::load_from_bytes_sync(bytes, Arc::new(assets.clone()))
                .unwrap();
        let material = prefab
            .nodes
            .iter()
            .find_map(|node| node.mesh.as_ref())
            .unwrap()
            .material;
        assets
            .materials
            .get(material)
            .unwrap()
            .as_physical()
            .unwrap()
            .set_roughness(0.5);
        assert_eq!(
            plan.verify_decoded(&prefab, &assets).unwrap_err().code(),
            GaussianRelightingProxyVerificationErrorCode::DecodedMismatch
        );
        assets
            .materials
            .get(material)
            .unwrap()
            .as_physical()
            .unwrap()
            .set_roughness(1.0);

        let mut transformed = (*prefab).clone();
        let split_child = transformed.nodes[0].children_indices[0];
        transformed.nodes[split_child].transform.position.x = 1.0;
        assert_eq!(
            plan.verify_decoded(&transformed, &assets)
                .unwrap_err()
                .code(),
            GaussianRelightingProxyVerificationErrorCode::DecodedMismatch
        );

        let mut reordered = (*prefab).clone();
        reordered.nodes[0].children_indices.reverse();
        assert_eq!(
            plan.verify_decoded(&reordered, &assets).unwrap_err().code(),
            GaussianRelightingProxyVerificationErrorCode::DecodedMismatch
        );
    }
}
