use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::types::{AUTHORING_API_VERSION, CapabilityCatalog, MAX_OPERATIONS, MAX_QUERY_LIMIT};

fn reference(name: &str) -> Value {
    json!({"$ref":format!("#/$defs/{name}")})
}
fn optional(value: Value) -> Value {
    Value::Object(serde_json::Map::from_iter([(
        "anyOf".into(),
        Value::Array(vec![value, json!({"type":"null"})]),
    )]))
}
fn text() -> Value {
    json!({"type":"string","minLength":1,"maxLength":1024})
}
fn name() -> Value {
    json!({"type":"string","minLength":1,"maxLength":256})
}
fn alias() -> Value {
    json!({"type":"string","minLength":1,"maxLength":128,"pattern":"^[A-Za-z0-9_-]+$"})
}
fn scalar() -> Value {
    json!({"type":"number"})
}
fn nonnegative() -> Value {
    json!({"type":"number","minimum":0})
}
fn unit() -> Value {
    json!({"type":"number","minimum":0,"maximum":1})
}
fn vector(size: u8, component: Value) -> Value {
    let mut schema = json!({"type":"array","minItems":size,"maxItems":size});
    schema["items"] = component;
    schema
}
fn enumeration(values: &[&str]) -> Value {
    json!({"type":"string","enum":values})
}
fn object(fields: Vec<(&str, Value)>, optional: &[&str]) -> Value {
    let required: Vec<_> = fields
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| !optional.contains(name))
        .collect();
    let mut schema = json!({"type":"object","required":required,"additionalProperties":false});
    schema["properties"] = Value::Object(
        fields
            .into_iter()
            .map(|(name, value)| (name.to_owned(), value))
            .collect(),
    );
    schema
}
fn tagged(tag: &str, value: &str, fields: Vec<(&str, Value)>, optional: &[&str]) -> Value {
    let mut all = vec![(tag, json!({"type":"string","const":value}))];
    all.extend(fields);
    object(all, optional)
}
fn operation(
    value: &str,
    fields: Vec<(&str, Value)>,
    optional: &[&str],
    description: &str,
) -> Value {
    let mut schema = tagged("op", value, fields, optional);
    schema["description"] = json!(description);
    schema
}
fn refs() -> Value {
    json!({"type":"object","properties":{},"additionalProperties":reference("entity_ref")})
}

fn json_value() -> Value {
    // Behavior descriptors accept arbitrary JSON. Describe every value type
    // explicitly because model providers may reject an unconstrained `{}`.
    json!({"anyOf":[
        {"type":"null"},
        {"type":"boolean"},
        {"type":"number"},
        {"type":"string"},
        {"type":"array","items":reference("json_value")},
        {"type":"object","properties":{},"additionalProperties":reference("json_value")}
    ]})
}

/// Structural JSON Schema for the serialized request. Scene reference, catalog,
/// quaternion, finite-number and cross-field checks remain authoritative in
/// `prepare`; a schema alone cannot establish a valid scene transaction.
#[must_use]
pub fn edit_request_schema() -> Value {
    // Tags are distinct, so `anyOf` has the same semantics as `oneOf` while
    // using the composition keyword supported by model tool schemas.
    let entity_ref = json!({"anyOf":[
        tagged("type","id",vec![("id",text())],&[]),
        tagged("type","alias",vec![("alias",alias())],&[])
    ]});
    let transform = object(
        vec![
            ("translation", vector(3, scalar())),
            ("rotation", vector(4, scalar())),
            ("scale", vector(3, scalar())),
        ],
        &[],
    );
    let material = json!({"anyOf":[
        tagged("type","physical",vec![("color",vector(4,unit())),("roughness",unit()),("metalness",unit())],&[]),
        tagged("type","phong",vec![("color",vector(4,unit())),("specular",vector(3,unit())),("shininess",nonnegative())],&[]),
        tagged("type","unlit",vec![("color",vector(4,unit()))],&[])
    ]});
    let positive = || json!({"type":"number","exclusiveMinimum":0});
    let light_kind = json!({"anyOf":[
        tagged("kind","directional",vec![],&[]),
        tagged("kind","point",vec![("range",positive())],&[]),
        tagged("kind","spot",vec![("range",positive()),("inner_cone",nonnegative()),("outer_cone",positive())],&[]),
        tagged("kind","rect_area",vec![("width",positive()),("height",positive()),("range",positive())],&[])
    ]});
    let light = object(
        vec![
            ("color", vector(3, nonnegative())),
            ("intensity", nonnegative()),
            ("kind", light_kind),
            ("cast_shadows", json!({"type":"boolean"})),
        ],
        &[],
    );
    let camera = object(
        vec![
            ("projection", enumeration(&["perspective", "orthographic"])),
            ("fov_radians", positive()),
            ("aspect", positive()),
            ("near", scalar()),
            ("far", optional(scalar())),
            ("ortho_size", positive()),
        ],
        &["far"],
    );
    let owner = json!({"anyOf":[tagged("type","scene",vec![],&[]),
        tagged("type","node",vec![("node",reference("entity_ref"))],&[])]});
    let phase = enumeration(&["before_animation", "after_animation"]);
    let key = json!({"anyOf":[
        tagged("type","translation",vec![("value",vector(3,scalar()))],&[]),
        tagged("type","rotation",vec![("value",vector(4,scalar()))],&[]),
        tagged("type","scale",vec![("value",vector(3,scalar()))],&[])
    ]});
    let operations = vec![
        operation(
            "create_node",
            vec![
                ("alias", alias()),
                (
                    "kind",
                    enumeration(&[
                        "empty",
                        "box",
                        "sphere",
                        "plane",
                        "camera",
                        "directional_light",
                        "point_light",
                        "spot_light",
                        "rect_area_light",
                    ]),
                ),
                ("name", name()),
                ("parent", optional(reference("entity_ref"))),
            ],
            &["parent"],
            "Create an object with engine defaults; optionally parent it to an existing or earlier-created node.",
        ),
        operation(
            "set_transform",
            vec![
                ("node", reference("entity_ref")),
                ("local", reference("transform")),
            ],
            &[],
            "Replace local TRS. Position uses scene units and rotation is a unit XYZW quaternion.",
        ),
        operation(
            "rename_node",
            vec![("node", reference("entity_ref")), ("name", name())],
            &[],
            "Change display name while retaining the stable node ID.",
        ),
        operation(
            "delete_node",
            vec![("node", reference("entity_ref"))],
            &[],
            "Delete a subtree and its node-owned behaviors while retaining shared assets. Any remaining animation, skin or external behavior reference blocks deletion.",
        ),
        operation(
            "create_material",
            vec![
                ("alias", alias()),
                ("name", name()),
                ("parameters", reference("material")),
            ],
            &[],
            "Create an unbound standard material; assign it explicitly to a mesh.",
        ),
        operation(
            "set_material",
            vec![
                ("material", reference("entity_ref")),
                ("parameters", reference("material")),
            ],
            &[],
            "Edit a standard material without changing its type. Existing textures/extensions/provenance remain; all users of this shared asset are affected.",
        ),
        operation(
            "assign_material",
            vec![
                ("node", reference("entity_ref")),
                ("material", reference("entity_ref")),
            ],
            &[],
            "Bind a material asset to one existing mesh.",
        ),
        operation(
            "make_material_unique",
            vec![("node", reference("entity_ref")), ("alias", alias())],
            &[],
            "Copy the mesh's complete material and rebind only this mesh. Texture bindings, advanced parameters and glTF source/overrides are retained. Use the alias to edit the new material in the same request.",
        ),
        operation(
            "set_light",
            vec![
                ("node", reference("entity_ref")),
                ("parameters", reference("light")),
            ],
            &[],
            "Edit an existing light of the same kind. Colors are linear RGB, ranges use scene units, cone angles use radians. Retain advanced shadow configuration.",
        ),
        operation(
            "set_camera",
            vec![
                ("node", reference("entity_ref")),
                ("parameters", reference("camera")),
            ],
            &[],
            "Edit an existing camera lens, retaining AA/debug settings. FOV is radians; null far means infinite perspective projection.",
        ),
        operation(
            "set_active_camera",
            vec![("node", reference("entity_ref"))],
            &[],
            "Select the scene's active camera without changing the editor camera.",
        ),
        operation(
            "camera_look_at",
            vec![
                ("node", reference("entity_ref")),
                ("target_world", vector(3, scalar())),
                ("up_world", vector(3, scalar())),
            ],
            &[],
            "Aim camera local -Z at a world point. Only a root camera or translated parent chain is supported; rotated/scaled parents and degenerate directions are rejected.",
        ),
        operation(
            "attach_behavior",
            vec![
                ("alias", alias()),
                ("type_id", text()),
                (
                    "version",
                    json!({"type":"integer","minimum":1,"maximum":u32::MAX}),
                ),
                ("owner", reference("owner")),
                ("params", reference("json_value")),
                ("node_refs", refs()),
                ("asset_refs", refs()),
                ("enabled", json!({"type":"boolean"})),
                ("phase", optional(phase)),
            ],
            &["params", "phase"],
            "Attach a type/version from the current creation catalog. Missing/null params use descriptor defaults. Supplied params are complete and must pass the descriptor. This does not execute native code.",
        ),
        operation(
            "create_trs_clip",
            vec![
                ("alias", alias()),
                ("node", reference("entity_ref")),
                ("name", name()),
                (
                    "channels",
                    json!({"type":"array","minItems":1,"maxItems":3,"uniqueItems":true,"items":enumeration(&["translation","rotation","scale"])}),
                ),
            ],
            &[],
            "Create one clip and one action for one node, including its initial local pose at zero; playback startup remains the engine default.",
        ),
        operation(
            "upsert_trs_key",
            vec![
                ("clip", reference("entity_ref")),
                ("time", nonnegative()),
                ("key", reference("key")),
            ],
            &[],
            "Insert/replace a key by property/time in seconds; extends clip duration. Exactly one action and one matching track are required. Shared/ambiguous and CubicSpline tracks are rejected.",
        ),
        operation(
            "record_trs_key",
            vec![
                ("clip", reference("entity_ref")),
                ("node", reference("entity_ref")),
                ("time", nonnegative()),
                (
                    "channels",
                    json!({"type":"array","minItems":1,"maxItems":3,"uniqueItems":true,"items":enumeration(&["translation","rotation","scale"])}),
                ),
            ],
            &[],
            "Capture the current local node pose as keys, including a rotation computed by camera_look_at. Requires a private single-node action; preserves existing rest defaults.",
        ),
    ];
    let mut schema = object(
        vec![
            (
                "base_revision",
                // Some model APIs reject u64::MAX as an oversized schema
                // literal. Serde and the exact revision check enforce the
                // full u64 domain without advertising that redundant bound.
                json!({"type":"integer","minimum":0}),
            ),
            (
                "label",
                json!({"type":"string","minLength":1,"maxLength":128}),
            ),
            (
                "operations",
                json!({"type":"array","minItems":1,"maxItems":MAX_OPERATIONS,"items":{"anyOf":operations}}),
            ),
        ],
        &[],
    );
    schema["$schema"] = json!("https://json-schema.org/draft/2020-12/schema");
    schema["title"] = json!("Myth editor authoring edit request v1");
    schema["$defs"] = json!({"entity_ref":entity_ref,"transform":transform,"material":material,"light":light,"camera":camera,"owner":owner,"key":key,"json_value":json_value()});
    schema
}

#[must_use]
pub fn query_request_schema() -> Value {
    let mut schema = object(
        vec![
            (
                "kind",
                enumeration(&["nodes", "assets", "animations", "behaviors"]),
            ),
            ("after_id", optional(text())),
            (
                "limit",
                json!({"type":"integer","minimum":1,"maximum":MAX_QUERY_LIMIT,"default":25}),
            ),
            (
                "ids",
                json!({"type":"array","maxItems":MAX_QUERY_LIMIT,"items":text(),"default":[]}),
            ),
            ("search", optional(json!({"type":"string","maxLength":256}))),
        ],
        &["after_id", "limit", "ids", "search"],
    );
    schema["$schema"] = json!("https://json-schema.org/draft/2020-12/schema");
    schema["title"] = json!("Myth editor authoring query request v1");
    schema
}

#[must_use]
pub fn capabilities() -> CapabilityCatalog {
    CapabilityCatalog {
        api_version: AUTHORING_API_VERSION,
        description: "CPU-only, typed scene editing proposals. Query stable IDs, prepare a complete candidate, then let the editor validate its current revision and install it as one Undo transaction.".into(),
        limits: BTreeMap::from([("operations_per_request".into(),MAX_OPERATIONS),("query_page_items".into(),usize::from(MAX_QUERY_LIMIT))]),
        conventions: vec![
            "Transforms are local TRS; quaternions are unit XYZW; distances use scene units; angles use radians; animation time uses seconds; colors use linear values.".into(),
            "References use stable document IDs or unique aliases from earlier create operations in the same request; display names are never identifiers.".into(),
            "Names and labels are bounded by UTF-8 byte length; schema structural checks are followed by authoritative scene and semantic validation.".into(),
            "A prepared proposal does not mutate the active scene or save files. Runtime loading, project/scene identity, pending draft checks and final revision checks belong to the application.".into(),
        ],
        limitations: vec![
            "No file access, source-code execution, import, GPU-light authoring, arbitrary JSON replacement or reparenting of existing objects. Deletion retains shared assets and rejects dangling references.".into(),
            "Material editing supports selected standard parameters only and affects all asset users. Make a material unique to edit one mesh independently; custom parameter schemas and material type conversion are unsupported.".into(),
            "Light kind conversion, advanced shadow editing and camera AA editing are not exposed by this API.".into(),
            "TRS key tools reject shared clips, ambiguous tracks and CubicSpline; Morph and skeletal track authoring are not exposed.".into(),
            "Behavior metadata validates configuration; project-specific behavior execution still requires the compiled project preview host.".into(),
        ],
        edit_request_schema: edit_request_schema(), query_request_schema: query_request_schema(),
    }
}
