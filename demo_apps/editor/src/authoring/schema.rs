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
fn range(minimum: f32, maximum: f32) -> Value {
    json!({"type":"number","minimum":minimum,"maximum":maximum})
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
            (
                "intensity",
                json!({"type":"number","minimum":0,"description":"Engine-relative strength, not calibrated lux/candela. Directional has no distance falloff; point/spot use inverse-square falloff plus a range cutoff; rectangle uses radiance-like strength integrated over its transformed area. Start with existing values and inspect the rendered camera before increasing."}),
            ),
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
    let mut operations = vec![
        operation(
            "create_proxy",
            vec![
                ("alias", alias()),
                (
                    "kind",
                    enumeration(
                        &crate::previs::proxies::ProxyKind::ALL
                            .map(crate::previs::proxies::ProxyKind::id),
                    ),
                ),
                ("name", name()),
                ("position", vector(3, scalar())),
            ],
            &[],
            "Create a static, meter-scale proxy with one named root and editable primitive children. The alias identifies the root for later transform/animation operations. No external files or skeletal animation are created.",
        ),
        operation(
            "create_shot",
            vec![
                ("alias", alias()),
                ("parameters", reference("shot_parameters")),
            ],
            &[],
            "Create Shot metadata with existing camera/action references. The alias identifies the Shot, not a scene node. Frames sample clip absolute time frame/fps; end_frame is exclusive. No behaviors, simulation, rendering, export or saving are performed.",
        ),
        operation(
            "update_shot",
            vec![
                ("shot", reference("entity_ref")),
                ("parameters", reference("shot_parameters")),
            ],
            &[],
            "Replace all parameters of an existing Shot while retaining its ID. Submitted camera/action references must resolve. Scene camera lenses and animation curves remain unchanged; broken old references can be repaired by replacement.",
        ),
        operation(
            "delete_shot",
            vec![("shot", reference("entity_ref"))],
            &[],
            "Remove one Shot's metadata, including a Shot with broken references. Scene cameras, actions, curves and proxy assets remain. The complete prepared batch installs as one Undo without writing files.",
        ),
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
            "Replace local TRS on exactly the supplied node ID. For whole-object placement use the queried group_root; only target a child when the user explicitly requested part editing. Position uses scene units and rotation is a unit XYZW quaternion. A transform_lock_source blocks changes, including parent transforms that would move a locked descendant.",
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
            "Delete exactly the supplied subtree and its node-owned behaviors while retaining shared assets. For a whole-object request use the queried group_root. Locks on that subtree and any remaining animation, skin or external behavior reference block deletion. Never unlock to bypass a rejection.",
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
            "assign_texture",
            vec![
                ("material", reference("entity_ref")),
                (
                    "slot",
                    enumeration(&super::texture_bindings::MaterialTextureSlot::NAMES),
                ),
                ("texture_id", optional(text())),
            ],
            &[],
            "Bind an existing 2D scene texture ID, or null to clear; retain UV transform. map/emissive_map/specular_map/sheen_color_map accept color textures with their declared sRGB or linear encoding (ordinary color images usually use sRGB); all other slots require linear data. Query textures first. Physical supports all listed slots; Phong supports map/normal_map/specular_map/emissive_map; Unlit supports map. Custom materials require their own schema. Shared material changes affect all users; use make_material_unique for one mesh.",
        ),
        operation(
            "set_light",
            vec![
                ("node", reference("entity_ref")),
                ("parameters", reference("light")),
            ],
            &[],
            "Edit an existing light of the same kind. Colors are linear RGB, ranges are world-space cutoff distances (not brightness), cone angles use radians. Intensity is engine-relative, not calibrated physical photometry. Account for existing direct lights, ambient, IBL and scene exposure; inspect capture_viewport image_diagnostics with the actual image. Retain advanced shadow configuration.",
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
                ("phase", optional(phase.clone())),
            ],
            &["params", "phase"],
            "Attach a type/version from the current creation catalog. Missing/null params use descriptor defaults. Supplied params are complete and must pass the descriptor. This does not execute native code.",
        ),
        operation(
            "update_behavior",
            vec![
                ("behavior", reference("entity_ref")),
                ("owner", reference("owner")),
                ("params", reference("json_value")),
                ("node_refs", refs()),
                ("asset_refs", refs()),
                ("enabled", json!({"type":"boolean"})),
                ("phase", phase),
            ],
            &[],
            "Read get_behavior and the exact type schema first. Replace the complete editable configuration, retaining instance ID, type, version and authored initial state. Empty reference maps clear optional references; required references must remain. Requires current type/version metadata. No code execution or live-state capture.",
        ),
        operation(
            "duplicate_behavior",
            vec![("behavior", reference("entity_ref")), ("alias", alias())],
            &[],
            "Copy one behavior after its source with a fresh instance ID, preserving parameters/state/owner/references and forcing disabled. The alias can address the copy in later operations. Unknown types retain their data; configuration edits require a registered schema.",
        ),
        operation(
            "remove_behavior",
            vec![("behavior", reference("entity_ref"))],
            &[],
            "Remove one behavior instance by its stable ID or a prior alias. Does not delete source code, registered types or other instances. Unknown implementations can be removed.",
        ),
        operation(
            "reorder_behavior",
            vec![
                ("behavior", reference("entity_ref")),
                ("direction", enumeration(&["earlier", "later"])),
            ],
            &[],
            "Swap with the adjacent instance in document order. BeforeAnimation still runs before AfterAnimation. Both affected behaviors must be unlocked; moving beyond an edge is rejected.",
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
    operations.extend(visual_operation_schemas());
    operations.push(operation("frame_subject", vec![
        ("camera", reference("entity_ref")),
        ("subject", reference("entity_ref")),
        ("settings", object(vec![
            ("subject_to_camera", vector(3, scalar())),
            ("up", vector(3, scalar())),
            ("occupancy", range(0.1, 0.95)),
            ("width", json!({"type":"integer","minimum":64,"maximum":4096})),
            ("height", json!({"type":"integer","minimum":64,"maximum":4096})),
        ], &[])),
    ], &[], "Fit the entire authored primitive subtree using its actual world bounds and the perspective camera's existing vertical FOV. subject_to_camera and up are world directions; occupancy is the maximum fraction of frame width/height. Only camera translation/rotation change, never lens, subject, assets or animation keys. Width/height must match the intended Shot output. External/deformed geometry and scaled camera ancestry are rejected; use get_node_bounds/manual camera authoring for those. This is a frustum fit, not an occlusion test."));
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
    schema["properties"]["scope"] = optional(object(
        vec![
            (
                "node_ids",
                json!({"type":"array","maxItems":128,"uniqueItems":true,"items":text()}),
            ),
            (
                "clip_ids",
                json!({"type":"array","maxItems":128,"uniqueItems":true,"items":text()}),
            ),
        ],
        &[],
    ));
    schema["properties"]["scope"]["description"] = json!(
        "Optional strict boundary for local edits using existing stable IDs, not aliases. Only the listed node records (except hierarchy) and existing clips bound exclusively to those nodes may change. Listed nodes' rest transforms may follow their authored pose. Assets, animation players/bindings, other clips/nodes, scene settings and Shot metadata must remain identical. No creation/deletion. Supply this for instructions such as 'only change this camera'. Checked against the final normalized candidate; violations reject the whole batch."
    );
    schema["$defs"] = json!({"entity_ref":entity_ref,"transform":transform,"material":material,"light":light,"camera":camera,"owner":owner,"key":key,"json_value":json_value(),"camera_aa":camera_aa_schema(),"background":background_schema(),"tone_mapping":tone_mapping_schema(),"bloom":bloom_schema()});
    schema["$defs"]["shot_parameters"] = shot_parameters_schema();
    schema
}

fn shot_parameters_schema() -> Value {
    let mut schema = object(
        vec![
            ("name", name()),
            ("camera", reference("entity_ref")),
            ("sequence", optional(text())),
            (
                "actions",
                json!({"type":"array","maxItems":crate::animation::inspection::MAX_INSPECTION_ACTIONS,"items":object(vec![("player",reference("entity_ref")),("action",text())],&[])}),
            ),
            (
                "start_frame",
                json!({"type":"integer","minimum":0,"maximum":crate::previs::document::MAX_ABSOLUTE_FRAME - 1}),
            ),
            (
                "end_frame",
                json!({"type":"integer","minimum":1,"maximum":crate::previs::document::MAX_ABSOLUTE_FRAME}),
            ),
            ("fps", json!({"type":"integer","minimum":1,"maximum":120})),
            (
                "width",
                json!({"type":"integer","minimum":64,"maximum":4096}),
            ),
            (
                "height",
                json!({"type":"integer","minimum":64,"maximum":4096}),
            ),
        ],
        &["sequence"],
    );
    schema["description"] = json!(
        "When sequence is set, actions must be empty and frame/fps samples that scene-time sequence with authored section looping/speed/crossfades. Without sequence, legacy actions use absolute clip time and ignore startup offsets/speed/looping; disjoint actions may share a player. Start inclusive, end exclusive; 1..36000 frames and at most 4096×2160 total pixels. Empty actions without sequence renders static authored pose. Camera and player aliases must identify nodes from earlier operations."
    );
    schema
}

fn camera_aa_schema() -> Value {
    let quality = || enumeration(&["low", "medium", "high"]);
    let samples = || json!({"type":"integer","enum":[1,4]});
    json!({"anyOf":[
        tagged("mode","none",vec![],&[]),
        tagged("mode","fxaa",vec![("quality",quality())],&[]),
        tagged("mode","msaa",vec![("samples",samples())],&[]),
        tagged("mode","msaa_fxaa",vec![("samples",samples()),("quality",quality())],&[]),
        tagged("mode","taa",vec![("feedback_weight",unit()),("sharpen_intensity",unit())],&[]),
        tagged("mode","taa_fxaa",vec![("feedback_weight",unit()),("sharpen_intensity",unit()),("quality",quality())],&[])
    ]})
}

fn rotation_radians_schema() -> Value {
    range(-std::f32::consts::TAU, std::f32::consts::TAU)
}

fn background_schema() -> Value {
    json!({"anyOf":[
        tagged("mode","color",vec![("color",vector(4,unit()))],&[]),
        tagged("mode","gradient",vec![("top",vector(4,unit())),("bottom",vector(4,unit()))],&[]),
        tagged("mode","texture",vec![("texture_id",text()),("mapping",enumeration(&["equirectangular","planar","cube"])),("intensity",range(0.0,1.0e6)),("rotation_radians",rotation_radians_schema())],&[])
    ]})
}

fn tone_mapping_schema() -> Value {
    object(
        vec![
            (
                "mode",
                enumeration(&[
                    "linear",
                    "neutral",
                    "reinhard",
                    "cineon",
                    "aces_filmic",
                    "agx_none",
                    "agx_punchy",
                ]),
            ),
            ("exposure", range(0.0, 1.0e6)),
            ("gamma", range(0.01, 10.0)),
            ("contrast", range(0.0, 10.0)),
            ("saturation", range(0.0, 10.0)),
        ],
        &[],
    )
}

fn bloom_schema() -> Value {
    object(
        vec![
            ("enabled", json!({"type":"boolean"})),
            ("strength", range(0.0, 100.0)),
            ("radius", unit()),
        ],
        &[],
    )
}

fn visual_operation_schemas() -> Vec<Value> {
    vec![
        operation(
            "set_environment_lighting",
            vec![
                ("ambient", vector(3, range(0.0, 1.0e6))),
                ("intensity", range(0.0, 1.0e6)),
                ("rotation_radians", rotation_radians_schema()),
            ],
            &[],
            "Set linear ambient RGB and IBL multiplier/rotation in radians. Zero ambient removes constant fill; zero intensity disables IBL. Preserve map, background and bake sizes; no new light or texture is created.",
        ),
        operation(
            "set_ibl_texture",
            vec![("texture_id", optional(text()))],
            &[],
            "Bind an existing Environment asset ID (2D panorama or cubemap), or explicit null to clear the stored map. Preserve IBL intensity/rotation and background. Ordinary textures, model image dependencies, paths, arrays and LUTs are rejected; existing legacy environment bindings remain valid. Disable procedural sky before assigning a map.",
        ),
        operation(
            "set_background",
            vec![("background", reference("background"))],
            &[],
            "Set a solid/gradient background or existing environment and synchronize rendered values. Gradient sets background intensity to 1 so the specified linear colors are not multiplied by a previous HDR gain; solid color preserves its inactive intensity. Preserve IBL and unrelated settings. Equirectangular and cube mappings require Environment assets; planar accepts ordinary 2D backdrops. This tool does not disable/edit an active procedural sky.",
        ),
        operation(
            "set_tone_mapping",
            vec![("parameters", reference("tone_mapping"))],
            &[],
            "Set scene-wide basic tone mapping: exposure is a multiplier, not EV. Gamma is an artistic adjustment (1 is neutral), not the display's sRGB transfer; preserve its current value unless asked to change it. Preserve LUT, vignette, grain and other advanced lens settings. Requires the High Fidelity render path.",
        ),
        operation(
            "set_bloom",
            vec![("parameters", reference("bloom"))],
            &[],
            "Set scene bloom enabled, strength and radius. Preserve mip count and Karis averaging. Requires the High Fidelity render path.",
        ),
        operation(
            "set_camera_aa",
            vec![
                ("node", reference("entity_ref")),
                ("anti_aliasing", reference("camera_aa")),
            ],
            &[],
            "Set one scene camera's AA, retaining its lens, pose and debug settings. Editor camera preferences remain unchanged. Only guaranteed MSAA counts 1 and 4 are offered. FXAA/TAA require High Fidelity; MSAA above one sample disables SSGI/SSR in that view without changing their authored switches.",
        ),
    ]
}

#[must_use]
pub fn query_request_schema() -> Value {
    let mut schema = object(
        vec![
            (
                "kind",
                enumeration(&[
                    "nodes",
                    "assets",
                    "textures",
                    "scene_settings",
                    "animations",
                    "behaviors",
                    "shots",
                ]),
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
    schema["description"] = json!(
        "Stable-ID summaries. nodes includes select_as_unit and locked (own flags), group_root (default whole-object selection root), effective_lock_source (self/ancestor protection), and transform_lock_source (also includes a protected descendant affected by parent movement). Source IDs are null when unblocked. Use group_root for whole-object requests, preserving explicit part IDs for part edits. shots returns bounded Shot metadata plus reference_diagnostics, empty when the scene camera and actions resolve; broken references are retained for repair. Malformed/unknown-version metadata is reported as an error, never replaced. scene_settings returns one item, ID scene-settings, with authored environment/background/tone/bloom/AA and read-only screen-space effects. textures lists existing texture IDs, basenames, dimensions and supported uses without URIs or pixels."
    );
    schema
}

#[must_use]
pub fn capabilities() -> CapabilityCatalog {
    CapabilityCatalog {
        api_version: AUTHORING_API_VERSION,
        description: "CPU-only, typed scene editing proposals. Query stable IDs, prepare a complete candidate, then let the editor validate its current revision and install it as one Undo transaction.".into(),
        limits: BTreeMap::from([("operations_per_request".into(),MAX_OPERATIONS),("query_page_items".into(),usize::from(MAX_QUERY_LIMIT)),("shots_per_scene".into(),crate::previs::document::MAX_SHOTS),("actions_per_shot".into(),crate::animation::inspection::MAX_INSPECTION_ACTIONS),("behavior_bytes".into(),super::MAX_BEHAVIOR_BYTES)]),
        conventions: vec![
            "Transforms are local TRS; quaternions are unit XYZW; distances use scene units; angles use radians; animation time uses seconds; colors use linear values.".into(),
            "References use stable document IDs or unique aliases from earlier create operations in the same request; display names are never identifiers.".into(),
            "For whole-object requests such as moving a character or cabinet, query nodes and target group_root when present. Explicit node IDs are never silently remapped: edit a child only for an explicit part-edit request. Selection grouping does not merge geometry, skeletons, materials or animation.".into(),
            "Node locks are inherited. Query effective_lock_source and transform_lock_source before proposing changes; a locked descendant also blocks parent movement and subtree deletion. Locked objects remain queryable. Explain the protecting node ID and ask the user to unlock it in the editor only if they want the edit; never automatically unlock or bypass protection.".into(),
            "Names and labels are bounded by UTF-8 byte length; schema structural checks are followed by authoritative scene and semantic validation.".into(),
            "A prepared proposal does not mutate the active scene or save files. Runtime loading, project/scene identity, pending draft checks and final revision checks belong to the application.".into(),
            "Query scene_settings before appearance edits and textures before assigning maps. Background edits synchronize rendered uniforms; basic appearance edits retain advanced fields. Exposure is a multiplier, not EV.".into(),
            "Shots reference existing scene cameras and either a sequence ID (actions empty) or exact animation player/action keys. frame/fps means scene time for sequences and clip time for legacy actions, with inclusive start and exclusive end. Proxy and Shot edits share the existing one-Undo transaction and never save files.".into(),
            "Use query_scene behaviors for instance IDs, get_behavior for bounded authored parameters/initial state/references, and list_behavior_types for the exact schema. Behavior updates replace all editable configuration while retaining identity/type/version/initial state. Copies start disabled; phase takes priority over document order. All behavior changes obey node and shared-asset locks.".into(),
        ],
        limitations: vec![
            "No file access, source-code execution, import, GPU-light authoring, arbitrary JSON replacement or reparenting of existing objects. Deletion retains shared assets and rejects dangling references.".into(),
            "Material editing supports selected standard parameters and validated 2D texture slots, and affects all asset users. Make a material unique to edit one mesh independently; custom parameter schemas and material type conversion are unsupported.".into(),
            "Light kind conversion and advanced shadow editing are not exposed by this API.".into(),
            "IBL and panorama/cubemap backgrounds require existing Environment assets; planar backdrops accept ordinary 2D textures. Procedural sky, LUT/lens-effect editing, SSSS registries and SSAO/SSGI/SSR editing are not exposed. Disable active procedural sky in the editor before replacing its map or background.".into(),
            "Scene camera AA is authored scene data; editor camera overrides and renderer/device preferences are separate. Tools allow only guaranteed MSAA counts 1/4. High Fidelity is required for post-processing/FXAA/TAA; MSAA above one sample prevents SSGI/SSR for that view.".into(),
            "TRS key tools reject shared clips, ambiguous tracks and CubicSpline; Morph and skeletal track authoring are not exposed.".into(),
            "Behavior metadata validates configuration; project-specific behavior execution still requires the compiled project preview host. Behavior inspection/configuration is limited to 64 KiB; opaque oversized data is rejected rather than truncated. Tools do not author Rust code or edit/capture runtime state; unknown types can be inspected, copied disabled, reordered or removed, but configuration edits require matching schema metadata.".into(),
            "Shot authoring is static previs metadata: no SceneLogic/Behaviors/simulation, photographic planning semantics, file access, preview rendering or export tools. Deleting a referenced camera retains its Shot with a diagnostic. Query shots to repair or remove stale references; unknown metadata versions cannot be overwritten.".into(),
        ],
        edit_request_schema: edit_request_schema(), query_request_schema: query_request_schema(),
    }
}
