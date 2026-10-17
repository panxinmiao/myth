// ── Depth Prepass / Shadow Pass Entry Point ─────────────────────────────
//
// Renders depth-only, with optional normal/velocity output for screen-
// space effects (SSAO, TAA).  Also used as shadow pass geometry shader.

{{ vertex_input_code }}
{{ binding_code }}
{{ scene_lighting_structs }}
{$ include 'modules/geometry/morphing' $}
{$ include 'modules/geometry/skinning' $}
{$ include 'core/alpha_test' $}
$$ if USE_TERRAIN_MATERIAL and OUTPUT_NORMAL
{$ include 'modules/terrain_surface' $}
$$ endif

$$ if USE_GPU_SCENE is defined
{$ include 'modules/gpu_scene_transform' $}
$$ endif

struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
    $$ if USE_TERRAIN_MATERIAL and OUTPUT_NORMAL
    @location({{ loc.next() }}) terrain_uv: vec2<f32>,
    @location({{ loc.next() }}) terrain_world_position: vec3<f32>,
    @location({{ loc.next() }}) terrain_phase: f32,
    $$ endif
    $$ if HAS_MAP
    @location({{ loc.next() }}) map_uv: vec2<f32>,
    $$ endif
    $$ if HAS_COLOR
    @location({{ loc.next() }}) color: vec4<f32>,
    $$ endif
    $$ if OUTPUT_NORMAL and HAS_NORMAL
    @location({{ loc.next() }}) world_normal: vec3<f32>,
    $$ endif
    $$ if HAS_VELOCITY_TARGET is defined
    @location({{ loc.next() }}) curr_unjittered_clip_position: vec4<f32>,
    @location({{ loc.next() }}) prev_clip_position: vec4<f32>,
    $$ endif
};

@vertex
$$ if USE_GPU_SCENE is defined
fn vs_main(in: VertexInput, @builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> VertexOutput {
$$ else
fn vs_main(in: VertexInput, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
$$ endif
    var out: VertexOutput;
    $$ if USE_TERRAIN_MATERIAL and OUTPUT_NORMAL
        $$ if HAS_TERRAIN_MORPH_POSITION
    out.terrain_phase = in.terrain_morph_blend.x;
        $$ else
    out.terrain_phase = 1.0;
        $$ endif
    $$ endif

    var local_position = vec3<f32>(in.position.xyz);

    $$ if HAS_VELOCITY_TARGET is defined
    var prev_local_position = vec3<f32>(in.position.xyz);
    $$ endif

    $$ if OUTPUT_NORMAL and HAS_NORMAL
    var local_normal = vec3<f32>(in.normal.xyz);
    $$ endif

    $$ if HAS_TERRAIN_MORPH_POSITION
    local_position = mix(in.terrain_morph_position, in.position.xyz, in.terrain_morph_blend.x);
        $$ if HAS_VELOCITY_TARGET
    prev_local_position = mix(in.terrain_morph_position, in.position.xyz, in.terrain_morph_blend.y);
        $$ endif
        $$ if OUTPUT_NORMAL and HAS_NORMAL and HAS_TERRAIN_MORPH_NORMAL
    local_normal = normalize(mix(in.terrain_morph_normal, in.normal.xyz, in.terrain_morph_blend.x));
        $$ endif
    $$ endif

    // ── Morph Target Blending ────────────────────────────────────────
    $$ if HAS_MORPH_TARGETS
        let morphed = apply_morph_targets(
            vertex_index,
            local_position,
            $$ if HAS_VELOCITY_TARGET is defined
            prev_local_position,
            $$ endif
            $$ if HAS_MORPH_NORMALS and HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
            local_normal,
            $$ endif
        );
        local_position = morphed.position;
        $$ if HAS_VELOCITY_TARGET is defined
        prev_local_position = morphed.prev_position;
        $$ endif
        $$ if HAS_MORPH_NORMALS and HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
        local_normal = morphed.normal;
        $$ endif
    $$ endif

    var local_pos = vec4<f32>(local_position, 1.0);
    $$ if HAS_VELOCITY_TARGET is defined
    var prev_local_pos = vec4<f32>(prev_local_position, 1.0);
    $$ endif

    // ── Skeletal Skinning ────────────────────────────────────────────
    $$ if HAS_SKINNING and SUPPORT_SKINNING
        let skinned = compute_skinned_vertex(
            local_pos,
            $$ if HAS_VELOCITY_TARGET is defined
            prev_local_pos,
            $$ endif
            $$ if HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
            local_normal,
            $$ endif
            vec4<u32>(in.joints),
            in.weights,
        );
        local_pos = skinned.position;
        $$ if HAS_VELOCITY_TARGET is defined
        prev_local_pos = skinned.prev_position;
        $$ endif
        $$ if HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
        local_normal = skinned.normal;
        $$ endif
    $$ endif

    $$ if USE_GPU_SCENE is defined
    let gpu_scene_visible = st_gpu_scene_visible_instances[instance_index];
    let gpu_scene_slot = gpu_scene_visible.slot;
    let model_world_matrix = st_gpu_scene_instances[gpu_scene_slot].world_matrix;
        $$ if HAS_VELOCITY_TARGET is defined
    let model_previous_world_matrix = st_gpu_scene_instances[gpu_scene_slot].previous_world_matrix;
        $$ endif
        $$ if OUTPUT_NORMAL and HAS_NORMAL
    let model_normal_matrix = gpu_scene_normal_matrix_from_inverse(
        st_gpu_scene_instances[gpu_scene_slot].world_matrix_inverse,
    );
        $$ endif
    $$ else
    let model_world_matrix = u_model.world_matrix;
        $$ if HAS_VELOCITY_TARGET is defined
    let model_previous_world_matrix = u_model.previous_world_matrix;
        $$ endif
        $$ if OUTPUT_NORMAL and HAS_NORMAL
    let model_normal_matrix = u_model.normal_matrix;
        $$ endif
    $$ endif

    let world_pos = model_world_matrix * local_pos;
    $$ if USE_TERRAIN_MATERIAL and OUTPUT_NORMAL
    out.terrain_uv = in.uv;
    out.terrain_world_position = world_pos.xyz / world_pos.w;
    $$ endif

    $$ if SHADOW_PASS
    out.position = u_shadow_light.view_projection * world_pos;
    $$ elif UNJITTERED_DEPTH
    out.position = u_render_state.unjittered_view_projection * world_pos;
    $$ else
    out.position = u_render_state.view_projection * world_pos;
    $$ endif

    $$ if HAS_VELOCITY_TARGET is defined
    let prev_world_pos = model_previous_world_matrix * prev_local_pos;
    out.prev_clip_position = u_render_state.prev_unjittered_view_projection * prev_world_pos;
    out.curr_unjittered_clip_position = u_render_state.unjittered_view_projection * world_pos;
    $$ endif

    {$ include 'mixins/map_uv_vertex' $}
    $$ if HAS_COLOR
    out.color = in.color;
    $$ endif

    $$ if OUTPUT_NORMAL and HAS_NORMAL
    out.world_normal = normalize(model_normal_matrix * local_normal);
    $$ endif

    return out;
}

$$ if HAS_VELOCITY_TARGET is defined
// Preserve previous surface depth for rigid, skinned and morphed geometry.
// Reject before division, including points behind the previous camera. A finite
// out-of-screen sentinel also protects other consumers that only read XY.
fn temporal_motion(current: vec4<f32>, previous: vec4<f32>) -> vec4<f32> {
    if (current.w <= 0.000001 || previous.w <= 0.000001
        || previous.z <= 0.0 || previous.z > previous.w
        || any(abs(previous.xy) > vec2<f32>(previous.w * 3.0))) {
        return vec4<f32>(2.0, 2.0, 0.0, 0.0);
    }
    let velocity = (current.xy / current.w - previous.xy / previous.w) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(clamp(velocity, vec2<f32>(-2.0), vec2<f32>(2.0)), previous.z / previous.w, 1.0);
}
$$ endif

$$ if OUTPUT_NORMAL

struct FragmentOutput {
    @location(0) normal: vec4<f32>,

    $$ if OUTPUT_FEATURE_ID is defined
    @location(1) feature_id: vec2<u32>,
    $$ endif

    $$ if HAS_VELOCITY_TARGET is defined
        $$ if OUTPUT_FEATURE_ID is defined
    @location(2) velocity: vec4<f32>,
        $$ else
    @location(1) velocity: vec4<f32>,
        $$ endif
    $$ endif
};

@fragment
fn fs_main(varyings: VertexOutput) -> FragmentOutput {
    $$ if ALPHA_MODE == "MASK" or ALPHA_MODE == "BLEND_MASK"
    {$ include 'mixins/material_color' $}
    $$ endif

    var out: FragmentOutput;

    $$ if HAS_NORMAL
        $$ if USE_TERRAIN_MATERIAL
    let terrain_surface = evaluate_terrain_surface(varyings.terrain_uv, varyings.terrain_world_position, varyings.world_normal, varyings.terrain_phase);
    let view_normal = normalize((u_render_state.view_matrix * vec4f(terrain_surface.normal, 0.0)).xyz);
        $$ else
    let view_normal = normalize((u_render_state.view_matrix * vec4<f32>(varyings.world_normal, 0.0)).xyz);
        $$ endif
    out.normal = vec4<f32>(view_normal * 0.5 + 0.5, 1.0);
    $$ else
    out.normal = vec4<f32>(0.5, 0.5, 1.0, 1.0);
    $$ endif

    $$ if OUTPUT_FEATURE_ID is defined
    out.feature_id = vec2<u32>(u_material.sss_id, u_material.ssr_id);
    $$ endif

    $$ if HAS_VELOCITY_TARGET is defined
    out.velocity = temporal_motion(varyings.curr_unjittered_clip_position, varyings.prev_clip_position);
    $$ endif

    return out;
}

$$ elif HAS_VELOCITY_TARGET is defined

struct FragmentOutput {
    @location(0) velocity: vec4<f32>,
};

@fragment
fn fs_main(varyings: VertexOutput) -> FragmentOutput {
    $$ if ALPHA_MODE == "MASK" or ALPHA_MODE == "BLEND_MASK"
    {$ include 'mixins/material_color' $}
    $$ endif

    var out: FragmentOutput;
    out.velocity = temporal_motion(varyings.curr_unjittered_clip_position, varyings.prev_clip_position);
    return out;
}

$$ else

@fragment
fn fs_main(varyings: VertexOutput) {
    $$ if ALPHA_MODE == "MASK" or ALPHA_MODE == "BLEND_MASK"
    {$ include 'mixins/material_color' $}
    $$ endif
}

$$ endif
