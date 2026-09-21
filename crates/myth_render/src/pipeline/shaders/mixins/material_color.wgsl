// Shared base color and coverage for main, depth and shadow fragment shaders.
// Requires `varyings` with optional color and map_uv fields, and core/alpha_test.
var diffuse_color = u_material.color;

$$ if HAS_COLOR
    diffuse_color *= varyings.color;
$$ endif

$$ if HAS_MAP
    diffuse_color *= textureSample(t_map, s_map, varyings.map_uv);
$$ endif

var opacity = diffuse_color.a * u_material.opacity;
$$ if ALPHA_MODE == "MASK" or ALPHA_MODE == "BLEND_MASK"
    apply_alpha_test(&opacity, u_material.alpha_test);
$$ endif
diffuse_color.a = opacity;
