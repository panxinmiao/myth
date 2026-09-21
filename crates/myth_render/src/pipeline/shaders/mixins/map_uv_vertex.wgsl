// Base-color UV selection and transform must match in color, depth and shadow passes.
$$ if HAS_MAP is defined
    out.map_uv = (u_material.map_transform * vec3<f32>(in.uv{{MAP_UV or ''}}, 1.0)).xy;
$$ endif
