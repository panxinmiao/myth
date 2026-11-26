$$ if HAS_TERRAIN_MORPH_POSITION
    $$ if HAS_TERRAIN_MORPH_BLEND or not USE_TERRAIN_MATERIAL
    let terrain_morph_phase = in.terrain_morph_blend;
    $$ else
    let terrain_morph_phase = u_material.weight_fields.zw;
    $$ endif
$$ elif USE_TERRAIN_MATERIAL
    let terrain_morph_phase = vec2f(1.0);
$$ endif
