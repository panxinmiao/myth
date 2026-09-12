// ── Blinn-Phong BSDF ────────────────────────────────────────────────────
//
// Classic Blinn-Phong shading model with Schlick Fresnel.
//
// Depends on: core/common.wgsl (RECIPROCAL_PI, F_Schlick, BRDF_Lambert, IncidentLight, GeometricContext, ReflectedLight)

fn G_BlinnPhong_Implicit() -> f32 {
    return 0.25;
}

fn D_BlinnPhong(shininess: f32, dot_nh: f32) -> f32 {
    return RECIPROCAL_PI * ( shininess * 0.5 + 1.0 ) * pow( dot_nh, shininess );
}

fn BRDF_BlinnPhong(
    light_dir: vec3<f32>,
    view_dir: vec3<f32>,
    normal: vec3<f32>,
    specular_color: vec3<f32>,
    shininess: f32,
) -> vec3<f32> {
    let half_dir = normalize(light_dir + view_dir);
    let dot_nh = saturate(dot(normal, half_dir));
    let dot_vh = saturate(dot(view_dir, half_dir));
    let F = F_Schlick(specular_color, 1.0, dot_vh);
    let G = G_BlinnPhong_Implicit();
    let D = D_BlinnPhong(shininess, dot_nh);
    return F * ( G * D );
}

struct SurfaceContext {
    diffuse_color: vec3<f32>,
    specular_shininess: f32,
    specular_color: vec3<f32>,
    specular_strength: f32,
};

/// Constructs a SurfaceContext from explicit parameters.
fn build_phong_material(diffuse: vec3<f32>, specular: vec3<f32>, shininess: f32, strength: f32) -> SurfaceContext {
    var m: SurfaceContext;
    m.diffuse_color = diffuse;
    m.specular_color = specular;
    m.specular_shininess = shininess;
    m.specular_strength = strength;
    return m;
}

fn RE_Direct(
    direct_light: IncidentLight,
    geometry: GeometricContext,
    material: SurfaceContext,
    reflected_light: ptr<function, ReflectedLight>,
) {
    let dot_nl = saturate(dot(geometry.normal, direct_light.direction));
    let irradiance = dot_nl * direct_light.color;
    let direct_diffuse = irradiance * BRDF_Lambert( material.diffuse_color );
    let direct_specular = irradiance * BRDF_BlinnPhong( direct_light.direction, geometry.view_dir, geometry.normal, material.specular_color, material.specular_shininess ) * material.specular_strength;
    (*reflected_light).direct_diffuse += direct_diffuse;
    (*reflected_light).direct_specular += direct_specular;
}

fn RE_IndirectDiffuse(
    irradiance: vec3<f32>,
    geometry: GeometricContext,
    material: SurfaceContext,
    reflected_light: ptr<function, ReflectedLight>,
) {
    let indirect_diffuse = irradiance * BRDF_Lambert( material.diffuse_color );
    (*reflected_light).indirect_diffuse += indirect_diffuse;
}

// Rectangular sources use the same isotropic GGX LTC tables as PBR. Map
// Blinn-Phong shininess to perceptual GGX roughness; this is an explicit
// approximation for area specular, while the diffuse polygon integral is exact.
fn RE_RectArea(
    light: RectAreaSample,
    geometry: GeometricContext,
    material: SurfaceContext,
    reflected_light: ptr<function, ReflectedLight>,
) {
    let roughness = clamp(pow(2.0 / (max(material.specular_shininess, 0.0) + 2.0), 0.25), 0.0, 1.0);
    let identity = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    let diffuse_integral = ltc_polygon_integral(
        geometry.normal, geometry.view_dir, geometry.position, identity, light.corners,
    );
    (*reflected_light).direct_diffuse += light.radiance * material.diffuse_color * diffuse_integral;
    (*reflected_light).direct_specular += light.radiance * material.specular_strength * ltc_specular_integral(
        geometry.normal, geometry.view_dir, geometry.position, light.corners,
        roughness, material.specular_color, 1.0,
    );
}
