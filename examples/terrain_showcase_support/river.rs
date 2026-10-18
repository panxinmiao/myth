//! Example-owned, static surface accents around a few shallow river reaches.
//! These thin, broken ribbons add local foam and ripple scale cues to the P8
//! opaque water surface; they do not simulate flow, depth absorption or refraction.
use myth::assets::AssetServer;
use myth::prelude::*;
use myth::resources::{Attribute, ImageDimension, PixelFormat, TextureSampler, VertexFormat};

use crate::world;

/// Match the actual four-metre P8 polyline rather than the analytic author
/// curve. The cross-section is horizontal, as on the streamed water mesh.
fn water_point(z: f64, offset: f64) -> Vec3 {
    let start = (z / 4.).floor() * 4.;
    let a = Vec2::new(world::river_x(start) as f32, start as f32);
    let b = Vec2::new(world::river_x(start + 4.) as f32, (start + 4.) as f32);
    let center = a.lerp(b, ((z - start) / 4.) as f32);
    let along = (b - a).normalize();
    let across = Vec2::new(along.y, -along.x);
    let position = center + across * offset as f32;
    Vec3::new(
        position.x,
        (world::floor(z) - 0.45 + 0.016) as f32,
        position.y,
    )
}

fn foam_map(assets: &AssetServer) -> TextureHandle {
    let (width, height) = (128_u32, 32_u32);
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / (width - 1) as f32;
            let v = y as f32 / (height - 1) as f32;
            // Rounded ends and feathered sides avoid hard white strips. The
            // uneven longitudinal envelope keeps each curve visibly broken.
            let ends = (u * 11.).min((1. - u) * 11.).clamp(0., 1.);
            let sides = (1. - (v * 2. - 1.).abs()).powf(1.8);
            let breakup =
                ((u * 37. + (u * 13.).sin() * 2.).sin() * 0.5 + 0.5).powf(0.8) * 0.85 + 0.15;
            let alpha = (ends * sides * breakup * 215.).round() as u8;
            pixels.extend([255, 255, 255, alpha]);
        }
    }
    let image = assets.images.add(Image::new(
        width,
        height,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(pixels),
    ));
    let mut texture = Texture::new_2d(Some("Cedar shallow-water foam"), image);
    texture.color_space = ColorSpace::Srgb;
    texture.generate_mipmaps = true;
    texture.sampler = TextureSampler::LINEAR_CLAMP;
    assets.textures.add(texture)
}

pub fn build(scene: &mut Scene, assets: &AssetServer) {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    // A few asymmetric shoal groups, leaving most of the river clear. Values
    // are (reach, across offset, length, half-width, bend, seed phase).
    // The nearest accents are only 3–6 cm wide and never span the channel.
    for (z, offset, length, half_width, bend, phase) in [
        (146., -2.4, 1.7, 0.023, 0.14, 0.4),
        (148.3, -1.1, 0.9, 0.018, -0.08, 1.9),
        (152.7, 0.6, 2.3, 0.028, 0.19, 2.6),
        (155.1, 1.7, 1.1, 0.019, -0.12, 0.8),
        (169.4, -2.1, 1.6, 0.024, 0.16, 2.1),
        (172.2, -0.7, 2.6, 0.031, -0.21, 0.2),
        (174.1, 0.2, 1.0, 0.018, 0.09, 1.4),
        (178.6, 2.0, 2.1, 0.025, -0.14, 2.9),
        (187.2, -1.4, 1.4, 0.020, 0.12, 0.7),
        (222.5, 1.2, 2.8, 0.027, 0.20, 1.6),
        (225.1, -0.4, 1.3, 0.021, -0.11, 2.3),
        (240.6, -1.7, 2.0, 0.026, 0.17, 0.9),
        (244.2, 0.8, 1.1, 0.018, -0.08, 2.7),
    ] {
        let point = |t: f64| {
            water_point(
                z + t * length,
                offset + bend * (t * std::f64::consts::PI + phase).sin(),
            )
        };
        let segments = 20;
        let base = positions.len() as u32;
        for i in 0..=segments {
            let t = f64::from(i) / f64::from(segments);
            let center = point(t);
            let tangent = (point((t + 0.005).min(1.)) - point((t - 0.005).max(0.))).normalize();
            let across = Vec3::new(tangent.z, 0., -tangent.x).normalize();
            let normal = tangent.cross(across).normalize();
            let width = half_width * (0.72 + 0.28 * (t * 11. + phase).sin());
            for (side, v) in [(-1., 0.), (1., 1.)] {
                positions.push((center + across * (side * width) as f32).to_array());
                normals.push(normal.to_array());
                uvs.push([t as f32, v]);
            }
            if i < segments {
                let a = base + i as u32 * 2;
                indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
            }
        }
    }
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(&positions, VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "normal",
        Attribute::new_planar(&normals, VertexFormat::Float32x3),
    );
    geometry.set_attribute("uv", Attribute::new_planar(&uvs, VertexFormat::Float32x2));
    geometry.set_indices_u32(&indices);
    let material = PhysicalMaterial::new(Vec4::new(0.38, 0.45, 0.40, 1.))
        .with_map(foam_map(assets))
        .with_opacity(0.32)
        .with_roughness(0.72)
        .with_metalness(0.)
        .with_side(Side::Double)
        .with_alpha_mode(AlphaMode::Blend);
    material.settings_mut().depth_write = false;
    let node = scene.add_mesh(Mesh::new(
        assets.geometries.add(geometry),
        assets.materials.add(material),
    ));
    // Depth testing lets the authored banks and bridge occlude the accents.
    // Transparent foam does not cast a second, ribbon-shaped shadow.
    scene.edit_node(node).set_shadows(false, true);
}
