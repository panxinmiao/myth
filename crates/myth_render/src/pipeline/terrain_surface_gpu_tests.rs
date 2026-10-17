//! Fixed-camera boundary measurements through the production surface evaluator.
use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use crate::{
    settings::{RendererInitConfig, RendererSettings},
    test_support::SharedTestContext,
};
use glam::{Vec3, Vec4};
use myth_resources::{
    buffer::GpuData,
    material::TerrainPbrUniforms,
    uniforms::{UniformArray, WgslStruct},
};
use myth_terrain::{
    Layer, PageCoord, TerrainMaterialProfile, TerrainWeightAtlas, TerrainWeightSource, WeightPage,
    cook, prepare_weight_atlas,
};
use wgpu::util::DeviceExt;

#[test]
fn terrain_surface_gpu_mixed_lod_edge_and_temporal_fields_are_continuous() {
    let mut root = cook::import_samples(&cook::fixture_input(false))
        .unwrap()
        .root;
    root.grid.max_lod = 1;
    root.layers = [7, 29]
        .map(|id| Layer {
            id,
            name: id.to_string(),
            material_slot: id.to_string(),
            uv_period_m: [4., 4.],
        })
        .to_vec();
    let samples = root.grid.weight_sample_count();
    let side = root.grid.weight_cells as usize + 1;
    let mut fine_weights = vec![0; samples * 2];
    for z in 0..side {
        for x in 0..side {
            let red = if x == 33 { 255 } else { 0 };
            fine_weights[z * side + x] = red;
            fine_weights[samples + z * side + x] = 255 - red;
        }
    }
    let fine = WeightPage {
        palette: vec![7, 29],
        weights: fine_weights,
    };
    let red = WeightPage {
        palette: vec![7],
        weights: vec![255; samples],
    };
    let blue = WeightPage {
        palette: vec![29],
        weights: vec![255; samples],
    };
    let fine_coord = PageCoord {
        lod: 0,
        x: -1,
        z: 0,
    };
    let coarse_coord = PageCoord { lod: 1, x: 0, z: 0 };
    let current = [
        TerrainWeightSource {
            coord: fine_coord,
            weights: &fine,
        },
        TerrainWeightSource {
            coord: coarse_coord,
            weights: &red,
        },
    ];
    let previous = [
        TerrainWeightSource {
            coord: fine_coord,
            weights: &blue,
        },
        TerrainWeightSource {
            coord: coarse_coord,
            weights: &blue,
        },
    ];
    let profile = TerrainMaterialProfile::default();
    let fine_atlas = prepare_weight_atlas(&root, fine_coord, &current, &previous, profile).unwrap();
    let coarse_atlas =
        prepare_weight_atlas(&root, coarse_coord, &current, &previous, profile).unwrap();
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        128,
        4,
        None,
    ))
    .unwrap();
    let source = ShaderGenerator::generate_custom_shader(
        "terrain_surface_boundary_gpu",
        &format!(
            r"
{}
struct Camera {{ camera_position:vec3f }};
@group(0) @binding(0) var<uniform> u_material:TerrainTestMaterial;
@group(0) @binding(1) var t_terrain_weights:texture_2d_array<f32>;
@group(0) @binding(2) var s_terrain_weights:sampler;
@group(0) @binding(3) var t_terrain_albedo:texture_2d_array<f32>;
@group(0) @binding(4) var s_terrain_albedo:sampler;
@group(0) @binding(5) var t_terrain_normal_pbr:texture_2d_array<f32>;
@group(0) @binding(6) var s_terrain_normal_pbr:sampler;
@group(0) @binding(7) var<uniform> u_render_state:Camera;
@group(0) @binding(8) var<uniform> parameters:vec4f;
{{$ include 'core/full_screen_vertex' $}}
{{$ include 'modules/terrain_surface' $}}
@fragment fn fs_main(in:VertexOutput)->@location(0) vec4f {{
    let z = in.position.x / 128.0;
    var uv = vec2f(1.0, z);
    if parameters.y > 0.5 {{ uv = vec2f(0.0,z * 0.5); }}
    if in.position.y > 3.0 {{
        uv = vec2f(f32(u32(in.position.x) % 65u) / 64.0,0.375);
        if parameters.z == 1.0 {{ uv.x = floor(in.position.x) / 128.0; }}
    }}
    let edge_t = in.position.x / (128.0 * 64.0);
    if parameters.z == 2.0 {{
        let delta = (in.position.x - 64.0) * 0.000001;
        uv = vec2f(0.5 / 64.0 + delta, 0.5 / 64.0 - delta);
    }}
    if parameters.z == 3.0 {{ uv = vec2f(0.0, edge_t); }}
    if parameters.z == 4.0 {{ uv = vec2f(edge_t, 0.0); }}
    if parameters.z == 5.0 {{ uv = vec2f(1.0, edge_t * 0.5); }}
    if parameters.z == 6.0 {{ uv = vec2f(edge_t * 0.5, 1.0); }}
    let surface = evaluate_terrain_surface(uv,vec3f(0.0,0.0,z * 32.0),vec3f(0.0,1.0,0.0),parameters.x);
    if in.position.y < 1.0 {{ return vec4f(surface.color,1.0); }}
    if in.position.y < 2.0 {{ return vec4f(surface.normal,1.0); }}
    if in.position.y < 3.0 {{ return vec4f(surface.roughness,surface.metalness,0.0,1.0); }}
    return vec4f(surface.color,1.0);
}}
",
            TerrainPbrUniforms::wgsl_struct_def("TerrainTestMaterial")
        ),
        &ShaderCompilationOptions::default(),
    );
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("terrain fixed boundary"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("terrain fixed boundary"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let render = |atlas: &TerrainWeightAtlas,
                  coarse: bool,
                  alpha: f32,
                  sampling_mode: f32|
     -> Vec<[f32; 4]> {
        let mut material = TerrainPbrUniforms {
            layer_count: atlas.palette.len() as u32,
            weight_cells: 64.,
            detail_start: 1000.,
            detail_end: 2000.,
            weight_fields: Vec4::new(
                atlas.current_count as f32,
                atlas.previous_count as f32,
                0.,
                0.,
            ),
            weight_rects: UniformArray::new([Vec4::ZERO; 32]),
            weight_meta: UniformArray::new([Vec4::ZERO; 32]),
            layer_colors: UniformArray::new([Vec4::ZERO; 4]),
            layer_uv: UniformArray::new([Vec4::new(0., 0., 1., 1.); 4]),
            layer_params: UniformArray::new([Vec4::ONE; 4]),
            ..Default::default()
        };
        for (i, rect) in atlas.rects.iter().enumerate() {
            material.weight_rects[i] = Vec4::from_array(*rect);
            material.weight_meta[i] = Vec4::new(atlas.lods[i] as f32, 0., 0., 0.);
        }
        // Channels belong to this atlas's local stable-ID palette. In
        // particular, a blue-only control uses channel zero for layer 29.
        let mut albedo_pixels = Vec::new();
        let mut normal_pixels = Vec::new();
        for (slot, id) in atlas.palette.iter().enumerate() {
            let (color, albedo, normal) = match id {
                7 => (
                    Vec4::new(1., 0., 0., 1.),
                    [255, 255, 255, 26],
                    [178, 128, 240, 204],
                ),
                29 => (
                    Vec4::new(0., 0., 1., 1.),
                    [255, 255, 255, 179],
                    [128, 168, 220, 51],
                ),
                _ => panic!("unexpected fixture layer {id}"),
            };
            material.layer_colors[slot] = color;
            albedo_pixels.extend(albedo);
            normal_pixels.extend(normal);
        }
        let uniform = |bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let material_buffer = uniform(material.as_bytes());
        let camera_buffer = uniform(bytemuck::bytes_of(&[0f32, 10., 0., 0.]));
        let params_buffer = uniform(bytemuck::bytes_of(&[
            alpha,
            if coarse { 1. } else { 0. },
            sampling_mode,
            0.,
        ]));
        let texture = |width, height, layers, data: &[u8]| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            gpu.queue.write_texture(
                t.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers,
                },
            );
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let weights = texture(
            atlas.side,
            atlas.side,
            atlas.rects.len() as u32,
            &atlas.rgba,
        );
        let colors = texture(1, 1, material.layer_count, &albedo_pixels);
        let normals = texture(1, 1, material.layer_count, &normal_pixels);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: material_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&weights),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&colors),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&normals),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });
        let size = wgpu::Extent3d {
            width: 128,
            height: 4,
            depth_or_array_layers: 1,
        };
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 128 * 4 * 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(128 * 16),
                    rows_per_image: Some(4),
                },
            },
            size,
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        bytemuck::cast_slice::<u8, [f32; 4]>(&readback.slice(..).get_mapped_range()).to_vec()
    };
    let normal = |x: f32, y: f32, z: f32| {
        let x = x / 255. * 2. - 1.;
        let y = y / 255. * 2. - 1.;
        let z = z / 255. * 2. - 1.;
        Vec3::new(x, z, y).normalize()
    };
    for alpha in [0., 0.25, 0.5, 0.75, 1.] {
        let fine = render(&fine_atlas, false, alpha, 0.);
        let coarse = render(&coarse_atlas, true, alpha, 0.);
        let expected_normal = (normal(128., 168., 220.) * (1. - alpha)
            + normal(178., 128., 240.) * alpha)
            .normalize();
        for x in 0..128 {
            for row in 0..3 {
                for channel in 0..4 {
                    assert!(
                        (fine[row * 128 + x][channel] - coarse[row * 128 + x][channel]).abs()
                            < 2e-6,
                        "boundary mismatch alpha={alpha} row={row} x={x}"
                    );
                }
            }
            assert!(
                (fine[x][0] - alpha).abs() < 2e-6 && (fine[x][2] - (1. - alpha)).abs() < 2e-6,
                "wrong temporal color"
            );
            assert!(
                Vec3::from_slice(&fine[128 + x][..3]).distance(expected_normal) < 2e-6,
                "wrong temporal normal"
            );
            assert!(
                (fine[256 + x][0] - (0.2 + 0.6 * alpha)).abs() < 2e-6,
                "wrong temporal roughness"
            );
            assert!(
                (fine[256 + x][1] - (179. + (26. - 179.) * alpha) / 255.).abs() < 2e-6,
                "wrong temporal metalness"
            );
        }
        if alpha == 1. {
            assert!(
                fine[384 + 33][0] > 0.9999 && fine[384 + 32][2] > 0.9999,
                "W>N subcell stripe was blurred away"
            );
        }
    }
    // Geometry, camera, UVs, lighting and W remain unchanged. Selecting four
    // LOD0 weight pages for this LOD1 patch restores a half-coarse-texel stripe
    // that its coarse WGHT page cannot represent. This is separate from W>N.
    let fixed_geometry = PageCoord {
        lod: 1,
        x: -1,
        z: 0,
    };
    let coarse_field = [TerrainWeightSource {
        coord: fixed_geometry,
        weights: &blue,
    }];
    let fine_field: Vec<_> = [-2, -1]
        .into_iter()
        .flat_map(|x| [0, 1].into_iter().map(move |z| PageCoord { lod: 0, x, z }))
        .map(|coord| TerrainWeightSource {
            coord,
            weights: if coord.x == -1 { &fine } else { &blue },
        })
        .collect();
    let coarse_weights =
        prepare_weight_atlas(&root, fixed_geometry, &coarse_field, &[], profile).unwrap();
    let fine_weights =
        prepare_weight_atlas(&root, fixed_geometry, &fine_field, &[], profile).unwrap();
    let before = render(&coarse_weights, false, 1., 1.);
    let after = render(&fine_weights, false, 1., 1.);
    assert!(
        before[384 + 97][2] > 0.9999,
        "coarse control must lose the fine stripe"
    );
    assert!(
        after[384 + 97][0] > 0.9999 && after[384 + 96][2] > 0.9999 && after[384 + 98][2] > 0.9999,
        "independent finer weight LOD did not recover the stripe on unchanged geometry"
    );

    // A valid 2:1 quadtree corner: four LOD0 siblings, two LOD1 side
    // neighbours and the diagonally touching LOD2 page. Both coarse edge
    // fields share their blue corner but ramp red at different rates. A
    // winner-takes-most seam blend jumps across the equal-influence diagonal.
    let mut corner_root = root.clone();
    corner_root.grid.max_lod = 2;
    corner_root.base_tile_bounds = myth_terrain::TileBounds {
        min_x: -4,
        min_z: -4,
        max_x_exclusive: 2,
        max_z_exclusive: 2,
    };
    let ramp = |along_z: bool| {
        let mut weights = vec![0; samples * 2];
        for z in 0..side {
            for x in 0..side {
                let red = if along_z {
                    (z * 255).min(255)
                } else {
                    (x * 128).min(255)
                } as u8;
                weights[z * side + x] = red;
                weights[samples + z * side + x] = 255 - red;
            }
        }
        WeightPage {
            palette: vec![7, 29],
            weights,
        }
    };
    let left_weights = ramp(true);
    let bottom_weights = ramp(false);
    let fine_corner = PageCoord { lod: 0, x: 0, z: 0 };
    let left_corner = PageCoord {
        lod: 1,
        x: -1,
        z: 0,
    };
    let bottom_corner = PageCoord {
        lod: 1,
        x: 0,
        z: -1,
    };
    let mut corner_sources = vec![
        TerrainWeightSource {
            coord: left_corner,
            weights: &left_weights,
        },
        TerrainWeightSource {
            coord: bottom_corner,
            weights: &bottom_weights,
        },
        TerrainWeightSource {
            coord: PageCoord {
                lod: 2,
                x: -1,
                z: -1,
            },
            weights: &blue,
        },
    ];
    for x in 0..2 {
        for z in 0..2 {
            corner_sources.push(TerrainWeightSource {
                coord: PageCoord { lod: 0, x, z },
                weights: &blue,
            });
        }
    }
    let atlas =
        |coord| prepare_weight_atlas(&corner_root, coord, &corner_sources, &[], profile).unwrap();
    let fine_corner_atlas = atlas(fine_corner);
    let diagonal = render(&fine_corner_atlas, false, 1., 2.);
    assert!(
        diagonal[64][0] > 0.001,
        "the corner fixture must contain a visible non-default mixture"
    );
    for row in 0..3 {
        for x in 1..128 {
            for channel in 0..3 {
                assert!(
                    (diagonal[row * 128 + x][channel] - diagonal[row * 128 + x - 1][channel]).abs()
                        < 0.002,
                    "coarse-neighbour selection jumps across corner diagonal, row={row} x={x}"
                );
            }
        }
    }
    for (fine_mode, coarse_mode, coarse_coord) in [(3., 5., left_corner), (4., 6., bottom_corner)] {
        let fine_edge = render(&fine_corner_atlas, false, 1., fine_mode);
        let coarse_edge = render(&atlas(coarse_coord), false, 1., coarse_mode);
        for row in 0..3 {
            for x in 0..128 {
                for channel in 0..4 {
                    assert!(
                        (fine_edge[row * 128 + x][channel] - coarse_edge[row * 128 + x][channel])
                            .abs()
                            < 2e-6,
                        "corner correction must retain the exact shared coarse field, mode={fine_mode} row={row} x={x}"
                    );
                }
            }
        }
    }
}
