//! A GPU-written local-light track with matching single-draw visible emitters.
use bytemuck::{Pod, Zeroable};
use myth::prelude::*;
use myth::renderer::{
    core::gpu::Tracked,
    graph::{
        composer::{FrameComposer, GpuLightBuffers},
        core::{BufferDesc, ComputePassBuilder, TemplateComputePass},
    },
    pipeline::ShaderCompilationOptions,
};
use myth::resources::uniforms::{
    GpuLightStorage, LightBufferMetadata, scene_lighting_structs_wgsl,
};
use myth_resources::myth_material;

pub const DESKTOP_LIGHT_COUNT: u32 = 2048;
pub const MOBILE_LIGHT_COUNT: u32 = 512;

/// Cluster tiles use physical surface pixels, so small desktop render targets
/// need the same compact field as portrait/mobile views.
#[must_use]
pub fn select_light_count(width: u32, height: u32, mobile: bool) -> u32 {
    if mobile || width.min(height) < 640 || u64::from(width) * 4 < u64::from(height) * 3 {
        MOBILE_LIGHT_COUNT
    } else {
        DESKTOP_LIGHT_COUNT
    }
}

const WORKGROUP_SIZE: u32 = 64;
const FIELD: &str = include_str!("field.wgsl");
const EMITTER_TEMPLATE: &str = concat!(
    include_str!("field.wgsl"),
    "\n",
    include_str!("emitters.wgsl")
);
const COMPUTE_TEMPLATE: &str = r"
{{ scene_lighting_structs }}
{{ tide_field }}
struct TideParams { time: f32, preset: u32, count: u32, _pad: u32, field_world: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u_params: TideParams;
@group(0) @binding(1) var<storage, read_write> metadata: LightBufferMetadata;
@group(0) @binding(2) var<storage, read_write> lights: array<Struct_lights>;
@group(0) @binding(3) var<storage, read_write> indirect_count: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_params.count) { return; }
    if (gid.x == 0u) {
        metadata.total_light_count = u_params.count;
        metadata.active_local_light_count = u_params.count;
        metadata.reserved_0 = 0u;
        metadata.reserved_1 = 0u;
        indirect_count[0] = u_params.count;
    }
    let stride = 2048u / u_params.count;
    let logical_index = gid.x * stride + (gid.x / 2u) % stride;
    let sample = tide_sample(logical_index, u_params.time, u_params.preset);
    var light: Struct_lights;
    light.color = sample.color;
    light.intensity = sample.intensity;
    light.position = (u_params.field_world * vec4<f32>(sample.position, 1.0)).xyz;
    let world_scale = max(length(u_params.field_world[0].xyz), max(length(u_params.field_world[1].xyz), length(u_params.field_world[2].xyz)));
    light.range = sample.range * world_scale;
    light.direction = vec3<f32>(0.0, -1.0, 0.0);
    light.decay = 2.0;
    light.light_type = 1u;
    light.flags = 0u;
    light.shadow_layer_index = -1;
    light.point_shadow_index = -1;
    lights[gid.x] = light;
}
";

#[myth_material(shader = "lumen_tides/emitters", shader_template_src = EMITTER_TEMPLATE)]
pub struct EmitterMaterial {
    #[uniform(default = "Vec4::ZERO")]
    pub field: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TideParams {
    time: f32,
    preset: u32,
    count: u32,
    pad: u32,
    field_world: [[f32; 4]; 4],
}

pub struct GpuLightField {
    pass: TemplateComputePass,
    params: Tracked<wgpu::Buffer>,
    material: MaterialHandle,
    pub count: u32,
    time: f32,
    preset: u32,
    world: Mat4,
}

impl GpuLightField {
    pub fn new(engine: &mut Engine, count: u32) -> Self {
        let geometry = engine
            .assets
            .geometries
            .add(emitter_geometry(DESKTOP_LIGHT_COUNT));
        let material = engine.assets.materials.add(emitter_material(count));
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .expect("active showcase scene");
        let emitters = scene.add_mesh(Mesh::new(geometry, material));
        scene.edit_node(emitters).set_shadows(false, false);
        Self::for_material(&mut engine.renderer, material, count)
    }

    /// Build GPU resources around an already loaded, persistent emitter asset.
    pub fn for_material(
        renderer: &mut myth::Renderer,
        material: MaterialHandle,
        count: u32,
    ) -> Self {
        assert!(matches!(count, DESKTOP_LIGHT_COUNT | MOBILE_LIGHT_COUNT));
        let mut options = ShaderCompilationOptions::default();
        options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
        options.inject_code("tide_field", FIELD);
        let pass = ComputePassBuilder::new("Lumen Tide Light Pipeline")
            .inline_shader_template("lumen_tides/generate_lights", COMPUTE_TEMPLATE)
            .shader_options(options)
            .bind_uniform_buffer(0, 0, wgpu::ShaderStages::COMPUTE)
            .bind_storage_buffer(0, 1, wgpu::ShaderStages::COMPUTE, false)
            .bind_storage_buffer(0, 2, wgpu::ShaderStages::COMPUTE, false)
            .bind_storage_buffer(0, 3, wgpu::ShaderStages::COMPUTE, false)
            .build(renderer);
        let context = renderer.wgpu_ctx().expect("initialized showcase renderer");
        let params = Tracked::new(context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Lumen Tide Params"),
            size: std::mem::size_of::<TideParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        Self {
            pass,
            params,
            material,
            count,
            time: 0.0,
            preset: 0,
            world: Mat4::IDENTITY,
        }
    }

    #[allow(dead_code, reason = "Capture selects a fixed tier before rendering")]
    pub fn set_count(&mut self, count: u32) -> bool {
        assert!(matches!(count, DESKTOP_LIGHT_COUNT | MOBILE_LIGHT_COUNT));
        let changed = self.count != count;
        self.count = count;
        changed
    }

    pub fn update(&mut self, engine: &mut Engine, time: f32, preset: u32) {
        self.update_assets(&engine.assets, time, preset);
    }

    pub fn update_assets(&mut self, assets: &myth::assets::AssetServer, time: f32, preset: u32) {
        self.time = time.rem_euclid(12.0);
        self.preset = preset;
        if let Some(material) = assets.materials.get(self.material)
            && let Some(material) = material.as_custom::<EmitterMaterial>()
        {
            material.set_field(Vec4::new(self.time, preset as f32, self.count as f32, 0.0));
        }
    }

    /// Keep light positions/ranges aligned with the visible emitter node.
    #[allow(
        dead_code,
        reason = "Standalone showcase keeps an identity field; editor instances can transform it"
    )]
    pub fn set_world_transform(&mut self, world: Mat4) {
        self.world = world;
    }

    pub fn render(&self, engine: &mut Engine, enabled: bool) {
        self.upload(&engine.renderer);
        let Some(composer) = engine.compose_frame() else {
            return;
        };
        self.inject(composer, enabled).render();
    }

    /// Upload before borrowing the renderer for frame composition.
    pub fn upload(&self, renderer: &myth::Renderer) {
        if let Some(context) = renderer.wgpu_ctx() {
            context.queue.write_buffer(
                &self.params,
                0,
                bytemuck::bytes_of(&TideParams {
                    time: self.time,
                    preset: self.preset,
                    count: self.count,
                    pad: 0,
                    field_world: self.world.to_cols_array_2d(),
                }),
            );
        }
    }

    /// Retain the host's existing post-processing and terminal UI pass chain.
    #[must_use]
    pub fn inject<'a>(&'a self, composer: FrameComposer<'a>, enabled: bool) -> FrameComposer<'a> {
        let pass = &self.pass;
        let params = &self.params;
        let count = self.count;
        composer.inject_gpu_local_lights(move |ctx| {
            if !enabled {
                return None;
            }
            Some(ctx.with_group("Lumen_Tide_Lights", |ctx| {
                ctx.graph.add_pass("Lumen_Tide_Light_Generate", |builder| {
                    let metadata = builder.create_buffer(
                        "Lumen_Tide_Metadata",
                        BufferDesc::new(
                            std::mem::size_of::<LightBufferMetadata>() as u64,
                            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
                        ),
                    );
                    let lights = builder.create_buffer(
                        "Lumen_Tide_Lights",
                        BufferDesc::new(
                            u64::from(count) * std::mem::size_of::<GpuLightStorage>() as u64,
                            wgpu::BufferUsages::STORAGE,
                        ),
                    );
                    let indirect = builder.create_buffer(
                        "Lumen_Tide_Count",
                        BufferDesc::new(4, wgpu::BufferUsages::STORAGE),
                    );
                    let node = pass.build_node(
                        builder,
                        "Lumen Tide Generate",
                        [count.div_ceil(WORKGROUP_SIZE), 1, 1],
                        Some("Lumen Tide BG"),
                        |bindings| {
                            bindings.bind_tracked_buffer(0, 0, params);
                            bindings.bind_buffer(0, 1, metadata);
                            bindings.bind_buffer(0, 2, lights);
                            bindings.bind_buffer(0, 3, indirect);
                        },
                    );
                    (
                        node,
                        GpuLightBuffers {
                            light_metadata: metadata,
                            light_storage: lights,
                            indirect_count_buffer: Some(indirect),
                        },
                    )
                })
            }))
        })
    }
}

/// Keep one geometry across responsive tier changes. The vertex shader clips
/// unselected IDs using the same interleaved map as the compute producer.
#[must_use]
pub fn emitter_geometry(count: u32) -> Geometry {
    let corners: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let faces = [
        0u32, 2, 4, 4, 2, 1, 1, 2, 5, 5, 2, 0, 4, 3, 0, 1, 3, 4, 5, 3, 1, 0, 3, 5,
    ];
    let mut positions = Vec::with_capacity(count as usize * 6);
    let mut particle_ids = Vec::with_capacity(count as usize * 6);
    let mut indices = Vec::with_capacity(count as usize * 24);
    for index in 0..count {
        positions.extend_from_slice(&corners);
        let stride = 2048 / count;
        // Alternate the sampled band so the small tier retains both side aisles.
        let logical_index = index * stride + (index / 2) % stride;
        particle_ids.extend(std::iter::repeat_n(logical_index as f32, 6));
        indices.extend(faces.iter().map(|vertex| index * 6 + vertex));
    }
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        myth::Attribute::new_planar(&positions, myth::VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "particle_id",
        myth::Attribute::new_planar(&particle_ids, myth::VertexFormat::Float32),
    );
    geometry.set_indices_u32(&indices);
    geometry.set_bounding_volume(myth::resources::BoundingBox {
        min: Vec3::new(-7.0, -0.1, -16.0),
        max: Vec3::new(7.0, 9.0, 12.0),
    });
    geometry
}

#[must_use]
pub fn emitter_material(count: u32) -> Material {
    Material::new_custom(
        EmitterMaterial::default()
            .with_field(Vec4::new(0.0, 0.0, count as f32, 0.0))
            .with_alpha_mode(AlphaMode::Blend)
            .with_depth_write(false)
            .with_side(Side::Double),
    )
}
