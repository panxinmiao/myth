use std::any::Any;

use myth::assets::AssetServer;
use myth::prelude::*;
use myth::render::ClusteredShadingMode;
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
use myth::scene_io::Result;

use crate::parameters::Uniforms;
use crate::{EmitterMaterial, FieldLogic};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ComputeUniforms {
    field: Uniforms,
    world: [[f32; 4]; 4],
}

struct Resources {
    pass: TemplateComputePass,
    params: Tracked<wgpu::Buffer>,
}

/// GPU allocations live with the host, across document rebuilds. No buffers or
/// pipelines are serialized. Call prepare after scene.prepare_render and before
/// begin_frame; inject preserves the host's camera, post processing and UI.
#[derive(Default)]
pub struct GpuLightRenderer {
    resources: Option<Resources>,
    count: u32,
    enabled: bool,
    previous_clustered_mode: Option<ClusteredShadingMode>,
}

impl GpuLightRenderer {
    pub fn prepare(
        &mut self,
        renderer: &mut myth::Renderer,
        scene: &Scene,
        assets: &AssetServer,
    ) -> Result<()> {
        self.enabled = false;
        let mut fields = scene.logic_instances().filter_map(|logic| {
            let any: &dyn Any = logic;
            any.downcast_ref::<FieldLogic>()
        });
        let Some(logic) = fields.next() else {
            self.restore_clustered_mode(renderer);
            return Ok(());
        };
        if fields.next().is_some()
            || scene.behavior_instances().any(|instance| {
                instance.metadata().type_id.as_deref() == Some("showcase.lumen-tides")
            })
        {
            self.restore_clustered_mode(renderer);
            return Err(crate::invalid(
                "Only one GPU light field producer is supported per scene; Grid/Volume cannot be combined with another field or Lumen Tides",
            ));
        }
        let result = self.prepare_field(renderer, scene, assets, logic);
        if result.is_err() || !self.enabled {
            self.restore_clustered_mode(renderer);
        }
        result
    }

    fn prepare_field(
        &mut self,
        renderer: &mut myth::Renderer,
        scene: &Scene,
        assets: &AssetServer,
        logic: &FieldLogic,
    ) -> Result<()> {
        logic.parameters.validate()?;
        crate::behavior::validate_bindings(scene, assets, logic)?;
        crate::behavior::update_bounds(scene, assets, logic)?;
        let world: Mat4 = scene
            .world_transform(logic.emitters)
            .ok_or_else(|| crate::invalid("GPU field transform is unavailable"))?
            .into();
        if !world.is_finite() {
            return Err(crate::invalid("GPU field world transform must be finite"));
        }
        let uniforms = logic.parameters.uniforms();
        let material = assets
            .materials
            .get(logic.material)
            .expect("validated material");
        material
            .as_custom::<EmitterMaterial>()
            .expect("validated material type")
            .set_uniforms(uniforms);
        // Match mesh/light extraction: visibility belongs to this node and is
        // not inherited from its ancestors. The marker checkbox affects only
        // geometry; hiding the emitter node stops its illumination as well.
        if !scene
            .node(logic.emitters)
            .ok_or_else(|| crate::invalid("GPU emitter node is unavailable"))?
            .visible
        {
            return Ok(());
        }
        if !logic.parameters.local_lights || logic.parameters.intensity == 0.0 {
            return Ok(());
        }
        if renderer.wgpu_ctx().is_none() {
            return Err(crate::invalid(
                "GPU light field needs an initialized rendering host",
            ));
        }
        if self.resources.is_none() {
            self.resources = Some(Resources::new(renderer));
        }
        let resources = self.resources.as_ref().expect("GPU resources initialized");
        let context = renderer.wgpu_ctx().expect("validated rendering host");
        context.queue.write_buffer(
            &resources.params,
            0,
            bytemuck::bytes_of(&ComputeUniforms {
                field: uniforms,
                world: world.to_cols_array_2d(),
            }),
        );
        self.count = logic.parameters.count;
        let mode = renderer.settings().clustered_shading;
        if self.previous_clustered_mode.is_none() || mode != ClusteredShadingMode::ForceOn {
            self.previous_clustered_mode = Some(mode);
        }
        renderer.set_clustered_shading_mode(ClusteredShadingMode::ForceOn);
        self.enabled = true;
        Ok(())
    }

    #[must_use]
    pub fn inject<'a>(&'a self, composer: FrameComposer<'a>) -> FrameComposer<'a> {
        if !self.enabled {
            return composer;
        }
        let resources = self
            .resources
            .as_ref()
            .expect("enabled GPU field has resources");
        let count = self.count;
        composer.inject_gpu_local_lights(move |ctx| {
            Some(ctx.with_group("GPU_Field", |ctx| {
                ctx.graph.add_pass("GPU_Field_Generate", |builder| {
                    let metadata = builder.create_buffer(
                        "GPU_Field_Metadata",
                        BufferDesc::new(
                            std::mem::size_of::<LightBufferMetadata>() as u64,
                            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
                        ),
                    );
                    let lights = builder.create_buffer(
                        "GPU_Field_Lights",
                        BufferDesc::new(
                            u64::from(count) * std::mem::size_of::<GpuLightStorage>() as u64,
                            wgpu::BufferUsages::STORAGE,
                        ),
                    );
                    let indirect = builder.create_buffer(
                        "GPU_Field_Count",
                        BufferDesc::new(4, wgpu::BufferUsages::STORAGE),
                    );
                    let node = resources.pass.build_node(
                        builder,
                        "GPU field lights",
                        [count.div_ceil(64), 1, 1],
                        Some("GPU field bindings"),
                        |bindings| {
                            bindings.bind_tracked_buffer(0, 0, &resources.params);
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

    fn restore_clustered_mode(&mut self, renderer: &mut myth::Renderer) {
        if let Some(mode) = self.previous_clustered_mode.take()
            && renderer.settings().clustered_shading == ClusteredShadingMode::ForceOn
        {
            renderer.set_clustered_shading_mode(mode);
        }
    }
}

impl Resources {
    fn new(renderer: &mut myth::Renderer) -> Self {
        let mut options = ShaderCompilationOptions::default();
        options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
        options.inject_code("field_sample_code", crate::material::FIELD_SHADER);
        let pass = ComputePassBuilder::new("GPU field pipeline")
            .inline_shader_template("myth/gpu-light-field/compute", include_str!("compute.wgsl"))
            .shader_options(options)
            .bind_uniform_buffer(0, 0, wgpu::ShaderStages::COMPUTE)
            .bind_storage_buffer(0, 1, wgpu::ShaderStages::COMPUTE, false)
            .bind_storage_buffer(0, 2, wgpu::ShaderStages::COMPUTE, false)
            .bind_storage_buffer(0, 3, wgpu::ShaderStages::COMPUTE, false)
            .build(renderer);
        let params = Tracked::new(
            renderer
                .wgpu_ctx()
                .expect("initialized renderer")
                .device
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("GPU field uniforms"),
                    size: std::mem::size_of::<ComputeUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
        );
        Self { pass, params }
    }
}
