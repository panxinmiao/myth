//! One bounded render-pipeline compiler shared by all native renderers.
//!
//! This worker owns only immutable descriptors and cloned WGPU handles. Scene
//! state, typed uploads and Queue submission stay on the renderer owner thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::pipeline_key::{GraphicsPipelineKey, SimpleGeometryPipelineKey};
use super::vertex::VertexLayoutSignature;

pub(super) const PIPELINE_JOB_CAPACITY: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum BackgroundPipelineKey {
    Graphics(GraphicsPipelineKey),
    SimpleGeometry(SimpleGeometryPipelineKey),
}

pub(super) struct PreparedRenderPipeline {
    pub device: wgpu::Device,
    pub shader_module: wgpu::ShaderModule,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub label: String,
    pub vertex_layout: VertexLayoutSignature,
    pub color_targets: Vec<Option<wgpu::ColorTargetState>>,
    pub primitive: wgpu::PrimitiveState,
    pub depth_stencil: Option<wgpu::DepthStencilState>,
    pub multisample: wgpu::MultisampleState,
    pub driver_cache: Option<wgpu::PipelineCache>,
}

impl PreparedRenderPipeline {
    pub fn from_descriptor(
        device: &wgpu::Device,
        descriptor: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> Self {
        Self {
            device: device.clone(),
            shader_module: descriptor.vertex.module.clone(),
            pipeline_layout: descriptor
                .layout
                .expect("background geometry pipelines require an explicit layout")
                .clone(),
            label: descriptor
                .label
                .unwrap_or("Background Render Pipeline")
                .to_owned(),
            vertex_layout: VertexLayoutSignature {
                buffers: descriptor
                    .vertex
                    .buffers
                    .iter()
                    .map(|buffer| super::vertex::VertexBufferLayoutSignature {
                        array_stride: buffer.array_stride,
                        step_mode: buffer.step_mode,
                        attributes: buffer.attributes.to_vec(),
                    })
                    .collect(),
            },
            color_targets: descriptor
                .fragment
                .as_ref()
                .expect("background geometry pipelines require a fragment entry")
                .targets
                .to_vec(),
            primitive: descriptor.primitive,
            depth_stencil: descriptor.depth_stencil.clone(),
            multisample: descriptor.multisample,
            driver_cache: descriptor.cache.cloned(),
        }
    }

    fn create(&self) -> Result<(wgpu::RenderPipeline, u64), String> {
        let buffers: Vec<_> = self
            .vertex_layout
            .buffers
            .iter()
            .map(|buffer| wgpu::VertexBufferLayout {
                array_stride: buffer.array_stride,
                step_mode: buffer.step_mode,
                attributes: &buffer.attributes,
            })
            .collect();
        // wgpu reports creation failures through the device's error scopes.
        // A returned handle alone does not mean the descriptor was accepted.
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let started = std::time::Instant::now();
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&self.label),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader_module,
                    entry_point: Some("vs_main"),
                    buffers: &buffers,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader_module,
                    entry_point: Some("fs_main"),
                    targets: &self.color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: self.primitive,
                depth_stencil: self.depth_stencil.clone(),
                multisample: self.multisample,
                multiview_mask: None,
                cache: self.driver_cache.as_ref(),
            });
        let create_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        // Pop and resolve every scope in reverse order on this worker thread.
        let error = pollster::block_on(validation.pop())
            .or(pollster::block_on(internal.pop()))
            .or(pollster::block_on(memory.pop()));
        match error {
            Some(error) => Err(error.to_string()),
            None => Ok((pipeline, create_ns)),
        }
    }
}

pub(super) struct PipelineJob {
    pub key: BackgroundPipelineKey,
    pub generation: u64,
    pub current_generation: Arc<AtomicU64>,
    pub ticket: u64,
    pub pipeline: PreparedRenderPipeline,
    pub reply: flume::Sender<PipelineCompletion>,
}

pub(super) struct PipelineCompletion {
    pub key: BackgroundPipelineKey,
    pub generation: u64,
    pub ticket: u64,
    pub result: Result<wgpu::RenderPipeline, String>,
    pub create_ns: u64,
}

/// One receiver belongs to each exact pending request. Its one-slot reply
/// cannot block the shared worker, even if that renderer stops polling.
pub(super) struct PendingPipeline {
    pub ticket: u64,
    pub completion: flume::Receiver<PipelineCompletion>,
}

pub(super) struct BackgroundCompiler {
    pub jobs: flume::Sender<PipelineJob>,
}

static SHARED_COMPILER: parking_lot::Mutex<Option<flume::Sender<PipelineJob>>> =
    parking_lot::Mutex::new(None);

impl BackgroundCompiler {
    pub fn new() -> Result<Self, String> {
        let mut shared = SHARED_COMPILER.lock();
        if let Some(jobs) = shared.as_ref().filter(|jobs| !jobs.is_disconnected()) {
            return Ok(Self { jobs: jobs.clone() });
        }
        let jobs = spawn_compiler()?;
        *shared = Some(jobs.clone());
        Ok(Self { jobs })
    }
}

fn spawn_compiler() -> Result<flume::Sender<PipelineJob>, String> {
    let (jobs, requests) = flume::bounded::<PipelineJob>(PIPELINE_JOB_CAPACITY);
    // One process-lifetime worker serves all devices/views. Each job owns
    // immutable descriptors, device handles, and a distinct one-slot reply.
    // Dropping a renderer drops its receivers and never joins a driver call.
    std::thread::Builder::new()
        .name("myth-pipeline-compiler".to_owned())
        .spawn(move || {
            while let Ok(job) = requests.recv() {
                if job.generation != job.current_generation.load(Ordering::Acquire) {
                    continue;
                }
                let started = std::time::Instant::now();
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    job.pipeline.create()
                }))
                .map_err(|payload| {
                    if let Some(message) = payload.downcast_ref::<String>() {
                        message.clone()
                    } else if let Some(message) = payload.downcast_ref::<&str>() {
                        (*message).to_owned()
                    } else {
                        "render pipeline creation panicked".to_owned()
                    }
                })
                .flatten();
                log::trace!(
                    "Background pipeline ticket={} generation={} took {:?}; key={:?}",
                    job.ticket,
                    job.generation,
                    started.elapsed(),
                    job.key,
                );
                if job.generation != job.current_generation.load(Ordering::Acquire) {
                    continue;
                }
                let (result, create_ns) = match result {
                    Ok((pipeline, create_ns)) => (Ok(pipeline), create_ns),
                    Err(error) => (Err(error), 0),
                };
                // Exactly one send to this job's private capacity-one channel.
                // A canceled renderer only drops this result, never the worker.
                let _ = job.reply.send(PipelineCompletion {
                    key: job.key,
                    generation: job.generation,
                    ticket: job.ticket,
                    result,
                    create_ns,
                });
            }
        })
        .map_err(|error| error.to_string())?;
    Ok(jobs)
}
