//! Owned material generations for the synchronous rigid-opaque handoff.
use super::*;
use myth_resources::TextureHandle;
use myth_resources::material::{
    AlphaMode, MaterialPublicationGate, MaterialTrait, MaterialType, UnlitMaterial,
};
use rustc_hash::FxHashMap;
use std::{any::Any, fmt};

pub(crate) struct FrozenMaterialRecipe {
    revision: u64,
    version: u64,
    forward_depth: bool,
    unlit: Option<UnlitMaterial>,
    recipe: PlannedMaterialRecipe,
}

impl FrozenMaterialRecipe {
    pub(crate) fn capture(source: &Material) -> Result<Self, String> {
        let guard = source.try_read_publication().ok_or("busy material")?;
        let settings = source.settings();
        let policy = source.pipeline_overrides();
        if settings.alpha_mode != AlphaMode::Opaque
            || settings.resolved_blend_state().is_some()
            || !policy.writes_scene_depth(&settings)
            || policy
                .color_write_mask
                .is_some_and(|mask| mask != wgpu::ColorWrites::ALL)
            || source.use_transmission()
            || source.data.is_opaque_far_background()
        {
            return Err("material is outside the rigid opaque slice".into());
        }
        if !matches!(
            source.data,
            MaterialType::Unlit(_) | MaterialType::Custom(_)
        ) {
            return Err("unsupported built-in material".into());
        }
        let revision = guard.revision();
        let version = source.data.version();
        let forward_depth = source.data.supports_forward_opaque_depth();
        let mut sources = Vec::new();
        source.visit_textures(&mut |s| sources.push(*s));
        drop(guard);
        if sources
            .iter()
            .any(|s| !matches!(s, TextureSource::Asset(_)))
        {
            return Err("material reads a live render attachment".into());
        }
        // The generated Clone acquires its own publication guard.
        let unlit = source.as_unlit().cloned();
        let mut recipe = PlannedMaterialRecipe::new();
        recipe
            .capture(source, version, &sources, None, None, None)
            .map_err(|e| format!("material capture failed: {e:?}"))?;
        let uniform = recipe
            .uniform_buffer
            .as_ref()
            .ok_or("missing primary uniform")?;
        for binding in &recipe.bindings {
            if matches!(
                binding.desc,
                BindingDesc::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    ..
                }
            ) {
                return Err("material depends on writable GPU storage".into());
            }
            if let PlannedMaterialBindingResource::Buffer { buffer, .. } = &binding.resource
                && buffer.id != uniform.id
            {
                return Err("material depends on an external raw buffer".into());
            }
        }
        if source.publication_gate().idle_revision() != Some(revision) {
            return Err("material changed during capture".into());
        }
        Ok(Self {
            revision,
            version,
            forward_depth,
            unlit,
            recipe,
        })
    }

    // Shared lighting buffers may advance independently of the material gate.
    pub(crate) fn current(&self, source: &Material) -> bool {
        let Some(guard) = source.try_read_publication() else {
            return false;
        };
        if self.revision != guard.revision() || self.version != source.data.version() {
            return false;
        }
        if self.unlit.is_some() {
            return true;
        }
        let mut builder = ResourceBuilder::new();
        source.define_bindings(&mut builder);
        let mut saved = self.shared_buffers();
        for binding in builder.bindings {
            if let BindingResource::SharedBuffer(snapshot) = binding.resource
                && !saved.next().is_some_and(|s| s.same_snapshot(&snapshot))
            {
                return false;
            }
        }
        saved.next().is_none()
    }

    pub(crate) fn textures(&self) -> impl Iterator<Item = TextureHandle> + '_ {
        self.recipe.topology_sources.iter().map(|s| match s {
            TextureSource::Asset(h) => *h,
            TextureSource::Attachment(..) => unreachable!("capture rejects attachments"),
        })
    }
    pub(crate) fn shared_buffers(&self) -> impl Iterator<Item = &SharedBufferSnapshot> {
        self.recipe
            .bindings
            .iter()
            .filter_map(|b| match &b.resource {
                PlannedMaterialBindingResource::SharedBuffer(buffer) => Some(buffer),
                _ => None,
            })
    }
    pub(crate) fn copied_bytes(&self) -> usize {
        self.recipe.active_bytes()
            + self
                .unlit
                .as_ref()
                .map_or(0, |_| self.recipe.uniform_bytes.len())
    }
    pub(crate) fn held_bytes(&self) -> usize {
        size_of::<Self>()
            + self.recipe.retained_bytes()
            + self
                .unlit
                .as_ref()
                .map_or(0, |_| self.recipe.uniform_bytes.len())
    }
    pub(crate) fn instantiate(
        self: &Arc<Self>,
        handles: &FxHashMap<TextureHandle, TextureHandle>,
    ) -> Material {
        if let Some(builtin) = &self.unlit {
            let material = builtin.clone();
            if let Some(source) = material.map() {
                material.set_map(Some(handles[&source]));
            }
            return Material::from(material);
        }
        let mapped = self.textures().map(|h| (h, handles[&h])).collect();
        Material::new_custom(FrozenCustomMaterial {
            source: self.clone(),
            mapped,
            gate: MaterialPublicationGate::new(),
        })
    }
}

struct FrozenCustomMaterial {
    source: Arc<FrozenMaterialRecipe>,
    mapped: FxHashMap<TextureHandle, TextureHandle>,
    gate: MaterialPublicationGate,
}
impl fmt::Debug for FrozenCustomMaterial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrozenCustomMaterial")
            .field("shader", &self.shader_name())
            .finish_non_exhaustive()
    }
}
impl MaterialTrait for FrozenCustomMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
impl FrozenCustomMaterial {
    fn pipeline(&self) -> &MaterialPipelineSnapshot {
        self.source
            .recipe
            .pipeline_snapshot
            .as_deref()
            .expect("captured pipeline")
    }
}
impl RenderableMaterialTrait for FrozenCustomMaterial {
    fn shader_name(&self) -> &'static str {
        self.pipeline().shader_name
    }
    fn shader_template(&self) -> Option<&'static str> {
        self.pipeline().shader_template
    }
    fn shader_template_mode(&self) -> ShaderTemplateMode {
        self.pipeline().shader_template_mode
    }
    fn depth_shader_template(&self) -> Option<&'static str> {
        self.pipeline().depth_shader_template
    }
    fn supports_forward_opaque_depth(&self) -> bool {
        self.source.forward_depth
    }
    fn publication_gate(&self) -> &MaterialPublicationGate {
        &self.gate
    }
    fn version(&self) -> u64 {
        self.source.version
    }
    fn shader_defines(&self) -> ShaderDefines {
        self.pipeline().shader_defines.clone()
    }
    fn settings(&self) -> MaterialSettings {
        self.pipeline().settings
    }
    fn pipeline_overrides(&self) -> MaterialPipelineOverrides {
        self.pipeline().overrides
    }
    fn uniform_buffer(&self) -> BufferRef {
        self.source
            .recipe
            .uniform_buffer
            .clone()
            .expect("captured uniform")
    }
    fn with_uniform_bytes(&self, f: &mut dyn FnMut(&[u8])) {
        f(&self.source.recipe.uniform_bytes);
    }
    fn visit_textures(&self, visitor: &mut dyn FnMut(&TextureSource)) {
        for h in self.source.textures() {
            visitor(&TextureSource::Asset(self.mapped[&h]));
        }
    }
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        let mut frozen = self.source.recipe.borrowed_builder(true);
        for binding in &mut frozen.bindings {
            if let BindingResource::Texture(Some(TextureSource::Asset(h))) = &mut binding.resource {
                *h = self.mapped[h];
            }
        }
        builder.bindings.extend(frozen.bindings);
    }
    fn canonical_binding_stamp(&self) -> Option<CanonicalMaterialBindingStamp> {
        self.source.recipe.canonical_binding_stamp
    }
    fn shared_storage_binding_snapshot(&self) -> Option<SharedStorageMaterialBindingSnapshot> {
        self.source.recipe.shared_storage.clone()
    }
    fn share_material_binding_snapshot(&self) -> bool {
        self.source.recipe.share_binding_snapshot
    }
}
