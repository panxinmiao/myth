//! Real macro-generated application materials and portable feature registries.
//! Every test uses CPU assets only.

// Authoring serialization must retain the exact representable fixture values.
#![allow(clippy::float_cmp)]

use std::collections::BTreeMap;
use std::path::Path;

use glam::{Vec2, Vec3, Vec4};
use myth_assets::AssetServer;
use myth_resources::uniforms::Mat3Uniform;
use myth_resources::{
    Material, MaterialType, PhysicalFeatures, RenderableMaterialTrait, ShaderDefines, SssProfile,
    TextureHandle, TextureSlot, TextureTransform, myth_material,
};
use myth_scene_io::{
    AssetDocument, AssetId, CustomMaterialDocument, MaterialCodec, MaterialCodecRegistry,
    MaterialDocument, MaterialSettingsDocument, MaterialSide, PhysicalMaterialDocument, Result,
    SceneIoError, ShaderBindingResource, SssProfileDocument, TextureColorSpace, TextureDocument,
    TextureSlotDocument, behavior_json_value, resolve_assets, resolve_assets_with_codecs,
    snapshot_assets, snapshot_assets_with_codecs,
};
use myth_scene_io::{
    GeometryDocument, MeshDocument, NodeDocument, SceneDocument, SceneRegistries,
    WorldMarkerBatchDocument, WorldMarkerDocument,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const SHADER: &str =
    "fn custom_color() -> vec4<f32> { return u_material.color * u_material.gain; }";

#[test]
fn explicit_blend_state_survives_authoring_document_roundtrip() {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Dst,
        dst_factor: wgpu::BlendFactor::Src,
        operation: wgpu::BlendOperation::Add,
    };
    let settings = myth_resources::material::MaterialSettings {
        alpha_mode: myth_resources::material::AlphaMode::Blend,
        blend_state: Some(wgpu::BlendState {
            color: component,
            alpha: component,
        }),
        ..Default::default()
    };
    let json = serde_json::to_string(&MaterialSettingsDocument::from(settings)).unwrap();
    let document: MaterialSettingsDocument = serde_json::from_str(&json).unwrap();
    assert_eq!(
        myth_resources::material::MaterialSettings::from(&document),
        settings
    );
    let old_document: MaterialSettingsDocument = serde_json::from_str("{}").unwrap();
    assert_eq!(
        myth_resources::material::MaterialSettings::from(&old_document).blend_state,
        None
    );
}

#[myth_material(shader = "persistence-test", shader_src = SHADER)]
pub struct ApplicationMaterial {
    #[uniform(default = "Vec4::ONE")]
    pub color: Vec4,
    #[uniform(default = "1.0")]
    pub gain: f32,
    #[texture]
    pub map: TextureSlot,
}

impl ApplicationMaterial {
    fn extra_defines(&self, defines: &mut ShaderDefines) {
        if self.gain() > 1.0 {
            defines.set("HIGH_GAIN", "1");
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    color: [f32; 4],
    gain: f32,
    map: TextureSlotDocument,
    map_matrix: [f32; 9],
    auto_sync: bool,
    settings: MaterialSettingsDocument,
}

fn parameters(value: &Value) -> Result<Parameters> {
    let parsed: Parameters = serde_json::from_value(value.clone()).map_err(|error| {
        SceneIoError::Invalid(format!("application material parameters: {error}"))
    })?;
    if !parsed.gain.is_finite() || parsed.map.channel > 1 {
        return Err(SceneIoError::Invalid(
            "application material parameters are invalid".into(),
        ));
    }
    Ok(parsed)
}

struct ApplicationCodec {
    corrupt_gain: bool,
}

impl MaterialCodec for ApplicationCodec {
    fn id(&self) -> &'static str {
        "test.application-material"
    }
    fn version(&self) -> u32 {
        1
    }
    fn validate_parameters(&self, _: u32, value: &Value) -> Result<()> {
        parameters(value).map(|_| ())
    }
    fn supports(&self, material: &dyn RenderableMaterialTrait) -> bool {
        material.as_any().is::<ApplicationMaterial>()
    }
    fn encode(
        &self,
        material: &dyn RenderableMaterialTrait,
        texture_ref: &mut dyn FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<Value> {
        let value = material
            .as_any()
            .downcast_ref::<ApplicationMaterial>()
            .unwrap()
            .clone();
        let mut slot = TextureSlot::default();
        value.configure_map(|source| slot = source.clone());
        // Texture resolution happens after the private clone's publication lock is released.
        let asset = slot.texture.map(texture_ref).transpose()?;
        let uniforms = value.uniforms();
        let matrix = uniforms.map_transform;
        behavior_json_value(&Parameters {
            color: uniforms.color.into(),
            gain: uniforms.gain,
            map: TextureSlotDocument {
                asset,
                offset: slot.transform.offset.into(),
                rotation: slot.transform.rotation,
                scale: slot.transform.scale.into(),
                channel: slot.channel,
            },
            map_matrix: [
                matrix.col0.x,
                matrix.col0.y,
                matrix.col0.z,
                matrix.col1.x,
                matrix.col1.y,
                matrix.col1.z,
                matrix.col2.x,
                matrix.col2.y,
                matrix.col2.z,
            ],
            auto_sync: value.auto_sync_texture_to_uniforms(),
            settings: value.settings().into(),
        })
    }
    fn decode(
        &self,
        _: u32,
        value: &Value,
        texture: &mut dyn FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<Box<dyn RenderableMaterialTrait>> {
        let data = parameters(value)?;
        let mut material = ApplicationMaterial::default();
        let handle = data.map.asset.as_deref().map(texture).transpose()?;
        material.configure_map(|slot| {
            slot.texture = handle;
            slot.channel = data.map.channel;
            slot.transform = TextureTransform {
                offset: Vec2::from_array(data.map.offset),
                rotation: data.map.rotation,
                scale: Vec2::from_array(data.map.scale),
            };
        });
        material.set_auto_sync_texture_to_uniforms(data.auto_sync);
        *material.settings_mut() = (&data.settings).into();
        {
            let mut uniforms = material.uniforms_mut();
            uniforms.color = Vec4::from_array(data.color);
            uniforms.gain = data.gain + if self.corrupt_gain { 1.0 } else { 0.0 };
            uniforms.map_transform = Mat3Uniform::from_cols_array(&data.map_matrix);
        }
        Ok(Box::new(material))
    }
}

fn codecs(corrupt_gain: bool) -> MaterialCodecRegistry {
    let mut registry = MaterialCodecRegistry::default();
    registry
        .register(ApplicationCodec { corrupt_gain })
        .unwrap();
    registry
}

async fn captured() -> (BTreeMap<AssetId, AssetDocument>, CustomMaterialDocument) {
    let assets = BTreeMap::from([(
        "texture".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 8,
            squares: 2,
        }),
    )]);
    let server = AssetServer::new();
    let resolved = resolve_assets(&assets, Path::new("."), &server)
        .await
        .unwrap();
    let material = ApplicationMaterial::default();
    material.set_gain(2.5);
    material.set_color(Vec4::new(0.2, 0.3, 0.7, 0.9));
    material.configure_map(|slot| {
        slot.texture = Some(resolved.textures["texture"]);
        slot.channel = 1;
        slot.transform.offset = Vec2::new(0.2, 0.4);
        slot.transform.rotation = 0.37;
        slot.transform.scale = Vec2::new(2.0, 3.0);
    });
    material.flush_texture_transforms();
    material.set_depth_write(false);
    material.set_side(myth_resources::Side::Double);
    let mut runtime = Material::new(MaterialType::Custom(Box::new(material)));
    runtime.name = Some("Application shader".into());
    let document = codecs(false)
        .capture(&runtime, &mut |_| Ok("texture".into()))
        .unwrap();
    (assets, document)
}

#[tokio::test]
async fn application_shader_restores_source_uniforms_defines_bindings_and_edits() {
    let (mut docs, custom) = captured().await;
    assert_eq!(custom.contract.shader_source.as_deref(), Some(SHADER));
    assert_eq!(custom.contract.defines["HIGH_GAIN"], "1");
    assert_eq!(custom.contract.defines["MAP_UV"], "1");
    assert_eq!(custom.contract.settings.side, MaterialSide::Double);
    docs.insert(
        "surface".into(),
        AssetDocument::Material(MaterialDocument::Custom(Box::new(custom))),
    );
    let mut parsed: BTreeMap<AssetId, AssetDocument> =
        serde_json::from_str(&serde_json::to_string(&docs).unwrap()).unwrap();
    let server = AssetServer::new();
    let registry = codecs(false);
    let resolved = resolve_assets_with_codecs(&parsed, Path::new("."), &server, &registry)
        .await
        .unwrap();
    let material = server.materials.get(resolved.materials["surface"]).unwrap();
    let custom = material
        .as_any()
        .downcast_ref::<ApplicationMaterial>()
        .unwrap();
    assert_eq!(custom.map(), Some(resolved.textures["texture"]));
    snapshot_assets_with_codecs(&mut parsed, &resolved, &server, &registry).unwrap();
    assert_eq!(docs, parsed);
    custom.set_gain(0.125);
    snapshot_assets_with_codecs(&mut parsed, &resolved, &server, &registry).unwrap();
    let AssetDocument::Material(MaterialDocument::Custom(saved)) = &parsed["surface"] else {
        panic!()
    };
    assert_eq!(saved.parameters["gain"], 0.125);
    assert!(!saved.contract.defines.contains_key("HIGH_GAIN"));
    let fresh = AssetServer::new();
    let reopened = resolve_assets_with_codecs(&parsed, Path::new("."), &fresh, &registry)
        .await
        .unwrap();
    let restored = fresh.materials.get(reopened.materials["surface"]).unwrap();
    assert_eq!(
        restored
            .as_any()
            .downcast_ref::<ApplicationMaterial>()
            .unwrap()
            .gain(),
        0.125
    );
}

#[tokio::test]
async fn loaded_scene_retains_material_registry_and_reuses_marker_atlas_on_reopen() {
    let (assets, custom) = captured().await;
    let mut document = SceneDocument::new();
    document.assets = assets;
    document.assets.insert(
        "surface".into(),
        AssetDocument::Material(MaterialDocument::Custom(Box::new(custom))),
    );
    document.assets.insert(
        "box".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    let mut node = NodeDocument::new("mesh");
    node.mesh = Some(MeshDocument::new("box", "surface"));
    document.nodes.push(node);
    document.roots.push("mesh".into());
    document.world_markers.push(WorldMarkerBatchDocument {
        atlas: Some("texture".into()),
        markers: vec![WorldMarkerDocument::from(&myth_scene::WorldMarker::new(
            42,
            Vec3::ZERO,
            Vec2::splat(24.0),
        ))],
        ..Default::default()
    });
    assert!(
        matches!(document.instantiate(".").await, Err(SceneIoError::Unsupported(message)) if message.contains("not registered"))
    );
    let registries = SceneRegistries {
        materials: codecs(false),
        ..Default::default()
    };
    let mut loaded = document
        .instantiate_with_registries(".", &registries)
        .await
        .unwrap();
    drop(registries);
    let mesh = loaded.scene.mesh(loaded.node("mesh").unwrap()).unwrap();
    let material = loaded.assets.materials.get(mesh.material).unwrap();
    let custom = material
        .as_any()
        .downcast_ref::<ApplicationMaterial>()
        .unwrap();
    custom.set_gain(4.25);
    assert_eq!(custom.map(), loaded.scene.world_marker_batches()[0].atlas);
    let saved = loaded.snapshot().unwrap();
    let json = saved.to_json().unwrap();
    drop(material);
    drop(loaded);
    let registries = SceneRegistries {
        materials: codecs(false),
        ..Default::default()
    };
    let mut reopened = SceneDocument::from_json(&json)
        .unwrap()
        .instantiate_with_registries(".", &registries)
        .await
        .unwrap();
    assert_eq!(reopened.snapshot().unwrap(), saved);
    let mesh = reopened.scene.mesh(reopened.node("mesh").unwrap()).unwrap();
    let material = reopened.assets.materials.get(mesh.material).unwrap();
    let custom = material
        .as_any()
        .downcast_ref::<ApplicationMaterial>()
        .unwrap();
    assert_eq!(custom.gain(), 4.25);
    assert_eq!(custom.map(), reopened.scene.world_marker_batches()[0].atlas);
}

#[tokio::test]
async fn custom_preflight_rejects_missing_codec_version_and_invalid_parameters_before_io() {
    let (mut docs, custom) = captured().await;
    docs.insert(
        "texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "missing-application-shader-texture.png".into(),
            color_space: TextureColorSpace::Linear,
            mipmaps: false,
        }),
    );
    docs.insert(
        "surface".into(),
        AssetDocument::Material(MaterialDocument::Custom(Box::new(custom))),
    );
    let server = AssetServer::new();
    assert!(
        matches!(resolve_assets(&docs, Path::new("."), &server).await, Err(SceneIoError::Unsupported(message)) if message.contains("not registered"))
    );
    let AssetDocument::Material(MaterialDocument::Custom(custom)) =
        docs.get_mut("surface").unwrap()
    else {
        panic!()
    };
    custom.version = 2;
    assert!(
        matches!(resolve_assets_with_codecs(&docs, Path::new("."), &server, &codecs(false)).await, Err(SceneIoError::Unsupported(message)) if message.contains("version 2"))
    );
    let AssetDocument::Material(MaterialDocument::Custom(custom)) =
        docs.get_mut("surface").unwrap()
    else {
        panic!()
    };
    custom.version = 1;
    custom.parameters["unknown_field"] = Value::Bool(true);
    assert!(
        matches!(resolve_assets_with_codecs(&docs, Path::new("."), &server, &codecs(false)).await, Err(SceneIoError::Invalid(message)) if message.contains("unknown field"))
    );
}

#[tokio::test]
async fn lossy_codec_is_rejected_and_logical_texture_aliases_are_equivalent() {
    let (docs, mut custom) = captured().await;
    let server = AssetServer::new();
    let resolved = resolve_assets(&docs, Path::new("."), &server)
        .await
        .unwrap();
    let handle = resolved.textures["texture"];
    assert!(
        matches!(codecs(true).restore(&custom, &mut |_| Ok(handle)), Err(SceneIoError::Unsupported(message)) if message.contains("contract"))
    );
    // A cache can return the same runtime texture for two declared logical IDs.
    custom.texture_assets.insert("a-alias".into());
    assert!(custom.contract.bindings.iter().any(|binding| matches!(&binding.resource, ShaderBindingResource::Texture { asset: Some(id), .. } if id == "texture")));
    let restored = codecs(false).restore(&custom, &mut |_| Ok(handle)).unwrap();
    assert!(
        matches!(codecs(true).capture(&restored, &mut |_| Ok("texture".into())), Err(SceneIoError::Unsupported(message)) if message.contains("contract"))
    );
    assert_eq!(
        restored
            .as_any()
            .downcast_ref::<ApplicationMaterial>()
            .unwrap()
            .map(),
        Some(handle)
    );
    assert_eq!(custom.parameters["map"]["asset"], "texture");
    custom.contract.shader_source = Some("fn altered_source() {}".into());
    assert!(
        matches!(codecs(false).restore(&custom, &mut |_| Ok(handle)), Err(SceneIoError::Unsupported(message)) if message.contains("contract"))
    );
}

#[tokio::test]
async fn shared_sss_profiles_rebind_and_registry_edits_refresh_even_when_disabled() {
    let mut physical = PhysicalMaterialDocument {
        sss_profile: Some("skin-profile".into()),
        ssr_id: 217,
        features: (PhysicalFeatures::STANDARD_PBR | PhysicalFeatures::SSS | PhysicalFeatures::SSR)
            .bits(),
        ..Default::default()
    };
    let mut docs = BTreeMap::from([
        (
            "skin-profile".into(),
            AssetDocument::SssProfile(SssProfileDocument {
                scatter_color: [0.3, 0.6, 0.9],
                scatter_radius: 0.42,
            }),
        ),
        (
            "skin-a".into(),
            AssetDocument::Material(MaterialDocument::Physical(Box::new(physical.clone()))),
        ),
    ]);
    // Preserve registry bindings even when the corresponding feature is disabled.
    physical.features &= !PhysicalFeatures::SSS.bits();
    docs.insert(
        "skin-b".into(),
        AssetDocument::Material(MaterialDocument::Physical(Box::new(physical))),
    );
    let first = AssetServer::new();
    let resolved = resolve_assets(&docs, Path::new("."), &first).await.unwrap();
    let original_id = resolved.sss_profiles["skin-profile"];
    snapshot_assets(&mut docs, &resolved, &first).unwrap();
    let mut saved: BTreeMap<AssetId, AssetDocument> =
        serde_json::from_str(&serde_json::to_string(&docs).unwrap()).unwrap();
    let fresh = AssetServer::new();
    fresh
        .sss_registry
        .write()
        .add(&SssProfile::new(Vec3::ONE, 1.0))
        .unwrap();
    let reopened = resolve_assets(&saved, Path::new("."), &fresh)
        .await
        .unwrap();
    let profile_id = reopened.sss_profiles["skin-profile"];
    assert_ne!(original_id, profile_id);
    for id in ["skin-a", "skin-b"] {
        let runtime = fresh.materials.get(reopened.materials[id]).unwrap();
        let value = runtime.as_physical().unwrap();
        assert_eq!(value.uniforms().sss_id, profile_id.to_u32());
        assert_eq!(value.uniforms().ssr_id, 217);
        assert_eq!(
            value.features().contains(PhysicalFeatures::SSS),
            id == "skin-a"
        );
    }
    snapshot_assets(&mut saved, &reopened, &fresh).unwrap();
    assert_eq!(saved, docs);
    fresh
        .sss_registry
        .write()
        .update(profile_id, &SssProfile::new(Vec3::new(0.7, 0.5, 0.2), 1.25));
    snapshot_assets(&mut saved, &reopened, &fresh).unwrap();
    assert_eq!(
        saved["skin-profile"],
        AssetDocument::SssProfile(SssProfileDocument {
            scatter_color: [0.7, 0.5, 0.2],
            scatter_radius: 1.25
        })
    );
    fresh.sss_registry.write().remove(profile_id);
    let previous = saved.clone();
    assert!(snapshot_assets(&mut saved, &reopened, &fresh).is_err());
    assert_eq!(saved, previous);
}

#[tokio::test]
async fn sss_requires_correct_asset_kind_and_captured_runtime_ids_are_checked() {
    let mut physical = PhysicalMaterialDocument {
        sss_profile: Some("wrong".into()),
        ..Default::default()
    };
    let mut docs = BTreeMap::from([
        (
            "wrong".into(),
            AssetDocument::Texture(TextureDocument::Checkerboard {
                size: 8,
                squares: 2,
            }),
        ),
        (
            "surface".into(),
            AssetDocument::Material(MaterialDocument::Physical(Box::new(physical.clone()))),
        ),
    ]);
    let server = AssetServer::new();
    assert!(
        resolve_assets(&docs, Path::new("."), &server)
            .await
            .is_err()
    );
    physical.sss_profile = None;
    docs.insert(
        "surface".into(),
        AssetDocument::Material(MaterialDocument::Physical(Box::new(physical))),
    );
    let resolved = resolve_assets(&docs, Path::new("."), &server)
        .await
        .unwrap();
    let material = server.materials.get(resolved.materials["surface"]).unwrap();
    let value = material.as_physical().unwrap();
    value.uniforms_mut().ssr_id = 256;
    assert!(matches!(
        snapshot_assets(&mut docs, &resolved, &server),
        Err(SceneIoError::Invalid(_))
    ));
    value.uniforms_mut().ssr_id = 0;
    let unregistered = server
        .sss_registry
        .write()
        .add(&SssProfile::new(Vec3::ONE, 1.0))
        .unwrap();
    value.set_sss_id(Some(unregistered));
    assert!(
        matches!(snapshot_assets(&mut docs, &resolved, &server), Err(SceneIoError::Unsupported(message)) if message.contains("no registered logical"))
    );
}

#[test]
fn v1_physical_fields_default_without_registry_state() {
    let parsed: PhysicalMaterialDocument =
        serde_json::from_str("{\"features\":7,\"data\":{}}").unwrap();
    assert_eq!(parsed.sss_profile, None);
    assert_eq!(parsed.ssr_id, 0);
}

#[derive(Debug)]
struct BufferAliasMaterial {
    base: ApplicationMaterial,
    first: myth_resources::buffer::BufferRef,
    second: myth_resources::buffer::BufferRef,
}

impl BufferAliasMaterial {
    fn new(shared: bool) -> Self {
        let first = myth_resources::buffer::BufferRef::new(16, wgpu::BufferUsages::STORAGE, None);
        let second = if shared {
            first.clone()
        } else {
            myth_resources::buffer::BufferRef::new(16, wgpu::BufferUsages::STORAGE, None)
        };
        Self {
            base: ApplicationMaterial::default(),
            first,
            second,
        }
    }
}

impl myth_resources::MaterialTrait for BufferAliasMaterial {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl RenderableMaterialTrait for BufferAliasMaterial {
    fn shader_name(&self) -> &'static str {
        self.base.shader_name()
    }
    fn shader_template(&self) -> Option<&'static str> {
        self.base.shader_template()
    }
    fn publication_gate(&self) -> &myth_resources::material::MaterialPublicationGate {
        self.base.publication_gate()
    }
    fn version(&self) -> u64 {
        self.base.version()
    }
    fn shader_defines(&self) -> ShaderDefines {
        self.base.shader_defines()
    }
    fn settings(&self) -> myth_resources::material::MaterialSettings {
        self.base.settings()
    }
    fn visit_textures(&self, visitor: &mut dyn FnMut(&myth_resources::texture::TextureSource)) {
        self.base.visit_textures(visitor);
    }
    fn uniform_buffer(&self) -> myth_resources::buffer::BufferRef {
        self.base.uniform_buffer()
    }
    fn with_uniform_bytes(&self, visitor: &mut dyn FnMut(&[u8])) {
        self.base.with_uniform_bytes(visitor);
    }
    fn define_bindings<'a>(&'a self, builder: &mut myth_resources::ResourceBuilder<'a>) {
        self.base.define_bindings(builder);
        for (name, buffer) in [("first", &self.first), ("second", &self.second)] {
            builder.add_uniform_buffer(
                name,
                buffer,
                Some(&[0; 16]),
                wgpu::ShaderStages::FRAGMENT,
                false,
                None,
                Some(myth_resources::builder::WgslStructName::Name("u32".into())),
            );
            builder.bindings.last_mut().unwrap().desc = myth_resources::BindingDesc::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            };
        }
    }
}

struct BufferAliasCodec {
    shared: bool,
}
impl MaterialCodec for BufferAliasCodec {
    fn id(&self) -> &'static str {
        "test.buffer-alias"
    }
    fn version(&self) -> u32 {
        1
    }
    fn validate_parameters(&self, _: u32, parameters: &Value) -> Result<()> {
        if parameters.is_boolean() {
            Ok(())
        } else {
            Err(SceneIoError::Invalid("expected alias boolean".into()))
        }
    }
    fn supports(&self, material: &dyn RenderableMaterialTrait) -> bool {
        material.as_any().is::<BufferAliasMaterial>()
    }
    fn encode(
        &self,
        material: &dyn RenderableMaterialTrait,
        _: &mut dyn FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<Value> {
        let material = material
            .as_any()
            .downcast_ref::<BufferAliasMaterial>()
            .unwrap();
        Ok(Value::Bool(material.first.id == material.second.id))
    }
    fn decode(
        &self,
        _: u32,
        _: &Value,
        _: &mut dyn FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<Box<dyn RenderableMaterialTrait>> {
        Ok(Box::new(BufferAliasMaterial::new(self.shared)))
    }
}

#[test]
fn same_bytes_do_not_hide_changed_storage_buffer_sharing() {
    for shared in [false, true] {
        let material = Material::new(MaterialType::Custom(Box::new(BufferAliasMaterial::new(
            shared,
        ))));
        let mut registry = MaterialCodecRegistry::default();
        registry.register(BufferAliasCodec { shared }).unwrap();
        let document = registry
            .capture(&material, &mut |_| panic!("no textures"))
            .unwrap();
        let groups: Vec<_> = document
            .contract
            .bindings
            .iter()
            .filter_map(|binding| {
                if let ShaderBindingResource::Buffer { group, .. } = binding.resource {
                    Some(group)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(groups, if shared { vec![0, 1, 1] } else { vec![0, 1, 2] });
        registry
            .restore(&document, &mut |_| panic!("no textures"))
            .unwrap();
        let mut incorrect = MaterialCodecRegistry::default();
        incorrect
            .register(BufferAliasCodec { shared: !shared })
            .unwrap();
        assert!(
            matches!(incorrect.restore(&document, &mut |_| panic!("no textures")), Err(SceneIoError::Unsupported(message)) if message.contains("contract"))
        );
    }
}
