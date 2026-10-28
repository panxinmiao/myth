use myth_resources::material::{AlphaMode, Material, MaterialSettings, RenderableMaterialTrait};

#[myth_resources::myth_material(
    shader = "test/procedural_cutout",
    shader_template_src = "// color coverage",
    depth_shader_template_src = "// matching depth coverage"
)]
struct ProceduralCutoutMaterial {
    #[uniform]
    threshold: f32,
}

#[test]
fn generated_custom_material_retains_coverage_template_and_epoch() {
    let material = ProceduralCutoutMaterial::default();
    assert_eq!(
        material.depth_shader_template(),
        Some("// matching depth coverage")
    );
    let before = material.version();
    material.settings_mut().blend_state = Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent::OVER,
    });
    assert!(material.version() > before);
    let wrapped = Material::new_custom(material);
    assert_eq!(
        wrapped.depth_shader_template(),
        Some("// matching depth coverage")
    );
    assert_eq!(
        wrapped
            .settings()
            .resolved_blend_state()
            .unwrap()
            .color
            .dst_factor,
        wgpu::BlendFactor::One
    );
}

#[test]
fn unset_blend_override_preserves_existing_alpha_policy() {
    assert_eq!(MaterialSettings::default().resolved_blend_state(), None);
    assert_eq!(
        MaterialSettings {
            alpha_mode: AlphaMode::Blend,
            ..Default::default()
        }
        .resolved_blend_state(),
        Some(wgpu::BlendState::ALPHA_BLENDING)
    );
    let override_state = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
    assert_eq!(
        MaterialSettings {
            alpha_mode: AlphaMode::Blend,
            blend_state: Some(override_state),
            ..Default::default()
        }
        .resolved_blend_state(),
        Some(override_state)
    );
}

#[test]
fn depth_bypass_surfaces_do_not_prime_an_equal_depth_color_pass() {
    assert!(MaterialSettings::default().writes_scene_depth());
    assert!(
        MaterialSettings {
            alpha_mode: AlphaMode::Mask,
            ..Default::default()
        }
        .writes_scene_depth()
    );
    assert!(
        !MaterialSettings {
            depth_write: false,
            ..Default::default()
        }
        .writes_scene_depth()
    );
    assert!(
        !MaterialSettings {
            depth_test: false,
            ..Default::default()
        }
        .writes_scene_depth()
    );
    assert!(
        !MaterialSettings {
            alpha_mode: AlphaMode::Blend,
            ..Default::default()
        }
        .writes_scene_depth()
    );
}
