use myth_resources::material::{
    AlphaMode, Material, MaterialPipelineOverrides, MaterialSettings, RenderableMaterialTrait,
};

#[test]
fn optional_raster_policy_preserves_defaults_and_bypasses_equal_prepass() {
    let settings = MaterialSettings::default();
    let default = MaterialPipelineOverrides::default();
    assert_eq!(
        default.main_depth_compare(&settings, false),
        wgpu::CompareFunction::Greater
    );
    assert_eq!(
        default.main_depth_compare(&settings, true),
        wgpu::CompareFunction::Equal
    );
    assert!(default.writes_scene_depth(&settings));

    let override_policy = MaterialPipelineOverrides {
        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
        transparent_sort_bias: Some(-60000.0),
    };
    for has_prepass in [false, true] {
        assert_eq!(
            override_policy.main_depth_compare(&settings, has_prepass),
            wgpu::CompareFunction::GreaterEqual
        );
        assert_eq!(
            override_policy.main_depth_compare(
                &MaterialSettings {
                    depth_test: false,
                    ..settings
                },
                has_prepass
            ),
            wgpu::CompareFunction::Always
        );
    }
    assert!(!override_policy.writes_scene_depth(&settings));
}

#[test]
fn generated_raster_policy_publishes_an_epoch_and_clone_is_independent() {
    let material = ProceduralCutoutMaterial::default();
    let before = material.version();
    drop(material.pipeline_overrides_mut());
    assert_eq!(material.version(), before);
    {
        let mut policy = material.pipeline_overrides_mut();
        policy.depth_compare = Some(wgpu::CompareFunction::GreaterEqual);
        policy.transparent_sort_bias = Some(-820000.0);
        assert!(material.publication_gate().try_read().is_none());
    }
    assert!(material.version() > before);
    let cloned = material.clone();
    assert_eq!(cloned.pipeline_overrides(), material.pipeline_overrides());
    cloned.pipeline_overrides_mut().transparent_sort_bias = Some(20000.0);
    assert_eq!(
        material.pipeline_overrides().transparent_sort_bias,
        Some(-820000.0)
    );
    let wrapped = Material::new_custom(material);
    assert_eq!(
        wrapped.pipeline_overrides().depth_compare,
        Some(wgpu::CompareFunction::GreaterEqual)
    );
    assert_eq!(
        wrapped.as_renderable().pipeline_overrides(),
        wrapped.pipeline_overrides()
    );
}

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
