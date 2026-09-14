//! Ordinary Gaussian Inspector edits are immediate, reversible and persistent.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;
use std::sync::Arc;

use myth::prelude::{
    GaussianInstance, GaussianPresentation, GaussianRadialReveal, GaussianReveal, Vec3,
};
use myth::resources::{
    GaussianAsset, GaussianAssetHandle, GaussianAssetSettings, GaussianColorSpace,
    GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding,
    GaussianPageId, GaussianShTable, GaussianSourceBasis,
};
use myth_editor::assets::gaussian::editor as gaussian_editor;
use myth_editor::scene::runtime_sync;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::gaussian::{
    GaussianClipDocument, GaussianDotShapeDocument, GaussianLodDocument,
    GaussianNativeSurfaceModeDocument, GaussianRevealDocument,
};
use myth_scene_io::{
    AssetDocument, GaussianDocument, GaussianSourceDocument, NodeDocument, SceneDocument,
};

struct Fixture {
    root: PathBuf,
    document: SceneDocument,
    bytes: Vec<u8>,
}

impl Fixture {
    fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("myth-gaussian-inspector-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let splat = GaussianPackedV1Splat::try_from_components(
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, 0.15, 0.02],
            0.9,
        )
        .unwrap();
        let table = Arc::new(GaussianShTable::new(0, vec![0x3400_3800, 0]).unwrap());
        let page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            Vec3::splat(-1.0),
            Vec3::ONE,
            0,
            GaussianPageEncoding::MythPackedV1(
                GaussianPackedV1Page::new(vec![splat], table, None).unwrap(),
            ),
        )
        .unwrap();
        let asset = GaussianAsset::new(
            vec![page],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings {
                mip_splatting: true,
                kernel_size: 0.3,
                color_space: GaussianColorSpace::LinRec709Display,
            },
        )
        .unwrap();
        let bytes = myth::assets::native_gaussian::encode_gaussian(&asset).unwrap();
        std::fs::write(root.join("source.myth-gaussian"), &bytes).unwrap();
        let mut instance = GaussianInstance::new(GaussianAssetHandle::default());
        instance.presentation = GaussianPresentation::new(GaussianReveal::Radial(
            GaussianRadialReveal::new(Vec3::ZERO, 2.0).unwrap(),
        ));
        let mut document = SceneDocument::new();
        document.assets.insert(
            "source".into(),
            AssetDocument::Gaussian(GaussianSourceDocument::Native {
                uri: "source.myth-gaussian".into(),
            }),
        );
        let mut node = NodeDocument::new("cloud");
        node.gaussian = Some(GaussianDocument::from_runtime(&instance, "source".into()).unwrap());
        document.nodes.push(node);
        document.roots.push("cloud".into());
        Self {
            root,
            document,
            bytes,
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        assert_eq!(self.root.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.root
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-gaussian-inspector-")
        );
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn edited(before: &SceneDocument) -> SceneDocument {
    let mut after = before.clone();
    after.nodes[0].visible = false;
    let value = after.nodes[0].gaussian.as_mut().unwrap();
    value.cast_shadows = true;
    value.lod_constraint = GaussianLodDocument::CoarsestOnly;
    value.native_surface.mode = GaussianNativeSurfaceModeDocument::MaxDensityPlane;
    value.native_surface.alpha_cutoff = 0.14;
    value.native_surface.material.roughness = 0.81;
    value.native_surface.material.metalness = 0.15;
    value.native_surface.material.direct_strength = 0.6;
    value.native_surface.material.ibl_strength = 1.7;
    value.native_surface.material.baked_radiance_strength = 0.4;
    value.native_surface.material.ambient_strength = 0.2;
    value.native_surface.material.receive_shadows = false;
    let GaussianRevealDocument::Radial(reveal) = &mut value.presentation.reveal else {
        unreachable!()
    };
    reveal.progress = 0.45;
    reveal.dot_shape = GaussianDotShapeDocument::Spherical {
        clamp_to_source: false,
    };
    reveal.dot_size = 0.02;
    reveal.dot_keep_fraction = 0.4;
    after
}

#[tokio::test]
async fn gaussian_component_patch_undo_redo_and_save_keep_source_and_handles() {
    let fixture = Fixture::new();
    let before = fixture.document.clone();
    let after = edited(&before);
    assert!(runtime_sync::can_patch(&before, &after));
    let mut session =
        EditorSession::from_document(before.clone(), fixture.root.clone(), None).unwrap();
    let mut live = workflow::instantiate_document(&before, &fixture.root)
        .await
        .unwrap();
    let node = live.node("cloud").unwrap();
    let asset_handle = live.bindings.assets.gaussians["source"];
    let asset = live.assets.gaussian_assets.get(asset_handle).unwrap();
    session
        .apply_document("Edit Gaussian properties", after.clone())
        .unwrap();
    runtime_sync::patch(&mut live, &before, &after).unwrap();
    assert_eq!(live.node("cloud"), Some(node));
    assert_eq!(live.scene.gaussian_asset(node), Some(asset_handle));
    assert!(Arc::ptr_eq(
        &asset,
        &live.assets.gaussian_assets.get(asset_handle).unwrap()
    ));
    assert_eq!(live.snapshot().unwrap(), after);
    assert!(session.undo());
    runtime_sync::patch(&mut live, &after, &session.document).unwrap();
    assert_eq!(live.snapshot().unwrap(), before);
    assert!(session.redo());
    runtime_sync::patch(&mut live, &before, &session.document).unwrap();
    assert_eq!(live.snapshot().unwrap(), after);
    let path = fixture.root.join("saved.mythscene");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    let (reopened, _) = workflow::open(path).await.unwrap();
    assert_eq!(saved.document, reopened.document);
    assert_eq!(reopened.document.nodes[0].gaussian, after.nodes[0].gaussian);
    assert_eq!(
        std::fs::read(fixture.root.join("source.myth-gaussian")).unwrap(),
        fixture.bytes
    );
}

#[tokio::test]
async fn invalid_gaussian_patch_is_atomic_and_resource_changes_require_rebuild() {
    let fixture = Fixture::new();
    let before = &fixture.document;
    let mut live = workflow::instantiate_document(before, &fixture.root)
        .await
        .unwrap();
    let mut after = edited(before);
    after.nodes[0].transform.translation = [7.0, 8.0, 9.0];
    after.nodes[0].gaussian.as_mut().unwrap().clip = Some(GaussianClipDocument {
        minimum: [2.0; 3],
        maximum: [1.0; 3],
    });
    assert!(runtime_sync::patch(&mut live, before, &after).is_err());
    assert_eq!(&live.snapshot().unwrap(), before);
    after = edited(before);
    after.nodes[0].gaussian.as_mut().unwrap().asset = "different".into();
    assert!(!runtime_sync::can_patch(before, &after));
    after = before.clone();
    after.nodes[0].gaussian = None;
    assert!(!runtime_sync::can_patch(before, &after));
    after = edited(before);
    after.nodes[0].transform.translation[0] = 7.0;
    live.bindings
        .assets
        .gaussians
        .insert("source".into(), GaussianAssetHandle::default());
    assert!(runtime_sync::patch(&mut live, before, &after).is_err());
    assert_eq!(
        live.scene
            .node(live.node("cloud").unwrap())
            .unwrap()
            .transform
            .position,
        Vec3::ZERO
    );
}

#[test]
fn gaussian_inspector_emits_edits_but_disables_behavior_owned_surface_controls() {
    for managed in [false, true] {
        let context = egui::Context::default();
        let mut value = GaussianDocument::from_runtime(
            &GaussianInstance::new(GaussianAssetHandle::default()),
            "source".into(),
        )
        .unwrap();
        let initial = value.clone();
        let frame = |events: Vec<egui::Event>, value: &mut GaussianDocument| {
            let mut changed = false;
            let output = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(700.0, 900.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    egui::CentralPanel::default().show_inside(ui, |ui| {
                        changed = gaussian_editor::draw(ui, value, managed);
                    });
                },
            );
            (changed, output)
        };
        let (_, output) = frame(Vec::new(), &mut value);
        let position = output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::epaint::Shape::Text(text) if text.galley.job.text == "Native lighting" => {
                    Some(text.pos + text.galley.size() * 0.5)
                }
                _ => None,
            })
            .expect("Native lighting control is visible");
        frame(
            vec![
                egui::Event::PointerMoved(position),
                egui::Event::PointerButton {
                    pos: position,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            &mut value,
        );
        let (changed, _) = frame(
            vec![egui::Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            &mut value,
        );
        assert_eq!(changed, !managed);
        if managed {
            assert_eq!(value, initial);
        } else {
            assert_eq!(
                value.native_surface.mode,
                GaussianNativeSurfaceModeDocument::MaxDensityPlane
            );
        }
    }
}

#[test]
fn gaussian_inspector_preserves_valid_values_outside_widget_ranges() {
    let context = egui::Context::default();
    let mut instance = GaussianInstance::new(GaussianAssetHandle::default());
    instance.presentation = GaussianPresentation::new(GaussianReveal::Radial(
        GaussianRadialReveal::new(Vec3::ZERO, 20_000_000.0).unwrap(),
    ));
    let mut value = GaussianDocument::from_runtime(&instance, "source".into()).unwrap();
    let GaussianRevealDocument::Radial(radial) = &mut value.presentation.reveal else {
        unreachable!()
    };
    radial.lift_height = 20_000_000.0;
    radial.dot_shape = GaussianDotShapeDocument::Spherical {
        clamp_to_source: false,
    };
    radial.dot_size = 10_000.0;
    value.validate().unwrap();
    let initial = value.clone();
    let frame = |events: Vec<egui::Event>, value: &mut GaussianDocument| {
        let mut changed = false;
        let output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(700.0, 900.0),
                )),
                events,
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show_inside(ui, |ui| {
                    changed = gaussian_editor::draw(ui, value, false);
                });
            },
        );
        (changed, output)
    };
    for _ in 0..3 {
        let (changed, _) = frame(Vec::new(), &mut value);
        assert!(
            !changed,
            "Opening the Inspector must not create an authoring edit"
        );
        assert_eq!(value, initial);
    }
    let (_, output) = frame(Vec::new(), &mut value);
    let position = output
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            egui::epaint::Shape::Text(text) if text.galley.job.text == "Native lighting" => {
                Some(text.pos + text.galley.size() * 0.5)
            }
            _ => None,
        })
        .unwrap();
    frame(
        vec![
            egui::Event::PointerMoved(position),
            egui::Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        &mut value,
    );
    let (changed, _) = frame(
        vec![egui::Event::PointerButton {
            pos: position,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut value,
    );
    assert!(changed);
    assert_eq!(
        value.native_surface.mode,
        GaussianNativeSurfaceModeDocument::MaxDensityPlane
    );
    assert_eq!(
        value.presentation, initial.presentation,
        "An unrelated property edit must not clamp the authored reveal"
    );
}
