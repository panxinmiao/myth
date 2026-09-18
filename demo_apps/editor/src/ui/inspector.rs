//! Object, pose, material and scene inspection.

use super::hierarchy::node_kind;
use super::state::UiAction;
use super::state::UiInput;
use super::widgets::ACCENT;
use super::widgets::MUTED;
use super::widgets::asset_description;
use super::widgets::color3_editor;
use super::widgets::color4_editor;
use super::widgets::number_editor;
use super::widgets::vec3_editor;
use crate::animation::pose::PoseSession;
use crate::scene::node_policy::PolicyIndex;
use crate::ui::display_name;
use egui::RichText;
use egui::Ui;
use glam::EulerRot;
use glam::Quat;
use myth_scene_io::AssetDocument;
use myth_scene_io::MaterialDocument;
use myth_scene_io::ProjectionDocument;
use myth_scene_io::SceneDocument;

pub(super) fn pose_inspector(
    ui: &mut Ui,
    document: &SceneDocument,
    selected: Option<&str>,
    pose: &PoseSession,
    actions: &mut Vec<UiAction>,
) {
    ui.label(format!("Animation pose at {:.3} s", pose.time));
    ui.weak("Adjust the pose, then Capture TRS in Animation. Scene defaults stay unchanged.");
    let Some(node) = selected.and_then(|id| document.nodes.iter().find(|node| node.id == id))
    else {
        ui.weak("Select an object or camera to pose.");
        return;
    };
    display_name::label(ui, node.name.as_deref().unwrap_or(&node.id));
    let mut transform = node.transform.clone();
    let mut changed = false;
    let transform_unlocked = PolicyIndex::new(document)
        .is_ok_and(|policy| policy.transform_lock_source(&node.id).is_none());
    ui.add_enabled_ui(!pose.playing && transform_unlocked, |ui| {
        changed |= vec3_editor(ui, "Position", &mut transform.translation, 0.05);
        let (x, y, z) = Quat::from_array(transform.rotation).to_euler(EulerRot::XYZ);
        let mut angles = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
        if vec3_editor(ui, "Rotation (degrees)", &mut angles, 0.5) {
            transform.rotation = Quat::from_euler(
                EulerRot::XYZ,
                angles[0].to_radians(),
                angles[1].to_radians(),
                angles[2].to_radians(),
            )
            .normalize()
            .to_array();
            changed = true;
        }
        changed |= vec3_editor(ui, "Scale", &mut transform.scale, 0.01);
    });
    if changed {
        actions.push(UiAction::EditPose {
            node: node.id.clone(),
            transform,
        });
    }
    if node.camera.is_some() {
        ui.weak("Capture editor view records this camera's position and rotation at the cursor.");
    }
}

/// Keep lock navigation outside disabled authoring controls so a locked node
/// remains inspectable and its owning lock can always be located.
pub(super) fn node_lock_notice(
    ui: &mut Ui,
    input: &UiInput<'_>,
    editable: bool,
    actions: &mut Vec<UiAction>,
) {
    let Some(id) = input.selection else {
        return;
    };
    let Ok(policy) = PolicyIndex::new(input.document) else {
        ui.weak("Node policy could not be read; editing is disabled.");
        return;
    };
    let label = |source: &str| {
        input
            .document
            .nodes
            .iter()
            .find(|node| node.id == source)
            .and_then(|node| node.name.as_deref())
            .unwrap_or(source)
            .to_owned()
    };
    if let Some(source) = policy.lock_source(id) {
        ui.colored_label(ACCENT, format!("Editing locked by {}", label(source)));
        ui.weak("This object is read-only. Selection and framing remain available.");
        if source == id
            && ui
                .add_enabled(editable, egui::Button::new("Unlock"))
                .clicked()
        {
            actions.push(UiAction::SetNodeLocked {
                node: id.into(),
                locked: false,
            });
        }
        if source != id && ui.button("Select locking ancestor").clicked() {
            actions.push(UiAction::Select(Some(source.into())));
        }
        ui.separator();
    } else if let Some(source) = policy.transform_lock_source(id) {
        ui.weak(format!("Transform locked by descendant {}", label(source)));
        if ui.small_button("Select locked descendant").clicked() {
            actions.push(UiAction::Select(Some(source.into())));
        }
        ui.separator();
    }
}

pub(super) fn node_scope_notice(
    ui: &mut Ui,
    input: &UiInput<'_>,
    scope: Option<&str>,
    actions: &mut Vec<UiAction>,
) -> bool {
    let Some(id) = input.selection else {
        return true;
    };
    let Ok(policy) = PolicyIndex::new(input.document) else {
        return false;
    };
    let target = policy.selection_target(id, scope);
    if target == id {
        return true;
    }
    let name = input
        .document
        .nodes
        .iter()
        .find(|node| node.id == target)
        .and_then(|node| node.name.as_deref())
        .unwrap_or(&target);
    ui.weak(format!(
        "Part of group {name}. Enter the group to edit its members."
    ));
    if ui.button("Enter group").clicked() {
        actions.push(UiAction::EnterGroup(target));
    }
    ui.separator();
    false
}

pub(super) fn inspector(ui: &mut Ui, input: &UiInput<'_>, actions: &mut Vec<UiAction>) {
    let Some(index) = input
        .selection
        .and_then(|id| input.document.nodes.iter().position(|node| node.id == id))
    else {
        scene_inspector(ui, input.document, actions, SceneSettingsSection::All);
        return;
    };
    let mut node = input.document.nodes[index].clone();
    let policy = PolicyIndex::new(input.document).ok();
    let unlocked = policy
        .as_ref()
        .is_some_and(|policy| policy.lock_source(&node.id).is_none());
    let transform_unlocked = policy
        .as_ref()
        .is_some_and(|policy| policy.transform_lock_source(&node.id).is_none());
    let mut changed = false;
    let mut active_camera = false;
    let mut edited_material = None;
    ui.push_id(node.id.clone(), |ui| {
        if !unlocked { ui.disable(); }
        let mut name = node.name.clone().unwrap_or_default();
        ui.weak(node_kind(&node));
        if ui
            .add(
                egui::TextEdit::singleline(&mut name)
                    .hint_text("Node name")
                    .desired_width(f32::INFINITY),
            )
            .changed()
        {
            node.name = (!name.is_empty()).then_some(name);
            changed = true;
        }
        changed |= ui.add_enabled(transform_unlocked, egui::Checkbox::new(&mut node.visible, "Visible")).changed();
        egui::CollapsingHeader::new("Transform")
            .default_open(true)
            .show(ui, |ui| {
                if !transform_unlocked { ui.disable(); }
                changed |= vec3_editor(ui, "Position", &mut node.transform.translation, 0.05);
                let (x, y, z) = Quat::from_array(node.transform.rotation).to_euler(EulerRot::XYZ);
                let mut angles = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
                if vec3_editor(ui, "Rotation (degrees)", &mut angles, 0.5) {
                    node.transform.rotation = Quat::from_euler(
                        EulerRot::XYZ,
                        angles[0].to_radians(),
                        angles[1].to_radians(),
                        angles[2].to_radians(),
                    )
                    .normalize()
                    .to_array();
                    changed = true;
                }
                changed |= vec3_editor(ui, "Scale", &mut node.transform.scale, 0.01);
            });
        if let Some(camera) = &mut node.camera {
            egui::CollapsingHeader::new("Camera")
                .default_open(true)
                .show(ui, |ui| {
                    let previous_projection = camera.projection;
                    egui::ComboBox::from_id_salt("projection")
                        .selected_text(match camera.projection {
                            ProjectionDocument::Perspective => "Perspective",
                            ProjectionDocument::Orthographic => "Orthographic",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut camera.projection,
                                ProjectionDocument::Perspective,
                                "Perspective",
                            );
                            ui.selectable_value(
                                &mut camera.projection,
                                ProjectionDocument::Orthographic,
                                "Orthographic",
                            );
                        });
                    if camera.projection != previous_projection {
                        camera.near = camera.near.max(0.001);
                        if camera.far.is_some_and(|far| far <= camera.near)
                            || (camera.projection == ProjectionDocument::Orthographic
                                && camera.far.is_none())
                        {
                            camera.far = Some(1000.0_f32.max(camera.near + 1.0));
                        }
                        changed = true;
                    }
                    if camera.projection == ProjectionDocument::Perspective {
                        let mut fov = camera.fov_radians.to_degrees();
                        if ui
                            .add(
                                egui::Slider::new(&mut fov, 1.0..=179.0)
                                    .text("FOV")
                                    .suffix("°"),
                            )
                            .changed()
                        {
                            camera.fov_radians = fov.to_radians();
                            changed = true;
                        }
                    } else {
                        changed |=
                            number_editor(ui, "Size", &mut camera.ortho_size, 0.1, 0.001..=1.0e6);
                    }
                    changed |= number_editor(
                        ui,
                        "Aspect (width / height)",
                        &mut camera.aspect,
                        0.01,
                        0.001..=1000.0,
                    );
                    ui.horizontal_wrapped(|ui| {
                        for (label, aspect) in [
                            ("16:9", 16.0 / 9.0),
                            ("4:3", 4.0 / 3.0),
                            ("1:1", 1.0),
                            ("9:16", 9.0 / 16.0),
                        ] {
                            if ui.small_button(label).clicked() {
                                camera.aspect = aspect;
                                changed = true;
                            }
                        }
                    });
                    // Adjacent representable values preserve near < far even
                    // for large coordinates where adding 0.001 rounds away.
                    let near_max = camera.far.map_or(1.0e6, f32::next_down);
                    let near_min = if camera.projection == ProjectionDocument::Perspective {
                        f32::MIN_POSITIVE.min(near_max)
                    } else { (-1.0e9_f32).min(near_max) };
                    changed |= number_editor(
                        ui,
                        "Near",
                        &mut camera.near,
                        0.01,
                        near_min..=near_max,
                    );
                    if camera.projection == ProjectionDocument::Perspective {
                        let mut finite = camera.far.is_some();
                        if ui.checkbox(&mut finite, "Finite lighting depth range")
                            .on_hover_text("Sets clustered-light depth and limits directional shadow reach. Perspective geometry, including Gaussian splats, keeps infinite far clipping. Uncheck for automatic lighting depth.")
                            .changed() {
                            camera.far = finite.then(|| 1000.0_f32.max(camera.near.next_up()));
                            changed = true;
                        }
                        if let Some(far) = &mut camera.far {
                            let far_min = camera.near.next_up();
                            changed |= number_editor(ui, "Lighting far", far, 1.0,
                                far_min..=1.0e9_f32.max(far_min));
                        }
                        ui.weak("Geometry keeps infinite far clipping.");
                    } else if let Some(far) = &mut camera.far {
                        let far_min = camera.near.next_up();
                        changed |= number_editor(ui, "Far", far, 1.0,
                            far_min..=1.0e9_f32.max(far_min));
                    }
                    if input.document.active_camera.as_deref() == Some(&node.id) {
                        ui.colored_label(ACCENT, "Active scene camera");
                    } else if ui.button("Use as scene camera").clicked() {
                        active_camera = true;
                    }
                    ui.weak("Camera aspect uses this lens ratio; Fit viewport adapts the preview without changing it.");
                    ui.separator();
                    ui.strong("Anti-aliasing");
                    changed |= crate::ui::render_settings::draw_camera_aa(ui, camera);
                    ui.separator();
                    if let Some(behavior) = input.document.behaviors.iter().find(|behavior|
                        behavior.type_id == myth_scene_io::ORBIT_CAMERA_TYPE
                        && matches!(&behavior.owner, myth_scene_io::BehaviorOwner::Node(id) if id == &node.id)) {
                        if ui.button("Edit Orbit controller").clicked() { actions.push(UiAction::InspectBehavior(behavior.id.clone())); }
                    } else if ui.button("Add Orbit controller").on_hover_text("Control this camera during Play. Edit target, pan, zoom, damping and limits in SceneLogic.").clicked() {
                        actions.push(UiAction::AddOrbit(node.id.clone()));
                    }
                });
        }
        if let Some(light) = &mut node.light {
            egui::CollapsingHeader::new("Light")
                .default_open(true)
                .show(ui, |ui| { changed |= crate::ui::render_settings::draw_light(ui, light); });
        }
        if let Some(mesh) = &mut node.mesh {
            egui::CollapsingHeader::new("Mesh")
                .default_open(true)
                .show(ui, |ui| {
                    ui.label("Geometry");
                    ui.add(
                        egui::Label::new(RichText::new(&mesh.geometry).small().color(MUTED))
                            .truncate(),
                    )
                    .on_hover_text(&mesh.geometry);
                    changed |= ui.checkbox(&mut mesh.visible, "Render mesh").changed();
                    changed |= ui
                        .checkbox(&mut mesh.cast_shadows, "Cast shadows")
                        .changed();
                    changed |= ui
                        .checkbox(&mut mesh.receive_shadows, "Receive shadows")
                        .changed();
                });
            if let Some(AssetDocument::Material(material)) =
                input.document.assets.get(&mesh.material)
            {
                let mut material = material.clone();
                egui::CollapsingHeader::new("Material")
                    .default_open(true)
                    .show(ui, |ui| {
                        let uses = input
                            .document
                            .nodes
                            .iter()
                            .filter(|node| {
                                node.mesh
                                    .as_ref()
                                    .is_some_and(|other| other.material == mesh.material)
                            })
                            .count();
                        ui.weak(format!("Shared asset · {uses} mesh instance(s)"));
                        ui.add(egui::Label::new(RichText::new(&mesh.material).small()).truncate())
                            .on_hover_text(&mesh.material);
                        if material_inspector(ui, &mut material) {
                            edited_material =
                                Some((mesh.material.clone(), AssetDocument::Material(material)));
                        }
                    });
            }
        }
        if let Some(gaussian) = &mut node.gaussian {
            if let Some(source) = crate::assets::gaussian::import::source_info(input.document, &gaussian.asset) {
                ui.add(egui::Label::new(format!("Imported from: {}", display_name::short_name(&source.name))).truncate())
                    .on_hover_text(source.original_source.display().to_string());
            }
            if let Some(asset) = input.document.assets.get(&gaussian.asset) {
                let (_, source) = asset_description(asset);
                ui.add(egui::Label::new(format!("Current asset: {}", display_name::compact_name(&source, 42))).truncate()).on_hover_text(source);
            }
            let managed = crate::assets::gaussian::editor::behavior_controls_component(input.document, &node.id);
            changed |= crate::assets::gaussian::editor::draw(ui, gaussian, managed);
        }
        ui.separator();
        ui.add(egui::Label::new(RichText::new(&node.id).small().color(MUTED)).truncate())
            .on_hover_text(&node.id);
    });
    if changed || active_camera || edited_material.is_some() {
        let mut document = input.document.clone();
        if active_camera {
            document.active_camera = Some(node.id.clone());
        }
        document.nodes[index] = node;
        if let Some((id, material)) = edited_material {
            document.assets.insert(id, material);
        }
        actions.push(UiAction::ReplaceDocument {
            label: "Edit properties".into(),
            document: Box::new(document),
        });
    }
}

pub(super) fn material_inspector(ui: &mut Ui, material: &mut MaterialDocument) -> bool {
    let mut changed = false;
    match material {
        MaterialDocument::Physical(material) => {
            ui.weak("Physical material");
            let p = &mut material.data.parameters;
            changed |= color4_editor(ui, "Base color", &mut p.color);
            changed |= ui
                .add(egui::Slider::new(&mut p.roughness, 0.0..=1.0).text("Roughness"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut p.metalness, 0.0..=1.0).text("Metalness"))
                .changed();
            changed |= color3_editor(ui, "Emissive", &mut p.emissive);
            changed |= number_editor(ui, "Emission", &mut p.emissive_intensity, 0.1, 0.0..=1.0e6);
        }
        MaterialDocument::Unlit(material) => {
            ui.weak("Unlit material");
            changed |= color4_editor(ui, "Color", &mut material.parameters.color);
            changed |= ui
                .add(egui::Slider::new(&mut material.parameters.opacity, 0.0..=1.0).text("Opacity"))
                .changed();
        }
        MaterialDocument::Phong(material) => {
            ui.weak("Phong material");
            changed |= color4_editor(ui, "Color", &mut material.parameters.color);
            changed |= color3_editor(ui, "Specular", &mut material.parameters.specular);
            changed |= number_editor(
                ui,
                "Shininess",
                &mut material.parameters.shininess,
                1.0,
                0.0..=1.0e4,
            );
        }
        MaterialDocument::Gltf {
            overrides: Some(material),
            ..
        } => {
            ui.weak("glTF material override");
            changed |= material_inspector(ui, material);
        }
        MaterialDocument::Gltf {
            overrides: None, ..
        } => {
            ui.weak("Source material has no authored override. Reload the scene to capture editable values.");
        }
        MaterialDocument::Custom(material) => {
            ui.weak(format!("Custom material: {}", material.codec));
            ui.weak(
                "Custom parameters are preserved; a dedicated inspector is required to edit them.",
            );
        }
    }
    changed
}

#[derive(Clone, Copy)]
pub(super) enum SceneSettingsSection {
    All,
    Environment,
    Rendering,
}

pub(super) fn scene_inspector(
    ui: &mut Ui,
    source: &SceneDocument,
    actions: &mut Vec<UiAction>,
    section: SceneSettingsSection,
) {
    let mut settings = source.settings.clone();
    let mut changed = false;
    if matches!(
        section,
        SceneSettingsSection::All | SceneSettingsSection::Environment
    ) {
        ui.strong("ENVIRONMENT");
        let output = crate::ui::render_settings::draw_environment_with_metadata(
            ui,
            &mut settings,
            &source.assets,
            &source.editor_metadata,
        );
        changed |= output.changed;
        for action in output.actions {
            actions.push(match action {
                crate::ui::render_settings::EnvironmentAction::ImportHdr(target) => {
                    UiAction::ImportEnvironment(target)
                }
                crate::ui::render_settings::EnvironmentAction::Choose(target) => {
                    UiAction::ChooseEnvironment(target)
                }
                crate::ui::render_settings::EnvironmentAction::Locate(id) => {
                    UiAction::LocateLibraryAsset(id)
                }
                crate::ui::render_settings::EnvironmentAction::SaveToLibrary(asset) => {
                    UiAction::AssetLibrary(
                        crate::assets::library::panel::LibraryCommand::SaveEnvironment { asset },
                    )
                }
            });
        }
    }
    if matches!(
        section,
        SceneSettingsSection::All | SceneSettingsSection::Rendering
    ) {
        ui.separator();
        ui.strong("SCENE RENDER SETTINGS");
        if ui.button("Import and apply color LUT...").clicked() {
            actions.push(UiAction::ImportLut);
        }
        changed |= crate::ui::render_settings::draw_postprocess(ui, &mut settings, &source.assets);
    }
    if changed {
        let mut document = source.clone();
        document.settings = settings;
        actions.push(UiAction::ReplaceDocument {
            label: "Edit scene settings".into(),
            document: Box::new(document),
        });
    }
}
