use std::collections::{BTreeMap, BTreeSet};

use myth_scene_io::{
    AssetDocument, BehaviorAssetReference, BehaviorCatalog, BehaviorDocument, BehaviorOwner,
    BehaviorTypeDescriptor, MaterialDocument, NodeDocument, Result, SceneDocument, SceneIoError,
};

use crate::animation::authoring as animation;
use crate::assets::materials::editor as materials;
use crate::previs::{document as previs, proxies};
use crate::scene::session::{AddKind, EditorSession};

use super::types::{
    BehaviorOrder, CameraProjection, EditOperation, EditRequest, EditSummary, EntityRef,
    LightParameters, MAX_OPERATIONS, NodeKind, OwnerRef, PreparedEdit, ShotParameters,
    StandardMaterialParameters, TrsChannel, TrsKeyValue,
};
use super::visual_settings;

pub(super) fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Authoring: {message}"))
}

/// Prepare against an exact in-process document revision and the current
/// project's catalog. This does not execute a catalog's native implementation.
pub fn prepare(
    session: &EditorSession,
    request: EditRequest,
    catalog: &BehaviorCatalog,
) -> Result<PreparedEdit> {
    if request.base_revision != session.revision() {
        return Err(invalid(
            "document revision changed; query the current scene and prepare again",
        ));
    }
    valid_text(&request.label, "label", 128)?;
    if request.operations.is_empty() || request.operations.len() > MAX_OPERATIONS {
        return Err(invalid(format!("provide 1..={MAX_OPERATIONS} operations")));
    }
    catalog.validate()?;
    session.document.validate()?;
    let mut document = session.document.clone();
    let mut aliases = BTreeMap::new();
    let mut summary = Vec::new();
    let mut created_trs_targets = BTreeSet::new();
    for (index, operation) in request.operations.into_iter().enumerate() {
        let trs_target = match &operation {
            EditOperation::CreateTrsClip { node, .. } => Some(node.clone()),
            _ => None,
        };
        let result = apply_operation(&mut document, &mut aliases, operation, session, catalog)
            .map_err(|error| invalid(format!("operation {index}: {error}")))?;
        if let Some(target) = trs_target {
            created_trs_targets.insert(node_id(&document, &target, &aliases)?);
        }
        summary.push(result);
    }
    // A newly created clip initially captures its first key as the rest pose.
    // Later operations may leave a different authored pose. The generic session
    // normalizer only synchronizes previously existing rest entries; finalize
    // the rest entries introduced by explicit TRS creation here. Existing
    // imported rest data and every recorded key remain unchanged.
    for node in &document.nodes {
        if created_trs_targets.contains(&node.id)
            && !session
                .document
                .animation
                .rest_transforms
                .contains_key(&node.id)
            && let Some(rest) = document.animation.rest_transforms.get_mut(&node.id)
        {
            rest.clone_from(&node.transform);
        }
    }
    crate::behavior::editor::validate_logic_edit_with_catalog(&document, catalog)?;
    // Reuse the session's rest-pose normalization and source invariants. Only a
    // clone receives this command; the host performs the actual final commit.
    let mut normalized = session.clone();
    normalized.apply_document(&request.label, document)?;
    if let Some(scope) = &request.scope {
        super::scope::validate(&session.document, &normalized.document, scope)?;
    }
    Ok(PreparedEdit {
        base_revision: request.base_revision,
        label: request.label,
        document: normalized.document,
        summary,
        created_ids: aliases
            .into_iter()
            .map(|(alias, (_, id))| (alias, id))
            .collect(),
    })
}

pub fn prepare_builtin(session: &EditorSession, request: EditRequest) -> Result<PreparedEdit> {
    prepare(
        session,
        request,
        &crate::scene::workflow::builtin_behavior_catalog(),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EntityKind {
    Node,
    Shot,
    Material,
    Behavior,
    Clip,
}
type Aliases = BTreeMap<String, (EntityKind, String)>;

fn valid_text(value: &str, label: &str, limit: usize) -> Result<()> {
    if value.trim().is_empty() || value.len() > limit || value.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{label} must have 1..={limit} bytes without control characters"
        )));
    }
    Ok(())
}

fn check_alias(aliases: &Aliases, alias: &str) -> Result<()> {
    valid_text(alias, "alias", 128)?;
    if !alias
        .bytes()
        .all(|value| value.is_ascii_alphanumeric() || matches!(value, b'_' | b'-'))
    {
        return Err(invalid(
            "aliases may contain only ASCII letters, digits, '-' and '_'",
        ));
    }
    if aliases.contains_key(alias) {
        return Err(invalid(format!("duplicate alias '{alias}'")));
    }
    Ok(())
}

fn resolve(reference: &EntityRef, aliases: &Aliases, kind: EntityKind) -> Result<String> {
    match reference {
        EntityRef::Id { id } => {
            valid_text(id, "id", 1024)?;
            Ok(id.clone())
        }
        EntityRef::Alias { alias } => match aliases.get(alias) {
            Some((actual, id)) if *actual == kind => Ok(id.clone()),
            Some(_) => Err(invalid(format!(
                "alias '{alias}' has the wrong object type"
            ))),
            None => Err(invalid(format!("alias '{alias}' has not been created yet"))),
        },
    }
}

fn node_mut<'a>(document: &'a mut SceneDocument, id: &str) -> Result<&'a mut NodeDocument> {
    document
        .nodes
        .iter_mut()
        .find(|node| node.id == id)
        .ok_or_else(|| invalid(format!("node '{id}' does not exist")))
}

fn node_id(document: &SceneDocument, reference: &EntityRef, aliases: &Aliases) -> Result<String> {
    let id = resolve(reference, aliases, EntityKind::Node)?;
    if !document.nodes.iter().any(|node| node.id == id) {
        return Err(invalid(format!("node '{id}' does not exist")));
    }
    Ok(id)
}

fn summary(operation: &str, targets: Vec<String>, description: impl Into<String>) -> EditSummary {
    EditSummary {
        operation: operation.into(),
        targets,
        description: description.into(),
    }
}

fn resolve_shot_parameters(
    document: &SceneDocument,
    aliases: &Aliases,
    id: String,
    parameters: ShotParameters,
) -> Result<previs::Shot> {
    let camera = node_id(document, &parameters.camera, aliases)?;
    let actions = parameters
        .actions
        .into_iter()
        .map(|selection| {
            Ok(crate::animation::inspection::ActionSelection {
                player: node_id(document, &selection.player, aliases)?,
                action: selection.action,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let shot = previs::Shot {
        id,
        name: parameters.name,
        camera,
        actions,
        sequence: parameters.sequence,
        start_frame: parameters.start_frame,
        end_frame: parameters.end_frame,
        fps: parameters.fps,
        width: parameters.width,
        height: parameters.height,
    };
    previs::validate_references(document, &shot).map_err(invalid)?;
    Ok(shot)
}

fn apply_operation(
    document: &mut SceneDocument,
    aliases: &mut Aliases,
    operation: EditOperation,
    session: &EditorSession,
    catalog: &BehaviorCatalog,
) -> Result<EditSummary> {
    match operation {
        EditOperation::FrameSubject {
            camera,
            subject,
            settings,
        } => {
            let camera = node_id(document, &camera, aliases)?;
            let subject = node_id(document, &subject, aliases)?;
            let (candidate, _) =
                crate::previs::framing::frame_subject(document, &camera, &subject, &settings)
                    .map_err(invalid)?;
            *document = candidate;
            Ok(summary(
                "frame_subject",
                vec![camera],
                "Frame the authored subject bounds; only the camera pose changes",
            ))
        }
        EditOperation::CreateProxy {
            alias,
            kind,
            name,
            position,
        } => {
            check_alias(aliases, &alias)?;
            valid_text(&name, "proxy name", 256)?;
            let (mut candidate, id) = proxies::add_proxy(document, kind, position)?;
            node_mut(&mut candidate, &id)?.name = Some(name.clone());
            *document = candidate;
            aliases.insert(alias, (EntityKind::Node, id.clone()));
            Ok(summary(
                "create_proxy",
                vec![id],
                format!(
                    "Create {} '{name}' as editable primitive parts",
                    kind.label()
                ),
            ))
        }
        EditOperation::CreateShot { alias, parameters } => {
            check_alias(aliases, &alias)?;
            let mut metadata = previs::read(document).map_err(invalid)?;
            let original = previs::read(&session.document).map_err(invalid)?;
            let id = loop {
                let id = format!("authoring-shot-{}", uuid::Uuid::new_v4());
                if !metadata
                    .shots
                    .iter()
                    .chain(&original.shots)
                    .any(|shot| shot.id == id)
                    && !aliases.values().any(|(_, existing)| existing == &id)
                {
                    break id;
                }
            };
            let shot = resolve_shot_parameters(document, aliases, id.clone(), parameters)?;
            let name = shot.name.clone();
            metadata.shots.push(shot);
            *document = previs::write(document, &metadata).map_err(invalid)?;
            aliases.insert(alias, (EntityKind::Shot, id.clone()));
            Ok(summary(
                "create_shot",
                vec![id],
                format!(
                    "Create Shot '{name}' with camera/action references and fixed output timing"
                ),
            ))
        }
        EditOperation::UpdateShot { shot, parameters } => {
            let id = resolve(&shot, aliases, EntityKind::Shot)?;
            let mut metadata = previs::read(document).map_err(invalid)?;
            let existing = metadata
                .shots
                .iter_mut()
                .find(|shot| shot.id == id)
                .ok_or_else(|| invalid(format!("Shot '{id}' does not exist")))?;
            *existing = resolve_shot_parameters(document, aliases, id.clone(), parameters)?;
            *document = previs::write(document, &metadata).map_err(invalid)?;
            Ok(summary(
                "update_shot",
                vec![id],
                "Replace Shot metadata; retain its identity and scene-owned camera/animation data",
            ))
        }
        EditOperation::DeleteShot { shot } => {
            let id = resolve(&shot, aliases, EntityKind::Shot)?;
            let mut metadata = previs::read(document).map_err(invalid)?;
            let index = metadata
                .shots
                .iter()
                .position(|shot| shot.id == id)
                .ok_or_else(|| invalid(format!("Shot '{id}' does not exist")))?;
            metadata.shots.remove(index);
            *document = previs::write(document, &metadata).map_err(invalid)?;
            Ok(summary(
                "delete_shot",
                vec![id],
                "Delete Shot metadata; retain scene cameras, animation and proxy assets",
            ))
        }
        EditOperation::CreateNode {
            alias,
            kind,
            name,
            parent,
        } => {
            check_alias(aliases, &alias)?;
            valid_text(&name, "node name", 256)?;
            let parent = parent
                .as_ref()
                .map(|value| node_id(document, value, aliases))
                .transpose()?;
            let mut isolated =
                EditorSession::from_document(document.clone(), session.asset_base.clone(), None)?;
            let temporary_id = isolated.add(kind.into())?;
            *document = isolated.document;
            // The constructor's short allocator starts at one in this isolated
            // session. Give the new object a durable identity before publishing
            // aliases, so delete/create never reuses a removed node's ID.
            let id = loop {
                let id = format!("authoring-node-{}", uuid::Uuid::new_v4());
                if !document.nodes.iter().any(|node| node.id == id)
                    && !session.document.nodes.iter().any(|node| node.id == id)
                    && !aliases.values().any(|(_, existing)| existing == &id)
                {
                    break id;
                }
            };
            node_mut(document, &temporary_id)?.id.clone_from(&id);
            for root in &mut document.roots {
                if root == &temporary_id {
                    root.clone_from(&id);
                }
            }
            if document.active_camera.as_ref() == Some(&temporary_id) {
                document.active_camera = Some(id.clone());
            }
            node_mut(document, &id)?.name = Some(name.clone());
            if let Some(parent) = parent {
                document.roots.retain(|root| root != &id);
                node_mut(document, &parent)?.children.push(id.clone());
            }
            aliases.insert(alias, (EntityKind::Node, id.clone()));
            Ok(summary(
                "create_node",
                vec![id],
                format!("Create {kind:?} '{name}'"),
            ))
        }
        EditOperation::SetTransform { node, local } => {
            let id = node_id(document, &node, aliases)?;
            local.validate()?;
            node_mut(document, &id)?.transform = local;
            Ok(summary(
                "set_transform",
                vec![id],
                "Set local translation, XYZW rotation and scale",
            ))
        }
        EditOperation::RenameNode { node, name } => {
            valid_text(&name, "node name", 256)?;
            let id = node_id(document, &node, aliases)?;
            node_mut(document, &id)?.name = Some(name.clone());
            Ok(summary(
                "rename_node",
                vec![id],
                format!("Rename node to '{name}'"),
            ))
        }
        EditOperation::DeleteNode { node } => {
            let id = node_id(document, &node, aliases)?;
            let mut isolated =
                EditorSession::from_document(document.clone(), session.asset_base.clone(), None)?;
            isolated.selected = Some(id.clone());
            isolated.delete_selected()?;
            let removed: Vec<_> = document
                .nodes
                .iter()
                .filter(|node| {
                    !isolated
                        .document
                        .nodes
                        .iter()
                        .any(|remaining| remaining.id == node.id)
                })
                .map(|node| node.id.clone())
                .collect();
            let count = removed.len();
            *document = isolated.document;
            Ok(summary(
                "delete_node",
                removed,
                format!("Delete subtree '{id}' ({count} nodes); retain shared assets"),
            ))
        }
        EditOperation::CreateMaterial {
            alias,
            name,
            parameters,
        } => {
            check_alias(aliases, &alias)?;
            valid_text(&name, "material name", 256)?;
            let (created, id) = materials::create_material(document, parameters.kind(), None)?;
            *document = materials::rename_material(&created, &id, &name)?;
            set_material(document, &id, &parameters)?;
            aliases.insert(alias, (EntityKind::Material, id.clone()));
            Ok(summary(
                "create_material",
                vec![id],
                format!("Create standard material '{name}'"),
            ))
        }
        EditOperation::SetMaterial {
            material,
            parameters,
        } => {
            let id = resolve(&material, aliases, EntityKind::Material)?;
            let users = crate::assets::materials::library::material_usage(document, &id).total();
            set_material(document, &id, &parameters)?;
            Ok(summary(
                "set_material",
                vec![id],
                format!("Edit shared material; {users} scene references use this asset"),
            ))
        }
        EditOperation::AssignMaterial { node, material } => {
            let node = node_id(document, &node, aliases)?;
            let material = resolve(&material, aliases, EntityKind::Material)?;
            *document = materials::assign_material(document, &node, &material)?;
            Ok(summary(
                "assign_material",
                vec![node, material],
                "Bind a material asset to one mesh",
            ))
        }
        EditOperation::MakeMaterialUnique { node, alias } => {
            check_alias(aliases, &alias)?;
            let node = node_id(document, &node, aliases)?;
            let (candidate, material) = materials::make_unique(document, &node)?;
            *document = candidate;
            aliases.insert(alias, (EntityKind::Material, material.clone()));
            Ok(summary(
                "make_material_unique",
                vec![node, material],
                "Copy complete material for one mesh; retain textures, source and advanced parameters",
            ))
        }
        EditOperation::AssignTexture {
            material,
            slot,
            texture_id,
        } => {
            let material = resolve(&material, aliases, EntityKind::Material)?;
            if let Some(id) = &texture_id {
                valid_text(id, "texture id", 1024)?;
                super::texture_bindings::validate_texture(document, id, slot)?;
            }
            *document =
                materials::assign_texture(document, &material, slot.name(), texture_id.as_deref())?;
            Ok(summary(
                "assign_texture",
                vec![material],
                format!(
                    "Bind {} to {}; retain UV transform and all other slots",
                    texture_id.as_deref().unwrap_or("no texture"),
                    slot.name()
                ),
            ))
        }
        EditOperation::SetLight { node, parameters } => {
            let id = node_id(document, &node, aliases)?;
            validate_light(&parameters)?;
            let light = node_mut(document, &id)?
                .light
                .as_mut()
                .ok_or_else(|| invalid("node has no light"))?;
            if std::mem::discriminant(&light.kind) != std::mem::discriminant(&parameters.kind) {
                return Err(invalid(
                    "changing the light kind is unsupported; create the required light kind",
                ));
            }
            light.color = parameters.color;
            light.intensity = parameters.intensity;
            light.kind = parameters.kind;
            light.cast_shadows = parameters.cast_shadows;
            light.validate()?;
            Ok(summary(
                "set_light",
                vec![id],
                "Set light parameters; retain flags and advanced shadow settings",
            ))
        }
        EditOperation::SetCamera { node, parameters } => {
            let id = node_id(document, &node, aliases)?;
            let camera = node_mut(document, &id)?
                .camera
                .as_mut()
                .ok_or_else(|| invalid("node has no camera"))?;
            camera.projection = match parameters.projection {
                CameraProjection::Perspective => myth_scene_io::ProjectionDocument::Perspective,
                CameraProjection::Orthographic => myth_scene_io::ProjectionDocument::Orthographic,
            };
            camera.fov_radians = parameters.fov_radians;
            camera.aspect = parameters.aspect;
            camera.near = parameters.near;
            camera.far = parameters.far;
            camera.ortho_size = parameters.ortho_size;
            camera.validate()?;
            Ok(summary(
                "set_camera",
                vec![id],
                "Set lens parameters; retain anti-aliasing and debug settings",
            ))
        }
        EditOperation::SetCameraAa {
            node,
            anti_aliasing,
        } => {
            anti_aliasing.validate()?;
            if let myth_scene_io::AntiAliasingDocument::Msaa { samples }
            | myth_scene_io::AntiAliasingDocument::MsaaFxaa { samples, .. } = &anti_aliasing
                && !matches!(samples, 1 | 4)
            {
                return Err(invalid(
                    "camera AA tools allow only MSAA samples 1 or 4, guaranteed by the editor render attachments; adapter-specific counts require separate capability validation",
                ));
            }
            let id = node_id(document, &node, aliases)?;
            let camera = node_mut(document, &id)?
                .camera
                .as_mut()
                .ok_or_else(|| invalid("node has no camera"))?;
            camera.anti_aliasing = anti_aliasing;
            camera.validate()?;
            Ok(summary(
                "set_camera_aa",
                vec![id],
                "Set scene camera anti-aliasing; retain lens, pose and editor camera preferences",
            ))
        }
        EditOperation::SetEnvironmentLighting {
            ambient,
            intensity,
            rotation_radians,
        } => {
            visual_settings::set_environment_lighting(
                document,
                ambient,
                intensity,
                rotation_radians,
            )?;
            Ok(summary(
                "set_environment_lighting",
                vec![visual_settings::SCENE_SETTINGS_ID.into()],
                "Set ambient and IBL intensity/rotation; retain texture, background and bake quality",
            ))
        }
        EditOperation::SetIblTexture { texture_id } => {
            visual_settings::set_ibl_texture(document, texture_id)?;
            Ok(summary(
                "set_ibl_texture",
                vec![visual_settings::SCENE_SETTINGS_ID.into()],
                "Set the stored IBL map from an existing environment asset; preserve intensity and background",
            ))
        }
        EditOperation::SetBackground { background } => {
            let gradient = matches!(
                &background,
                visual_settings::BackgroundParameters::Gradient { .. }
            );
            visual_settings::set_background(document, background)?;
            Ok(summary(
                "set_background",
                vec![visual_settings::SCENE_SETTINGS_ID.into()],
                if gradient {
                    "Set gradient colors and background intensity to 1; preserve IBL"
                } else {
                    "Set background and its rendered uniforms; preserve IBL and unrelated settings"
                },
            ))
        }
        EditOperation::SetToneMapping { parameters } => {
            visual_settings::set_tone_mapping(document, &parameters)?;
            Ok(summary(
                "set_tone_mapping",
                vec![visual_settings::SCENE_SETTINGS_ID.into()],
                "Set basic tone mapping; retain LUT, vignette, grain and other lens effects",
            ))
        }
        EditOperation::SetBloom { parameters } => {
            visual_settings::set_bloom(document, &parameters)?;
            Ok(summary(
                "set_bloom",
                vec![visual_settings::SCENE_SETTINGS_ID.into()],
                "Set bloom enabled/strength/radius; retain mip count and Karis averaging",
            ))
        }
        EditOperation::SetActiveCamera { node } => {
            let id = node_id(document, &node, aliases)?;
            if node_mut(document, &id)?.camera.is_none() {
                return Err(invalid("node has no camera"));
            }
            document.active_camera = Some(id.clone());
            Ok(summary(
                "set_active_camera",
                vec![id],
                "Set the scene's active camera",
            ))
        }
        EditOperation::CameraLookAt {
            node,
            target_world,
            up_world,
        } => {
            let id = node_id(document, &node, aliases)?;
            camera_look_at(document, &id, target_world, up_world)?;
            Ok(summary(
                "camera_look_at",
                vec![id],
                "Aim camera -Z at the world-space target",
            ))
        }
        EditOperation::AttachBehavior {
            alias,
            type_id,
            version,
            owner,
            params,
            node_refs,
            asset_refs,
            enabled,
            phase,
        } => {
            check_alias(aliases, &alias)?;
            let descriptor = catalog.types.iter().find(|item| item.type_id == type_id && item.version == version)
                .ok_or_else(|| invalid(format!("behavior '{type_id}' version {version} is not in the current creation catalog")))?;
            let owner = match owner {
                OwnerRef::Scene => BehaviorOwner::Scene,
                OwnerRef::Node { node } => BehaviorOwner::Node(node_id(document, &node, aliases)?),
            };
            let mut behavior = descriptor.create_document(owner)?;
            if let Some(params) = params {
                behavior.params = params;
            }
            behavior.enabled = enabled;
            if let Some(phase) = phase {
                behavior.phase = phase;
            }
            for (name, reference) in node_refs {
                if !descriptor.node_refs.iter().any(|field| field.name == name) {
                    return Err(invalid(format!(
                        "undeclared behavior node reference '{name}'"
                    )));
                }
                behavior
                    .node_refs
                    .insert(name, node_id(document, &reference, aliases)?);
            }
            for (name, reference) in asset_refs {
                let field = descriptor
                    .asset_refs
                    .iter()
                    .find(|field| field.name == name)
                    .ok_or_else(|| {
                        invalid(format!("undeclared behavior asset reference '{name}'"))
                    })?;
                let id = match &reference {
                    EntityRef::Id { id } => id.clone(),
                    EntityRef::Alias { .. } => resolve(&reference, aliases, EntityKind::Material)?,
                };
                if !document.assets.contains_key(&id) {
                    return Err(invalid(format!("asset '{id}' does not exist")));
                }
                behavior.asset_refs.insert(
                    name,
                    BehaviorAssetReference {
                        asset: id,
                        kind: field.kind,
                    },
                );
            }
            descriptor.validate_document(&behavior)?;
            super::behaviors::bounded_value(&behavior)?;
            super::behaviors::require_unlocked(document, &behavior)?;
            let id = behavior.id.clone();
            document.behaviors.push(behavior);
            aliases.insert(alias, (EntityKind::Behavior, id.clone()));
            Ok(summary(
                "attach_behavior",
                vec![id],
                format!("Attach registered behavior '{type_id}' v{version}"),
            ))
        }
        EditOperation::UpdateBehavior {
            behavior,
            owner,
            params,
            node_refs,
            asset_refs,
            enabled,
            phase,
        } => {
            let id = resolve(&behavior, aliases, EntityKind::Behavior)?;
            let original = behavior_by_id(document, &id)?;
            super::behaviors::require_unlocked(document, original)?;
            super::behaviors::bounded_value(original)?;
            let descriptor = catalog.types.iter().find(|descriptor| {
                descriptor.type_id == original.type_id && descriptor.version == original.version
            }).ok_or_else(|| invalid("behavior configuration editing requires its exact type/version in the current catalog; Build / refresh behaviors first"))?;
            let mut updated = original.clone();
            updated.owner = match owner {
                OwnerRef::Scene => BehaviorOwner::Scene,
                OwnerRef::Node { node } => BehaviorOwner::Node(node_id(document, &node, aliases)?),
            };
            updated.params = params;
            updated.enabled = enabled;
            updated.phase = phase;
            replace_behavior_references(
                document,
                aliases,
                descriptor,
                &mut updated,
                node_refs,
                asset_refs,
            )?;
            descriptor.validate_document(&updated)?;
            super::behaviors::require_unlocked(document, &updated)?;
            super::behaviors::bounded_value(&updated)?;
            *document = crate::behavior::editor::edit_behavior(
                document,
                &id,
                &serde_json::to_string(&updated)?,
                catalog,
            )?;
            // The form helper normalizes known codec state as well as params.
            // This tool only edits configuration: retain the authored state
            // exactly, including its original JSON number representation.
            document
                .behaviors
                .iter_mut()
                .find(|value| value.id == id)
                .expect("updated behavior")
                .state = updated.state;
            Ok(summary(
                "update_behavior",
                vec![id],
                "Update authored behavior configuration, retaining identity and initial state",
            ))
        }
        EditOperation::DuplicateBehavior { behavior, alias } => {
            check_alias(aliases, &alias)?;
            let id = resolve(&behavior, aliases, EntityKind::Behavior)?;
            let original = behavior_by_id(document, &id)?;
            super::behaviors::require_unlocked(document, original)?;
            super::behaviors::bounded_value(original)?;
            let index = document
                .behaviors
                .iter()
                .position(|value| value.id == id)
                .expect("resolved behavior");
            *document = crate::behavior::editor::duplicate_behavior(document, &id)?;
            super::behaviors::bounded_value(&document.behaviors[index + 1])?;
            let copy = document.behaviors[index + 1].id.clone();
            aliases.insert(alias, (EntityKind::Behavior, copy.clone()));
            Ok(summary(
                "duplicate_behavior",
                vec![id, copy],
                "Create a disabled behavior copy with a fresh instance ID",
            ))
        }
        EditOperation::RemoveBehavior { behavior } => {
            let id = resolve(&behavior, aliases, EntityKind::Behavior)?;
            super::behaviors::require_unlocked(document, behavior_by_id(document, &id)?)?;
            *document = crate::behavior::editor::remove_behavior(document, &id)?;
            Ok(summary(
                "remove_behavior",
                vec![id],
                "Remove only this behavior instance; retain its Rust type and source",
            ))
        }
        EditOperation::ReorderBehavior {
            behavior,
            direction,
        } => {
            let id = resolve(&behavior, aliases, EntityKind::Behavior)?;
            let original = behavior_by_id(document, &id)?;
            super::behaviors::require_unlocked(document, original)?;
            let index = document
                .behaviors
                .iter()
                .position(|value| value.id == id)
                .expect("resolved behavior");
            let (step, neighbor) = match direction {
                BehaviorOrder::Earlier => (-1, index.checked_sub(1)),
                BehaviorOrder::Later => (
                    1,
                    index
                        .checked_add(1)
                        .filter(|&value| value < document.behaviors.len()),
                ),
            };
            if let Some(neighbor) = neighbor {
                super::behaviors::require_unlocked(document, &document.behaviors[neighbor])?;
            }
            *document = crate::behavior::editor::reorder_behavior(document, &id, step)?;
            Ok(summary(
                "reorder_behavior",
                vec![id],
                "Move one place in document order; execution phase still takes priority",
            ))
        }
        EditOperation::CreateTrsClip {
            alias,
            node,
            name,
            channels,
        } => {
            check_alias(aliases, &alias)?;
            valid_text(&name, "animation name", 256)?;
            if channels.is_empty() || channels.len() > 3 {
                return Err(invalid("choose 1..=3 distinct TRS channels"));
            }
            let node = node_id(document, &node, aliases)?;
            let mut selected = animation::TrsChannels::default();
            for channel in channels {
                let present = match channel {
                    TrsChannel::Translation => &mut selected.translation,
                    TrsChannel::Rotation => &mut selected.rotation,
                    TrsChannel::Scale => &mut selected.scale,
                };
                if *present {
                    return Err(invalid("duplicate TRS channel"));
                }
                *present = true;
            }
            let created = animation::create_transform_clip(document, &node, selected)?;
            let id = created
                .animation
                .clips
                .keys()
                .find(|id| !document.animation.clips.contains_key(*id))
                .ok_or_else(|| invalid("clip creation produced no new identity"))?
                .clone();
            *document = animation::rename_clip(&created, &id, &name)?;
            aliases.insert(alias, (EntityKind::Clip, id.clone()));
            Ok(summary(
                "create_trs_clip",
                vec![node, id],
                format!("Create animation clip '{name}' with initial local pose"),
            ))
        }
        EditOperation::UpsertTrsKey { clip, time, key } => {
            let id = resolve(&clip, aliases, EntityKind::Clip)?;
            if animation::clip_references(document, &id).len() != 1 {
                return Err(invalid(
                    "TRS key editing requires a clip bound to exactly one action; make shared clips unique first",
                ));
            }
            let (property, value) = match key {
                TrsKeyValue::Translation { value } => (
                    myth_scene_io::AnimationProperty::Translation,
                    animation::KeyValue::Vector3(value),
                ),
                TrsKeyValue::Rotation { value } => {
                    myth_scene_io::TransformDocument {
                        rotation: value,
                        ..Default::default()
                    }
                    .validate()?;
                    (
                        myth_scene_io::AnimationProperty::Rotation,
                        animation::KeyValue::Quaternion(value),
                    )
                }
                TrsKeyValue::Scale { value } => (
                    myth_scene_io::AnimationProperty::Scale,
                    animation::KeyValue::Vector3(value),
                ),
            };
            let clip = document
                .animation
                .clips
                .get(&id)
                .ok_or_else(|| invalid("clip does not exist"))?;
            let tracks: Vec<_> = clip
                .tracks
                .iter()
                .enumerate()
                .filter(|(_, track)| track.property == property)
                .map(|(index, _)| index)
                .collect();
            if tracks.len() != 1 {
                return Err(invalid(
                    "property must identify exactly one track; multi-node and missing tracks are unsupported",
                ));
            }
            *document = animation::upsert_key(document, &id, tracks[0], time, value)?;
            Ok(summary(
                "upsert_trs_key",
                vec![id],
                format!("Set {property:?} key at {time} seconds"),
            ))
        }
        EditOperation::RecordTrsKey {
            clip,
            node,
            time,
            channels,
        } => {
            let id = resolve(&clip, aliases, EntityKind::Clip)?;
            let target = node_id(document, &node, aliases)?;
            let references = animation::clip_references(document, &id);
            if references.len() != 1 {
                return Err(invalid(
                    "recording requires a clip bound to exactly one action",
                ));
            }
            let reference = &references[0];
            if document.animation.players[&reference.player].actions[&reference.action]
                .targets
                .iter()
                .any(|id| id != &target)
            {
                return Err(invalid(
                    "recording requires a single-node action bound to the requested node",
                ));
            }
            if channels.is_empty() || channels.len() > 3 {
                return Err(invalid("choose 1..=3 distinct TRS channels"));
            }
            let mut selected = animation::TrsChannels::default();
            for channel in channels {
                let present = match channel {
                    TrsChannel::Translation => &mut selected.translation,
                    TrsChannel::Rotation => &mut selected.rotation,
                    TrsChannel::Scale => &mut selected.scale,
                };
                if *present {
                    return Err(invalid("duplicate TRS channel"));
                }
                *present = true;
            }
            let pose = node_mut(document, &target)?.transform.clone();
            *document = animation::record_transform(
                document,
                &reference.player,
                &reference.action,
                &target,
                time,
                &pose,
                selected,
            )?;
            Ok(summary(
                "record_trs_key",
                vec![id, target],
                format!("Record current local pose at {time} seconds"),
            ))
        }
    }
}

fn behavior_by_id<'a>(document: &'a SceneDocument, id: &str) -> Result<&'a BehaviorDocument> {
    document
        .behaviors
        .iter()
        .find(|behavior| behavior.id == id)
        .ok_or_else(|| invalid(format!("behavior instance '{id}' does not exist")))
}

fn replace_behavior_references(
    document: &SceneDocument,
    aliases: &Aliases,
    descriptor: &BehaviorTypeDescriptor,
    behavior: &mut BehaviorDocument,
    node_refs: BTreeMap<String, EntityRef>,
    asset_refs: BTreeMap<String, EntityRef>,
) -> Result<()> {
    behavior.node_refs.clear();
    behavior.asset_refs.clear();
    for (name, reference) in node_refs {
        if !descriptor.node_refs.iter().any(|field| field.name == name) {
            return Err(invalid(format!(
                "undeclared behavior node reference '{name}'"
            )));
        }
        behavior
            .node_refs
            .insert(name, node_id(document, &reference, aliases)?);
    }
    for (name, reference) in asset_refs {
        let field = descriptor
            .asset_refs
            .iter()
            .find(|field| field.name == name)
            .ok_or_else(|| invalid(format!("undeclared behavior asset reference '{name}'")))?;
        let id = match &reference {
            EntityRef::Id { id } => id.clone(),
            EntityRef::Alias { .. } => resolve(&reference, aliases, EntityKind::Material)?,
        };
        if !document.assets.contains_key(&id) {
            return Err(invalid(format!("asset '{id}' does not exist")));
        }
        behavior.asset_refs.insert(
            name,
            BehaviorAssetReference {
                asset: id,
                kind: field.kind,
            },
        );
    }
    Ok(())
}

impl From<NodeKind> for AddKind {
    fn from(value: NodeKind) -> Self {
        match value {
            NodeKind::Empty => Self::Empty,
            NodeKind::Box => Self::Box,
            NodeKind::Sphere => Self::Sphere,
            NodeKind::Plane => Self::Plane,
            NodeKind::Camera => Self::Camera,
            NodeKind::DirectionalLight => Self::DirectionalLight,
            NodeKind::PointLight => Self::PointLight,
            NodeKind::SpotLight => Self::SpotLight,
            NodeKind::RectAreaLight => Self::RectAreaLight,
        }
    }
}

impl StandardMaterialParameters {
    fn kind(&self) -> materials::MaterialKind {
        match self {
            Self::Physical { .. } => materials::MaterialKind::Physical,
            Self::Phong { .. } => materials::MaterialKind::Phong,
            Self::Unlit { .. } => materials::MaterialKind::Unlit,
        }
    }
}

fn unit(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}
fn nonnegative(value: f32) -> bool {
    value.is_finite() && value >= 0.0
}

fn set_material(
    document: &mut SceneDocument,
    id: &str,
    parameters: &StandardMaterialParameters,
) -> Result<()> {
    let Some(AssetDocument::Material(material)) = document.assets.get_mut(id) else {
        return Err(invalid("asset is not a material"));
    };
    let material = match material {
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => value.as_mut(),
        MaterialDocument::Gltf {
            overrides: None, ..
        } => return Err(invalid("glTF material has no loaded authored override")),
        other => other,
    };
    let color = match parameters {
        StandardMaterialParameters::Physical { color, .. }
        | StandardMaterialParameters::Phong { color, .. }
        | StandardMaterialParameters::Unlit { color } => color,
    };
    if !color.iter().copied().all(unit) {
        return Err(invalid(
            "material color requires finite linear RGBA values in [0, 1]",
        ));
    }
    match (material, parameters) {
        (
            MaterialDocument::Physical(material),
            StandardMaterialParameters::Physical {
                color,
                roughness,
                metalness,
            },
        ) => {
            if !unit(*roughness) || !unit(*metalness) {
                return Err(invalid("roughness and metalness must be within [0, 1]"));
            }
            material.data.parameters.color = *color;
            material.data.parameters.roughness = *roughness;
            material.data.parameters.metalness = *metalness;
        }
        (
            MaterialDocument::Phong(material),
            StandardMaterialParameters::Phong {
                color,
                specular,
                shininess,
            },
        ) => {
            if !specular.iter().copied().all(unit) || !nonnegative(*shininess) {
                return Err(invalid(
                    "Phong specular must be within [0, 1] and shininess nonnegative",
                ));
            }
            material.parameters.color = *color;
            material.parameters.specular = *specular;
            material.parameters.shininess = *shininess;
        }
        (MaterialDocument::Unlit(material), StandardMaterialParameters::Unlit { color }) => {
            material.parameters.color = *color;
        }
        _ => {
            return Err(invalid(
                "material type differs or is custom; create and assign a standard material explicitly",
            ));
        }
    }
    Ok(())
}

fn validate_light(value: &LightParameters) -> Result<()> {
    use myth_scene_io::LightKindDocument;
    if !value.color.iter().copied().all(nonnegative) || !nonnegative(value.intensity) {
        return Err(invalid(
            "light color and intensity must be finite and nonnegative",
        ));
    }
    let valid = match value.kind {
        LightKindDocument::Directional => true,
        LightKindDocument::Point { range } => nonnegative(range) && range > 0.0,
        LightKindDocument::Spot {
            range,
            inner_cone,
            outer_cone,
        } => {
            nonnegative(range)
                && range > 0.0
                && nonnegative(inner_cone)
                && nonnegative(outer_cone)
                && inner_cone <= outer_cone
                && outer_cone > 0.0
                && outer_cone <= std::f32::consts::FRAC_PI_2
        }
        LightKindDocument::RectArea {
            range,
            width,
            height,
        } => [range, width, height]
            .iter()
            .all(|value| nonnegative(*value) && *value > 0.0),
    };
    if !valid {
        return Err(invalid(
            "light distances/sizes must be positive; spot cones require 0 <= inner <= outer <= pi/2",
        ));
    }
    Ok(())
}

fn camera_look_at(
    document: &mut SceneDocument,
    id: &str,
    target: [f32; 3],
    up: [f32; 3],
) -> Result<()> {
    use glam::{Mat4, Quat, Vec3};
    let camera = node_mut(document, id)?;
    if camera.camera.is_none() {
        return Err(invalid("look-at requires a camera node"));
    }
    let mut eye = Vec3::from_array(camera.transform.translation);
    let mut current = id.to_owned();
    let mut visited = BTreeSet::new();
    while let Some(parent) = document
        .nodes
        .iter()
        .find(|node| node.children.contains(&current))
    {
        if !visited.insert(parent.id.clone()) {
            return Err(invalid("camera parent cycle"));
        }
        let rotation = Quat::from_array(parent.transform.rotation);
        let scale = Vec3::from_array(parent.transform.scale);
        if rotation.dot(Quat::IDENTITY).abs() < 1.0 - 1e-6 || !scale.abs_diff_eq(Vec3::ONE, 1e-6) {
            return Err(invalid(
                "look-at does not support rotated or scaled camera parents; use a root camera or translated parent chain",
            ));
        }
        eye += Vec3::from_array(parent.transform.translation);
        current.clone_from(&parent.id);
    }
    let target = Vec3::from_array(target);
    let up = Vec3::from_array(up);
    let forward = target - eye;
    if !target.is_finite()
        || !up.is_finite()
        || !eye.is_finite()
        || forward.length_squared() < 1e-10
        || up.length_squared() < 1e-10
        || forward.normalize().cross(up.normalize()).length_squared() < 1e-10
    {
        return Err(invalid(
            "look-at needs finite distinct eye/target positions and a nonparallel, nonzero up vector",
        ));
    }
    let (_, rotation, _) = Mat4::look_at_rh(eye, target, up.normalize())
        .inverse()
        .to_scale_rotation_translation();
    node_mut(document, id)?.transform.rotation = rotation.normalize().to_array();
    Ok(())
}
