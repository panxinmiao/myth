use std::collections::BTreeSet;

use crate::previs::document as previs;
use crate::scene::node_policy::PolicyIndex;
use myth_scene_io::{AssetDocument, Result, SceneDocument};

use super::operations::invalid;
use super::types::{MAX_QUERY_LIMIT, QueryItem, QueryKind, QueryPage, QueryRequest};
use super::visual_settings;

/// Stable-ID pagination over bounded summaries. Callers attach the session
/// revision to the response and reject cursors from another document revision.
pub fn query(document: &SceneDocument, request: &QueryRequest) -> Result<QueryPage> {
    if request.limit == 0 || request.limit > MAX_QUERY_LIMIT {
        return Err(invalid(format!(
            "query limit must be within 1..={MAX_QUERY_LIMIT}"
        )));
    }
    if request.ids.len() > usize::from(MAX_QUERY_LIMIT)
        || request.ids.iter().any(|id| invalid_id(id))
        || request.after_id.as_ref().is_some_and(|id| invalid_id(id))
        || request
            .search
            .as_ref()
            .is_some_and(|search| search.len() > 256)
    {
        return Err(invalid("query identifier/search limits exceeded"));
    }
    let ids: BTreeSet<_> = request.ids.iter().map(String::as_str).collect();
    let search = request.search.as_deref().unwrap_or_default().to_lowercase();
    let shots = if request.kind == QueryKind::Shots {
        Some(previs::read(document).map_err(invalid)?)
    } else {
        None
    };
    let mut candidates: Vec<(&str, &str)> = match request.kind {
        QueryKind::Shots => shots
            .as_ref()
            .expect("Shot query was decoded")
            .shots
            .iter()
            .map(|shot| (shot.id.as_str(), shot.name.as_str()))
            .collect(),
        QueryKind::Nodes => document
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node.name.as_deref().unwrap_or_default()))
            .collect(),
        QueryKind::Assets => document
            .assets
            .iter()
            .map(|(id, asset)| {
                let name = match asset {
                    AssetDocument::Material(material) => {
                        crate::assets::materials::editor::authored_name(material)
                    }
                    _ => None,
                };
                (id.as_str(), name.unwrap_or_default())
            })
            .collect(),
        QueryKind::Textures => document
            .assets
            .iter()
            .filter_map(|(id, asset)| {
                let AssetDocument::Texture(texture) = asset else {
                    return None;
                };
                Some((
                    id.as_str(),
                    visual_settings::texture_name(texture).unwrap_or_default(),
                ))
            })
            .collect(),
        QueryKind::SceneSettings => {
            vec![(visual_settings::SCENE_SETTINGS_ID, "Scene visual settings")]
        }
        QueryKind::Animations => document
            .animation
            .clips
            .iter()
            .map(|(id, clip)| (id.as_str(), clip.name.as_str()))
            .collect(),
        QueryKind::Behaviors => document
            .behaviors
            .iter()
            .map(|behavior| (behavior.id.as_str(), behavior.type_id.as_str()))
            .collect(),
    };
    candidates.retain(|(id, name)| {
        (ids.is_empty() || ids.contains(id))
            && (search.is_empty()
                || id.to_lowercase().contains(&search)
                || name.to_lowercase().contains(&search))
    });
    candidates.sort_unstable_by_key(|(id, _)| *id);
    let total_matches = candidates.len();
    candidates.retain(|(id, _)| request.after_id.as_deref().is_none_or(|after| *id > after));
    let has_more = candidates.len() > usize::from(request.limit);
    candidates.truncate(usize::from(request.limit));
    let next_after_id =
        has_more.then(|| candidates.last().expect("positive page limit").0.to_owned());
    let policy = if request.kind == QueryKind::Nodes {
        Some(PolicyIndex::new(document)?)
    } else {
        None
    };
    let items = candidates
        .into_iter()
        .map(|(id, _)| summarize(document, request.kind, id, shots.as_ref(), policy.as_ref()))
        .collect();
    Ok(QueryPage {
        kind: request.kind,
        total_matches,
        next_after_id,
        items,
    })
}

fn invalid_id(id: &str) -> bool {
    id.trim().is_empty() || id.len() > 1024 || id.chars().any(char::is_control)
}

fn summarize(
    document: &SceneDocument,
    kind: QueryKind,
    id: &str,
    shots: Option<&previs::PrevisDocument>,
    policy: Option<&PolicyIndex>,
) -> QueryItem {
    match kind {
        QueryKind::Shots => {
            let shot = shots
                .expect("Shot query was decoded")
                .shots
                .iter()
                .find(|shot| shot.id == id)
                .expect("queried Shot exists");
            QueryItem::Shot {
                shot: shot.clone(),
                reference_diagnostics: previs::validate_references(document, shot)
                    .err()
                    .into_iter()
                    .collect(),
            }
        }
        QueryKind::Nodes => {
            let policy = policy.expect("node query policy was decoded");
            let flags = policy.flags(id);
            let group_root = policy.selection_target(id, None);
            let node = document
                .nodes
                .iter()
                .find(|node| node.id == id)
                .expect("queried node exists");
            let mut components = Vec::new();
            if node.mesh.is_some() {
                components.push("mesh".into());
            }
            if node.camera.is_some() {
                components.push("camera".into());
            }
            if node.light.is_some() {
                components.push("light".into());
            }
            if node.gaussian.is_some() {
                components.push("gaussian".into());
            }
            if document.animation.players.contains_key(id) {
                components.push("animation_player".into());
            }
            if document.animation.skins.contains_key(id) {
                components.push("skin".into());
            }
            if document.animation.morph_weights.contains_key(id) {
                components.push("morph".into());
            }
            QueryItem::Node {
                id: id.into(),
                name: node.name.clone(),
                parent: document
                    .nodes
                    .iter()
                    .find(|parent| parent.children.iter().any(|child| child == id))
                    .map(|parent| parent.id.clone()),
                children: node.children.len(),
                local: node.transform.clone(),
                visible: node.visible,
                components,
                material: node.mesh.as_ref().map(|mesh| mesh.material.clone()),
                select_as_unit: flags.select_as_unit,
                locked: flags.locked,
                group_root: (group_root != id || flags.select_as_unit).then_some(group_root),
                effective_lock_source: policy.lock_source(id).map(str::to_owned),
                transform_lock_source: policy.transform_lock_source(id).map(str::to_owned),
            }
        }
        QueryKind::Assets => {
            let asset = &document.assets[id];
            let (kind, name, users) = match asset {
                AssetDocument::Material(material) => (
                    "material",
                    crate::assets::materials::editor::authored_name(material).map(str::to_owned),
                    Some(crate::assets::materials::library::material_usage(document, id).total()),
                ),
                AssetDocument::Geometry(_) => ("geometry", None, None),
                AssetDocument::Texture(_) => ("texture", None, None),
                AssetDocument::Gaussian(_) => ("gaussian", None, None),
                AssetDocument::Terrain(_) => ("terrain", None, None),
                AssetDocument::SssProfile(_) => ("sss_profile", None, None),
            };
            QueryItem::Asset {
                id: id.into(),
                name,
                asset_kind: kind.into(),
                material_users: users,
            }
        }
        QueryKind::Textures => {
            let AssetDocument::Texture(texture) = &document.assets[id] else {
                unreachable!("texture query includes only textures");
            };
            QueryItem::Texture {
                id: id.into(),
                name: visual_settings::texture_name(texture)
                    .map(|name| name.chars().take(256).collect()),
                source_kind: visual_settings::texture_source_kind(texture).into(),
                dimension: visual_settings::texture_dimension(texture).into(),
                color_space: super::texture_bindings::color_space(texture),
                allowed_uses: {
                    let mut uses = Vec::new();
                    let dimension = texture.view_dimension();
                    if crate::assets::library::environment::is_environment_asset(document, id) {
                        uses.push("ibl".into());
                        uses.push(if dimension == wgpu::TextureViewDimension::Cube {
                            "background_cube".into()
                        } else {
                            "background_equirectangular".into()
                        });
                    }
                    if dimension == wgpu::TextureViewDimension::D2 {
                        uses.push("background_planar".into());
                        uses.push("material_texture_slot".into());
                    }
                    uses
                },
            }
        }
        QueryKind::SceneSettings => QueryItem::SceneSettings {
            id: id.into(),
            settings: Box::new(visual_settings::settings_summary(document)),
        },
        QueryKind::Animations => {
            let clip = &document.animation.clips[id];
            QueryItem::Animation {
                id: id.into(),
                name: clip.name.clone(),
                duration: clip.duration,
                tracks: clip.tracks.len(),
                keys: clip.tracks.iter().map(|track| track.times.len()).sum(),
                actions: crate::animation::authoring::clip_references(document, id).len(),
            }
        }
        QueryKind::Behaviors => {
            let behavior = document
                .behaviors
                .iter()
                .find(|behavior| behavior.id == id)
                .expect("queried behavior exists");
            QueryItem::Behavior {
                id: id.into(),
                type_id: behavior.type_id.clone(),
                version: behavior.version,
                owner: behavior.owner.clone(),
                enabled: behavior.enabled,
                phase: behavior.phase,
            }
        }
    }
}
