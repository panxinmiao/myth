//! Bounded greybox discovery and geometry-backed shot observation.

use super::EditorApp;
use crate::previs::{
    document, framing,
    proxies::{ProxyCategory, ProxyKind},
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LibraryQuery {
    #[serde(default)]
    category: Option<ProxyCategory>,
    #[serde(default)]
    search: String,
    #[serde(default)]
    offset: usize,
    #[serde(default = "page_size")]
    limit: usize,
}
fn page_size() -> usize {
    24
}

pub(super) fn list_library(args: Value) -> Result<Value, String> {
    let request: LibraryQuery = serde_json::from_value(args).map_err(|e| e.to_string())?;
    if request.search.len() > 256 || !(1..=32).contains(&request.limit) {
        return Err("Use a search of at most 256 bytes and limit 1..32.".into());
    }
    let entries: Vec<_> = ProxyKind::ALL
        .into_iter()
        .filter(|kind| {
            request
                .category
                .is_none_or(|category| kind.category() == category)
                && kind.matches_search(&request.search)
        })
        .collect();
    Ok(json!({"total":entries.len(),"offset":request.offset,
        "next_offset":(request.offset.saturating_add(request.limit)<entries.len()).then_some(request.offset.saturating_add(request.limit)),
        "categories":ProxyCategory::ALL.map(|category| json!({"id":category.id(),"label":category.label()})),
        "items":entries.into_iter().skip(request.offset).take(request.limit).map(ProxyKind::descriptor).collect::<Vec<_>>(),
        "creation":"prepare_scene_edit -> create_proxy; kind is the catalog ID. Roots are ordinary editable nodes. Person proxies have no skeleton or gait."}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DescribeRequest {
    shot_id: String,
    subject_ids: Vec<String>,
    #[serde(default)]
    sample_id: Option<String>,
}

impl EditorApp {
    pub(super) fn describe_agent_shot(&self, mut args: Value) -> Result<Value, String> {
        self.agent_edit_guard()?;
        self.animation_inspection_scope(&mut args)?;
        if self.agent.loading() {
            return Err("Scene observation is still loading.".into());
        }
        let request: DescribeRequest = serde_json::from_value(args).map_err(|e| e.to_string())?;
        if request.shot_id.len() > 1024
            || request.subject_ids.is_empty()
            || request.subject_ids.len() > 16
            || request.subject_ids.iter().any(|id| id.len() > 1024)
        {
            return Err("Provide a Shot ID and 1..16 bounded subject IDs.".into());
        }
        self.require_agent_animation_sample(request.sample_id.as_deref())?;
        if self.agent.inspection.active() && request.sample_id.is_none() {
            return Err("Pass the active sample_id or restore_animation_view before describing an authored pose.".into());
        }
        let document = self.agent_document();
        let shot = document::read(document)?
            .shots
            .into_iter()
            .find(|shot| shot.id == request.shot_id)
            .ok_or("Shot ID not found.")?;
        let camera = document
            .nodes
            .iter()
            .find(|node| node.id == shot.camera)
            .and_then(|node| node.camera.as_ref())
            .ok_or("Shot camera reference is missing or is not a camera.")?;
        let loaded = self.agent_loaded();
        let camera_handle = loaded
            .node(&shot.camera)
            .ok_or("Shot camera is not loaded.")?;
        let camera_node = loaded
            .scene
            .node(camera_handle)
            .ok_or("Shot camera is not loaded.")?;
        let camera_world = glam::Mat4::from(*camera_node.world_matrix());
        let subjects: Vec<_> = request
            .subject_ids
            .iter()
            .map(|id| {
                let result = crate::previs::loaded_bounds::subject_bounds(document, loaded, id)
                    .and_then(|bounds| {
                        framing::describe_bounds(
                            bounds,
                            camera_world,
                            camera,
                            shot.width,
                            shot.height,
                        )
                    });
                match result {
                    Ok(report) => json!({"subject_id":id,"projection":report}),
                    Err(error) => json!({"subject_id":id,"error":error}),
                }
            })
            .collect();
        Ok(json!({"shot":shot,"subjects":subjects,
            "pose_source":if request.sample_id.is_some() {"current_animation_inspection"} else {"authored_document"},
            "animation_inspection":self.agent.inspection.metadata(),
            "precision":"Complete visible static mesh subtree bounds from loaded geometry. Gaussian, skinning, Morph and missing geometry are rejected per subject. This is projection/frustum inspection, not occlusion, collision or final-image visibility. The current observation is not automatically sampled from the Shot's action list."}))
    }
}

pub(super) fn library_schema() -> Value {
    json!({"type":"object","additionalProperties":false,"properties":{
        "category":{"type":"string","enum":ProxyCategory::ALL.map(ProxyCategory::id)},
        "search":{"type":"string","maxLength":256},
        "offset":{"type":"integer","minimum":0},
        "limit":{"type":"integer","minimum":1,"maximum":32}
    }})
}

pub(super) fn describe_schema() -> Value {
    json!({"type":"object","additionalProperties":false,"required":["base_revision","shot_id","subject_ids"],"properties":{
        "base_revision":{"type":"integer","minimum":0},
        "proposal_id":{"type":["string","null"]},
        "shot_id":{"type":"string","minLength":1,"maxLength":1024},
        "subject_ids":{"type":"array","minItems":1,"maxItems":16,"items":{"type":"string","minLength":1,"maxLength":1024}},
        "sample_id":{"type":["string","null"],"maxLength":128}
    }})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_discovery_is_bounded_and_uses_creation_ids() {
        let full = list_library(json!({})).unwrap();
        assert_eq!(full["total"], ProxyKind::ALL.len());
        let page = list_library(json!({"category":"furniture","limit":2})).unwrap();
        assert_eq!(page["items"].as_array().unwrap().len(), 2);
        for item in page["items"].as_array().unwrap() {
            let kind: ProxyKind = serde_json::from_value(item["id"].clone()).unwrap();
            assert_eq!(kind.category(), ProxyCategory::Furniture);
        }
        assert_eq!(
            list_library(json!({"offset":usize::MAX})).unwrap()["items"],
            json!([])
        );
        for args in [
            json!({"limit":0}),
            json!({"limit":33}),
            json!({"category":"unknown"}),
            json!({"path":"private"}),
        ] {
            assert!(list_library(args).is_err());
        }
    }
}
