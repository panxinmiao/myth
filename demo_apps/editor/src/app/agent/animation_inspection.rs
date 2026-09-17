//! Versioned animation observations, separate from the runtime installed by Apply.

use super::{EditorApp, SceneStamp};
use crate::agent::ToolReply;
use crate::agent::panel::AnimationInspectionUi;
use crate::animation::inspection::{ActionSelection, AnimationInspection, AnimationSample};
use crate::scene::workflow;
use myth_scene_io::{LoadedScene, SceneDocument};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use tokio::{sync::oneshot, task::JoinHandle};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SampleRequest {
    base_revision: u64,
    #[serde(default)]
    proposal_id: Option<String>,
    #[serde(default)]
    actions: Vec<ActionSelection>,
    #[serde(default)]
    sequence: Option<String>,
    time_seconds: f32,
}

impl SampleRequest {
    fn sample(
        &self,
        sampler: &mut AnimationInspection,
        loaded: &mut LoadedScene,
    ) -> Result<AnimationSample, String> {
        if let Some(sequence) = &self.sequence {
            sampler.sample_sequence(loaded, sequence, self.time_seconds)
        } else {
            sampler.sample(loaded, &self.actions, self.time_seconds)
        }
    }
}

struct Observation {
    id: String,
    base: SceneStamp,
    request: SampleRequest,
    sample: AnimationSample,
    display_document: SceneDocument,
    sampler: AnimationInspection,
}

type PreparedObservation = (
    LoadedScene,
    AnimationSample,
    SceneDocument,
    AnimationInspection,
);

struct PendingObservation {
    id: String,
    base: SceneStamp,
    request: SampleRequest,
    started: Instant,
    task: JoinHandle<Result<PreparedObservation, String>>,
    reply: oneshot::Sender<ToolReply>,
}

#[derive(Default)]
pub(super) struct Workspace {
    pending: Option<PendingObservation>,
    observation: Option<Observation>,
    /// Changes even when sampling the same document and timestamp again.
    pub(super) epoch: u64,
}

impl Workspace {
    pub(super) fn loading(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn active(&self) -> bool {
        self.pending.is_some() || self.observation.is_some()
    }

    pub(super) fn display_document(&self) -> Option<&SceneDocument> {
        self.observation
            .as_ref()
            .map(|observation| &observation.display_document)
    }

    pub(super) fn metadata(&self) -> Value {
        match &self.observation {
            Some(observation) => json!({
                "loading":self.loading(), "sample_id":observation.id,
                "base_revision":observation.base.revision,
                "proposal_id":observation.request.proposal_id,
                "sample":observation.sample,
                "policy":if observation.request.sequence.is_some() {"Scene sequence at absolute time with authored section trim/rate/loop/crossfades and property ownership. Same evaluator as Scene Play and Shot export. No behaviors, events or authored edits."} else {"Selected actions at clip time, weight/speed 1; other actions stopped. No scene-logic updates, playback simulation, event dispatch or authored edits."}
            }),
            None => json!({"loading":self.loading(),"sample_id":null}),
        }
    }

    fn cancel_pending(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.task.abort();
            let _ = pending.reply.send(ToolReply::error(
                "cancelled",
                "Animation inspection was cancelled.",
            ));
        }
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        self.cancel_pending();
    }
}

impl EditorApp {
    /// Strip the tool envelope before deserializing a bounded domain query.
    pub(super) fn animation_inspection_scope(&self, args: &mut Value) -> Result<(), String> {
        let fields = args
            .as_object_mut()
            .ok_or("Tool arguments must be an object.")?;
        let revision = fields
            .remove("base_revision")
            .and_then(|value| value.as_u64());
        let proposal = fields.remove("proposal_id").unwrap_or(Value::Null);
        let proposal: Option<String> =
            serde_json::from_value(proposal).map_err(|e| e.to_string())?;
        if revision != Some(self.session.revision())
            || proposal.as_deref() != self.agent.proposal.as_ref().map(|p| p.id.as_str())
        {
            return Err("Scene or candidate changed. Read get_editor_context and use its exact base_revision and proposal_id before inspecting animation indices.".into());
        }
        Ok(())
    }

    pub(super) fn start_agent_animation_inspection(
        &mut self,
        args: Value,
        reply: oneshot::Sender<ToolReply>,
    ) {
        let request = (|| -> Result<SampleRequest, String> {
            self.agent_edit_guard()?;
            if self.agent.loading() {
                return Err("Another candidate or animation inspection is loading.".into());
            }
            let request: SampleRequest = serde_json::from_value(args).map_err(|e| e.to_string())?;
            if request.base_revision != self.session.revision()
                || request.proposal_id.as_deref()
                    != self.agent.proposal.as_ref().map(|p| p.id.as_str())
            {
                return Err(
                    "Read the current context and pass its exact base_revision and proposal_id."
                        .into(),
                );
            }
            if (request.sequence.is_none() && request.actions.is_empty())
                || (request.sequence.is_some() && !request.actions.is_empty())
                || request.actions.len() > 16
                || !request.time_seconds.is_finite()
                || !(0.0..=1.0e6).contains(&request.time_seconds)
            {
                return Err(
                    "Choose a sequence OR 1..16 actions and a finite time within 0..=1000000 seconds."
                        .into(),
                );
            }
            // Validate stable bindings before any resource load begins.
            let document = self.agent_document();
            if let Some(sequence) = &request.sequence
                && !document.animation.sequences.contains_key(sequence)
            {
                return Err("Sequence ID not found. Query sequences first.".into());
            }
            let mut players = std::collections::BTreeSet::new();
            for selection in &request.actions {
                if !players.insert((&selection.player, &selection.action))
                    || [&selection.player, &selection.action]
                        .into_iter()
                        .any(|id| {
                            id.is_empty() || id.len() > 1024 || id.chars().any(char::is_control)
                        })
                {
                    return Err(
                        "Choose distinct player/action pairs with complete IDs of 1..=1024 bytes."
                            .into(),
                    );
                }
                if !document
                    .animation
                    .players
                    .get(&selection.player)
                    .is_some_and(|player| player.actions.contains_key(&selection.action))
                {
                    return Err("Animation binding not found. Use inspect_animation to choose player and action IDs.".into());
                }
            }
            Ok(request)
        })();
        let request = match request {
            Ok(request) => request,
            Err(error) => {
                let _ = reply.send(ToolReply::error("invalid_animation_sample", &error));
                return;
            }
        };
        // Reuse the isolated runtime and its authored baseline across timestamps.
        // Imported assets can be large; a new cursor must not reload the GLB.
        let stamp = self.agent_stamp();
        if let (Some(observation), Some(loaded)) = (
            &mut self.agent.inspection.observation,
            &mut self.agent_animation_preview,
        ) && observation.base == stamp
            && observation.request.proposal_id == request.proposal_id
        {
            let result = request.sample(&mut observation.sampler, loaded);
            match result {
                Ok(sample) => {
                    crate::animation::pose::update_pose_document(
                        &mut observation.display_document,
                        loaded,
                    );
                    observation.id = uuid::Uuid::new_v4().to_string();
                    observation.request = request;
                    observation.sample = sample;
                    self.agent.inspection.epoch = self.agent.inspection.epoch.wrapping_add(1);
                    self.invalidate_view_history();
                    self.refresh_agent_animation_ui();
                    let _ = reply.send(ToolReply::json(json!({"ok":true,
                        "animation_inspection":self.agent.inspection.metadata()})));
                }
                Err(error) => {
                    let _ = reply.send(ToolReply::error("animation_sample_failed", &error));
                }
            }
            return;
        }
        let mut document = self.agent_document().clone();
        let asset_base = self.session.asset_base.clone();
        let sample_request = request.clone();
        let task = tokio::spawn(async move {
            let mut loaded = workflow::instantiate_document(&document, &asset_base)
                .await
                .map_err(|error| error.to_string())?;
            tokio::task::spawn_blocking(move || {
                let mut sampler = AnimationInspection::default();
                let sample = sample_request.sample(&mut sampler, &mut loaded)?;
                crate::animation::pose::update_pose_document(&mut document, &loaded);
                Ok((loaded, sample, document, sampler))
            })
            .await
            .map_err(|_| "Animation sampler stopped.".to_owned())?
        });
        self.agent.inspection.epoch = self.agent.inspection.epoch.wrapping_add(1);
        if self.agent.proposal.is_none() && !self.agent.inspection.active() {
            self.agent.selection = self.session.selected.clone();
        }
        self.agent.inspection.pending = Some(PendingObservation {
            id: uuid::Uuid::new_v4().to_string(),
            base: self.agent_stamp(),
            request,
            started: Instant::now(),
            task,
            reply,
        });
        self.refresh_agent_animation_ui();
    }

    pub(super) fn refresh_agent_animation_ui(&mut self) {
        let request = self
            .agent
            .inspection
            .pending
            .as_ref()
            .map(|p| &p.request)
            .or_else(|| {
                self.agent
                    .inspection
                    .observation
                    .as_ref()
                    .map(|p| &p.request)
            });
        self.ui_state.agent.animation_inspection = request.map(|request| AnimationInspectionUi {
            time_seconds: request.time_seconds,
            action_labels: request.sequence.as_ref().map_or_else(
                || {
                    request
                        .actions
                        .iter()
                        .map(|action| format!("{} · {}", action.player, action.action))
                        .collect()
                },
                |id| vec![format!("Sequence · {id}")],
            ),
            loading: self.agent.inspection.loading(),
        });
    }

    pub(super) fn cancel_agent_animation_load(&mut self) {
        self.agent.inspection.cancel_pending();
        self.refresh_agent_animation_ui();
    }

    pub(super) fn restore_agent_animation_view(&mut self) {
        self.agent.inspection.cancel_pending();
        self.agent.inspection.observation = None;
        self.agent.inspection.epoch = self.agent.inspection.epoch.wrapping_add(1);
        self.agent_animation_preview = None;
        if self.agent.proposal.is_none() {
            self.agent.selection = None;
        }
        self.ui_state.agent.animation_inspection = None;
        self.invalidate_view_history();
    }

    pub(super) fn poll_agent_animation_inspection(&mut self) {
        let stamp = self.agent_stamp();
        let proposal = self.agent.proposal.as_ref().map(|p| p.id.as_str());
        if self
            .agent
            .inspection
            .observation
            .as_ref()
            .is_some_and(|observation| {
                observation.base != stamp || observation.request.proposal_id.as_deref() != proposal
            })
            || self
                .agent
                .inspection
                .pending
                .as_ref()
                .is_some_and(|pending| {
                    pending.base != stamp || pending.request.proposal_id.as_deref() != proposal
                })
        {
            self.restore_agent_animation_view();
        }
        let Some(pending) = &self.agent.inspection.pending else {
            return;
        };
        if pending.reply.is_closed() || pending.started.elapsed() > Duration::from_secs(90) {
            self.cancel_agent_animation_load();
            return;
        }
        if !pending.task.is_finished() {
            return;
        }
        let pending = self
            .agent
            .inspection
            .pending
            .take()
            .expect("completed observation");
        let result = pollster::block_on(pending.task)
            .map_err(|_| "Animation inspection loader stopped.".to_owned())
            .and_then(std::convert::identity);
        if pending.base != self.agent_stamp()
            || pending.request.proposal_id.as_deref()
                != self.agent.proposal.as_ref().map(|p| p.id.as_str())
            || self.agent_edit_guard().is_err()
        {
            let _ = pending.reply.send(ToolReply::error(
                "conflict",
                "Scene or editor state changed while loading the animation inspection.",
            ));
        } else {
            match result {
                Ok((loaded, sample, display_document, sampler)) => {
                    self.agent_animation_preview = Some(loaded);
                    self.agent.inspection.observation = Some(Observation {
                        id: pending.id,
                        base: pending.base,
                        request: pending.request,
                        sample,
                        display_document,
                        sampler,
                    });
                    self.invalidate_view_history();
                    let _ = pending.reply.send(ToolReply::json(json!({
                        "ok":true, "animation_inspection":self.agent.inspection.metadata(),
                        "note":"The isolated pose is now visible; use get_animation_pose for transforms and capture_viewport for the next rendered frame. See policy for sequence vs clip-time semantics; neither runs scene behaviors."
                    })));
                }
                Err(error) => {
                    let _ = pending
                        .reply
                        .send(ToolReply::error("animation_sample_failed", &error));
                }
            }
        }
        self.refresh_agent_animation_ui();
    }

    pub(super) fn agent_animation_pose(&self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Request {
            sample_id: String,
            node_ids: Vec<String>,
        }
        let request: Request = serde_json::from_value(args).map_err(|e| e.to_string())?;
        self.require_agent_animation_sample(Some(&request.sample_id))?;
        let loaded = self
            .agent_animation_preview
            .as_ref()
            .ok_or("No animation inspection is visible.")?;
        let nodes = crate::animation::inspection::read_nodes(loaded, &request.node_ids)?;
        Ok(json!({"animation_inspection":self.agent.inspection.metadata(),"nodes":nodes}))
    }

    pub(super) fn require_agent_animation_sample(
        &self,
        sample_id: Option<&str>,
    ) -> Result<(), String> {
        if self.agent.inspection.loading() {
            return Err("Animation inspection is still loading.".into());
        }
        if let Some(sample_id) = sample_id {
            let observation = self
                .agent
                .inspection
                .observation
                .as_ref()
                .filter(|observation| {
                    observation.id == sample_id
                        && observation.base == self.agent_stamp()
                        && observation.request.proposal_id.as_deref()
                            == self.agent.proposal.as_ref().map(|p| p.id.as_str())
                })
                .ok_or("Animation sample is stale or was cleared. Preview the animation again.")?;
            if self.agent_animation_preview.is_none() || observation.id.is_empty() {
                return Err("No animation inspection is visible.".into());
            }
        }
        Ok(())
    }
}

pub(super) fn preview_schema() -> Value {
    json!({"type":"object","additionalProperties":false,
        "properties":{
            "base_revision":{"type":"integer","minimum":0},
            "proposal_id":{"type":["string","null"]},
            "time_seconds":{"type":"number","minimum":0,"maximum":1_000_000},
            "actions":{"type":"array","minItems":1,"maxItems":16,"items":{
                "type":"object","additionalProperties":false,"required":["player","action"],
                "properties":{"player":{"type":"string","minLength":1,"maxLength":1024},"action":{"type":"string","minLength":1,"maxLength":1024}}
            }}
        },"required":["base_revision","actions","time_seconds"]})
}

pub(super) fn sequence_preview_schema() -> Value {
    json!({"type":"object","additionalProperties":false,"required":["base_revision","sequence","time_seconds"],"properties":{
        "base_revision":{"type":"integer","minimum":0},"proposal_id":{"type":["string","null"]},
        "sequence":{"type":"string","minLength":1,"maxLength":128},
        "time_seconds":{"type":"number","minimum":0,"maximum":1_000_000}
    }})
}

pub(super) fn inspect_schema() -> Value {
    // Tool providers expect an object at the root. The domain's tagged enum
    // still rejects fields that do not belong to the chosen view at dispatch.
    let domain = crate::authoring::animation_inspection_schema();
    let mut properties = serde_json::Map::new();
    for branch in domain["anyOf"].as_array().expect("animation views") {
        properties.extend(
            branch["properties"]
                .as_object()
                .expect("view properties")
                .clone(),
        );
    }
    properties.insert(
        "view".into(),
        json!({"type":"string","enum":["bindings","tracks","keys"]}),
    );
    properties.insert(
        "base_revision".into(),
        json!({"type":"integer","minimum":0}),
    );
    properties.insert("proposal_id".into(), json!({"type":["string","null"]}));
    json!({"type":"object","additionalProperties":false,"properties":properties,
        "required":["base_revision","view","clip_id"],
        "description":"bindings: offset/limit; tracks: selector/offset/limit; keys: required track_index, optional selector/start_key/limit/time_range/component_offset/component_limit. Omit fields from other views."})
}
