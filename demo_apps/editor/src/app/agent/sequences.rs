//! Bounded sequence discovery and isolated, undoable performance proposals.

use super::{EditorApp, PendingProposal, PreparedEdit, Proposal, ToolReply, authoring, workflow};
use crate::animation::inspection::ActionSelection;
use crate::animation::sequence_authoring::{self, WalkTo};
use crate::assets::characters::{self, usage};
use crate::scene::session::EditorSession;
use myth_scene_io::{AnimationSequenceDocument, LoadedScene, SceneDocument, SceneIoError};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::oneshot;

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Query {
    sequence_id: Option<String>,
    track_id: Option<String>,
    offset: usize,
    limit: Option<usize>,
}

pub(super) fn query(document: &SceneDocument, args: Value) -> Result<Value, String> {
    let request: Query = serde_json::from_value(args).map_err(|e| e.to_string())?;
    let limit = request.limit.unwrap_or(16);
    if !(1..=32).contains(&limit)
        || request.offset > 4096
        || [&request.sequence_id, &request.track_id]
            .into_iter()
            .flatten()
            .any(|id| id.len() > 1024)
    {
        return Err("Use limit 1..32, offset 0..4096 and bounded stable IDs.".into());
    }
    let (kind, total, items) = if let Some(id) = &request.sequence_id {
        let sequence = document
            .animation
            .sequences
            .get(id)
            .ok_or("Sequence ID not found.")?;
        if let Some(track) = &request.track_id {
            let track = sequence
                .tracks
                .iter()
                .find(|entry| &entry.id == track)
                .ok_or("Track ID not found.")?;
            (
                "sections",
                track.sections.len(),
                track
                    .sections
                    .iter()
                    .skip(request.offset)
                    .take(limit)
                    .map(|section| json!(section))
                    .collect::<Vec<_>>(),
            )
        } else {
            ("tracks", sequence.tracks.len(), sequence.tracks.iter().skip(request.offset).take(limit).map(|track| json!({"id":track.id,"name":track.name,"player":track.player,"section_count":track.sections.len()})).collect())
        }
    } else {
        if request.track_id.is_some() {
            return Err("track_id requires sequence_id.".into());
        }
        ("sequences", document.animation.sequences.len(), document.animation.sequences.iter().skip(request.offset).take(limit).map(|(id,seq)| json!({"id":id,"name":seq.name,"duration":seq.duration,"looping":seq.looping,"track_count":seq.tracks.len()})).collect())
    };
    Ok(
        json!({"view":kind,"items":items,"total":total,"active_sequence":document.animation.active_sequence,
        "sequence":request.sequence_id.as_ref().and_then(|id| document.animation.sequences.get(id).map(|seq| json!({"id":id,"name":seq.name,"duration":seq.duration,"looping":seq.looping}))),
        "next_offset":(request.offset.saturating_add(limit)<total).then_some(request.offset+limit),
        "policy":"Scene time in seconds. Sections use player/action binding IDs, not clip names. Source looping stops at section end; gaps and the non-looping sequence end hold the last pose. Adjacent overlaps require matching property sets and fade_in/fade_out equal to the overlap. Tracks may not overlap in target properties. preview_sequence evaluates this schedule; preview_animation remains independent clip audition."}),
    )
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Upsert,
    Delete,
    Activate,
    WalkTo,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    base_revision: u64,
    operation: Operation,
    sequence_id: Option<String>,
    sequence: Option<AnimationSequenceDocument>,
    #[serde(default)]
    activate: bool,
    walk_to: Option<WalkTo>,
    walk_motion_id: Option<String>,
    idle_motion_id: Option<String>,
    name: Option<String>,
}

impl Request {
    fn validate(&self) -> Result<(), String> {
        if self
            .sequence_id
            .as_ref()
            .is_some_and(|id| id.is_empty() || id.len() > 128 || id.chars().any(char::is_control))
            || self.name.as_ref().is_some_and(|name| {
                name.trim().is_empty() || name.len() > 256 || name.chars().any(char::is_control)
            })
        {
            return Err(
                "Use a nonempty sequence ID up to 128 bytes and name up to 256 bytes.".into(),
            );
        }
        match self.operation {
            Operation::Upsert => {
                if self.sequence_id.is_none() || self.sequence.is_none() {
                    return Err("Upsert requires sequence_id and a complete sequence.".into());
                }
                let sequence = self.sequence.as_ref().unwrap();
                if sequence.tracks.len() > 32
                    || sequence.tracks.iter().any(|t| t.sections.len() > 64)
                {
                    return Err(
                        "Agent upsert is bounded to 32 tracks with 64 sections each.".into(),
                    );
                }
            }
            Operation::Delete => {
                if self.sequence_id.is_none() {
                    return Err("Delete requires sequence_id.".into());
                }
            }
            Operation::Activate => (),
            Operation::WalkTo => {
                self.walk_to
                    .as_ref()
                    .ok_or("Walk_to requires movement parameters.")?
                    .validate()?;
                for id in [&self.walk_motion_id, &self.idle_motion_id] {
                    let motion = id.as_deref().and_then(characters::motion).ok_or(
                        "Query the character library and choose exact Walk and Idle motion IDs.",
                    )?;
                    if motion.root_motion {
                        return Err("Walk_to requires in-place motions: the placement track owns displacement. Use explicit sections for root motion.".into());
                    }
                }
                if self.walk_motion_id == self.idle_motion_id {
                    return Err("Choose distinct Walk and Idle motions.".into());
                }
                let walk = characters::motion(self.walk_motion_id.as_deref().unwrap()).unwrap();
                let idle = characters::motion(self.idle_motion_id.as_deref().unwrap()).unwrap();
                if !walk.default_loop
                    || !walk.tags.iter().any(|tag| tag == "walking")
                    || !idle.default_loop
                    || !idle.tags.iter().any(|tag| tag == "idle")
                {
                    return Err("Walk_to needs a loopable walking motion and a loopable idle motion. Use explicit sequence sections for other performances.".into());
                }
            }
        }
        if !matches!(self.operation, Operation::Upsert)
            && (self.sequence.is_some() || self.activate)
            || !matches!(self.operation, Operation::WalkTo)
                && (self.walk_to.is_some()
                    || self.walk_motion_id.is_some()
                    || self.idle_motion_id.is_some()
                    || self.name.is_some())
        {
            return Err("Omit fields belonging to other sequence operations.".into());
        }
        Ok(())
    }
}

impl EditorApp {
    pub(super) fn prepare_sequence_proposal(
        &mut self,
        mut args: Value,
        reply: oneshot::Sender<ToolReply>,
    ) {
        let prior = args
            .get("proposal_id")
            .and_then(Value::as_str)
            .and_then(|id| self.agent.proposal.as_ref().filter(|p| p.id == id))
            .map(|p| p.edit.summary.clone())
            .unwrap_or_default();
        let prepared = (|| -> Result<_, String> {
            let source = self.proposal_source(&mut args)?;
            let request: Request = serde_json::from_value(args).map_err(|e| e.to_string())?;
            if request.base_revision != self.session.revision() {
                return Err("Scene revision changed; query context again.".into());
            }
            request.validate()?;
            Ok((source, request))
        })();
        let (source, request) = match prepared {
            Ok(value) => value,
            Err(error) => {
                let _ = reply.send(ToolReply::error("invalid_sequence_edit", &error));
                return;
            }
        };
        let seed = PreparedEdit {
            base_revision: request.base_revision,
            label: "Arrange scene sequence".into(),
            document: source.document.clone(),
            summary: prior,
            created_ids: std::collections::BTreeMap::default(),
        };
        let proposal = Proposal {
            id: uuid::Uuid::new_v4().to_string(),
            base: self.agent_stamp(),
            edit: seed.clone(),
        };
        let normalizer = self.session.clone();
        let task = tokio::spawn(prepare_candidate(source, normalizer, request, seed));
        self.agent.preparing = Some(PendingProposal {
            proposal,
            task,
            reply,
        });
        self.refresh_agent_proposal_ui();
    }
}

async fn prepare_candidate(
    mut source: EditorSession,
    mut normalizer: EditorSession,
    request: Request,
    mut edit: PreparedEdit,
) -> myth_scene_io::Result<(PreparedEdit, LoadedScene)> {
    request.validate().map_err(SceneIoError::Invalid)?;
    let id = request
        .sequence_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    let (document, description) = match request.operation {
        Operation::Upsert => (
            sequence_authoring::upsert(
                &source.document,
                &id,
                request.sequence.unwrap(),
                request.activate,
            )
            .map_err(SceneIoError::Invalid)?,
            "Create or replace an editable scene-time sequence".into(),
        ),
        Operation::Delete => (
            sequence_authoring::remove(&source.document, &id).map_err(SceneIoError::Invalid)?,
            "Delete sequence; keep source clips and any Shot references for repair".into(),
        ),
        Operation::Activate => (
            sequence_authoring::activate(&source.document, request.sequence_id.as_deref())
                .map_err(SceneIoError::Invalid)?,
            "Choose the startup sequence for Scene Play".into(),
        ),
        Operation::WalkTo => {
            let movement = request.walk_to.as_ref().unwrap();
            if !usage::scene_characters(&source.document)?
                .iter()
                .any(|actor| actor.root_id == movement.actor)
            {
                return Err(SceneIoError::Invalid("Walk_to requires an exact catalog character root from query_character_library.scene_characters.".into()));
            }
            let walk_id = request.walk_motion_id.as_deref().unwrap();
            let idle_id = request.idle_motion_id.as_deref().unwrap();
            // Source imports operate on private session copies; no Apply or file write occurs.
            let (walk_scene, walk_runtime, walk_instance) =
                usage::apply_motion(source, &movement.actor, walk_id).await?;
            drop(walk_runtime);
            let (idle_scene, idle_runtime, idle_instance) =
                usage::apply_motion(walk_scene, &movement.actor, idle_id).await?;
            drop(idle_runtime);
            source = idle_scene;
            let binding =
                |instance: usage::CharacterInstance| -> myth_scene_io::Result<ActionSelection> {
                    Ok(ActionSelection {
                        player: instance.player.ok_or_else(|| {
                            SceneIoError::Invalid("Motion import returned no player".into())
                        })?,
                        action: instance.action.ok_or_else(|| {
                            SceneIoError::Invalid("Motion import returned no action".into())
                        })?,
                    })
                };
            let walk = binding(walk_instance)?;
            let idle = binding(idle_instance)?;
            let entry = characters::motion(walk_id).unwrap();
            let nominal = characters::catalog()
                .motions
                .iter()
                .find(|paired| {
                    paired.root_motion
                        && paired.pack == entry.pack
                        && paired.source_name == entry.source_name
                })
                .map(|paired| {
                    glam::Vec2::new(paired.root_displacement[0], paired.root_displacement[2])
                        .length()
                        / paired.duration_seconds
                });
            let (document, report) = sequence_authoring::walk_to(
                &source.document,
                &id,
                request.name.as_deref().unwrap_or("Walk to destination"),
                movement,
                &walk,
                &idle,
                nominal,
            )
            .map_err(SceneIoError::Invalid)?;
            edit.created_ids
                .insert("actor".into(), movement.actor.clone());
            edit.created_ids.insert("walk_action".into(), walk.action);
            edit.created_ids.insert("idle_action".into(), idle.action);
            edit.created_ids
                .insert("placement_action".into(), report.placement_action.clone());
            (
                document,
                format!(
                    "Walk {:.2}m; decelerate/crossfade at {:.2}s; arrive at {:.2}s; Idle through {:.2}s. Source rate {:.2}. Straight path, static upright hierarchy, no navigation/collision/foot IK. Placement and motion are editable sequence tracks.",
                    report.distance_meters,
                    report.transition_start_seconds,
                    report.arrival_seconds,
                    report.end_seconds,
                    report.source_playback_rate
                ),
            )
        }
    };
    normalizer.apply_document(&edit.label, document)?;
    edit.document = normalizer.document;
    if !matches!(request.operation, Operation::Activate) || request.sequence_id.is_some() {
        edit.created_ids.insert("sequence".into(), id.clone());
    }
    let targets =
        if matches!(request.operation, Operation::Activate) && request.sequence_id.is_none() {
            Vec::new()
        } else {
            vec![id]
        };
    edit.summary.push(authoring::EditSummary {
        operation: "sequence".into(),
        targets,
        description,
    });
    let loaded = workflow::instantiate_document(&edit.document, &normalizer.asset_base).await?;
    Ok((edit, loaded))
}

pub(super) fn query_schema() -> Value {
    json!({"type":"object","additionalProperties":false,"required":["base_revision"],"properties":{
        "base_revision":{"type":"integer","minimum":0},"proposal_id":{"type":["string","null"]},
        "sequence_id":{"type":"string","maxLength":128},"track_id":{"type":"string","maxLength":128},
        "offset":{"type":"integer","minimum":0,"maximum":4096},"limit":{"type":"integer","minimum":1,"maximum":32}
    }})
}

pub(super) fn prepare_schema() -> Value {
    let id = json!({"type":"string","minLength":1,"maxLength":128});
    let number = json!({"type":"number","minimum":0});
    let section = json!({"type":"object","additionalProperties":false,
        "required":["id","action","start","end","source_start","source_end","speed","looping","fade_in","fade_out"],
        "properties":{"id":id,"action":{"type":"string","minLength":1,"maxLength":1024},"start":number,"end":number,"source_start":number,"source_end":{"type":["number","null"],"minimum":0},"speed":{"type":"number","exclusiveMinimum":0},"looping":{"type":"boolean"},"fade_in":number,"fade_out":number}});
    let sequence = json!({"type":"object","additionalProperties":false,"required":["name","duration","looping","tracks"],"properties":{
        "name":{"type":"string","maxLength":256},"duration":{"type":"number","exclusiveMinimum":0,"maximum":3600},"looping":{"type":"boolean"},
        "tracks":{"type":"array","maxItems":32,"items":{"type":"object","additionalProperties":false,"required":["id","name","player","sections"],"properties":{
            "id":id,"name":{"type":"string","maxLength":256},"player":{"type":"string","maxLength":1024},"sections":{"type":"array","maxItems":64,"items":section}
        }}}
    }});
    json!({"type":"object","additionalProperties":false,"required":["base_revision","operation"],"properties":{
        "base_revision":{"type":"integer","minimum":0},"proposal_id":{"type":["string","null"]},
        "operation":{"type":"string","enum":["upsert","delete","activate","walk_to"]},"sequence_id":{"type":["string","null"],"maxLength":128},
        "sequence":sequence,"activate":{"type":"boolean"},"name":{"type":"string","maxLength":256},
        "walk_motion_id":{"type":"string","maxLength":128},"idle_motion_id":{"type":"string","maxLength":128},
        "walk_to":{"type":"object","additionalProperties":false,"required":["actor","destination","start","speed","transition","idle_seconds"],"properties":{
            "actor":{"type":"string","maxLength":1024},"destination":{"type":"array","minItems":3,"maxItems":3,"items":{"type":"number"}},
            "start":{"type":"number","minimum":0,"maximum":3600},"speed":{"type":"number","minimum":0.1,"maximum":10},"transition":{"type":"number","minimum":0.05,"maximum":2},"idle_seconds":{"type":"number","minimum":0.1,"maximum":600}
        }}
    },"description":"upsert: sequence_id + complete sequence, optional activate. delete: sequence_id. activate: sequence_id or null to disable. walk_to: walk_to object + exact in-place catalog walk_motion_id/idle_motion_id, optional sequence_id (append a new actor) and name; creates and activates editable placement/motion tracks, speed sets world travel duration. No arbitrary paths, code, navigation, files or auto-apply."})
}

#[cfg(test)]
mod tests;
