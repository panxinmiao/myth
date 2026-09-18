//! Baselines must survive real editor saves and recovery, and remain undoable.
use std::path::PathBuf;

use myth_editor::assets::browser as content_library;
use myth_editor::assets::reimport;
use myth_editor::scene::recovery;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::SceneDocument;

const ORIGINAL: &str = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,2]}],"nodes":[{"name":"Assembly","children":[1]},{"name":"Wheel"},{"name":"Flag"}]}"#;
const UPDATED: &str = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[1]}],"nodes":[{"name":"NewPart"},{"name":"Assembly","translation":[0,2,0],"children":[2,0]},{"name":"Wheel","translation":[0,3,0]}]}"#;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-reimport-flow-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn source(&self) -> PathBuf {
        self.0.join("model.gltf")
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-editor-reimport-flow-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn imported(directory: &Directory) -> EditorSession {
    std::fs::write(directory.source(), ORIGINAL).unwrap();
    let empty =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let (session, loaded) = workflow::import(empty, directory.source()).await.unwrap();
    assert!(
        myth_editor::scene::node_policy::PolicyIndex::new(&session.document)
            .unwrap()
            .flags(session.selected.as_deref().unwrap())
            .select_as_unit
    );
    assert_eq!(
        loaded.bindings.editor_metadata,
        session.document.editor_metadata
    );
    assert!(
        reimport::imports(&session.document)[0]
            .unsupported_reason
            .is_none()
    );
    session
}

fn independently_sequenced_document() -> SceneDocument {
    use myth_scene_io::{
        AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
        AnimationPlayerDocument, AnimationProperty, AnimationSequenceDocument,
        AnimationTrackDocument, AnimationValues, NodeDocument, SequenceSectionDocument,
        SequenceTrackDocument, TransformDocument,
    };
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("sequence-actor"));
    document.roots.push("sequence-actor".into());
    document
        .animation
        .rest_transforms
        .insert("sequence-actor".into(), TransformDocument::default());
    document.animation.clips.insert(
        "scene-motion".into(),
        AnimationClipDocument {
            name: "Independent scene motion".into(),
            duration: 2.0,
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Translation,
                source_path: vec![],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 2.0],
                values: AnimationValues::Vector3(vec![[0.0; 3], [4.0, 0.0, 0.0]]),
            }],
            events: vec![],
        },
    );
    let mut player = AnimationPlayerDocument::default();
    player.actions.insert(
        "move".into(),
        AnimationActionDocument::new("scene-motion", vec!["sequence-actor".into()]),
    );
    document
        .animation
        .players
        .insert("sequence-actor".into(), player);
    document.animation.sequences.insert(
        "scene-sequence".into(),
        AnimationSequenceDocument {
            name: "Independent scene sequence".into(),
            duration: 2.0,
            looping: false,
            tracks: vec![SequenceTrackDocument {
                id: "scene-track".into(),
                name: "Placement".into(),
                player: "sequence-actor".into(),
                sections: vec![SequenceSectionDocument {
                    id: "scene-section".into(),
                    action: "move".into(),
                    start: 0.0,
                    end: 2.0,
                    source_start: 0.0,
                    source_end: None,
                    speed: 1.0,
                    looping: false,
                    fade_in: 0.0,
                    fade_out: 0.0,
                }],
            }],
        },
    );
    document.animation.active_sequence = Some("scene-sequence".into());
    document.validate().unwrap();
    document
}

async fn assert_independent_sequence_plays(document: &SceneDocument, base: &std::path::Path) {
    let mut loaded = workflow::instantiate_document(document, base)
        .await
        .unwrap();
    // Nonsequential seeks prove the original global schedule still drives its actor.
    for (time, expected_x) in [(1.0, 2.0), (0.0, 0.0), (2.0, 4.0)] {
        loaded.scene.seek_sequence(time).unwrap();
        let actor = loaded.node("sequence-actor").unwrap();
        let position = loaded.scene.node(actor).unwrap().transform.position;
        assert!(
            (position.x - expected_x).abs() < 1e-5,
            "sequence time {time}"
        );
    }
}

#[tokio::test]
async fn save_as_reopen_reimport_retains_ids_overrides_and_one_undo_step() {
    let directory = Directory::new();
    std::fs::write(directory.source(), ORIGINAL).unwrap();
    let initial = independently_sequenced_document();
    assert_independent_sequence_plays(&initial, &directory.0).await;
    let original_schedule = initial.animation.sequences.clone();
    let original_active = initial.animation.active_sequence.clone();
    let empty = EditorSession::from_document(initial, directory.0.clone(), None).unwrap();
    // This is the public import -> record_import -> extract_import path, not a
    // locally reconstructed baseline. An unrelated scene schedule must not block it.
    let (mut session, loaded) = workflow::import(empty, directory.source())
        .await
        .unwrap_or_else(|error| panic!("import with independent scene sequence failed: {error}"));
    assert_eq!(
        loaded.bindings.editor_metadata,
        session.document.editor_metadata
    );
    assert!(
        reimport::imports(&session.document)[0]
            .unsupported_reason
            .is_none()
    );
    assert_eq!(session.document.animation.sequences, original_schedule);
    assert_eq!(session.document.animation.active_sequence, original_active);
    assert_independent_sequence_plays(&session.document, &session.asset_base).await;
    let root = session.selected.clone().unwrap();
    let mut authored = session.document.clone();
    // An explicit opt-out must survive Save/Open and structural reimport.
    myth_editor::scene::node_policy::set_select_as_unit(&mut authored, &root, false).unwrap();
    let wheel = authored
        .nodes
        .iter_mut()
        .find(|node| node.name.as_deref() == Some("Wheel"))
        .unwrap();
    let wheel_id = wheel.id.clone();
    wheel.name = Some("Authored wheel".into());
    wheel.transform.translation = [6.0, 0.0, 0.0];
    session
        .apply_document("Edit imported wheel", authored)
        .unwrap();
    let mut expected_metadata = session.document.editor_metadata.clone();
    let model_key = content_library::entries(&session.document).unwrap()[0]
        .key
        .clone();
    // The reimport baseline stays byte-for-byte equivalent. Only the retained
    // library locator changes because this scene is saved one directory deeper.
    expected_metadata
        .get_mut("myth.editor.content-library.v1")
        .unwrap()["models"][&model_key]["source"] =
        serde_json::Value::String("../model.gltf".into());
    let saved_dir = directory.0.join("scenes");
    std::fs::create_dir(&saved_dir).unwrap();
    let destination = saved_dir.join("scene.myth-scene.json");
    workflow::save(session, destination.clone()).await.unwrap();
    let (mut reopened, _) = workflow::open(destination).await.unwrap();
    assert_eq!(reopened.document.editor_metadata, expected_metadata);
    assert_independent_sequence_plays(&reopened.document, &reopened.asset_base).await;
    let before = reopened.document.clone();
    std::fs::write(directory.source(), UPDATED).unwrap();
    let (plan, loaded) = workflow::prepare_reimport(&reopened, &root).await.unwrap();
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert!(loaded.is_some());
    assert_eq!(plan.added_nodes.len(), 1);
    assert_eq!(plan.removed_nodes.len(), 1);
    let candidate = plan.apply(&reopened.document).unwrap();
    assert_eq!(candidate.animation.sequences, original_schedule);
    assert_eq!(candidate.animation.active_sequence, original_active);
    assert_independent_sequence_plays(&candidate, &reopened.asset_base).await;
    assert!(
        !myth_editor::scene::node_policy::PolicyIndex::new(&candidate)
            .unwrap()
            .flags(&root)
            .select_as_unit
    );
    let wheel = candidate
        .nodes
        .iter()
        .find(|node| node.id == wheel_id)
        .unwrap();
    assert_eq!(wheel.name.as_deref(), Some("Authored wheel"));
    assert_eq!(
        wheel.transform.translation.map(f32::to_bits),
        [6.0, 0.0, 0.0].map(f32::to_bits)
    );
    assert!(
        candidate
            .nodes
            .iter()
            .any(|node| node.name.as_deref() == Some("NewPart"))
    );
    assert!(
        !candidate
            .nodes
            .iter()
            .any(|node| node.name.as_deref() == Some("Flag"))
    );
    reopened
        .apply_document("Reimport model structure", candidate.clone())
        .unwrap();
    assert_eq!(reopened.undo_label(), Some("Reimport model structure"));
    assert!(reopened.undo());
    assert_eq!(reopened.document, before);
    assert!(reopened.redo());
    assert_eq!(reopened.document, candidate);
    assert_independent_sequence_plays(&reopened.document, &reopened.asset_base).await;
    assert_eq!(
        std::fs::read_to_string(directory.source()).unwrap(),
        UPDATED
    );
}

#[tokio::test]
async fn recovery_and_relink_keep_baseline_available_without_rewriting_sources() {
    let directory = Directory::new();
    let session = imported(&directory).await;
    let root = session.selected.clone().unwrap();
    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    let (restored, _) = recovery::restore(&snapshot).await.unwrap();
    assert_eq!(
        restored.document.editor_metadata,
        session.document.editor_metadata
    );
    let new_source = directory.0.join("moved.gltf");
    std::fs::rename(directory.source(), &new_source).unwrap();
    let old_uri = directory.source().to_string_lossy().replace('\\', "/");
    let (moved, _) = workflow::relink(restored, &old_uri, &new_source)
        .await
        .unwrap();
    assert_eq!(reimport::imports(&moved.document)[0].source, new_source);
    std::fs::write(&new_source, UPDATED).unwrap();
    let (plan, loaded) = workflow::prepare_reimport(&moved, &root).await.unwrap();
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert!(loaded.is_some());
    assert_eq!(std::fs::read_to_string(new_source).unwrap(), UPDATED);
}

#[tokio::test]
async fn locked_reimport_is_rejected_before_loading_the_source() {
    let directory = Directory::new();
    let mut session = imported(&directory).await;
    let root = session.selected.clone().unwrap();
    session.set_node_locked(&root, true).unwrap();
    let before = session.document.clone();
    std::fs::write(directory.source(), b"broken glTF").unwrap();
    let error = workflow::prepare_reimport(&session, &root)
        .await
        .err()
        .expect("locked reimport is rejected");
    assert!(error.to_string().contains("editing lock"));
    assert_eq!(session.document, before);
}

#[tokio::test]
async fn changed_source_after_review_or_failed_preparation_preserves_session() {
    let directory = Directory::new();
    let session = imported(&directory).await;
    let root = session.selected.clone().unwrap();
    let before = session.document.clone();
    std::fs::write(directory.source(), UPDATED).unwrap();
    let (plan, _) = workflow::prepare_reimport(&session, &root).await.unwrap();
    std::fs::write(directory.source(), ORIGINAL).unwrap();
    assert!(plan.apply(&session.document).is_err());
    std::fs::write(directory.source(), b"broken glTF").unwrap();
    assert!(workflow::prepare_reimport(&session, &root).await.is_err());
    assert_eq!(session.document, before);
    assert_eq!(session.undo_label(), Some("Import glTF"));
}

#[tokio::test]
async fn deleting_an_import_root_removes_baseline_but_retains_library_source_and_undo_restores_it()
{
    let directory = Directory::new();
    let mut session = imported(&directory).await;
    let before = session.document.clone();
    let source_key = content_library::entries(&before).unwrap()[0].key.clone();
    session.delete_selected().unwrap();
    assert!(reimport::imports(&session.document).is_empty());
    let sources = content_library::entries(&session.document).unwrap();
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0].key, source_key);
    assert!(sources[0].instances.is_empty());
    let dependencies =
        myth_editor::project::assets::scene_dependencies(&session.document, &session.asset_base);
    assert_eq!(dependencies.len(), 1);
    assert_eq!(dependencies[0].path, Some(directory.source()));
    assert_eq!(dependencies[0].assets, [source_key]);
    assert_eq!(
        dependencies[0].status,
        myth_editor::project::assets::DependencyStatus::Available
    );
    workflow::instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    assert!(session.undo());
    assert_eq!(session.document, before);
    assert_eq!(reimport::imports(&session.document).len(), 1);
}
