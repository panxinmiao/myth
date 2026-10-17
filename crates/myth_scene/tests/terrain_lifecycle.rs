#![cfg(feature = "terrain")]

use myth_resources::TerrainHandle;
use myth_scene::{Scene, SceneFullRebuildReasons, SceneMutationFlags, TerrainInstance};
use slotmap::SlotMap;

fn instance() -> TerrainInstance {
    TerrainInstance::new(TerrainHandle::default())
}

#[test]
fn authored_owner_removal_cleans_generated_subtrees_even_after_reparenting() {
    let mut scene = Scene::new();
    let owner = scene.add_terrain_instance("terrain", instance());
    let page = scene.create_node();
    scene.attach(page, owner);
    let detail = scene.create_node();
    scene.attach(detail, page);
    assert!(scene.mark_terrain_generated_node(page, owner));
    assert_eq!(scene.terrain_generated_owner(detail), Some(owner));
    assert!(!scene.mark_terrain_generated_node(owner, owner));
    let unrelated = scene.create_node();
    assert!(!scene.mark_terrain_generated_node(unrelated, owner));
    scene.attach(page, unrelated);

    scene.remove_node(owner);
    assert!(!scene.has_terrain_instances());
    assert!(scene.node(page).is_none());
    assert!(scene.node(detail).is_none());
    assert!(scene.node(unrelated).is_some());
    assert!(scene.node(unrelated).unwrap().children().is_empty());
    assert!(!scene.is_terrain_generated_node(page));
}

#[test]
fn replacing_asset_and_removing_component_release_pages_without_removing_owner() {
    let mut handles: SlotMap<TerrainHandle, ()> = SlotMap::with_key();
    let first = handles.insert(());
    let second = handles.insert(());
    let mut scene = Scene::new();
    let owner = scene.add_terrain_instance("terrain", TerrainInstance::new(first));
    let page = scene.create_node();
    scene.attach(page, owner);
    assert!(scene.mark_terrain_generated_node(page, owner));
    scene.edit_terrain_instance(owner, |value| value.asset = second);
    assert!(scene.node(page).is_none());
    assert_eq!(scene.terrain_instance(owner).unwrap().asset, second);

    let replacement = scene.create_node();
    scene.attach(replacement, owner);
    assert!(scene.mark_terrain_generated_node(replacement, owner));
    scene.remove_terrain_instance(owner).unwrap();
    assert!(scene.node(replacement).is_none());
    assert!(scene.node(owner).is_some());
    assert!(!scene.has_terrain_instances());
}

#[test]
fn tracked_edits_and_untracked_storage_changes_reach_render_consumers() {
    let mut scene = Scene::new();
    let owner = scene.add_terrain_instance("terrain", instance());
    let acknowledged = scene.render_mutations().cursor;
    assert!(scene.acknowledge_render_mutations(acknowledged));
    scene.edit_terrain_instance(owner, |_| {});
    assert!(scene.render_mutations().entries.is_empty());
    scene.edit_node(owner).set_shadows(false, false);
    let edited = scene.terrain_instance(owner).unwrap();
    assert!(!edited.cast_shadows && !edited.receive_shadows);
    scene
        .edit_node(owner)
        .set_cast_shadows(true)
        .set_receive_shadows(true);
    let edited = scene.terrain_instance(owner).unwrap();
    assert!(edited.cast_shadows && edited.receive_shadows);
    scene.edit_terrain_instance(owner, |value| value.anchor_tile = [-45, 72]);
    let batch = scene.render_mutations();
    assert!(!batch.requires_full_rebuild);
    assert!(batch.entries.iter().any(
        |change| change.node == owner && change.flags.contains(SceneMutationFlags::RENDERABLE)
    ));
    let before_clear = batch.cursor;
    scene.terrain_instances.clear();
    assert!(scene.acknowledge_render_mutations(before_clear));
    assert!(
        scene
            .render_mutations()
            .full_rebuild_reasons
            .contains(SceneFullRebuildReasons::UNTRACKED_STORAGE)
    );
    assert!(!scene.has_terrain_instances());

    let replacement = Scene::new();
    assert_ne!(replacement.id(), scene.id());
    assert!(!replacement.has_terrain_instances());
}
