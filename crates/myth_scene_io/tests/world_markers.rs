#![allow(clippy::float_cmp)]

use glam::{Mat4, UVec2, Vec2, Vec3, Vec4};
use myth_scene::world_marker::layout_world_markers_with_view_projection;
use myth_scene::{WorldMarker, WorldMarkerBatch, WorldMarkerOcclusion};
use myth_scene_io::*;

#[tokio::test]
async fn marker_batches_restore_atlases_authored_edits_and_hit_layout() {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "atlas".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 8,
            squares: 2,
        }),
    );
    let mut marker = WorldMarker::new(42, Vec3::new(0.0, 0.0, 0.5), Vec2::new(28.0, 36.0));
    marker.pivot = Vec2::new(0.25, 0.75);
    marker.color = Vec4::new(0.2, 0.7, 1.2, 0.8);
    marker.uv_rect = Vec4::new(0.25, 0.5, 0.75, 1.0);
    marker.priority = 9;
    document.world_markers.push(WorldMarkerBatchDocument {
        atlas: Some("atlas".into()),
        markers: vec![WorldMarkerDocument::from(&marker)],
        declutter: false,
        viewport_margin_px: 12.0,
        ..Default::default()
    });
    document.world_markers.push(WorldMarkerBatchDocument {
        enabled: false,
        markers: vec![WorldMarkerDocument::from(&marker)],
        ..Default::default()
    });
    let mut loaded = document.instantiate(".").await.unwrap();
    loaded.scene.edit_world_marker_batches(|batches| {
        batches[0].markers[0].anchor.x = 0.1;
        batches[0].occlusion = WorldMarkerOcclusion::ALWAYS_VISIBLE;
        batches[1].markers[0].priority = -4;
    });
    let expected_layout = layout_world_markers_with_view_projection(
        Mat4::IDENTITY,
        UVec2::splat(256),
        loaded.scene.world_marker_batches(),
    );
    assert_eq!(expected_layout.len(), 1);
    let expected = loaded.snapshot().unwrap();
    assert_eq!(expected.world_markers[0].atlas.as_deref(), Some("atlas"));
    assert_eq!(expected.world_markers[1].markers[0].priority, -4);
    let json = expected.to_json().unwrap();
    drop(loaded);
    let mut reopened = SceneDocument::from_json(&json)
        .unwrap()
        .instantiate(".")
        .await
        .unwrap();
    assert_eq!(reopened.snapshot().unwrap(), expected);
    let atlas = reopened.scene.world_marker_batches()[0].atlas.unwrap();
    assert_eq!(atlas, reopened.bindings.assets.textures["atlas"]);
    assert!(reopened.assets.textures.get(atlas).is_some());
    assert_eq!(
        layout_world_markers_with_view_projection(
            Mat4::IDENTITY,
            UVec2::splat(256),
            reopened.scene.world_marker_batches(),
        ),
        expected_layout
    );
}

#[tokio::test]
async fn unregistered_atlases_and_nonfinite_markers_fail_capture_without_changing_bindings() {
    let mut loaded = SceneDocument::new().instantiate(".").await.unwrap();
    loaded
        .scene
        .replace_world_marker_batches(vec![WorldMarkerBatch {
            atlas: Some(myth_resources::TextureHandle::default()),
            ..Default::default()
        }]);
    assert!(matches!(
        loaded.snapshot(),
        Err(SceneIoError::Unsupported(_))
    ));
    loaded.scene.edit_world_marker_batches(|batches| {
        batches[0].atlas = None;
        batches[0]
            .markers
            .push(WorldMarker::new(0, Vec3::splat(f32::NAN), Vec2::ONE));
    });
    assert!(matches!(loaded.snapshot(), Err(SceneIoError::Invalid(_))));
    assert!(loaded.bindings.nodes.is_empty());
}

#[test]
fn atlas_references_are_validated_even_for_disabled_batches() {
    let mut document = SceneDocument::new();
    document.world_markers.push(WorldMarkerBatchDocument {
        enabled: false,
        atlas: Some("missing".into()),
        ..Default::default()
    });
    assert!(document.validate().is_err());
    document.assets.insert(
        "missing".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    assert!(document.validate().is_err());
}
