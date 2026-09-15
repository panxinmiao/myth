// Copyright 2026 Sam Wasserman (wassermanproductions.com)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified for Myth Engine, 2026-09-16: ported static dimensions/compositions
// from Blockout builders.ts at 3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9.
// Replaced Three.js rendering and articulated person animation with native
// scene recipes, shared assets and independently editable block parts.
// See ../../third_party/blockout/{NOTICE,LICENSE,README.md} for provenance.

//! Small, self-contained previs proxies. Units are meters, +Y is up and the
//! person faces -Z. Roots sit on the ground and children use local transforms.
//! The caller installs the returned document as one Undo and selects its root.

use myth_scene_io::{
    AssetDocument, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, Result,
    SceneDocument, SceneIoError,
};

pub const BLOCKOUT_CREDIT: &str = "Sam Wasserman (wassermanproductions.com)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyKind {
    Person,
    Door,
    Desk,
    Chair,
}

impl ProxyKind {
    pub const ALL: [Self; 4] = [Self::Person, Self::Door, Self::Desk, Self::Chair];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Person => "Person Proxy",
            Self::Door => "Door Proxy",
            Self::Desk => "Desk Proxy",
            Self::Chair => "Chair Proxy",
        }
    }
}

/// Prepare a static proxy without changing the original scene or loading files.
/// Returned root IDs are fresh even when proxies share their geometry/material.
pub fn add_proxy(
    document: &SceneDocument,
    kind: ProxyKind,
    position: [f32; 3],
) -> Result<(SceneDocument, String)> {
    if !position.iter().all(|value| value.is_finite()) {
        return Err(SceneIoError::Invalid(
            "Proxy position must contain finite coordinates".into(),
        ));
    }
    document.validate()?;
    let mut candidate = document.clone();
    let root_id = loop {
        let id = format!("previs-proxy/{}", uuid::Uuid::new_v4());
        if !candidate
            .nodes
            .iter()
            .any(|node| node.id == id || node.id.starts_with(&format!("{id}/")))
        {
            break id;
        }
    };
    let mut root = NodeDocument::new(&root_id);
    root.name = Some(unique_name(&candidate, kind.label()));
    root.transform.translation = position;
    let material = reuse_asset(
        &mut candidate,
        "previs-proxy-grey-v1",
        AssetDocument::Material(MaterialDocument::physical(
            [0.48, 0.49, 0.52, 1.0],
            0.9,
            0.0,
        )),
    );
    let box_geometry = reuse_asset(
        &mut candidate,
        "previs-proxy-unit-box-v1",
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    let parts = match kind {
        ProxyKind::Person => person(),
        ProxyKind::Door => door(),
        ProxyKind::Desk => desk(),
        ProxyKind::Chair => chair(),
    };
    for (index, part) in parts.into_iter().enumerate() {
        let id = format!("{root_id}/part-{index}");
        let geometry = if part.sphere {
            reuse_asset(
                &mut candidate,
                "previs-proxy-unit-sphere-v1",
                AssetDocument::Geometry(GeometryDocument::Sphere {
                    radius: 0.5,
                    width_segments: 12,
                    height_segments: 8,
                }),
            )
        } else {
            box_geometry.clone()
        };
        let mut node = NodeDocument::new(&id);
        node.name = Some(part.name.into());
        node.transform.translation = part.position;
        node.transform.scale = part.size;
        let mut mesh = MeshDocument::new(geometry, &material);
        mesh.name = part.name.into();
        node.mesh = Some(mesh);
        root.children.push(id);
        candidate.nodes.push(node);
    }
    candidate.roots.push(root_id.clone());
    candidate.nodes.push(root);
    candidate.validate()?;
    Ok((candidate, root_id))
}

fn unique_name(document: &SceneDocument, label: &str) -> String {
    let mut name = label.to_owned();
    let mut index = 2;
    while document
        .nodes
        .iter()
        .any(|node| node.name.as_deref() == Some(&name))
    {
        name = format!("{label} {index}");
        index += 1;
    }
    name
}

/// Equal recipes are safe to share. An unrelated asset with our suggested ID
/// is retained and a separate suffixed ID is allocated for the proxy resource.
fn reuse_asset(document: &mut SceneDocument, label: &str, asset: AssetDocument) -> String {
    if let Some((id, _)) = document
        .assets
        .iter()
        .find(|(_, existing)| **existing == asset)
    {
        return id.clone();
    }
    let mut id = label.to_owned();
    let mut index = 2;
    while document.assets.contains_key(&id) {
        id = format!("{label}-{index}");
        index += 1;
    }
    document.assets.insert(id.clone(), asset);
    id
}

struct Part {
    name: &'static str,
    position: [f32; 3],
    size: [f32; 3],
    sphere: bool,
}

impl Part {
    const fn block(name: &'static str, position: [f32; 3], size: [f32; 3]) -> Self {
        Self {
            name,
            position,
            size,
            sphere: false,
        }
    }

    const fn ball(name: &'static str, position: [f32; 3], diameter: f32) -> Self {
        Self {
            name,
            position,
            size: [diameter; 3],
            sphere: true,
        }
    }
}

// Blockout person.man proportions: 1.78 m, leg ratio 0.47, head diameter
// ratio 0.13 and 0.34 m torso width. Our static body replaces capsules/joints
// with boxes and places the head at exactly 1.78 m to provide a scale reference.
fn person() -> Vec<Part> {
    const HEIGHT: f32 = 1.78;
    let leg = HEIGHT * 0.47;
    let head = HEIGHT * 0.13;
    let torso = HEIGHT - leg - head;
    let torso_bottom = leg + 0.07;
    let torso_top = HEIGHT - head - 0.05;
    let shoulder = torso_top - 0.05;
    let upper_arm = torso * 0.5;
    let lower_arm = torso * 0.48;
    let upper_leg = leg * 0.52;
    let lower_leg = leg * 0.48;
    let mut parts = vec![
        Part::block("Pelvis", [0.0, leg + 0.02, 0.0], [0.34, 0.18, 0.2]),
        Part::block(
            "Torso",
            [0.0, (torso_top + torso_bottom) * 0.5, 0.0],
            [0.34, torso_top - torso_bottom, 0.2],
        ),
        Part::block("Neck", [0.0, HEIGHT - head - 0.01, 0.0], [0.10, 0.10, 0.10]),
        Part::ball("Head", [0.0, HEIGHT - head * 0.5, 0.0], head),
    ];
    for (side, names) in [
        (
            -1.0,
            [
                "Left upper arm",
                "Left forearm",
                "Left thigh",
                "Left shin",
                "Left foot",
            ],
        ),
        (
            1.0,
            [
                "Right upper arm",
                "Right forearm",
                "Right thigh",
                "Right shin",
                "Right foot",
            ],
        ),
    ] {
        let arm_x = side * 0.24;
        let leg_x = side * 0.34 * 0.28;
        parts.extend([
            Part::block(
                names[0],
                [arm_x, shoulder - upper_arm * 0.5, 0.0],
                [0.11, upper_arm, 0.11],
            ),
            Part::block(
                names[1],
                [arm_x, shoulder - upper_arm - lower_arm * 0.5, 0.0],
                [0.099, lower_arm, 0.099],
            ),
            Part::block(
                names[2],
                [leg_x, leg - upper_leg * 0.5, 0.0],
                [0.15, upper_leg, 0.15],
            ),
            Part::block(
                names[3],
                [leg_x, lower_leg * 0.5, 0.0],
                [0.1275, lower_leg, 0.1275],
            ),
            Part::block(names[4], [leg_x, 0.03, -0.05], [0.15, 0.06, 0.22]),
        ]);
    }
    parts
}

// Blockout furniture.door, builders.ts L1078-L1096.
fn door() -> Vec<Part> {
    vec![
        Part::block("Left frame", [-0.45, 1.05, 0.0], [0.1, 2.1, 0.15]),
        Part::block("Right frame", [0.45, 1.05, 0.0], [0.1, 2.1, 0.15]),
        Part::block("Top frame", [0.0, 2.04, 0.0], [1.0, 0.12, 0.15]),
        Part::block("Door panel", [0.0, 1.0, 0.0], [0.8, 2.0, 0.06]),
        Part::ball("Door knob", [0.3, 1.0, 0.05], 0.08),
    ]
}

// Blockout furniture.desk + tableTop, builders.ts L959-L973/L1576-L1580.
fn desk() -> Vec<Part> {
    vec![
        Part::block("Desk top", [0.0, 0.725, 0.0], [1.4, 0.05, 0.7]),
        Part::block("Back panel", [0.0, 0.45, 0.32], [1.3, 0.5, 0.04]),
        Part::block("Left panel", [-0.67, 0.36, 0.0], [0.05, 0.72, 0.7]),
        Part::block("Right panel", [0.67, 0.36, 0.0], [0.05, 0.72, 0.7]),
    ]
}

// Blockout furniture.chair + buildSimpleChair, builders.ts L1598-L1618.
fn chair() -> Vec<Part> {
    let mut parts = vec![
        Part::block("Seat", [0.0, 0.45, 0.0], [0.42, 0.06, 0.42]),
        Part::block("Backrest", [0.0, 0.68, 0.19], [0.42, 0.45, 0.05]),
    ];
    for (name, x, z) in [
        ("Front left leg", -0.16, -0.16),
        ("Front right leg", 0.16, -0.16),
        ("Back left leg", -0.16, 0.16),
        ("Back right leg", 0.16, 0.16),
    ] {
        parts.push(Part::block(name, [x, 0.225, z], [0.05, 0.45, 0.05]));
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_proxies_preserve_scene_and_share_resources() {
        let mut original = SceneDocument::new();
        original
            .editor_metadata
            .insert("unrelated".into(), serde_json::json!({"keep": true}));
        let mut current = original.clone();
        for kind in ProxyKind::ALL {
            let (first, first_id) = add_proxy(&current, kind, [2.0, 0.0, -3.0]).unwrap();
            let assets_before = first.assets.clone();
            let (second, second_id) = add_proxy(&first, kind, [-2.0, 0.0, 3.0]).unwrap();
            assert_ne!(first_id, second_id);
            assert_eq!(second.assets, assets_before);
            assert_eq!(second.editor_metadata, original.editor_metadata);
            for (id, expected_position) in
                [(first_id, [2.0, 0.0, -3.0]), (second_id, [-2.0, 0.0, 3.0])]
            {
                let root = second.nodes.iter().find(|node| node.id == id).unwrap();
                assert_eq!(
                    root.transform.translation.map(f32::to_bits),
                    expected_position.map(f32::to_bits)
                );
                assert!(!root.children.is_empty());
                assert!(second.roots.contains(&id));
                assert!(
                    root.children
                        .iter()
                        .all(|child| !second.roots.contains(child))
                );
            }
            let encoded = serde_json::to_string(&second).unwrap();
            assert_eq!(SceneDocument::from_json(&encoded).unwrap(), second);
            current = second;
        }
        assert!(original.nodes.is_empty());
    }

    #[test]
    fn nonfinite_placement_is_rejected() {
        let original = SceneDocument::new();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for axis in 0..3 {
                let mut position = [0.0; 3];
                position[axis] = value;
                assert!(add_proxy(&original, ProxyKind::Person, position).is_err());
            }
        }
        assert!(original.nodes.is_empty());
    }
}
