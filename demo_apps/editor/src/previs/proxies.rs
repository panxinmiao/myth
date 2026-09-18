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

//! Classified, self-contained greybox recipes. Units are meters, +Y is up and
//! the local front is -Z. Roots sit on the ground; children use local transforms.
//! The caller installs the returned document as one Undo and selects its root.

use myth_scene_io::{
    AssetDocument, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, Result,
    SceneDocument, SceneIoError,
};
use serde::{Deserialize, Serialize};

mod recipes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyCategory {
    People,
    Architecture,
    Furniture,
    Props,
}

impl ProxyCategory {
    pub const ALL: [Self; 4] = [
        Self::People,
        Self::Architecture,
        Self::Furniture,
        Self::Props,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::People => "People",
            Self::Architecture => "Architecture",
            Self::Furniture => "Furniture",
            Self::Props => "Props",
        }
    }

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::People => "people",
            Self::Architecture => "architecture",
            Self::Furniture => "furniture",
            Self::Props => "props",
        }
    }
}

/// Metadata is maintained alongside the stable creation identifier so UI and
/// Agent discovery cannot silently diverge from the recipes they instantiate.
macro_rules! proxy_catalog {
    ($( $variant:ident => ($id:literal, $label:literal, $category:ident,
        [$($tag:literal),*], $description:literal, $recipe:ident) ),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum ProxyKind { $($variant),+ }

        impl ProxyKind {
            pub const ALL: [Self; 24] = [$(Self::$variant),+];

            #[must_use]
            pub const fn id(self) -> &'static str {
                match self { $(Self::$variant => $id),+ }
            }

            #[must_use]
            pub const fn label(self) -> &'static str {
                match self { $(Self::$variant => $label),+ }
            }

            #[must_use]
            pub const fn category(self) -> ProxyCategory {
                match self { $(Self::$variant => ProxyCategory::$category),+ }
            }

            #[must_use]
            pub const fn tags(self) -> &'static [&'static str] {
                match self { $(Self::$variant => &[$($tag),*]),+ }
            }

            #[must_use]
            pub const fn description(self) -> &'static str {
                match self { $(Self::$variant => $description),+ }
            }

            fn parts(self) -> Vec<Part> {
                match self { $(Self::$variant => recipes::$recipe()),+ }
            }
        }
    }
}

proxy_catalog! {
    Person => ("person", "Person Proxy", People, ["human", "adult", "scale", "standing"],
        "A 1.78 m standing figure facing -Z. Static editable parts; no skeleton or walking animation.", person),
    PersonChild => ("person_child", "Child", People, ["human", "child", "scale", "standing"],
        "A simplified 1.20 m standing figure facing -Z. Static editable parts; no skeleton.", person_child),
    Door => ("door", "Door Proxy", Architecture, ["entrance", "interior", "closed"],
        "A closed door and frame, 1.00 m wide and 2.10 m high. All parts are editable.", door),
    Doorway => ("doorway", "Doorway", Architecture, ["entrance", "interior", "opening", "frame"],
        "An empty door frame with a 0.80 m clear opening. It does not cut a hole in adjacent walls.", doorway),
    Window => ("window", "Window frame", Architecture, ["interior", "opening", "frame"],
        "An open 1.20 by 1.40 m window frame with mullions. Place its bottom at the sill height; no glass.", window),
    Wall => ("wall", "Wall", Architecture, ["room", "interior", "module", "partition"],
        "A solid 3.00 m wide, 2.70 m high and 0.15 m thick wall module. Scale and combine to build rooms.", wall),
    Stairs => ("stairs", "Stairs", Architecture, ["steps", "interior", "module", "elevation"],
        "Five 0.40 m steps rising toward -Z, 1.20 m wide. A coarse blocking module, without collision logic.", stairs),
    Desk => ("desk", "Desk Proxy", Furniture, ["office", "work", "table", "surface"],
        "An office desk with side panels. The horizontal top surface is at local y=0.75 m.", desk),
    Chair => ("chair", "Chair Proxy", Furniture, ["seat", "dining", "office"],
        "A four-legged chair facing -Z. The seat surface is at local y=0.48 m.", chair),
    OfficeChair => ("office_chair", "Office chair", Furniture, ["office", "seat", "work"],
        "An office chair facing -Z with a static cross base. The seat surface is at local y=0.70 m.", office_chair),
    DiningTable => ("dining_table", "Dining table", Furniture, ["dining", "meeting", "table", "surface"],
        "A 1.80 by 0.90 m table with four legs. Its horizontal top surface is at local y=0.76 m.", dining_table),
    SideTable => ("side_table", "Side table", Furniture, ["living", "bedroom", "table", "surface"],
        "A 0.50 by 0.50 m table with four legs. Its horizontal top surface is at local y=0.55 m.", side_table),
    Couch => ("couch", "Couch", Furniture, ["living", "sofa", "seat"],
        "A 2.20 m wide couch facing -Z, with separate base, cushion, back and arms.", couch),
    Bed => ("bed", "Bed", Furniture, ["bedroom", "sleep", "interior"],
        "A double bed with separate frame, mattress and pillow. The pillow is at the -Z end.", bed),
    Shelf => ("shelf", "Shelf", Furniture, ["storage", "office", "bookshelf"],
        "An open shelf unit, 1.90 m high, with five editable shelves.", shelf),
    FilingCabinet => ("filing_cabinet", "Filing cabinet", Furniture, ["storage", "office", "drawers"],
        "A 1.30 m high cabinet with drawer outlines and handles facing -Z. Drawers are static.", filing_cabinet),
    Whiteboard => ("whiteboard", "Whiteboard", Furniture, ["office", "meeting", "classroom", "board"],
        "A freestanding 1.80 m high board facing -Z. Separate stand, frame and writing surface.", whiteboard),
    Monitor => ("monitor", "Monitor", Props, ["office", "computer", "screen", "desktop"],
        "A desktop monitor facing -Z. Place its ground-origin root on a desk or table surface.", monitor),
    Laptop => ("laptop", "Laptop", Props, ["office", "computer", "screen", "desktop"],
        "An open laptop facing -Z with an upright screen. Place its root on a desk or table surface.", laptop),
    Book => ("book", "Book", Props, ["office", "library", "desktop", "reading"],
        "A standing book, 0.22 m high. Rotate or scale its root to arrange books on a surface.", book),
    Crate => ("crate", "Crate", Props, ["storage", "warehouse", "box", "outdoor"],
        "A 0.82 m high storage crate with separate corner slats, normalized to rest on the ground.", crate_box),
    Bench => ("bench", "Bench", Furniture, ["seat", "park", "outdoor"],
        "A 1.60 m wide bench facing -Z with separate seat, back and supports.", bench),
    FloorLamp => ("floor_lamp", "Floor lamp", Furniture, ["living", "office", "lamp", "interior"],
        "A 1.65 m high lamp silhouette. This is geometry only; add an actual scene light separately.", floor_lamp),
    Refrigerator => ("refrigerator", "Refrigerator", Furniture, ["kitchen", "appliance", "storage"],
        "A 1.80 m high refrigerator with static door outlines and handles facing -Z.", refrigerator),
}

/// Actual unrotated recipe extents, computed from the same parts as creation.
/// Bounds are in the root's local coordinates; they are not runtime world bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ProxyBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct ProxyDescriptor {
    pub id: &'static str,
    pub label: &'static str,
    pub category: ProxyCategory,
    pub tags: &'static [&'static str],
    pub description: &'static str,
    pub bounds_meters: ProxyBounds,
    pub dimensions_meters: [f32; 3],
    pub part_count: usize,
    pub origin: &'static str,
    pub up_axis: &'static str,
    pub front_axis: &'static str,
}

impl ProxyKind {
    #[must_use]
    pub fn bounds(self) -> ProxyBounds {
        bounds_of_parts(&self.parts())
    }

    #[must_use]
    pub fn dimensions(self) -> [f32; 3] {
        let bounds = self.bounds();
        std::array::from_fn(|axis| bounds.max[axis] - bounds.min[axis])
    }

    #[must_use]
    pub fn descriptor(self) -> ProxyDescriptor {
        let parts = self.parts();
        let bounds = bounds_of_parts(&parts);
        ProxyDescriptor {
            id: self.id(),
            label: self.label(),
            category: self.category(),
            tags: self.tags(),
            description: self.description(),
            bounds_meters: bounds,
            dimensions_meters: std::array::from_fn(|axis| bounds.max[axis] - bounds.min[axis]),
            part_count: parts.len(),
            origin: "Local y=0 rests on the supporting surface; x/z are the placement anchor",
            up_axis: "+Y",
            front_axis: "-Z",
        }
    }

    /// Whitespace-separated terms must all match an ID, label, category, tag or
    /// description. This is shared by the library UI and Agent discovery.
    #[must_use]
    pub fn matches_search(self, query: &str) -> bool {
        let haystack = format!(
            "{} {} {} {} {}",
            self.id(),
            self.label(),
            self.category().label(),
            self.tags().join(" "),
            self.description()
        )
        .to_lowercase();
        query
            .to_lowercase()
            .split_whitespace()
            .all(|term| haystack.contains(term))
    }
}

fn bounds_of_parts(parts: &[Part]) -> ProxyBounds {
    let mut bounds = ProxyBounds {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };
    for part in parts {
        for axis in 0..3 {
            bounds.min[axis] = bounds.min[axis].min(part.position[axis] - part.size[axis] * 0.5);
            bounds.max[axis] = bounds.max[axis].max(part.position[axis] + part.size[axis] * 0.5);
        }
    }
    bounds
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
    let parts = kind.parts();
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
    crate::scene::node_policy::set_select_as_unit(&mut candidate, &root_id, true)?;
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
            assert_eq!(
                second.editor_metadata["unrelated"],
                original.editor_metadata["unrelated"]
            );
            let policy = crate::scene::node_policy::PolicyIndex::new(&second).unwrap();
            for (id, expected_position) in
                [(first_id, [2.0, 0.0, -3.0]), (second_id, [-2.0, 0.0, 3.0])]
            {
                let root = second.nodes.iter().find(|node| node.id == id).unwrap();
                assert_eq!(
                    root.transform.translation.map(f32::to_bits),
                    expected_position.map(f32::to_bits)
                );
                assert!(!root.children.is_empty());
                assert!(policy.flags(&id).select_as_unit);
                assert!(!policy.flags(&id).locked);
                assert!(root.children.iter().all(|child| {
                    policy.selection_target(child, None) == id
                        && !policy.flags(child).select_as_unit
                }));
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

    #[test]
    fn catalog_ids_categories_and_search_are_consistent() {
        let mut ids = std::collections::BTreeSet::new();
        for kind in ProxyKind::ALL {
            assert!(ids.insert(kind.id()), "duplicate creation ID");
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.id());
            assert_eq!(
                serde_json::from_value::<ProxyKind>(serde_json::json!(kind.id())).unwrap(),
                kind
            );
            assert!(kind.matches_search(kind.id()));
            assert!(kind.matches_search(&format!("{} {}", kind.category().id(), kind.tags()[0])));
            assert!(!kind.matches_search("nonexistent_catalog_keyword"));
            assert!(kind.matches_search(""));
            let descriptor = kind.descriptor();
            assert!(serde_json::to_string(&descriptor).unwrap().len() < 1500);
        }
        for category in ProxyCategory::ALL {
            assert!(
                ProxyKind::ALL
                    .iter()
                    .any(|kind| kind.category() == category)
            );
        }
        assert!(ProxyKind::OfficeChair.matches_search("OFFICE seat"));
        assert!(!ProxyKind::Desk.matches_search("office seat"));
    }

    #[test]
    fn catalog_bounds_match_created_editable_geometry() {
        for kind in ProxyKind::ALL {
            let position = [3.0, 0.75, -2.0];
            let (document, root_id) = add_proxy(&SceneDocument::new(), kind, position).unwrap();
            let root = document
                .nodes
                .iter()
                .find(|node| node.id == root_id)
                .unwrap();
            let mut measured = ProxyBounds {
                min: [f32::INFINITY; 3],
                max: [f32::NEG_INFINITY; 3],
            };
            for child_id in &root.children {
                let node = document
                    .nodes
                    .iter()
                    .find(|node| &node.id == child_id)
                    .unwrap();
                assert!(node.children.is_empty());
                assert!(node.name.as_ref().is_some_and(|name| !name.is_empty()));
                let mesh = node.mesh.as_ref().unwrap();
                let geometry_size = match &document.assets[&mesh.geometry] {
                    AssetDocument::Geometry(GeometryDocument::Box { size }) => *size,
                    AssetDocument::Geometry(GeometryDocument::Sphere { radius, .. }) => {
                        [radius * 2.0; 3]
                    }
                    other => panic!("unexpected geometry: {other:?}"),
                };
                for (axis, extent) in geometry_size.into_iter().enumerate() {
                    let size = extent * node.transform.scale[axis];
                    assert!(size.is_finite() && size > 0.0);
                    let center = node.transform.translation[axis];
                    assert!(center.is_finite());
                    measured.min[axis] = measured.min[axis].min(center - size * 0.5);
                    measured.max[axis] = measured.max[axis].max(center + size * 0.5);
                }
            }
            let descriptor = kind.descriptor();
            assert_eq!(measured, descriptor.bounds_meters, "{}", kind.id());
            assert!(
                measured.min[1].abs() < 1.0e-6,
                "{} must rest at y=0",
                kind.id()
            );
            assert_eq!(root.children.len(), descriptor.part_count);
            assert_eq!(
                root.transform.translation.map(f32::to_bits),
                position.map(f32::to_bits)
            );
            assert!(
                descriptor
                    .dimensions_meters
                    .into_iter()
                    .all(|size| size.is_finite() && size > 0.0)
            );
        }
    }

    #[test]
    fn existing_customized_proxy_resource_is_preserved() {
        let mut original = SceneDocument::new();
        let custom =
            AssetDocument::Material(MaterialDocument::physical([1.0, 0.0, 0.0, 1.0], 0.2, 0.0));
        original
            .assets
            .insert("previs-proxy-grey-v1".into(), custom.clone());
        let (candidate, root_id) = add_proxy(&original, ProxyKind::Desk, [0.0; 3]).unwrap();
        assert_eq!(candidate.assets["previs-proxy-grey-v1"], custom);
        let root = candidate
            .nodes
            .iter()
            .find(|node| node.id == root_id)
            .unwrap();
        for child in &root.children {
            let mesh = candidate
                .nodes
                .iter()
                .find(|node| &node.id == child)
                .unwrap()
                .mesh
                .as_ref()
                .unwrap();
            assert_ne!(mesh.material, "previs-proxy-grey-v1");
        }
    }
}
