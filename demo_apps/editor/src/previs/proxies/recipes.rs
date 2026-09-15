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
// See ../../../third_party/blockout/{NOTICE,LICENSE,README.md} for provenance.

use super::Part;

// Blockout person.man proportions: 1.78 m, leg ratio 0.47, head diameter
// ratio 0.13 and 0.34 m torso width. Our static body replaces capsules/joints
// with boxes and places the head at exactly 1.78 m to provide a scale reference.
pub(super) fn person() -> Vec<Part> {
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
pub(super) fn door() -> Vec<Part> {
    vec![
        Part::block("Left frame", [-0.45, 1.05, 0.0], [0.1, 2.1, 0.15]),
        Part::block("Right frame", [0.45, 1.05, 0.0], [0.1, 2.1, 0.15]),
        Part::block("Top frame", [0.0, 2.04, 0.0], [1.0, 0.12, 0.15]),
        Part::block("Door panel", [0.0, 1.0, 0.0], [0.8, 2.0, 0.06]),
        Part::ball("Door knob", [0.3, 1.0, 0.05], 0.08),
    ]
}

// Blockout furniture.desk + tableTop, builders.ts L959-L973/L1576-L1580.
pub(super) fn desk() -> Vec<Part> {
    vec![
        Part::block("Desk top", [0.0, 0.725, 0.0], [1.4, 0.05, 0.7]),
        Part::block("Back panel", [0.0, 0.45, 0.32], [1.3, 0.5, 0.04]),
        Part::block("Left panel", [-0.67, 0.36, 0.0], [0.05, 0.72, 0.7]),
        Part::block("Right panel", [0.67, 0.36, 0.0], [0.05, 0.72, 0.7]),
    ]
}

// Blockout furniture.chair + buildSimpleChair, builders.ts L1598-L1618.
pub(super) fn chair() -> Vec<Part> {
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

pub(super) fn person_child() -> Vec<Part> {
    let mut parts = person();
    let ratio = 1.2 / 1.78;
    for part in &mut parts {
        part.position = part.position.map(|value| value * ratio);
        part.size = part.size.map(|value| value * ratio);
    }
    parts
}

pub(super) fn doorway() -> Vec<Part> {
    door().into_iter().take(3).collect()
}

// furniture.window dimensions; replace the opaque slab by editable, empty
// frame members. No implied glass, transparency or wall-cutting behavior.
pub(super) fn window() -> Vec<Part> {
    vec![
        Part::block("Left frame", [-0.55, 0.7, 0.0], [0.1, 1.4, 0.12]),
        Part::block("Right frame", [0.55, 0.7, 0.0], [0.1, 1.4, 0.12]),
        Part::block("Bottom frame", [0.0, 0.05, 0.0], [1.0, 0.1, 0.12]),
        Part::block("Top frame", [0.0, 1.35, 0.0], [1.0, 0.1, 0.12]),
        Part::block("Vertical mullion", [0.0, 0.7, 0.0], [0.05, 1.2, 0.08]),
        Part::block("Horizontal mullion", [0.0, 0.7, 0.0], [1.0, 0.05, 0.08]),
    ]
}

// prim.wall / prim.stairs. Center the stair footprint around the anchor.
pub(super) fn wall() -> Vec<Part> {
    vec![Part::block("Wall", [0.0, 1.35, 0.0], [3.0, 2.7, 0.15])]
}

pub(super) fn stairs() -> Vec<Part> {
    ["Step 1", "Step 2", "Step 3", "Step 4", "Step 5"]
        .into_iter()
        .zip(0_u16..5)
        .map(|(name, index)| {
            let height = 0.4 * f32::from(index + 1);
            Part::block(
                name,
                [0.0, height * 0.5, 0.8 - f32::from(index) * 0.4],
                [1.2, height, 0.4],
            )
        })
        .collect()
}

// furniture.officeChair: retain seat/back proportions; replace the articulated
// five-star cylinder base by an editable static cross and spherical casters.
pub(super) fn office_chair() -> Vec<Part> {
    vec![
        Part::block("Seat", [0.0, 0.65, 0.0], [0.46, 0.1, 0.46]),
        Part::block("Backrest", [0.0, 0.95, 0.2], [0.44, 0.55, 0.08]),
        Part::block("Column", [0.0, 0.335, 0.0], [0.06, 0.57, 0.06]),
        Part::block("Left-right base", [0.0, 0.08, 0.0], [0.56, 0.04, 0.05]),
        Part::block("Front-back base", [0.0, 0.08, 0.0], [0.05, 0.04, 0.56]),
        Part::ball("Left caster", [-0.28, 0.04, 0.0], 0.08),
        Part::ball("Right caster", [0.28, 0.04, 0.0], 0.08),
        Part::ball("Front caster", [0.0, 0.04, -0.28], 0.08),
        Part::ball("Back caster", [0.0, 0.04, 0.28], 0.08),
    ]
}

pub(super) fn dining_table() -> Vec<Part> {
    table(1.8, 0.9, 0.76, 0.05)
}

pub(super) fn side_table() -> Vec<Part> {
    table(0.5, 0.5, 0.55, 0.04)
}

// furniture.diningTable/sideTable + tableTop/tableLegs. Join the legs to the
// underside for both top thicknesses (upstream assumed 0.05 m for every table).
fn table(width: f32, depth: f32, height: f32, thickness: f32) -> Vec<Part> {
    let mut parts = vec![Part::block(
        "Table top",
        [0.0, height - thickness * 0.5, 0.0],
        [width, thickness, depth],
    )];
    let x = width * 0.5 - 0.08;
    let z = depth * 0.5 - 0.08;
    let leg = height - thickness;
    for (name, x, z) in [
        ("Front left leg", -x, -z),
        ("Front right leg", x, -z),
        ("Back left leg", -x, z),
        ("Back right leg", x, z),
    ] {
        parts.push(Part::block(name, [x, leg * 0.5, z], [0.06, leg, 0.06]));
    }
    parts
}

pub(super) fn couch() -> Vec<Part> {
    vec![
        Part::block("Base", [0.0, 0.2, 0.0], [2.2, 0.4, 0.9]),
        Part::block("Backrest", [0.0, 0.55, 0.35], [2.2, 0.5, 0.2]),
        Part::block("Seat cushion", [0.0, 0.47, -0.05], [2.0, 0.15, 0.7]),
        Part::block("Left arm", [-1.0, 0.45, 0.0], [0.2, 0.5, 0.9]),
        Part::block("Right arm", [1.0, 0.45, 0.0], [0.2, 0.5, 0.9]),
    ]
}

pub(super) fn bed() -> Vec<Part> {
    vec![
        Part::block("Frame", [0.0, 0.175, 0.0], [1.6, 0.35, 2.0]),
        Part::block("Mattress", [0.0, 0.45, 0.0], [1.5, 0.2, 1.9]),
        Part::block("Pillow", [0.0, 0.6, -0.7], [1.3, 0.12, 0.4]),
    ]
}

pub(super) fn shelf() -> Vec<Part> {
    let mut parts = vec![
        Part::block("Left side", [-0.45, 0.95, 0.0], [0.05, 1.9, 0.5]),
        Part::block("Right side", [0.45, 0.95, 0.0], [0.05, 1.9, 0.5]),
    ];
    for (name, index) in ["Shelf 1", "Shelf 2", "Shelf 3", "Shelf 4", "Shelf 5"]
        .into_iter()
        .zip(0_u16..5)
    {
        // Fit the top shelf inside the nominal 1.90 m side panels.
        parts.push(Part::block(
            name,
            [0.0, 0.1 + f32::from(index) * 0.44, 0.0],
            [0.9, 0.04, 0.5],
        ));
    }
    parts
}

pub(super) fn filing_cabinet() -> Vec<Part> {
    let mut parts = vec![Part::block(
        "Cabinet body",
        [0.0, 0.65, 0.0],
        [0.45, 1.3, 0.6],
    )];
    for (index, (drawer, handle)) in (0_u16..3).zip([
        ("Lower drawer outline", "Lower drawer handle"),
        ("Middle drawer outline", "Middle drawer handle"),
        ("Upper drawer outline", "Upper drawer handle"),
    ]) {
        let offset = f32::from(index) * 0.42;
        parts.push(Part::block(
            drawer,
            [0.0, 0.35 + offset, -0.31],
            [0.42, 0.02, 0.02],
        ));
        parts.push(Part::block(
            handle,
            [0.0, 0.43 + offset, -0.32],
            [0.14, 0.03, 0.04],
        ));
    }
    parts
}

pub(super) fn whiteboard() -> Vec<Part> {
    vec![
        Part::block("Left stand", [-0.7, 0.9, 0.0], [0.05, 1.8, 0.05]),
        Part::block("Right stand", [0.7, 0.9, 0.0], [0.05, 1.8, 0.05]),
        Part::block("Board", [0.0, 1.2, -0.03], [1.6, 1.0, 0.05]),
        Part::block("Frame", [0.0, 1.2, 0.0], [1.7, 1.1, 0.03]),
    ]
}

pub(super) fn monitor() -> Vec<Part> {
    vec![
        Part::block("Base", [0.0, 0.01, 0.0], [0.2, 0.02, 0.15]),
        Part::block("Stand", [0.0, 0.12, 0.0], [0.04, 0.2, 0.04]),
        Part::block("Screen", [0.0, 0.4, 0.0], [0.6, 0.36, 0.03]),
    ]
}

// prop.laptop: upright, ground-safe lid; center the footprint and face -Z.
// There is no hinge behavior or powered display implied by the geometry.
pub(super) fn laptop() -> Vec<Part> {
    vec![
        Part::block("Base", [0.0, 0.01, 0.0], [0.34, 0.02, 0.24]),
        Part::block("Keyboard", [0.0, 0.0225, -0.01], [0.3, 0.005, 0.18]),
        Part::block("Lid", [0.0, 0.14, 0.11], [0.34, 0.24, 0.015]),
        Part::block("Screen", [0.0, 0.14, 0.1], [0.3, 0.2, 0.005]),
    ]
}

pub(super) fn book() -> Vec<Part> {
    vec![
        Part::block("Cover", [0.0, 0.11, 0.0], [0.16, 0.22, 0.04]),
        Part::block("Pages", [0.005, 0.11, 0.0], [0.15, 0.2, 0.03]),
    ]
}

pub(super) fn crate_box() -> Vec<Part> {
    let mut parts = vec![Part::block("Body", [0.0, 0.41, 0.0], [0.8, 0.8, 0.8])];
    for (name, x, z) in [
        ("Front left corner", -0.38, -0.38),
        ("Front right corner", 0.38, -0.38),
        ("Back left corner", -0.38, 0.38),
        ("Back right corner", 0.38, 0.38),
    ] {
        // Raise the upstream composition 0.01 m so its corner slats rest at y=0.
        parts.push(Part::block(name, [x, 0.41, z], [0.06, 0.82, 0.06]));
    }
    parts
}

pub(super) fn bench() -> Vec<Part> {
    vec![
        Part::block("Seat", [0.0, 0.45, 0.0], [1.6, 0.06, 0.42]),
        Part::block("Backrest", [0.0, 0.65, 0.2], [1.6, 0.35, 0.06]),
        Part::block("Left support", [-0.7, 0.225, 0.0], [0.08, 0.45, 0.4]),
        Part::block("Right support", [0.7, 0.225, 0.0], [0.08, 0.45, 0.4]),
    ]
}

// furniture.lamp: box silhouettes replace the cylinder/conical geometry.
pub(super) fn floor_lamp() -> Vec<Part> {
    vec![
        Part::block("Base", [0.0, 0.025, 0.0], [0.4, 0.05, 0.4]),
        Part::block("Pole", [0.0, 0.7, 0.0], [0.04, 1.4, 0.04]),
        Part::block("Shade", [0.0, 1.5, 0.0], [0.44, 0.3, 0.44]),
    ]
}

pub(super) fn refrigerator() -> Vec<Part> {
    vec![
        Part::block("Body", [0.0, 0.9, 0.0], [0.7, 1.8, 0.7]),
        Part::block("Door split", [0.0, 1.15, -0.35], [0.72, 0.02, 0.02]),
        Part::block("Lower handle", [0.28, 0.6, -0.37], [0.04, 0.35, 0.06]),
        Part::block("Upper handle", [0.28, 1.5, -0.37], [0.04, 0.35, 0.06]),
    ]
}
