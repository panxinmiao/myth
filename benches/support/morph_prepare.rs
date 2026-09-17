use myth_resources::mesh::MAX_MORPH_TARGETS;
use myth_resources::uniforms::MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH;
use myth_resources::{GeometryHandle, MaterialHandle, Mesh};
use slotmap::KeyData;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphPrepareCase {
    SteadySameIndices1,
    SteadySameIndices32,
    SteadySameIndices128,
    DisjointIndices32,
    PreviousOnly1,
    SteadyTop128Of256,
    IndependentTop128Of256,
}

pub const MORPH_PREPARE_CASES: [MorphPrepareCase; 7] = [
    MorphPrepareCase::SteadySameIndices1,
    MorphPrepareCase::SteadySameIndices32,
    MorphPrepareCase::SteadySameIndices128,
    MorphPrepareCase::DisjointIndices32,
    MorphPrepareCase::PreviousOnly1,
    MorphPrepareCase::SteadyTop128Of256,
    MorphPrepareCase::IndependentTop128Of256,
];

impl MorphPrepareCase {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SteadySameIndices1 | Self::SteadySameIndices32 | Self::SteadySameIndices128 => {
                "steady_same_indices"
            }
            Self::DisjointIndices32 => "disjoint_indices",
            Self::PreviousOnly1 => "previous_only",
            Self::SteadyTop128Of256 => "steady_same_top128",
            Self::IndependentTop128Of256 => "independent_top128",
        }
    }

    #[must_use]
    pub const fn parameter(self) -> &'static str {
        match self {
            Self::SteadySameIndices1 => "active_1",
            Self::SteadySameIndices32 => "active_32",
            Self::SteadySameIndices128 => "active_128",
            Self::DisjointIndices32 => "active_32_each_of_64",
            Self::PreviousOnly1 => "active_0_previous_1",
            Self::SteadyTop128Of256 | Self::IndependentTop128Of256 => "top128_each_of_256",
        }
    }

    #[must_use]
    pub const fn source_target_count(self) -> usize {
        match self {
            Self::SteadySameIndices1 | Self::PreviousOnly1 => 1,
            Self::SteadySameIndices32 => 32,
            Self::SteadySameIndices128 => 128,
            Self::DisjointIndices32 => 64,
            Self::SteadyTop128Of256 | Self::IndependentTop128Of256 => 256,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MorphPrepareObservation {
    pub current_count: u32,
    pub previous_count: u32,
    pub flags: u32,
    pub first_current_index: u32,
    pub first_previous_index: u32,
}

pub struct MorphPrepareFixture {
    case: MorphPrepareCase,
    mesh: Mesh,
}

impl MorphPrepareFixture {
    #[must_use]
    pub fn new(case: MorphPrepareCase) -> Self {
        let target_count = case.source_target_count();
        let mut mesh = morph_mesh(target_count);
        let (previous, current) = weights_for_case(case);

        // Publish one prior state so the fixture's previous influences model
        // the last submitted frame. The next setter authors the candidate
        // current state without advancing temporal history.
        mesh.set_morph_target_influences(&previous);
        mesh.update_morph_uniforms();
        mesh.set_morph_target_influences(&current);

        // The explicit legacy update above materialized its lazy CpuBuffer.
        // Execute packing once so every remaining one-time path is also
        // outside the Criterion timer and allocation counter.
        mesh.prepare_morph_uniforms();
        let fixture = Self { case, mesh };
        fixture.validate();
        fixture
    }

    #[inline]
    pub fn prepare(&self) {
        self.mesh.prepare_morph_uniforms();
    }

    #[must_use]
    pub fn observation(&self) -> MorphPrepareObservation {
        let uniforms = self.mesh.morph_uniforms();
        MorphPrepareObservation {
            current_count: uniforms.count,
            previous_count: uniforms.prev_count,
            flags: uniforms.flags,
            first_current_index: uniforms.indices[0].x,
            first_previous_index: uniforms.prev_indices[0].x,
        }
    }

    pub fn validate(&self) {
        let observation = self.observation();
        match self.case {
            MorphPrepareCase::SteadySameIndices1 => {
                assert_eq!(observation.current_count, 1);
                assert_eq!(observation.previous_count, 1);
                assert_indices_match(observation);
            }
            MorphPrepareCase::SteadySameIndices32 => {
                assert_eq!(observation.current_count, 32);
                assert_eq!(observation.previous_count, 32);
                assert_indices_match(observation);
            }
            MorphPrepareCase::SteadySameIndices128 => {
                assert_eq!(observation.current_count, 128);
                assert_eq!(observation.previous_count, 128);
                assert_indices_match(observation);
            }
            MorphPrepareCase::DisjointIndices32 => {
                assert_eq!(observation.current_count, 32);
                assert_eq!(observation.previous_count, 32);
                assert_eq!(observation.first_current_index, 32);
                assert_eq!(observation.first_previous_index, 0);
                assert_indices_do_not_match(observation);
            }
            MorphPrepareCase::PreviousOnly1 => {
                assert_eq!(observation.current_count, 0);
                assert_eq!(observation.previous_count, 1);
                assert_eq!(observation.first_previous_index, 0);
                assert_indices_do_not_match(observation);
            }
            MorphPrepareCase::SteadyTop128Of256 => {
                assert_eq!(observation.current_count, MAX_MORPH_TARGETS as u32);
                assert_eq!(observation.previous_count, MAX_MORPH_TARGETS as u32);
                assert_eq!(observation.first_current_index, 255);
                assert_eq!(observation.first_previous_index, 255);
                assert_indices_match(observation);
            }
            MorphPrepareCase::IndependentTop128Of256 => {
                assert_eq!(observation.current_count, MAX_MORPH_TARGETS as u32);
                assert_eq!(observation.previous_count, MAX_MORPH_TARGETS as u32);
                assert_eq!(observation.first_current_index, 0);
                assert_eq!(observation.first_previous_index, 255);
                assert_indices_do_not_match(observation);
            }
        }
    }
}

#[must_use]
pub fn rigid_mesh() -> Mesh {
    let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
    let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
    Mesh::new(geometry, material)
}

fn morph_mesh(target_count: usize) -> Mesh {
    let mut mesh = rigid_mesh();
    mesh.init_morph_targets(
        u32::try_from(target_count).expect("morph benchmark target count exceeds u32"),
        17,
    );
    mesh
}

fn weights_for_case(case: MorphPrepareCase) -> (Vec<f32>, Vec<f32>) {
    let target_count = case.source_target_count();
    let mut previous = vec![0.0; target_count];
    let mut current = vec![0.0; target_count];

    match case {
        MorphPrepareCase::SteadySameIndices1
        | MorphPrepareCase::SteadySameIndices32
        | MorphPrepareCase::SteadySameIndices128 => {
            for index in 0..target_count {
                let weight = (target_count - index) as f32;
                previous[index] = weight;
                current[index] = weight * 0.5;
            }
        }
        MorphPrepareCase::DisjointIndices32 => {
            for index in 0..32 {
                previous[index] = (32 - index) as f32;
                current[index + 32] = (32 - index) as f32;
            }
        }
        MorphPrepareCase::PreviousOnly1 => {
            previous[0] = 1.0;
        }
        MorphPrepareCase::SteadyTop128Of256 => {
            for index in 0..target_count {
                let weight = (index + 1) as f32;
                previous[index] = weight;
                current[index] = weight * 0.5;
            }
        }
        MorphPrepareCase::IndependentTop128Of256 => {
            for index in 0..target_count {
                previous[index] = (index + 1) as f32;
                current[index] = (target_count - index) as f32;
            }
        }
    }

    (previous, current)
}

fn assert_indices_match(observation: MorphPrepareObservation) {
    assert_ne!(
        observation.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
        0
    );
    assert_eq!(
        observation.first_current_index,
        observation.first_previous_index
    );
}

fn assert_indices_do_not_match(observation: MorphPrepareObservation) {
    assert_eq!(
        observation.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
        0
    );
}
