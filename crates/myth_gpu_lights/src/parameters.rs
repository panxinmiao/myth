use myth::scene_io::Result;
use serde::{Deserialize, Serialize};

pub const MAX_LIGHTS: u32 = 2048;
pub(crate) const DURATION: f32 = 12.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pattern {
    #[default]
    Grid,
    Volume,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Palette {
    Warm,
    #[default]
    Cool,
    Custom,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub pattern: Pattern,
    pub palette: Palette,
    /// Linear RGB endpoints, used by the Custom palette.
    pub color_start: [f32; 3],
    pub color_end: [f32; 3],
    pub count: u32,
    pub extent: [f32; 3],
    pub time: f32,
    pub speed: f32,
    pub paused: bool,
    /// Motion amplitude as a fraction of the field dimensions, from 0 to 1.
    pub motion: f32,
    pub intensity: f32,
    pub range: f32,
    pub emitter_size: f32,
    pub local_lights: bool,
    pub show_emitters: bool,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            pattern: Pattern::Grid,
            palette: Palette::Cool,
            color_start: [0.04, 0.3, 1.0],
            color_end: [0.02, 1.0, 0.5],
            count: 64,
            extent: [6.0, 3.0, 6.0],
            time: 0.0,
            speed: 1.0,
            paused: false,
            motion: 0.15,
            intensity: 0.5,
            range: 2.0,
            emitter_size: 0.035,
            local_lights: true,
            show_emitters: true,
        }
    }
}

impl Parameters {
    pub(crate) fn bounds(&self) -> myth::resources::BoundingBox {
        let half = myth::prelude::Vec3::from_array(self.extent) * (0.5 + 0.25 * self.motion)
            + myth::prelude::Vec3::splat(self.emitter_size);
        myth::resources::BoundingBox {
            min: -half,
            max: half,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_LIGHTS).contains(&self.count)
            || !valid(self.time, 0.0, DURATION)
            || self.time >= DURATION
            || !valid(self.speed, -100.0, 100.0)
            || !self.extent.iter().all(|&value| valid(value, 0.001, 1000.0))
            || !valid(self.motion, 0.0, 1.0)
            || !valid(self.intensity, 0.0, 1000.0)
            || !valid(self.range, 0.001, 1000.0)
            || !valid(self.emitter_size, 0.001, 1.0)
            || !self
                .color_start
                .iter()
                .chain(&self.color_end)
                .all(|&v| valid(v, 0.0, 1.0))
        {
            return Err(crate::invalid(
                "GPU field requires 1..2048 lights; time [0, 12), speed -100..100; dimensions/range 0.001..1000; motion/colors 0..1; intensity 0..1000; emitter size 0.001..1",
            ));
        }
        Ok(())
    }

    pub(crate) fn uniforms(&self) -> Uniforms {
        let (start, end) = match self.palette {
            Palette::Warm => ([1.0, 0.08, 0.015], [1.0, 0.7, 0.15]),
            Palette::Cool => ([0.04, 0.3, 1.0], [0.02, 1.0, 0.5]),
            Palette::Custom => (self.color_start, self.color_end),
        };
        Uniforms {
            controls: [
                self.time,
                self.count as f32,
                match self.pattern {
                    Pattern::Grid => 0.0,
                    Pattern::Volume => 1.0,
                },
                self.motion,
            ],
            dimensions: [self.extent[0], self.extent[1], self.extent[2], 0.0],
            illumination: [
                self.intensity,
                self.range,
                self.emitter_size,
                if self.show_emitters { 1.0 } else { 0.0 },
            ],
            color_start: [start[0], start[1], start[2], 0.0],
            color_end: [end[0], end[1], end[2], 0.0],
        }
    }
}

fn valid(value: f32, min: f32, max: f32) -> bool {
    value.is_finite() && (min..=max).contains(&value)
}

/// Identical layout for the custom material and the compute producer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable)]
#[serde(deny_unknown_fields)]
pub(crate) struct Uniforms {
    pub controls: [f32; 4],
    pub dimensions: [f32; 4],
    pub illumination: [f32; 4],
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
}

impl Uniforms {
    #[allow(
        clippy::float_cmp,
        reason = "Shader flags and array counts have exact discrete values"
    )]
    pub fn validate(&self) -> Result<()> {
        let [time, count, pattern, motion] = self.controls;
        let [intensity, range, emitter_size, visible] = self.illumination;
        if !valid(count, 1.0, MAX_LIGHTS as f32)
            || count.fract() != 0.0
            || (pattern != 0.0 && pattern != 1.0)
            || (visible != 0.0 && visible != 1.0)
            || self.dimensions[3] != 0.0
            || self.color_start[3] != 0.0
            || self.color_end[3] != 0.0
        {
            return Err(crate::invalid(
                "GPU emitter has invalid count, pattern, visibility or reserved uniforms",
            ));
        }
        Parameters {
            time,
            count: count as u32,
            motion,
            intensity,
            range,
            emitter_size,
            extent: self.dimensions[..3].try_into().expect("three dimensions"),
            color_start: self.color_start[..3].try_into().expect("three colors"),
            color_end: self.color_end[..3].try_into().expect("three colors"),
            ..Parameters::default()
        }
        .validate()
    }
}
