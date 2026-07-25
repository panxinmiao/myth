use std::error::Error;
use std::fmt;

use glam::Vec3;
use myth_resources::GaussianCloudHandle;

/// Scene-wide controls for transferring standard mesh lighting onto the
/// Gaussian layer.
///
/// A scene marks one or more mesh nodes as [`GaussianRelightingProxy`]. When
/// enabled, the renderer lights those opaque meshes into a screen-aligned HDR
/// texture and modulates the resolved Gaussian layer with it. The proxy mesh
/// is expected to use a neutral 0.5-gray diffuse material; the default
/// brightness of two compensates that albedo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianRelightingSettings {
    enabled: bool,
    blend: f32,
    brightness: f32,
    background: f32,
    texture_scale: f32,
}

impl GaussianRelightingSettings {
    pub const MIN_TEXTURE_SCALE: f32 = 0.1;
    pub const MAX_TEXTURE_SCALE: f32 = 1.0;
    pub const MAX_MULTIPLIER: f32 = 5.0;

    #[inline]
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Whether relighting can contribute to the current frame.
    ///
    /// A zero blend is treated exactly like a disabled effect so the renderer
    /// can omit proxy shadows, the offscreen pass, and its composite variant.
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled && self.blend > 0.0
    }

    #[inline]
    pub const fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[inline]
    #[must_use]
    pub const fn blend(&self) -> f32 {
        self.blend
    }

    pub fn set_blend(&mut self, blend: f32) -> Result<(), GaussianRelightingError> {
        validate_relighting_range("blend", blend, 0.0, 1.0)?;
        self.blend = blend;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn brightness(&self) -> f32 {
        self.brightness
    }

    pub fn set_brightness(&mut self, brightness: f32) -> Result<(), GaussianRelightingError> {
        validate_relighting_range("brightness", brightness, 0.0, Self::MAX_MULTIPLIER)?;
        self.brightness = brightness;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn background(&self) -> f32 {
        self.background
    }

    pub fn set_background(&mut self, background: f32) -> Result<(), GaussianRelightingError> {
        validate_relighting_range("background", background, 0.0, Self::MAX_MULTIPLIER)?;
        self.background = background;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn texture_scale(&self) -> f32 {
        self.texture_scale
    }

    pub fn set_texture_scale(&mut self, texture_scale: f32) -> Result<(), GaussianRelightingError> {
        validate_relighting_range(
            "texture_scale",
            texture_scale,
            Self::MIN_TEXTURE_SCALE,
            Self::MAX_TEXTURE_SCALE,
        )?;
        self.texture_scale = texture_scale;
        Ok(())
    }
}

impl Default for GaussianRelightingSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            blend: 1.0,
            brightness: 2.0,
            background: 1.0,
            texture_scale: 1.0,
        }
    }
}

/// Marks an opaque mesh node as input to the Gaussian relighting proxy pass.
///
/// Proxy nodes are hidden from the normal scene pass by default. Set
/// `visible_in_main` only when the same mesh is intentionally part of the
/// visible polygonal scene as well as the relighting approximation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GaussianRelightingProxy {
    visible_in_main: bool,
}

impl GaussianRelightingProxy {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            visible_in_main: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn visible_in_main(&self) -> bool {
        self.visible_in_main
    }

    #[inline]
    pub const fn set_visible_in_main(&mut self, visible_in_main: bool) {
        self.visible_in_main = visible_in_main;
    }
}

/// Why a Gaussian relighting parameter was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianRelightingError {
    NonFinite(&'static str),
    OutOfRange(&'static str),
}

impl fmt::Display for GaussianRelightingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(parameter) => {
                write!(formatter, "Gaussian relighting {parameter} must be finite")
            }
            Self::OutOfRange(parameter) => write!(
                formatter,
                "Gaussian relighting {parameter} is outside its supported range"
            ),
        }
    }
}

impl Error for GaussianRelightingError {}

fn validate_relighting_range(
    parameter: &'static str,
    value: f32,
    minimum: f32,
    maximum: f32,
) -> Result<(), GaussianRelightingError> {
    if !value.is_finite() {
        Err(GaussianRelightingError::NonFinite(parameter))
    } else if !(minimum..=maximum).contains(&value) {
        Err(GaussianRelightingError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

/// A Gaussian cloud together with its per-scene-instance presentation state.
///
/// Presentation belongs to the scene instance rather than the asset: the same
/// cloud may therefore be revealed independently by multiple nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianInstance {
    pub cloud: GaussianCloudHandle,
    pub presentation: GaussianPresentation,
    pub lod_constraint: GaussianLodConstraint,
}

impl GaussianInstance {
    #[inline]
    #[must_use]
    pub const fn new(cloud: GaussianCloudHandle) -> Self {
        Self {
            cloud,
            presentation: GaussianPresentation {
                reveal: GaussianReveal::None,
            },
            lod_constraint: GaussianLodConstraint::Adaptive,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_presentation(
        cloud: GaussianCloudHandle,
        presentation: GaussianPresentation,
    ) -> Self {
        Self {
            cloud,
            presentation,
            lod_constraint: GaussianLodConstraint::Adaptive,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_lod_constraint(
        cloud: GaussianCloudHandle,
        presentation: GaussianPresentation,
        lod_constraint: GaussianLodConstraint,
    ) -> Self {
        Self {
            cloud,
            presentation,
            lod_constraint,
        }
    }
}

impl From<GaussianCloudHandle> for GaussianInstance {
    #[inline]
    fn from(cloud: GaussianCloudHandle) -> Self {
        Self::new(cloud)
    }
}

/// Per-instance constraint applied to streamed Gaussian LOD selection.
///
/// Non-streamed assets ignore this setting. `CoarsestOnly` is useful while an
/// application prepares a coarse first frame before releasing adaptive LOD.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GaussianLodConstraint {
    #[default]
    Adaptive,
    CoarsestOnly,
}

/// Optional presentation effects applied to one Gaussian scene instance.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct GaussianPresentation {
    pub reveal: GaussianReveal,
}

impl GaussianPresentation {
    #[inline]
    #[must_use]
    pub const fn new(reveal: GaussianReveal) -> Self {
        Self { reveal }
    }
}

/// A built-in Gaussian reveal effect.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum GaussianReveal {
    #[default]
    None,
    Radial(GaussianRadialReveal),
    Grid(GaussianGridReveal),
}

/// Why a radial reveal parameter was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianRadialRevealError {
    NonFinite(&'static str),
    OutOfRange(&'static str),
}

impl fmt::Display for GaussianRadialRevealError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(parameter) => {
                write!(
                    formatter,
                    "Gaussian radial reveal {parameter} must be finite"
                )
            }
            Self::OutOfRange(parameter) => write!(
                formatter,
                "Gaussian radial reveal {parameter} is outside its supported range"
            ),
        }
    }
}

impl Error for GaussianRadialRevealError {}

/// Parameters for a radial Gaussian reveal in canonical Myth Gaussian
/// render-local space.
///
/// The renderer consumes an explicit [`Self::progress`] rather than owning a
/// clock. Applications remain responsible for animation and playback policy.
/// All values are finite by construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianRadialReveal {
    center: Vec3,
    progress: f32,
    end_radius: f32,
    band_width: f32,
    lift_height: f32,
    dot_scale: f32,
    oscillation: f32,
    tint: Vec3,
    tint_strength: f32,
}

impl GaussianRadialReveal {
    pub const DEFAULT_BAND_WIDTH: f32 = 1.0;
    pub const DEFAULT_LIFT_HEIGHT: f32 = 0.25;
    pub const DEFAULT_DOT_SCALE: f32 = 0.03;
    pub const DEFAULT_OSCILLATION: f32 = 0.1;

    /// Creates a reveal at its hidden starting state with conservative visual
    /// defaults. `end_radius` must be strictly positive.
    pub fn new(center: Vec3, end_radius: f32) -> Result<Self, GaussianRadialRevealError> {
        validate_vec3_finite("center", center)?;
        validate_positive("end_radius", end_radius)?;
        Ok(Self {
            center,
            progress: 0.0,
            end_radius,
            band_width: Self::DEFAULT_BAND_WIDTH,
            lift_height: Self::DEFAULT_LIFT_HEIGHT,
            dot_scale: Self::DEFAULT_DOT_SCALE,
            oscillation: Self::DEFAULT_OSCILLATION,
            tint: Vec3::ONE,
            tint_strength: 0.0,
        })
    }

    #[inline]
    #[must_use]
    pub const fn center(&self) -> Vec3 {
        self.center
    }

    #[inline]
    pub fn set_center(&mut self, center: Vec3) -> Result<(), GaussianRadialRevealError> {
        validate_vec3_finite("center", center)?;
        self.center = center;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn progress(&self) -> f32 {
        self.progress
    }

    #[inline]
    pub fn set_progress(&mut self, progress: f32) -> Result<(), GaussianRadialRevealError> {
        validate_unit("progress", progress)?;
        self.progress = progress;
        Ok(())
    }

    /// Current radial wave radius derived from progress.
    #[inline]
    #[must_use]
    pub fn radius(&self) -> f32 {
        self.progress * self.end_radius
    }

    #[inline]
    #[must_use]
    pub const fn end_radius(&self) -> f32 {
        self.end_radius
    }

    #[inline]
    pub fn set_end_radius(&mut self, end_radius: f32) -> Result<(), GaussianRadialRevealError> {
        validate_positive("end_radius", end_radius)?;
        self.end_radius = end_radius;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn band_width(&self) -> f32 {
        self.band_width
    }

    #[inline]
    pub fn set_band_width(&mut self, band_width: f32) -> Result<(), GaussianRadialRevealError> {
        validate_positive("band_width", band_width)?;
        self.band_width = band_width;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn lift_height(&self) -> f32 {
        self.lift_height
    }

    #[inline]
    pub fn set_lift_height(&mut self, lift_height: f32) -> Result<(), GaussianRadialRevealError> {
        validate_non_negative("lift_height", lift_height)?;
        self.lift_height = lift_height;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn dot_scale(&self) -> f32 {
        self.dot_scale
    }

    #[inline]
    pub fn set_dot_scale(&mut self, dot_scale: f32) -> Result<(), GaussianRadialRevealError> {
        validate_unit("dot_scale", dot_scale)?;
        self.dot_scale = dot_scale;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn oscillation(&self) -> f32 {
        self.oscillation
    }

    #[inline]
    pub fn set_oscillation(&mut self, oscillation: f32) -> Result<(), GaussianRadialRevealError> {
        validate_non_negative("oscillation", oscillation)?;
        self.oscillation = oscillation;
        Ok(())
    }

    /// Scene-linear tint. HDR values above one are supported.
    #[inline]
    #[must_use]
    pub const fn tint(&self) -> Vec3 {
        self.tint
    }

    #[inline]
    pub fn set_tint(&mut self, tint: Vec3) -> Result<(), GaussianRadialRevealError> {
        validate_vec3_finite("tint", tint)?;
        if tint.min_element() < 0.0 {
            return Err(GaussianRadialRevealError::OutOfRange("tint"));
        }
        self.tint = tint;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn tint_strength(&self) -> f32 {
        self.tint_strength
    }

    #[inline]
    pub fn set_tint_strength(
        &mut self,
        tint_strength: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_unit("tint_strength", tint_strength)?;
        self.tint_strength = tint_strength;
        Ok(())
    }
}

/// Why a grid reveal parameter was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianGridRevealError {
    NonFinite(&'static str),
    OutOfRange(&'static str),
}

impl fmt::Display for GaussianGridRevealError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(parameter) => {
                write!(formatter, "Gaussian grid reveal {parameter} must be finite")
            }
            Self::OutOfRange(parameter) => write!(
                formatter,
                "Gaussian grid reveal {parameter} is outside its supported range"
            ),
        }
    }
}

impl Error for GaussianGridRevealError {}

/// Parameters for a deterministic grid-eruption reveal in canonical Myth
/// Gaussian render-local space.
///
/// Splats are grouped into a three-dimensional grid, then each block erupts
/// from [`Self::center`] after a distance-based delay. During flight splats
/// become small spherical dots, then morph back to their source covariance
/// over a fixed 0.3-second landing interval. Applications animate only
/// [`Self::progress`]; the effect clock is derived from the full completion
/// time and therefore remains deterministic across frame rates.
///
/// All values and derived timing are finite by construction. A progress of
/// one restores the unmodified Gaussian presentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianGridReveal {
    center: Vec3,
    progress: f32,
    block_count: u32,
    block_size: f32,
    delay: f32,
    duration: f32,
    dot_size: f32,
    move_tint: Vec3,
    move_tint_intensity: f32,
    land_tint: Vec3,
    land_duration: f32,
    end_radius: f32,
}

impl GaussianGridReveal {
    pub const MIN_BLOCK_COUNT: u32 = 2;
    pub const MAX_BLOCK_COUNT: u32 = 20;
    pub const DEFAULT_BLOCK_COUNT: u32 = 10;
    pub const DEFAULT_BLOCK_SIZE: f32 = 2.0;
    pub const DEFAULT_DELAY: f32 = 0.2;
    pub const DEFAULT_DURATION: f32 = 1.0;
    pub const DEFAULT_DOT_SIZE: f32 = 0.01;
    pub const DEFAULT_MOVE_TINT: Vec3 = Vec3::new(1.0, 0.0, 1.0);
    pub const DEFAULT_MOVE_TINT_INTENSITY: f32 = 0.2;
    pub const DEFAULT_LAND_TINT: Vec3 = Vec3::new(2.0, 2.0, 0.0);
    pub const DEFAULT_LAND_DURATION: f32 = 0.6;
    pub const LANDING_MORPH_DURATION: f32 = 0.3;
    /// Conservative radius containing every grid block whose center can lie
    /// within `end_radius`, expressed as a multiple of block size.
    pub const BLOCK_HALF_DIAGONAL: f32 = 0.866_025_45;

    /// Creates a grid reveal at its hidden starting state. `end_radius` must
    /// be strictly positive.
    pub fn new(center: Vec3, end_radius: f32) -> Result<Self, GaussianGridRevealError> {
        validate_grid_vec3_finite("center", center)?;
        validate_grid_positive("end_radius", end_radius)?;
        validate_grid_swept_radius(end_radius, Self::DEFAULT_BLOCK_SIZE)?;
        validate_grid_completion_time(
            end_radius,
            Self::DEFAULT_DELAY,
            Self::DEFAULT_DURATION,
            Self::DEFAULT_LAND_DURATION,
        )?;
        Ok(Self {
            center,
            progress: 0.0,
            block_count: Self::DEFAULT_BLOCK_COUNT,
            block_size: Self::DEFAULT_BLOCK_SIZE,
            delay: Self::DEFAULT_DELAY,
            duration: Self::DEFAULT_DURATION,
            dot_size: Self::DEFAULT_DOT_SIZE,
            move_tint: Self::DEFAULT_MOVE_TINT,
            move_tint_intensity: Self::DEFAULT_MOVE_TINT_INTENSITY,
            land_tint: Self::DEFAULT_LAND_TINT,
            land_duration: Self::DEFAULT_LAND_DURATION,
            end_radius,
        })
    }

    #[inline]
    #[must_use]
    pub const fn center(&self) -> Vec3 {
        self.center
    }

    #[inline]
    pub fn set_center(&mut self, center: Vec3) -> Result<(), GaussianGridRevealError> {
        validate_grid_vec3_finite("center", center)?;
        self.center = center;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn progress(&self) -> f32 {
        self.progress
    }

    #[inline]
    pub fn set_progress(&mut self, progress: f32) -> Result<(), GaussianGridRevealError> {
        validate_grid_unit("progress", progress)?;
        self.progress = progress;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.block_count
    }

    #[inline]
    pub fn set_block_count(&mut self, block_count: u32) -> Result<(), GaussianGridRevealError> {
        if !(Self::MIN_BLOCK_COUNT..=Self::MAX_BLOCK_COUNT).contains(&block_count) {
            return Err(GaussianGridRevealError::OutOfRange("block_count"));
        }
        self.block_count = block_count;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn block_size(&self) -> f32 {
        self.block_size
    }

    #[inline]
    pub fn set_block_size(&mut self, block_size: f32) -> Result<(), GaussianGridRevealError> {
        validate_grid_positive("block_size", block_size)?;
        validate_grid_swept_radius(self.end_radius, block_size)?;
        self.block_size = block_size;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn delay(&self) -> f32 {
        self.delay
    }

    #[inline]
    pub fn set_delay(&mut self, delay: f32) -> Result<(), GaussianGridRevealError> {
        validate_grid_non_negative("delay", delay)?;
        validate_grid_completion_time(self.end_radius, delay, self.duration, self.land_duration)?;
        self.delay = delay;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn duration(&self) -> f32 {
        self.duration
    }

    #[inline]
    pub fn set_duration(&mut self, duration: f32) -> Result<(), GaussianGridRevealError> {
        validate_grid_positive("duration", duration)?;
        validate_grid_completion_time(self.end_radius, self.delay, duration, self.land_duration)?;
        self.duration = duration;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn dot_size(&self) -> f32 {
        self.dot_size
    }

    #[inline]
    pub fn set_dot_size(&mut self, dot_size: f32) -> Result<(), GaussianGridRevealError> {
        validate_grid_non_negative("dot_size", dot_size)?;
        self.dot_size = dot_size;
        Ok(())
    }

    /// Scene-linear tint blended into splats while their block is moving. HDR
    /// values above one are supported.
    #[inline]
    #[must_use]
    pub const fn move_tint(&self) -> Vec3 {
        self.move_tint
    }

    #[inline]
    pub fn set_move_tint(&mut self, move_tint: Vec3) -> Result<(), GaussianGridRevealError> {
        validate_grid_non_negative_vec3("move_tint", move_tint)?;
        self.move_tint = move_tint;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn move_tint_intensity(&self) -> f32 {
        self.move_tint_intensity
    }

    #[inline]
    pub fn set_move_tint_intensity(
        &mut self,
        move_tint_intensity: f32,
    ) -> Result<(), GaussianGridRevealError> {
        validate_grid_unit("move_tint_intensity", move_tint_intensity)?;
        self.move_tint_intensity = move_tint_intensity;
        Ok(())
    }

    /// Additive scene-linear tint applied as a block lands. HDR values above
    /// one are supported.
    #[inline]
    #[must_use]
    pub const fn land_tint(&self) -> Vec3 {
        self.land_tint
    }

    #[inline]
    pub fn set_land_tint(&mut self, land_tint: Vec3) -> Result<(), GaussianGridRevealError> {
        validate_grid_non_negative_vec3("land_tint", land_tint)?;
        self.land_tint = land_tint;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn land_duration(&self) -> f32 {
        self.land_duration
    }

    #[inline]
    pub fn set_land_duration(&mut self, land_duration: f32) -> Result<(), GaussianGridRevealError> {
        validate_grid_non_negative("land_duration", land_duration)?;
        validate_grid_completion_time(self.end_radius, self.delay, self.duration, land_duration)?;
        self.land_duration = land_duration;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn end_radius(&self) -> f32 {
        self.end_radius
    }

    #[inline]
    pub fn set_end_radius(&mut self, end_radius: f32) -> Result<(), GaussianGridRevealError> {
        validate_grid_positive("end_radius", end_radius)?;
        validate_grid_swept_radius(end_radius, self.block_size)?;
        validate_grid_completion_time(end_radius, self.delay, self.duration, self.land_duration)?;
        self.end_radius = end_radius;
        Ok(())
    }

    /// Time at which the furthest affected block has completed movement,
    /// covariance restoration, and its landing flash.
    #[inline]
    #[must_use]
    pub fn completion_time(&self) -> f32 {
        grid_completion_time(
            self.end_radius,
            self.delay,
            self.duration,
            self.land_duration,
        )
    }

    /// Deterministic effect clock derived from [`Self::progress`].
    #[inline]
    #[must_use]
    pub fn effect_time(&self) -> f32 {
        self.progress * self.completion_time()
    }

    /// Conservative source-space radius containing every splat assigned to an
    /// affected grid block.
    #[inline]
    #[must_use]
    pub fn swept_radius(&self) -> f32 {
        grid_swept_radius(self.end_radius, self.block_size)
    }
}

#[inline]
fn grid_swept_radius(end_radius: f32, block_size: f32) -> f32 {
    end_radius + GaussianGridReveal::BLOCK_HALF_DIAGONAL * block_size
}

#[inline]
fn validate_grid_swept_radius(
    end_radius: f32,
    block_size: f32,
) -> Result<(), GaussianGridRevealError> {
    if grid_swept_radius(end_radius, block_size).is_finite() {
        Ok(())
    } else {
        Err(GaussianGridRevealError::NonFinite("swept_radius"))
    }
}

#[inline]
fn grid_completion_time(end_radius: f32, delay: f32, duration: f32, land_duration: f32) -> f32 {
    end_radius * delay + duration + GaussianGridReveal::LANDING_MORPH_DURATION.max(land_duration)
}

#[inline]
fn validate_grid_completion_time(
    end_radius: f32,
    delay: f32,
    duration: f32,
    land_duration: f32,
) -> Result<(), GaussianGridRevealError> {
    if grid_completion_time(end_radius, delay, duration, land_duration).is_finite() {
        Ok(())
    } else {
        Err(GaussianGridRevealError::NonFinite("completion_time"))
    }
}

#[inline]
fn validate_grid_vec3_finite(
    parameter: &'static str,
    value: Vec3,
) -> Result<(), GaussianGridRevealError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(GaussianGridRevealError::NonFinite(parameter))
    }
}

#[inline]
fn validate_grid_non_negative_vec3(
    parameter: &'static str,
    value: Vec3,
) -> Result<(), GaussianGridRevealError> {
    validate_grid_vec3_finite(parameter, value)?;
    if value.min_element() < 0.0 {
        Err(GaussianGridRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[inline]
fn validate_grid_positive(
    parameter: &'static str,
    value: f32,
) -> Result<(), GaussianGridRevealError> {
    if !value.is_finite() {
        Err(GaussianGridRevealError::NonFinite(parameter))
    } else if value <= 0.0 {
        Err(GaussianGridRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[inline]
fn validate_grid_non_negative(
    parameter: &'static str,
    value: f32,
) -> Result<(), GaussianGridRevealError> {
    if !value.is_finite() {
        Err(GaussianGridRevealError::NonFinite(parameter))
    } else if value < 0.0 {
        Err(GaussianGridRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[inline]
fn validate_grid_unit(parameter: &'static str, value: f32) -> Result<(), GaussianGridRevealError> {
    if !value.is_finite() {
        Err(GaussianGridRevealError::NonFinite(parameter))
    } else if !(0.0..=1.0).contains(&value) {
        Err(GaussianGridRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[inline]
fn validate_vec3_finite(
    parameter: &'static str,
    value: Vec3,
) -> Result<(), GaussianRadialRevealError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(GaussianRadialRevealError::NonFinite(parameter))
    }
}

#[inline]
fn validate_positive(parameter: &'static str, value: f32) -> Result<(), GaussianRadialRevealError> {
    if !value.is_finite() {
        Err(GaussianRadialRevealError::NonFinite(parameter))
    } else if value <= 0.0 {
        Err(GaussianRadialRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[inline]
fn validate_non_negative(
    parameter: &'static str,
    value: f32,
) -> Result<(), GaussianRadialRevealError> {
    if !value.is_finite() {
        Err(GaussianRadialRevealError::NonFinite(parameter))
    } else if value < 0.0 {
        Err(GaussianRadialRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[inline]
fn validate_unit(parameter: &'static str, value: f32) -> Result<(), GaussianRadialRevealError> {
    if !value.is_finite() {
        Err(GaussianRadialRevealError::NonFinite(parameter))
    } else if !(0.0..=1.0).contains(&value) {
        Err(GaussianRadialRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relighting_settings_preserve_valid_state_when_an_edit_is_rejected() {
        let mut settings = GaussianRelightingSettings::default();
        settings.set_texture_scale(0.5).unwrap();
        settings.set_brightness(3.0).unwrap();

        assert_eq!(
            settings.set_texture_scale(0.0),
            Err(GaussianRelightingError::OutOfRange("texture_scale"))
        );
        assert_eq!(
            settings.set_brightness(f32::NAN),
            Err(GaussianRelightingError::NonFinite("brightness"))
        );
        assert_eq!(settings.texture_scale().to_bits(), 0.5_f32.to_bits());
        assert_eq!(settings.brightness().to_bits(), 3.0_f32.to_bits());
    }

    #[test]
    fn radial_reveal_rejects_invalid_state_without_mutating_valid_state() {
        let mut reveal = GaussianRadialReveal::new(Vec3::ZERO, 25.0).unwrap();
        reveal.set_progress(0.5).unwrap();
        assert_eq!(reveal.radius().to_bits(), 12.5_f32.to_bits());

        assert_eq!(
            reveal.set_progress(f32::NAN),
            Err(GaussianRadialRevealError::NonFinite("progress"))
        );
        assert_eq!(
            reveal.set_band_width(0.0),
            Err(GaussianRadialRevealError::OutOfRange("band_width"))
        );
        assert_eq!(
            reveal.set_tint(Vec3::new(1.0, -0.1, 1.0)),
            Err(GaussianRadialRevealError::OutOfRange("tint"))
        );
        assert_eq!(reveal.progress().to_bits(), 0.5_f32.to_bits());
        assert_eq!(
            reveal.band_width().to_bits(),
            GaussianRadialReveal::DEFAULT_BAND_WIDTH.to_bits()
        );
        assert_eq!(reveal.tint(), Vec3::ONE);
    }

    #[test]
    fn grid_reveal_uses_deterministic_progress_clock() {
        let mut reveal = GaussianGridReveal::new(Vec3::ZERO, 25.0).unwrap();
        reveal.set_progress(0.5).unwrap();

        assert_eq!(reveal.completion_time().to_bits(), 6.6_f32.to_bits());
        assert_eq!(reveal.effect_time().to_bits(), 3.3_f32.to_bits());
    }

    #[test]
    fn grid_reveal_rejects_invalid_state_without_mutating_valid_state() {
        let mut reveal = GaussianGridReveal::new(Vec3::ZERO, 25.0).unwrap();
        reveal.set_progress(0.4).unwrap();
        reveal.set_block_count(12).unwrap();
        reveal.set_move_tint(Vec3::new(0.25, 0.5, 2.0)).unwrap();

        assert_eq!(
            reveal.set_progress(f32::NAN),
            Err(GaussianGridRevealError::NonFinite("progress"))
        );
        assert_eq!(
            reveal.set_block_count(21),
            Err(GaussianGridRevealError::OutOfRange("block_count"))
        );
        assert_eq!(
            reveal.set_block_size(0.0),
            Err(GaussianGridRevealError::OutOfRange("block_size"))
        );
        assert_eq!(
            reveal.set_land_tint(Vec3::new(1.0, -0.1, 1.0)),
            Err(GaussianGridRevealError::OutOfRange("land_tint"))
        );
        assert_eq!(
            reveal.set_delay(f32::MAX),
            Err(GaussianGridRevealError::NonFinite("completion_time"))
        );

        assert_eq!(reveal.progress().to_bits(), 0.4_f32.to_bits());
        assert_eq!(reveal.block_count(), 12);
        assert_eq!(
            reveal.block_size().to_bits(),
            GaussianGridReveal::DEFAULT_BLOCK_SIZE.to_bits()
        );
        assert_eq!(reveal.move_tint(), Vec3::new(0.25, 0.5, 2.0));
        assert_eq!(
            reveal.delay().to_bits(),
            GaussianGridReveal::DEFAULT_DELAY.to_bits()
        );
        assert_eq!(reveal.land_tint(), GaussianGridReveal::DEFAULT_LAND_TINT);
    }

    #[test]
    fn grid_reveal_rejects_swept_radius_overflow_without_mutating_state() {
        let mut reveal = GaussianGridReveal::new(Vec3::ZERO, 25.0).unwrap();
        reveal.set_block_size(f32::MAX).unwrap();
        let large_block_size = reveal.block_size();
        let previous_end_radius = reveal.end_radius();

        assert_eq!(
            reveal.set_end_radius(f32::MAX * 0.5),
            Err(GaussianGridRevealError::NonFinite("swept_radius"))
        );
        assert_eq!(reveal.end_radius().to_bits(), previous_end_radius.to_bits());
        assert_eq!(reveal.block_size().to_bits(), large_block_size.to_bits());

        let mut reveal = GaussianGridReveal::new(Vec3::ZERO, f32::MAX * 0.5).unwrap();
        let previous_block_size = reveal.block_size();
        assert_eq!(
            reveal.set_block_size(f32::MAX),
            Err(GaussianGridRevealError::NonFinite("swept_radius"))
        );
        assert_eq!(reveal.block_size().to_bits(), previous_block_size.to_bits());
    }
}
