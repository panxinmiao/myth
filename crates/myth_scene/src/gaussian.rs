use std::error::Error;
use std::fmt;

use glam::Vec3;
use myth_resources::GaussianAssetHandle;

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

/// Selects how one Gaussian instance exposes a native raster surface.
///
/// Native surface extraction is opt-in so the established radiance-only 3DGS
/// path keeps its exact resource and shader footprint by default.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GaussianNativeSurfaceMode {
    /// Do not allocate or render native surface attributes for this instance.
    #[default]
    Disabled,
    /// Reconstruct a representative surface normal from the Gaussian's
    /// inverse-covariance density gradient and apply a deterministic fallback
    /// when that gradient is not well defined.
    MaxDensityPlane,
}

/// Approximate material controls used when a Gaussian instance participates in
/// the engine's native lighting pass.
///
/// The trained Gaussian color remains the base contribution; these controls do
/// not claim to recover a physically separated albedo from ordinary 3DGS data.
/// After the source layer is resolved once to linear premultiplied radiance,
/// native lighting follows `resolved * baked_radiance_strength + coverage *
/// (direct + ambient + IBL)`. The three lighting terms use the straight
/// resolved radiance as an approximate base color and apply their independent
/// strengths before the single coverage multiplication. Output alpha is never
/// changed by this material.
///
/// The default baked strength of one preserves the trained-radiance residual.
/// Enabling a native surface with the other default strengths therefore adds
/// engine lighting on top of that residual rather than replacing it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianNativeApproximateMaterial {
    roughness: f32,
    metalness: f32,
    baked_radiance_strength: f32,
    direct_strength: f32,
    ibl_strength: f32,
    ambient_strength: f32,
    receive_shadows: bool,
}

impl GaussianNativeApproximateMaterial {
    /// Upper bound for the independent lighting contribution multipliers.
    pub const MAX_STRENGTH: f32 = 16.0;

    /// Neutral dielectric defaults that preserve the trained radiance while
    /// allowing direct, image-based, and ambient lighting to be enabled.
    pub const DEFAULT: Self = Self {
        roughness: 0.5,
        metalness: 0.0,
        baked_radiance_strength: 1.0,
        direct_strength: 1.0,
        ibl_strength: 1.0,
        ambient_strength: 1.0,
        receive_shadows: true,
    };

    #[inline]
    #[must_use]
    pub const fn roughness(&self) -> f32 {
        self.roughness
    }

    pub fn set_roughness(
        &mut self,
        roughness: f32,
    ) -> Result<(), GaussianNativeApproximateMaterialError> {
        validate_native_material_range("roughness", roughness, 0.0, 1.0)?;
        self.roughness = roughness;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn metalness(&self) -> f32 {
        self.metalness
    }

    pub fn set_metalness(
        &mut self,
        metalness: f32,
    ) -> Result<(), GaussianNativeApproximateMaterialError> {
        validate_native_material_range("metalness", metalness, 0.0, 1.0)?;
        self.metalness = metalness;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn baked_radiance_strength(&self) -> f32 {
        self.baked_radiance_strength
    }

    pub fn set_baked_radiance_strength(
        &mut self,
        strength: f32,
    ) -> Result<(), GaussianNativeApproximateMaterialError> {
        validate_native_material_strength("baked_radiance_strength", strength)?;
        self.baked_radiance_strength = strength;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn direct_strength(&self) -> f32 {
        self.direct_strength
    }

    pub fn set_direct_strength(
        &mut self,
        strength: f32,
    ) -> Result<(), GaussianNativeApproximateMaterialError> {
        validate_native_material_strength("direct_strength", strength)?;
        self.direct_strength = strength;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn ibl_strength(&self) -> f32 {
        self.ibl_strength
    }

    pub fn set_ibl_strength(
        &mut self,
        strength: f32,
    ) -> Result<(), GaussianNativeApproximateMaterialError> {
        validate_native_material_strength("ibl_strength", strength)?;
        self.ibl_strength = strength;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn ambient_strength(&self) -> f32 {
        self.ambient_strength
    }

    pub fn set_ambient_strength(
        &mut self,
        strength: f32,
    ) -> Result<(), GaussianNativeApproximateMaterialError> {
        validate_native_material_strength("ambient_strength", strength)?;
        self.ambient_strength = strength;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn receive_shadows(&self) -> bool {
        self.receive_shadows
    }

    #[inline]
    pub const fn set_receive_shadows(&mut self, receive_shadows: bool) {
        self.receive_shadows = receive_shadows;
    }
}

impl Default for GaussianNativeApproximateMaterial {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why an approximate native Gaussian material parameter was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianNativeApproximateMaterialError {
    NonFinite(&'static str),
    OutOfRange(&'static str),
}

impl fmt::Display for GaussianNativeApproximateMaterialError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(parameter) => {
                write!(
                    formatter,
                    "Gaussian native material {parameter} must be finite"
                )
            }
            Self::OutOfRange(parameter) => write!(
                formatter,
                "Gaussian native material {parameter} is outside its supported range"
            ),
        }
    }
}

impl Error for GaussianNativeApproximateMaterialError {}

fn validate_native_material_range(
    parameter: &'static str,
    value: f32,
    minimum: f32,
    maximum: f32,
) -> Result<(), GaussianNativeApproximateMaterialError> {
    if !value.is_finite() {
        Err(GaussianNativeApproximateMaterialError::NonFinite(parameter))
    } else if !(minimum..=maximum).contains(&value) {
        Err(GaussianNativeApproximateMaterialError::OutOfRange(
            parameter,
        ))
    } else {
        Ok(())
    }
}

fn validate_native_material_strength(
    parameter: &'static str,
    value: f32,
) -> Result<(), GaussianNativeApproximateMaterialError> {
    validate_native_material_range(
        parameter,
        value,
        0.0,
        GaussianNativeApproximateMaterial::MAX_STRENGTH,
    )
}

/// Per-instance controls for the portable native Gaussian surface path.
///
/// Native lighting is selected globally for a rendered Gaussian view: if any
/// visible instance enables a native surface, the native deferred pass owns
/// the complete sorted Gaussian layer and the legacy lighting-proxy branch is
/// not built. Radiance-only instances in that mixed view remain unlit and act
/// as material-ID-zero foreground barriers, so a native instance behind them
/// cannot leak through.
///
/// The renderer bounds the per-view material table by both WebGPU buffer-size
/// limits. In the exceptional case that a view requests more native materials
/// than the device can bind, nearer instances retain deterministic priority
/// and excess instances safely fall back to the same radiance-only barrier
/// behavior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianNativeSurfaceSettings {
    mode: GaussianNativeSurfaceMode,
    alpha_cutoff: f32,
    material: GaussianNativeApproximateMaterial,
}

impl GaussianNativeSurfaceSettings {
    /// Disabled settings used by the radiance-only default path.
    pub const DISABLED: Self = Self {
        mode: GaussianNativeSurfaceMode::Disabled,
        alpha_cutoff: Self::DEFAULT_ALPHA_CUTOFF,
        material: GaussianNativeApproximateMaterial::DEFAULT,
    };

    /// Default per-splat local alpha cutoff. This matches visual picking and
    /// avoids treating the low-opacity support tail as an opaque surface. The
    /// portable raster path applies a `1 / 255` numerical floor to smaller
    /// values. This is not the cumulative iso-opacity threshold used by
    /// NVIDIA's renderer.
    pub const DEFAULT_ALPHA_CUTOFF: f32 = 0.3;

    /// Creates an enabled maximum-density-plane surface.
    #[inline]
    #[must_use]
    pub const fn max_density_plane() -> Self {
        Self {
            mode: GaussianNativeSurfaceMode::MaxDensityPlane,
            alpha_cutoff: Self::DEFAULT_ALPHA_CUTOFF,
            material: GaussianNativeApproximateMaterial::DEFAULT,
        }
    }

    #[inline]
    #[must_use]
    pub const fn mode(&self) -> GaussianNativeSurfaceMode {
        self.mode
    }

    #[inline]
    pub const fn set_mode(&mut self, mode: GaussianNativeSurfaceMode) {
        self.mode = mode;
    }

    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, GaussianNativeSurfaceMode::Disabled)
    }

    #[inline]
    #[must_use]
    pub const fn alpha_cutoff(&self) -> f32 {
        self.alpha_cutoff
    }

    pub fn set_alpha_cutoff(
        &mut self,
        alpha_cutoff: f32,
    ) -> Result<(), GaussianNativeSurfaceError> {
        if !alpha_cutoff.is_finite() {
            return Err(GaussianNativeSurfaceError::NonFiniteAlphaCutoff);
        }
        if !(0.0..=1.0).contains(&alpha_cutoff) {
            return Err(GaussianNativeSurfaceError::AlphaCutoffOutOfRange);
        }
        self.alpha_cutoff = alpha_cutoff;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn material(&self) -> &GaussianNativeApproximateMaterial {
        &self.material
    }

    #[inline]
    pub fn set_material(&mut self, material: GaussianNativeApproximateMaterial) {
        self.material = material;
    }

    #[inline]
    #[must_use]
    pub fn material_mut(&mut self) -> &mut GaussianNativeApproximateMaterial {
        &mut self.material
    }
}

impl Default for GaussianNativeSurfaceSettings {
    fn default() -> Self {
        Self::DISABLED
    }
}

/// Why a native Gaussian surface setting was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianNativeSurfaceError {
    NonFiniteAlphaCutoff,
    AlphaCutoffOutOfRange,
}

impl fmt::Display for GaussianNativeSurfaceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteAlphaCutoff => {
                formatter.write_str("Gaussian native surface alpha cutoff must be finite")
            }
            Self::AlphaCutoffOutOfRange => formatter
                .write_str("Gaussian native surface alpha cutoff must be in the range 0..=1"),
        }
    }
}

impl Error for GaussianNativeSurfaceError {}

/// A Gaussian asset together with its per-scene-instance presentation state.
///
/// Presentation belongs to the scene instance rather than the asset: the same
/// asset may therefore be revealed independently by multiple nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianInstance {
    pub asset: GaussianAssetHandle,
    pub presentation: GaussianPresentation,
    pub lod_constraint: GaussianLodConstraint,
    pub native_surface: GaussianNativeSurfaceSettings,
    /// Whether this Gaussian instance participates as a shadow caster.
    ///
    /// Casting is opt-in. Enabled instances are projected into the engine's
    /// directional, spot, and point shadow atlases by the native Gaussian
    /// shadow path.
    pub cast_shadows: bool,
}

impl GaussianInstance {
    #[inline]
    #[must_use]
    pub const fn new(asset: GaussianAssetHandle) -> Self {
        Self {
            asset,
            presentation: GaussianPresentation {
                reveal: GaussianReveal::None,
            },
            lod_constraint: GaussianLodConstraint::Progressive,
            native_surface: GaussianNativeSurfaceSettings::DISABLED,
            cast_shadows: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_presentation(
        asset: GaussianAssetHandle,
        presentation: GaussianPresentation,
    ) -> Self {
        Self {
            asset,
            presentation,
            lod_constraint: GaussianLodConstraint::Progressive,
            native_surface: GaussianNativeSurfaceSettings::DISABLED,
            cast_shadows: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_lod_constraint(
        asset: GaussianAssetHandle,
        presentation: GaussianPresentation,
        lod_constraint: GaussianLodConstraint,
    ) -> Self {
        Self {
            asset,
            presentation,
            lod_constraint,
            native_surface: GaussianNativeSurfaceSettings::DISABLED,
            cast_shadows: false,
        }
    }
}

impl From<GaussianAssetHandle> for GaussianInstance {
    #[inline]
    fn from(asset: GaussianAssetHandle) -> Self {
        Self::new(asset)
    }
}

/// Per-instance constraint applied to streamed Gaussian LOD selection.
///
/// Non-streamed assets ignore this setting. `Progressive` is the product
/// default: newly visible regions start from their coarsest authored
/// representation, then refine one stored tier per atomic transition.
/// `Adaptive` targets the camera-optimal representation immediately, while
/// `CoarsestOnly` is a hard quality pin for an independently selected stream.
/// MGS owns logical selection per view and instance while deduplicating shared
/// physical Pages by source identity.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GaussianLodConstraint {
    #[default]
    Progressive,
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

/// How the radial reveal's leading and restoring waves are scheduled.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum GaussianRadialRevealMode {
    /// The original Myth effect: compact dots, lift, and covariance
    /// restoration all occupy one moving band.
    #[default]
    CompactBand,
    /// A leading dot wave followed by an independently delayed lift and
    /// restoration wave.
    DelayedDualWave(GaussianRadialDualWave),
}

/// Kinematic timing for a delayed dual-wave radial reveal.
///
/// The leading and restoring radii both follow
/// `radius = speed * time + 0.5 * acceleration * time²`. The restoring wave
/// starts after [`Self::delay`]. Applications still animate the containing
/// [`GaussianRadialReveal`] through normalized progress.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianRadialDualWave {
    speed: f32,
    acceleration: f32,
    delay: f32,
}

impl GaussianRadialDualWave {
    pub const DEFAULT_SPEED: f32 = 5.0;
    pub const DEFAULT_ACCELERATION: f32 = 0.0;
    pub const DEFAULT_DELAY: f32 = 3.0;

    /// Creates dual-wave timing. Speed and acceleration must be finite and
    /// non-negative, and at least one of them must be strictly positive.
    pub fn new(
        speed: f32,
        acceleration: f32,
        delay: f32,
    ) -> Result<Self, GaussianRadialRevealError> {
        validate_radial_motion(speed, acceleration)?;
        validate_non_negative("delay", delay)?;
        Ok(Self {
            speed,
            acceleration,
            delay,
        })
    }

    /// Creates constant-speed timing that reaches `end_radius` after
    /// approximately `travel_duration` effect seconds.
    ///
    /// This scale-normalized constructor is useful for authored timelines:
    /// applications can preserve the same dot/restore separation across
    /// differently sized assets while [`Self::new`] remains available for
    /// physical speed and acceleration. The returned speed is specific to the
    /// supplied distance; use [`GaussianRadialReveal::set_linear_dual_wave`]
    /// when configuring an existing reveal.
    pub fn linear_for_travel_duration(
        end_radius: f32,
        travel_duration: f32,
        delay: f32,
    ) -> Result<Self, GaussianRadialRevealError> {
        validate_positive("end_radius", end_radius)?;
        validate_positive("travel_duration", travel_duration)?;
        validate_non_negative("delay", delay)?;
        let speed = f64::from(end_radius) / f64::from(travel_duration);
        if !speed.is_finite() || speed > f64::from(f32::MAX) {
            return Err(GaussianRadialRevealError::NonFinite("speed"));
        }
        let speed = speed as f32;
        if speed <= 0.0 {
            return Err(GaussianRadialRevealError::OutOfRange("speed"));
        }
        let timing = Self::new(speed, 0.0, delay)?;
        validate_radial_mode(
            GaussianRadialRevealMode::DelayedDualWave(timing),
            end_radius,
        )?;
        Ok(timing)
    }

    #[inline]
    #[must_use]
    pub const fn speed(&self) -> f32 {
        self.speed
    }

    #[inline]
    pub fn set_speed(&mut self, speed: f32) -> Result<(), GaussianRadialRevealError> {
        validate_radial_motion(speed, self.acceleration)?;
        self.speed = speed;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn acceleration(&self) -> f32 {
        self.acceleration
    }

    #[inline]
    pub fn set_acceleration(&mut self, acceleration: f32) -> Result<(), GaussianRadialRevealError> {
        validate_radial_motion(self.speed, acceleration)?;
        self.acceleration = acceleration;
        Ok(())
    }

    /// Atomically changes speed and acceleration. This is the convenient way
    /// to move between a speed-only and an acceleration-only motion without
    /// passing through the rejected all-zero state.
    #[inline]
    pub fn set_motion(
        &mut self,
        speed: f32,
        acceleration: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_radial_motion(speed, acceleration)?;
        self.speed = speed;
        self.acceleration = acceleration;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn delay(&self) -> f32 {
        self.delay
    }

    #[inline]
    pub fn set_delay(&mut self, delay: f32) -> Result<(), GaussianRadialRevealError> {
        validate_non_negative("delay", delay)?;
        self.delay = delay;
        Ok(())
    }
}

impl Default for GaussianRadialDualWave {
    fn default() -> Self {
        Self {
            speed: Self::DEFAULT_SPEED,
            acceleration: Self::DEFAULT_ACCELERATION,
            delay: Self::DEFAULT_DELAY,
        }
    }
}

/// Covariance used while a splat is in the radial reveal's dot phase.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GaussianRadialDotShape {
    /// Preserve source anisotropy and multiply every source scale by
    /// [`GaussianRadialReveal::dot_scale`].
    #[default]
    ScaledSource,
    /// Replace the source covariance with a sphere whose radius is
    /// [`GaussianRadialReveal::dot_size`].
    Spherical {
        /// Prevent the spherical dot from making a source splat larger.
        clamp_to_source: bool,
    },
}

/// How radial reveal tint is combined with the source colour.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GaussianRadialTintBlend {
    /// Interpolate from source colour to the configured tint.
    #[default]
    Mix,
    /// Add the configured scene-linear tint to the source colour.
    Additive,
}

/// Presentation selected when radial reveal progress reaches one.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GaussianRadialRevealFinish {
    /// Keep evaluating and displaying the final effect frame.
    ///
    /// This preserves the original radial reveal behavior, including its
    /// `end_radius` clipping.
    #[default]
    HoldLastFrame,
    /// Select the exact unmodified Gaussian presentation at completion.
    RestoreBaseline,
}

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
    shape_band_width: f32,
    lift_height: f32,
    dot_scale: f32,
    dot_size: f32,
    dot_keep_fraction: f32,
    oscillation: f32,
    dot_tint: Vec3,
    dot_tint_strength: f32,
    lift_tint: Vec3,
    lift_tint_strength: f32,
    mode: GaussianRadialRevealMode,
    dot_shape: GaussianRadialDotShape,
    tint_blend: GaussianRadialTintBlend,
    finish: GaussianRadialRevealFinish,
}

impl GaussianRadialReveal {
    pub const DEFAULT_BAND_WIDTH: f32 = 1.0;
    pub const DEFAULT_LIFT_HEIGHT: f32 = 0.25;
    pub const DEFAULT_DOT_SCALE: f32 = 0.03;
    pub const DEFAULT_DOT_SIZE: f32 = 0.005;
    /// Fraction of source splats retained while the spherical-dot
    /// presentation is fully coarse.
    pub const DEFAULT_DOT_KEEP_FRACTION: f32 = 1.0;
    pub const DEFAULT_OSCILLATION: f32 = 0.1;
    pub const DEFAULT_DUAL_WAVE_DOT_TINT: Vec3 = Vec3::new(0.0, 1.0, 1.0);
    pub const DEFAULT_DUAL_WAVE_LIFT_TINT: Vec3 = Vec3::new(5.0, 0.0, 0.0);
    pub const DEFAULT_DUAL_WAVE_LIFT_HEIGHT: f32 = 0.18;
    pub const DEFAULT_DUAL_WAVE_OSCILLATION: f32 = 0.05;

    /// Creates a reveal at its hidden starting state with conservative visual
    /// defaults. `end_radius` must be strictly positive. The default mode,
    /// dot shape, tint blend, and finish policy preserve the original Myth
    /// radial reveal exactly.
    pub fn new(center: Vec3, end_radius: f32) -> Result<Self, GaussianRadialRevealError> {
        validate_vec3_finite("center", center)?;
        validate_positive("end_radius", end_radius)?;
        Ok(Self {
            center,
            progress: 0.0,
            end_radius,
            band_width: Self::DEFAULT_BAND_WIDTH,
            shape_band_width: Self::DEFAULT_BAND_WIDTH,
            lift_height: Self::DEFAULT_LIFT_HEIGHT,
            dot_scale: Self::DEFAULT_DOT_SCALE,
            dot_size: Self::DEFAULT_DOT_SIZE,
            dot_keep_fraction: Self::DEFAULT_DOT_KEEP_FRACTION,
            oscillation: Self::DEFAULT_OSCILLATION,
            dot_tint: Vec3::ONE,
            dot_tint_strength: 0.0,
            lift_tint: Vec3::ONE,
            lift_tint_strength: 0.0,
            mode: GaussianRadialRevealMode::CompactBand,
            dot_shape: GaussianRadialDotShape::ScaledSource,
            tint_blend: GaussianRadialTintBlend::Mix,
            finish: GaussianRadialRevealFinish::HoldLastFrame,
        })
    }

    /// Creates a reveal with a delayed dot/lift wave preset.
    ///
    /// The preset uses spherical dots, separate cyan/red additive tints, and
    /// restores the exact baseline at completion. Its default motion travels
    /// at five render-local units per effect second and delays the restoring
    /// wave by three effect seconds.
    pub fn delayed_dual_wave(
        center: Vec3,
        end_radius: f32,
    ) -> Result<Self, GaussianRadialRevealError> {
        let mut reveal = Self::new(center, end_radius)?;
        reveal.set_mode(GaussianRadialRevealMode::DelayedDualWave(
            GaussianRadialDualWave::default(),
        ))?;
        reveal.set_dot_shape(GaussianRadialDotShape::Spherical {
            clamp_to_source: true,
        });
        reveal.set_tint_blend(GaussianRadialTintBlend::Additive);
        reveal.set_finish(GaussianRadialRevealFinish::RestoreBaseline);
        reveal.set_dot_size(Self::DEFAULT_DOT_SIZE)?;
        reveal.set_lift_height(Self::DEFAULT_DUAL_WAVE_LIFT_HEIGHT)?;
        reveal.set_oscillation(Self::DEFAULT_DUAL_WAVE_OSCILLATION)?;
        reveal.set_dot_tint(Self::DEFAULT_DUAL_WAVE_DOT_TINT)?;
        reveal.set_dot_tint_strength(1.0)?;
        reveal.set_lift_tint(Self::DEFAULT_DUAL_WAVE_LIFT_TINT)?;
        reveal.set_lift_tint_strength(1.0)?;
        Ok(reveal)
    }

    /// Creates a reveal with explicit scheduling while retaining all other
    /// conservative defaults from [`Self::new`].
    pub fn with_mode(
        center: Vec3,
        end_radius: f32,
        mode: GaussianRadialRevealMode,
    ) -> Result<Self, GaussianRadialRevealError> {
        let mut reveal = Self::new(center, end_radius)?;
        reveal.set_mode(mode)?;
        Ok(reveal)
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

    #[inline]
    #[must_use]
    pub const fn mode(&self) -> GaussianRadialRevealMode {
        self.mode
    }

    #[inline]
    pub fn set_mode(
        &mut self,
        mode: GaussianRadialRevealMode,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_radial_mode(mode, self.end_radius)?;
        self.mode = mode;
        Ok(())
    }

    /// Selects a constant-speed dual wave whose leading front traverses this
    /// reveal's `end_radius` in approximately `travel_duration` effect
    /// seconds. The restoring front starts after `delay` effect seconds.
    /// Call this again after changing `end_radius` to preserve the authored
    /// travel duration.
    #[inline]
    pub fn set_linear_dual_wave(
        &mut self,
        travel_duration: f32,
        delay: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        let timing = GaussianRadialDualWave::linear_for_travel_duration(
            self.end_radius,
            travel_duration,
            delay,
        )?;
        self.set_mode(GaussianRadialRevealMode::DelayedDualWave(timing))
    }

    #[inline]
    #[must_use]
    pub const fn dot_shape(&self) -> GaussianRadialDotShape {
        self.dot_shape
    }

    #[inline]
    pub const fn set_dot_shape(&mut self, dot_shape: GaussianRadialDotShape) {
        self.dot_shape = dot_shape;
    }

    #[inline]
    #[must_use]
    pub const fn tint_blend(&self) -> GaussianRadialTintBlend {
        self.tint_blend
    }

    #[inline]
    pub const fn set_tint_blend(&mut self, tint_blend: GaussianRadialTintBlend) {
        self.tint_blend = tint_blend;
    }

    #[inline]
    #[must_use]
    pub const fn finish(&self) -> GaussianRadialRevealFinish {
        self.finish
    }

    #[inline]
    pub const fn set_finish(&mut self, finish: GaussianRadialRevealFinish) {
        self.finish = finish;
    }

    /// Total deterministic effect time represented by progress one.
    ///
    /// Compact-band timing is normalized to one. Delayed dual-wave timing is
    /// the restoring-wave delay plus the time needed to reach `end_radius`.
    #[inline]
    #[must_use]
    pub fn completion_time(&self) -> f32 {
        radial_completion_time(self.mode, self.end_radius)
    }

    /// Deterministic effect clock derived from [`Self::progress`].
    #[inline]
    #[must_use]
    pub fn effect_time(&self) -> f32 {
        self.progress * self.completion_time()
    }

    /// Current leading (dot) wave radius derived from progress.
    #[inline]
    #[must_use]
    pub fn radius(&self) -> f32 {
        if self.progress <= 0.0 {
            return 0.0;
        }
        if self.progress >= 1.0 {
            return self.end_radius;
        }
        match self.mode {
            GaussianRadialRevealMode::CompactBand => self.progress * self.end_radius,
            GaussianRadialRevealMode::DelayedDualWave(dual_wave) => {
                radial_wave_radius(dual_wave, self.effect_time(), self.end_radius)
            }
        }
    }

    /// Current restoring-wave radius, or `None` when no independent restoring
    /// wave exists or its configured delay has not elapsed.
    #[inline]
    #[must_use]
    pub fn restore_radius(&self) -> Option<f32> {
        let GaussianRadialRevealMode::DelayedDualWave(dual_wave) = self.mode else {
            return None;
        };
        let effect_time = self.effect_time();
        if effect_time <= dual_wave.delay {
            return None;
        }
        if self.progress >= 1.0 {
            return Some(self.end_radius);
        }
        Some(radial_wave_radius(
            dual_wave,
            effect_time - dual_wave.delay,
            self.end_radius,
        ))
    }

    #[inline]
    #[must_use]
    pub const fn end_radius(&self) -> f32 {
        self.end_radius
    }

    #[inline]
    pub fn set_end_radius(&mut self, end_radius: f32) -> Result<(), GaussianRadialRevealError> {
        validate_positive("end_radius", end_radius)?;
        validate_radial_mode(self.mode, end_radius)?;
        self.end_radius = end_radius;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn band_width(&self) -> f32 {
        self.band_width
    }

    /// Sets both the visual highlight width and covariance-restoration width.
    ///
    /// This preserves the original one-band contract. Applications which
    /// deliberately decouple screen-visible styling from temporal shape
    /// restoration can override either width afterwards with
    /// [`Self::set_visual_band_width`] or [`Self::set_shape_band_width`].
    #[inline]
    pub fn set_band_width(&mut self, band_width: f32) -> Result<(), GaussianRadialRevealError> {
        validate_positive("band_width", band_width)?;
        self.band_width = band_width;
        self.shape_band_width = band_width;
        Ok(())
    }

    /// Source-local width used by the leading opacity, lift, and tint waves.
    #[inline]
    #[must_use]
    pub const fn visual_band_width(&self) -> f32 {
        self.band_width
    }

    /// Overrides only the source-local visual highlight width.
    #[inline]
    pub fn set_visual_band_width(
        &mut self,
        band_width: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_positive("visual_band_width", band_width)?;
        self.band_width = band_width;
        Ok(())
    }

    /// Source-local width used to restore Gaussian covariance and scale.
    #[inline]
    #[must_use]
    pub const fn shape_band_width(&self) -> f32 {
        self.shape_band_width
    }

    /// Overrides only the source-local covariance-restoration width.
    #[inline]
    pub fn set_shape_band_width(
        &mut self,
        band_width: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_positive("shape_band_width", band_width)?;
        self.shape_band_width = band_width;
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

    /// Absolute render-local radius used by
    /// [`GaussianRadialDotShape::Spherical`].
    #[inline]
    #[must_use]
    pub const fn dot_size(&self) -> f32 {
        self.dot_size
    }

    #[inline]
    pub fn set_dot_size(&mut self, dot_size: f32) -> Result<(), GaussianRadialRevealError> {
        validate_non_negative("dot_size", dot_size)?;
        self.dot_size = dot_size;
        Ok(())
    }

    /// Fraction of source splats retained during the fully spherical-dot
    /// phase.
    ///
    /// Sampling is deterministic and presentation-only: it does not alter
    /// streaming demand or the selected LOD workset. The restoring wave
    /// releases the omitted splats as covariance returns to the source, so a
    /// completed restore still displays the exact baseline population.
    #[inline]
    #[must_use]
    pub const fn dot_keep_fraction(&self) -> f32 {
        self.dot_keep_fraction
    }

    #[inline]
    pub fn set_dot_keep_fraction(
        &mut self,
        dot_keep_fraction: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_unit("dot_keep_fraction", dot_keep_fraction)?;
        self.dot_keep_fraction = dot_keep_fraction;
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

    /// Scene-linear dot-wave tint. HDR values above one are supported.
    ///
    /// This compatibility getter returns [`Self::dot_tint`].
    #[inline]
    #[must_use]
    pub const fn tint(&self) -> Vec3 {
        self.dot_tint
    }

    /// Atomically assigns the same tint to the dot and lift stages.
    ///
    /// This preserves the original single-tint setter semantics while
    /// allowing the two stages to be adjusted independently afterward.
    #[inline]
    pub fn set_tint(&mut self, tint: Vec3) -> Result<(), GaussianRadialRevealError> {
        validate_non_negative_vec3("tint", tint)?;
        self.dot_tint = tint;
        self.lift_tint = tint;
        Ok(())
    }

    /// Compatibility getter for [`Self::dot_tint_strength`].
    #[inline]
    #[must_use]
    pub const fn tint_strength(&self) -> f32 {
        self.dot_tint_strength
    }

    /// Atomically assigns the same strength to the dot and lift stages.
    #[inline]
    pub fn set_tint_strength(
        &mut self,
        tint_strength: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_unit("tint_strength", tint_strength)?;
        self.dot_tint_strength = tint_strength;
        self.lift_tint_strength = tint_strength;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn dot_tint(&self) -> Vec3 {
        self.dot_tint
    }

    #[inline]
    pub fn set_dot_tint(&mut self, dot_tint: Vec3) -> Result<(), GaussianRadialRevealError> {
        validate_non_negative_vec3("dot_tint", dot_tint)?;
        self.dot_tint = dot_tint;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn dot_tint_strength(&self) -> f32 {
        self.dot_tint_strength
    }

    #[inline]
    pub fn set_dot_tint_strength(
        &mut self,
        dot_tint_strength: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_unit("dot_tint_strength", dot_tint_strength)?;
        self.dot_tint_strength = dot_tint_strength;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn lift_tint(&self) -> Vec3 {
        self.lift_tint
    }

    #[inline]
    pub fn set_lift_tint(&mut self, lift_tint: Vec3) -> Result<(), GaussianRadialRevealError> {
        validate_non_negative_vec3("lift_tint", lift_tint)?;
        self.lift_tint = lift_tint;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn lift_tint_strength(&self) -> f32 {
        self.lift_tint_strength
    }

    #[inline]
    pub fn set_lift_tint_strength(
        &mut self,
        lift_tint_strength: f32,
    ) -> Result<(), GaussianRadialRevealError> {
        validate_unit("lift_tint_strength", lift_tint_strength)?;
        self.lift_tint_strength = lift_tint_strength;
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
fn validate_non_negative_vec3(
    parameter: &'static str,
    value: Vec3,
) -> Result<(), GaussianRadialRevealError> {
    validate_vec3_finite(parameter, value)?;
    if value.min_element() < 0.0 {
        Err(GaussianRadialRevealError::OutOfRange(parameter))
    } else {
        Ok(())
    }
}

#[inline]
fn validate_radial_motion(speed: f32, acceleration: f32) -> Result<(), GaussianRadialRevealError> {
    validate_non_negative("speed", speed)?;
    validate_non_negative("acceleration", acceleration)?;
    if speed == 0.0 && acceleration == 0.0 {
        Err(GaussianRadialRevealError::OutOfRange(
            "speed_and_acceleration",
        ))
    } else {
        Ok(())
    }
}

#[inline]
fn radial_dual_wave_travel_time(dual_wave: GaussianRadialDualWave, end_radius: f32) -> f32 {
    let distance = f64::from(end_radius);
    let speed = f64::from(dual_wave.speed);
    let acceleration = f64::from(dual_wave.acceleration);
    let travel_time = if acceleration == 0.0 {
        distance / speed
    } else {
        // This form of the positive quadratic root avoids subtractive
        // cancellation when acceleration is small relative to speed.
        let root = speed.mul_add(speed, 2.0 * acceleration * distance).sqrt();
        (2.0 * distance) / (root + speed)
    };
    travel_time as f32
}

#[inline]
fn radial_completion_time(mode: GaussianRadialRevealMode, end_radius: f32) -> f32 {
    match mode {
        GaussianRadialRevealMode::CompactBand => 1.0,
        GaussianRadialRevealMode::DelayedDualWave(dual_wave) => {
            dual_wave.delay + radial_dual_wave_travel_time(dual_wave, end_radius)
        }
    }
}

#[inline]
fn validate_radial_mode(
    mode: GaussianRadialRevealMode,
    end_radius: f32,
) -> Result<(), GaussianRadialRevealError> {
    let GaussianRadialRevealMode::DelayedDualWave(dual_wave) = mode else {
        return Ok(());
    };
    validate_radial_motion(dual_wave.speed, dual_wave.acceleration)?;
    validate_non_negative("delay", dual_wave.delay)?;
    let travel_time = radial_dual_wave_travel_time(dual_wave, end_radius);
    let completion_time = dual_wave.delay + travel_time;
    if !travel_time.is_finite() || !completion_time.is_finite() {
        Err(GaussianRadialRevealError::NonFinite("completion_time"))
    } else if travel_time <= 0.0 || completion_time <= 0.0 {
        Err(GaussianRadialRevealError::OutOfRange("completion_time"))
    } else {
        Ok(())
    }
}

#[inline]
fn radial_wave_radius(dual_wave: GaussianRadialDualWave, elapsed: f32, end_radius: f32) -> f32 {
    if elapsed <= 0.0 {
        return 0.0;
    }
    let travel_time = radial_dual_wave_travel_time(dual_wave, end_radius);
    if elapsed >= travel_time {
        return end_radius;
    }
    let time = f64::from(elapsed);
    let radius = f64::from(dual_wave.speed)
        .mul_add(time, 0.5 * f64::from(dual_wave.acceleration) * time * time);
    (radius.clamp(0.0, f64::from(end_radius))) as f32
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
    fn gaussian_instances_default_to_progressive_lod() {
        let asset = GaussianAssetHandle::default();
        assert_eq!(
            GaussianInstance::new(asset).lod_constraint,
            GaussianLodConstraint::Progressive
        );
        assert_eq!(
            GaussianInstance::with_presentation(asset, GaussianPresentation::default())
                .lod_constraint,
            GaussianLodConstraint::Progressive
        );
        assert_eq!(
            GaussianLodConstraint::default(),
            GaussianLodConstraint::Progressive
        );
        assert!(!GaussianInstance::new(asset).native_surface.is_enabled());
        assert!(!GaussianInstance::new(asset).cast_shadows);
    }

    #[test]
    fn native_surface_is_opt_in_and_rejects_invalid_alpha_without_mutation() {
        let mut settings = GaussianNativeSurfaceSettings::max_density_plane();
        assert!(settings.is_enabled());
        assert_eq!(settings.mode(), GaussianNativeSurfaceMode::MaxDensityPlane);
        assert_eq!(settings.alpha_cutoff().to_bits(), 0.3_f32.to_bits());

        settings.set_alpha_cutoff(0.6).unwrap();
        assert_eq!(
            settings.set_alpha_cutoff(f32::NAN),
            Err(GaussianNativeSurfaceError::NonFiniteAlphaCutoff)
        );
        assert_eq!(
            settings.set_alpha_cutoff(1.01),
            Err(GaussianNativeSurfaceError::AlphaCutoffOutOfRange)
        );
        assert_eq!(settings.alpha_cutoff().to_bits(), 0.6_f32.to_bits());
    }

    #[test]
    fn native_approximate_material_validates_finite_public_contract() {
        let mut material = GaussianNativeApproximateMaterial::default();
        assert_eq!(material.roughness().to_bits(), 0.5_f32.to_bits());
        assert_eq!(
            material.baked_radiance_strength().to_bits(),
            1.0_f32.to_bits()
        );
        assert!(material.receive_shadows());

        material.set_metalness(0.75).unwrap();
        material.set_direct_strength(2.0).unwrap();
        material.set_receive_shadows(false);
        assert_eq!(material.metalness().to_bits(), 0.75_f32.to_bits());
        assert_eq!(material.direct_strength().to_bits(), 2.0_f32.to_bits());
        assert!(!material.receive_shadows());
        assert_eq!(
            material.set_roughness(f32::NAN),
            Err(GaussianNativeApproximateMaterialError::NonFinite(
                "roughness"
            ))
        );
        assert_eq!(
            material.set_ibl_strength(GaussianNativeApproximateMaterial::MAX_STRENGTH + 1.0),
            Err(GaussianNativeApproximateMaterialError::OutOfRange(
                "ibl_strength"
            ))
        );
    }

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
        assert_eq!(
            reveal.dot_keep_fraction().to_bits(),
            GaussianRadialReveal::DEFAULT_DOT_KEEP_FRACTION.to_bits()
        );
    }

    #[test]
    fn radial_reveal_one_band_api_remains_compatible_with_split_widths() {
        let mut reveal = GaussianRadialReveal::new(Vec3::ZERO, 25.0).unwrap();
        reveal.set_band_width(3.0).unwrap();
        assert_eq!(reveal.band_width().to_bits(), 3.0_f32.to_bits());
        assert_eq!(reveal.visual_band_width().to_bits(), 3.0_f32.to_bits());
        assert_eq!(reveal.shape_band_width().to_bits(), 3.0_f32.to_bits());

        reveal.set_visual_band_width(1.5).unwrap();
        reveal.set_shape_band_width(4.0).unwrap();
        assert_eq!(reveal.band_width().to_bits(), 1.5_f32.to_bits());
        assert_eq!(reveal.visual_band_width().to_bits(), 1.5_f32.to_bits());
        assert_eq!(reveal.shape_band_width().to_bits(), 4.0_f32.to_bits());
        assert_eq!(
            reveal.set_shape_band_width(0.0),
            Err(GaussianRadialRevealError::OutOfRange("shape_band_width"))
        );
        assert_eq!(reveal.shape_band_width().to_bits(), 4.0_f32.to_bits());

        reveal.set_band_width(2.0).unwrap();
        assert_eq!(reveal.visual_band_width().to_bits(), 2.0_f32.to_bits());
        assert_eq!(reveal.shape_band_width().to_bits(), 2.0_f32.to_bits());
    }

    #[test]
    fn radial_dot_keep_fraction_is_strict_and_atomic() {
        let mut reveal = GaussianRadialReveal::new(Vec3::ZERO, 25.0).unwrap();

        reveal.set_dot_keep_fraction(0.35).unwrap();
        assert_eq!(reveal.dot_keep_fraction().to_bits(), 0.35_f32.to_bits());
        assert_eq!(
            reveal.set_dot_keep_fraction(f32::NAN),
            Err(GaussianRadialRevealError::NonFinite("dot_keep_fraction"))
        );
        assert_eq!(
            reveal.set_dot_keep_fraction(-f32::EPSILON),
            Err(GaussianRadialRevealError::OutOfRange("dot_keep_fraction"))
        );
        assert_eq!(
            reveal.set_dot_keep_fraction(1.0 + f32::EPSILON),
            Err(GaussianRadialRevealError::OutOfRange("dot_keep_fraction"))
        );
        assert_eq!(reveal.dot_keep_fraction().to_bits(), 0.35_f32.to_bits());

        reveal.set_dot_keep_fraction(0.0).unwrap();
        assert_eq!(reveal.dot_keep_fraction().to_bits(), 0.0_f32.to_bits());
        reveal.set_dot_keep_fraction(1.0).unwrap();
        assert_eq!(reveal.dot_keep_fraction().to_bits(), 1.0_f32.to_bits());
    }

    #[test]
    fn radial_compatibility_tint_setters_update_both_stages_atomically() {
        let mut reveal = GaussianRadialReveal::new(Vec3::ZERO, 25.0).unwrap();
        let tint = Vec3::new(0.2, 0.8, 3.0);
        reveal.set_tint(tint).unwrap();
        reveal.set_tint_strength(0.65).unwrap();

        assert_eq!(reveal.tint(), tint);
        assert_eq!(reveal.dot_tint(), tint);
        assert_eq!(reveal.lift_tint(), tint);
        assert_eq!(reveal.tint_strength().to_bits(), 0.65_f32.to_bits());
        assert_eq!(reveal.dot_tint_strength().to_bits(), 0.65_f32.to_bits());
        assert_eq!(reveal.lift_tint_strength().to_bits(), 0.65_f32.to_bits());

        assert_eq!(
            reveal.set_tint(Vec3::new(1.0, f32::NAN, 1.0)),
            Err(GaussianRadialRevealError::NonFinite("tint"))
        );
        assert_eq!(
            reveal.set_tint_strength(1.1),
            Err(GaussianRadialRevealError::OutOfRange("tint_strength"))
        );
        assert_eq!(reveal.dot_tint(), tint);
        assert_eq!(reveal.lift_tint(), tint);
        assert_eq!(reveal.dot_tint_strength().to_bits(), 0.65_f32.to_bits());
        assert_eq!(reveal.lift_tint_strength().to_bits(), 0.65_f32.to_bits());
    }

    #[test]
    fn radial_dual_wave_timing_rejects_invalid_edits_without_mutation() {
        assert_eq!(
            GaussianRadialDualWave::new(0.0, 0.0, 1.0),
            Err(GaussianRadialRevealError::OutOfRange(
                "speed_and_acceleration"
            ))
        );
        assert_eq!(
            GaussianRadialDualWave::new(f32::NAN, 1.0, 1.0),
            Err(GaussianRadialRevealError::NonFinite("speed"))
        );
        assert_eq!(
            GaussianRadialDualWave::new(1.0, -1.0, 1.0),
            Err(GaussianRadialRevealError::OutOfRange("acceleration"))
        );

        let mut timing = GaussianRadialDualWave::new(5.0, 0.0, 3.0).unwrap();
        assert_eq!(
            timing.set_speed(0.0),
            Err(GaussianRadialRevealError::OutOfRange(
                "speed_and_acceleration"
            ))
        );
        assert_eq!(
            timing.set_delay(f32::INFINITY),
            Err(GaussianRadialRevealError::NonFinite("delay"))
        );
        assert_eq!(timing.speed().to_bits(), 5.0_f32.to_bits());
        assert_eq!(timing.acceleration().to_bits(), 0.0_f32.to_bits());
        assert_eq!(timing.delay().to_bits(), 3.0_f32.to_bits());

        timing.set_motion(0.0, 2.0).unwrap();
        assert_eq!(timing.speed().to_bits(), 0.0_f32.to_bits());
        assert_eq!(timing.acceleration().to_bits(), 2.0_f32.to_bits());
    }

    #[test]
    fn radial_linear_travel_duration_timing_is_scale_normalized() {
        let timing = GaussianRadialDualWave::linear_for_travel_duration(100.0, 5.0, 3.0).unwrap();
        assert_eq!(timing.speed().to_bits(), 20.0_f32.to_bits());
        assert_eq!(timing.acceleration().to_bits(), 0.0_f32.to_bits());

        let mut reveal = GaussianRadialReveal::with_mode(
            Vec3::ZERO,
            100.0,
            GaussianRadialRevealMode::DelayedDualWave(timing),
        )
        .unwrap();
        assert_eq!(reveal.completion_time().to_bits(), 8.0_f32.to_bits());

        reveal.set_progress(5.0 / 8.0).unwrap();
        assert_eq!(reveal.radius().to_bits(), 100.0_f32.to_bits());
        assert_eq!(
            reveal.restore_radius().map(f32::to_bits),
            Some(40.0_f32.to_bits())
        );

        assert_eq!(
            GaussianRadialDualWave::linear_for_travel_duration(0.0, 5.0, 3.0),
            Err(GaussianRadialRevealError::OutOfRange("end_radius"))
        );
        assert_eq!(
            GaussianRadialDualWave::linear_for_travel_duration(25.0, 0.0, 3.0),
            Err(GaussianRadialRevealError::OutOfRange("travel_duration"))
        );
        assert_eq!(
            GaussianRadialDualWave::linear_for_travel_duration(f32::MAX, f32::MAX, f32::MAX),
            Err(GaussianRadialRevealError::NonFinite("completion_time"))
        );

        let mut reveal = GaussianRadialReveal::new(Vec3::ZERO, 50.0).unwrap();
        reveal.set_linear_dual_wave(5.0, 3.0).unwrap();
        assert_eq!(reveal.completion_time().to_bits(), 8.0_f32.to_bits());
    }

    #[test]
    fn radial_delayed_dual_wave_derives_both_wave_radii_from_progress() {
        let timing = GaussianRadialDualWave::new(5.0, 0.0, 3.0).unwrap();
        let mut reveal = GaussianRadialReveal::with_mode(
            Vec3::ZERO,
            25.0,
            GaussianRadialRevealMode::DelayedDualWave(timing),
        )
        .unwrap();

        assert_eq!(reveal.completion_time().to_bits(), 8.0_f32.to_bits());
        assert_eq!(reveal.radius().to_bits(), 0.0_f32.to_bits());
        assert_eq!(reveal.restore_radius(), None);

        reveal.set_progress(3.0 / 8.0).unwrap();
        assert_eq!(reveal.effect_time().to_bits(), 3.0_f32.to_bits());
        assert_eq!(reveal.radius().to_bits(), 15.0_f32.to_bits());
        assert_eq!(reveal.restore_radius(), None);

        reveal.set_progress(5.0 / 8.0).unwrap();
        assert_eq!(reveal.effect_time().to_bits(), 5.0_f32.to_bits());
        assert_eq!(reveal.radius().to_bits(), 25.0_f32.to_bits());
        assert_eq!(
            reveal.restore_radius().map(f32::to_bits),
            Some(10.0_f32.to_bits())
        );

        reveal.set_progress(1.0).unwrap();
        assert_eq!(reveal.radius().to_bits(), 25.0_f32.to_bits());
        assert_eq!(
            reveal.restore_radius().map(f32::to_bits),
            Some(25.0_f32.to_bits())
        );
    }

    #[test]
    fn radial_accelerated_dual_wave_uses_the_stable_positive_root() {
        let timing = GaussianRadialDualWave::new(1.0, 2.0, 1.0).unwrap();
        let reveal = GaussianRadialReveal::with_mode(
            Vec3::ZERO,
            6.0,
            GaussianRadialRevealMode::DelayedDualWave(timing),
        )
        .unwrap();

        // Six units are reached after two effect seconds, followed by the
        // configured one-second restoring-wave delay.
        assert_eq!(reveal.completion_time().to_bits(), 3.0_f32.to_bits());
    }

    #[test]
    fn radial_reveal_rejects_derived_time_overflow_atomically() {
        let mut reveal = GaussianRadialReveal::new(Vec3::ZERO, f32::MIN_POSITIVE).unwrap();
        let timing = GaussianRadialDualWave::new(f32::MIN_POSITIVE, 0.0, 0.0).unwrap();
        reveal
            .set_mode(GaussianRadialRevealMode::DelayedDualWave(timing))
            .unwrap();
        let previous_end_radius = reveal.end_radius();

        assert_eq!(
            reveal.set_end_radius(25.0),
            Err(GaussianRadialRevealError::NonFinite("completion_time"))
        );
        assert_eq!(reveal.end_radius().to_bits(), previous_end_radius.to_bits());
        assert_eq!(
            reveal.mode(),
            GaussianRadialRevealMode::DelayedDualWave(timing)
        );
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
