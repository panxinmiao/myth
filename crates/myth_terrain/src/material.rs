//! CPU preparation for the bounded four-layer terrain PBR renderer profile.
use crate::{Error, Grid, PageCoord, Result, Root, WeightPage, error::invalid};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainMaterialProfile {
    pub max_active_layers: usize,
    pub max_texture_dimension: u32,
    /// Newly allocated weight and layer texture storage, including declared
    /// mips. Shared immutable layer arrays are charged only on cache misses;
    /// the renderer additionally enforces its total live texture budget.
    pub max_page_texture_bytes: u64,
    /// Generated arrays during one synchronous compile. Static author images
    /// are borrowed, and already-resident shared arrays need no new allocation.
    pub max_preparation_bytes: u64,
    pub detail_fade_start_m: f32,
    pub detail_fade_end_m: f32,
    pub macro_period_m: [f64; 2],
    pub macro_strength: f32,
}
impl Default for TerrainMaterialProfile {
    fn default() -> Self {
        Self {
            max_active_layers: 4,
            max_texture_dimension: 2048,
            max_page_texture_bytes: 64 * 1024 * 1024,
            max_preparation_bytes: 128 * 1024 * 1024,
            detail_fade_start_m: 48.,
            detail_fade_end_m: 192.,
            macro_period_m: [128., 128.],
            macro_strength: 0.12,
        }
    }
}
impl TerrainMaterialProfile {
    pub fn validate(self) -> Result<()> {
        if !(1..=4).contains(&self.max_active_layers)
            || self.max_texture_dimension == 0
            || self.max_texture_dimension > 4096
            || self.max_page_texture_bytes == 0
            || self.max_preparation_bytes == 0
            || !self.detail_fade_start_m.is_finite()
            || !self.detail_fade_end_m.is_finite()
            || self.detail_fade_start_m < 0.
            || self.detail_fade_end_m <= self.detail_fade_start_m
            || self
                .macro_period_m
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            || !self.macro_strength.is_finite()
            || !(0. ..=1.).contains(&self.macro_strength)
        {
            return Err(invalid("unsupported terrain material profile"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TerrainWeightTexture {
    pub side: u32,
    /// Channel i refers to stable layer ID palette[i], never root layer index.
    pub palette: Vec<u32>,
    /// Row-major RGBA8Unorm, linear, no implicit sRGB conversion or mip chain.
    pub rgba: Vec<u8>,
}
pub fn prepare_weight_texture(
    root: &Root,
    page: &WeightPage,
    profile: TerrainMaterialProfile,
) -> Result<TerrainWeightTexture> {
    profile.validate()?;
    root.grid.validate()?;
    let side = root.grid.weight_cells + 1;
    let samples = (side as usize)
        .checked_mul(side as usize)
        .ok_or_else(|| invalid("weight dimensions"))?;
    if page.palette.is_empty() || page.palette.len() > profile.max_active_layers {
        return Err(Error::BudgetExceeded("terrain active layer profile".into()));
    }
    if side > profile.max_texture_dimension {
        return Err(Error::BudgetExceeded(
            "terrain weight texture dimensions".into(),
        ));
    }
    if !page.palette.windows(2).all(|p| p[0] < p[1])
        || page
            .palette
            .iter()
            .any(|id| !root.layers.iter().any(|l| l.id == *id))
        || page.weights.len() != samples * page.palette.len()
    {
        return Err(invalid("weight palette or payload"));
    }
    if (samples as u64) * 4 > profile.max_page_texture_bytes
        || (samples as u64) * 4 > profile.max_preparation_bytes
    {
        return Err(Error::BudgetExceeded(
            "terrain weight texture byte budget".into(),
        ));
    }
    let mut rgba = vec![0; samples * 4];
    for sample in 0..samples {
        let mut sum = 0u32;
        for layer in 0..page.palette.len() {
            let weight = page.weights[layer * samples + sample];
            sum += u32::from(weight);
            rgba[sample * 4 + layer] = weight;
        }
        if sum != 255 {
            return Err(invalid("terrain weight sum must be 255"));
        }
    }
    Ok(TerrainWeightTexture {
        side,
        palette: page.palette.clone(),
        rgba,
    })
}

/// `[phase_u, phase_v, repeats_u, repeats_v]`, independent of render origin,
/// scene translation and transient page placement. Repeated doubling computes
/// the integer-address phase without converting the distant address to f64.
pub fn stable_page_uv(grid: &Grid, coord: PageCoord, period_m: [f64; 2]) -> Result<[f32; 4]> {
    coord.validate(grid)?;
    if period_m.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(invalid("terrain UV period"));
    }
    let span = i128::from(grid.tile_cells) * (1i128 << coord.lod);
    let mut result = [0.; 4];
    for axis in 0..2 {
        let coordinate = if axis == 0 { coord.x } else { coord.z };
        let base = i128::from(coordinate) * span;
        result[axis] = (integer_metric_mod(base, grid.cell_size_m[axis], period_m[axis])
            / period_m[axis]) as f32;
        result[axis + 2] = (span as f64 * grid.cell_size_m[axis] / period_m[axis]) as f32;
    }
    if result.iter().any(|v| !v.is_finite()) {
        return Err(invalid("terrain UV range"));
    }
    Ok(result)
}
fn integer_metric_mod(integer: i128, metric: f64, period: f64) -> f64 {
    let mut count = integer.unsigned_abs();
    let mut term = metric.rem_euclid(period);
    let mut value = 0.;
    while count != 0 {
        if count & 1 != 0 {
            value = (value + term).rem_euclid(period);
        }
        term = (term + term).rem_euclid(period);
        count >>= 1;
    }
    if integer < 0 {
        (-value).rem_euclid(period)
    } else {
        value
    }
}

/// Explicit authoring order: normalized procedural base, then a normalized
/// painted override controlled by opacity, then one deterministic quantization.
/// The runtime consumes the baked WGHT result and never re-evaluates the rule.
pub fn compose_surface_weights(
    procedural: &[f64],
    painted: &[f64],
    paint_opacity: f64,
) -> Result<Vec<u8>> {
    if procedural.is_empty()
        || procedural.len() != painted.len()
        || procedural.len() > 65536
        || !paint_opacity.is_finite()
        || !(0. ..=1.).contains(&paint_opacity)
        || procedural
            .iter()
            .chain(painted)
            .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err(invalid("terrain weight composition input"));
    }
    let base_sum: f64 = procedural.iter().sum();
    let paint_sum: f64 = painted.iter().sum();
    if !base_sum.is_finite()
        || !paint_sum.is_finite()
        || base_sum <= 0.
        || (paint_opacity > 0. && paint_sum <= 0.)
    {
        return Err(invalid(
            "terrain weight composition has no normalized base/paint",
        ));
    }
    let exact: Vec<_> = procedural
        .iter()
        .zip(painted)
        .map(|(base, paint)| {
            255. * (base / base_sum * (1. - paint_opacity)
                + if paint_opacity > 0. {
                    paint / paint_sum * paint_opacity
                } else {
                    0.
                })
        })
        .collect();
    let mut result: Vec<u8> = exact.iter().map(|v| v.floor() as u8).collect();
    let sum: u32 = result.iter().map(|v| u32::from(*v)).sum();
    let mut order: Vec<_> = (0..result.len()).collect();
    order.sort_by(|a, b| {
        (exact[*b] - f64::from(result[*b]))
            .total_cmp(&(exact[*a] - f64::from(result[*a])))
            .then(a.cmp(b))
    });
    for i in order.into_iter().take((255 - sum) as usize) {
        result[i] += 1;
    }
    Ok(result)
}
