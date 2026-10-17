use crate::error::invalid;
use crate::{Coverage, CoveragePage, Grid, HeightPage, Result};

/// Samples the fixed v00-v11 triangles. Inputs are page-local cell coordinates
/// in `0..=tile_cells`; one cell spans `2^LOD` finest-grid cells. The caller
/// converts terrain coordinates using the selected page's LOD and origin.
/// A no-surface result preserves its coverage class rather than returning height zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceSample {
    Height(f64),
    Hole,
    Outside,
    Mixed,
}
pub fn sample_page_height(
    grid: &Grid,
    height: &HeightPage,
    coverage: &CoveragePage,
    u: f64,
    v: f64,
) -> Result<SurfaceSample> {
    grid.validate()?;
    let cells_per_edge = grid.tile_cells as usize;
    if height.ticks.len() != (cells_per_edge + 1) * (cells_per_edge + 1)
        || coverage.cells.len() != cells_per_edge * cells_per_edge
    {
        return Err(invalid("sample page dimensions"));
    }
    if !u.is_finite()
        || !v.is_finite()
        || u < 0.
        || v < 0.
        || u > cells_per_edge as f64
        || v > cells_per_edge as f64
    {
        return Err(invalid("sample outside page"));
    }
    let x = (u.floor() as usize).min(cells_per_edge - 1);
    let z = (v.floor() as usize).min(cells_per_edge - 1);
    match coverage.cells[z * cells_per_edge + x] {
        Coverage::Hole => return Ok(SurfaceSample::Hole),
        Coverage::Outside => return Ok(SurfaceSample::Outside),
        Coverage::Mixed => return Ok(SurfaceSample::Mixed),
        Coverage::Solid => {}
    }
    let stride = cells_per_edge + 1;
    let h00 = height.ticks[z * stride + x];
    let h10 = height.ticks[z * stride + x + 1];
    let h01 = height.ticks[(z + 1) * stride + x];
    let h11 = height.ticks[(z + 1) * stride + x + 1];
    let fx = u - x as f64;
    let fz = v - z as f64;
    // Subtract integer ticks before converting to avoid large-baseline cancellation.
    let tick = if fx >= fz {
        h00 as f64
            + (i128::from(h10) - i128::from(h00)) as f64 * (fx - fz)
            + (i128::from(h11) - i128::from(h00)) as f64 * fz
    } else {
        h00 as f64
            + (i128::from(h01) - i128::from(h00)) as f64 * (fz - fx)
            + (i128::from(h11) - i128::from(h00)) as f64 * fx
    };
    let height_m = tick * grid.height_quantum_m;
    if !height_m.is_finite() {
        return Err(invalid("non-finite sampled height"));
    }
    Ok(SurfaceSample::Height(height_m))
}
