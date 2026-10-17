//! Unquantized cross-LOD interpolation of the original quantized weight pages.
//! A descriptor maps patch UVs to a source page. Keeping original texels allows
//! fine edges to sample exactly the same coarse field as their neighbour.
use crate::{Error, PageCoord, Root, TerrainMaterialProfile, WeightPage, error::invalid};
use std::collections::BTreeSet;

pub const TERRAIN_MAX_WEIGHT_SOURCES: usize = 32;

#[derive(Clone, Copy)]
pub struct TerrainWeightSource<'a> {
    pub coord: PageCoord,
    pub weights: &'a WeightPage,
}

#[derive(Clone, Debug)]
pub struct TerrainWeightAtlas {
    pub side: u32,
    pub palette: Vec<u32>,
    /// Layer-major RGBA8, linear and without mips. Both temporal fields count
    /// towards the allocation budget, including their coarse edge neighbours.
    pub rgba: Vec<u8>,
    /// Source rectangle (min U, min V, max U, max V), in destination patch UVs.
    pub rects: Vec<[f32; 4]>,
    pub lods: Vec<u32>,
    pub current_count: u32,
    pub previous_count: u32,
}

pub fn prepare_weight_atlas(
    root: &Root,
    patch: PageCoord,
    current: &[TerrainWeightSource<'_>],
    previous: &[TerrainWeightSource<'_>],
    profile: TerrainMaterialProfile,
) -> crate::Result<TerrainWeightAtlas> {
    profile.validate()?;
    let layout = weight_atlas_layout(root, patch, current, previous, profile.max_active_layers)?;
    let side = root.grid.weight_cells + 1;
    let samples = side as usize * side as usize;
    let bytes = samples as u64 * 4 * layout.sources.len() as u64;
    if side > profile.max_texture_dimension
        || bytes > profile.max_page_texture_bytes
        || bytes > profile.max_preparation_bytes
    {
        return Err(Error::BudgetExceeded(
            "terrain temporal weight atlas budget".into(),
        ));
    }
    let mut rgba = vec![0; bytes as usize];
    for (slice, source) in layout.sources.iter().enumerate() {
        let weights = source.weights;
        if weights.palette.is_empty()
            || !weights.palette.windows(2).all(|p| p[0] < p[1])
            || weights.weights.len() != weights.palette.len() * samples
        {
            return Err(invalid("terrain weight source palette or dimensions"));
        }
        for sample in 0..samples {
            let mut sum = 0u32;
            for (channel, id) in weights.palette.iter().enumerate() {
                let value = weights.weights[channel * samples + sample];
                sum += u32::from(value);
                let output = layout.palette.binary_search(id).expect("palette union");
                rgba[(slice * samples + sample) * 4 + output] = value;
            }
            if sum != 255 {
                return Err(invalid("terrain weight sum must be 255"));
            }
        }
    }
    Ok(TerrainWeightAtlas {
        side,
        palette: layout.palette,
        rgba,
        rects: layout.rects,
        lods: layout.lods,
        current_count: layout.current_count,
        previous_count: layout.previous_count,
    })
}

/// Check structural publication limits without allocating or copying any RGBA
/// payload. The renderer applies its separate texture/preparation byte budgets.
pub fn validate_weight_atlas_sources(
    root: &Root,
    patch: PageCoord,
    current: &[TerrainWeightSource<'_>],
    previous: &[TerrainWeightSource<'_>],
    max_active_layers: usize,
) -> crate::Result<()> {
    weight_atlas_layout(root, patch, current, previous, max_active_layers).map(|_| ())
}

struct WeightAtlasLayout<'a> {
    sources: Vec<TerrainWeightSource<'a>>,
    palette: Vec<u32>,
    rects: Vec<[f32; 4]>,
    lods: Vec<u32>,
    current_count: u32,
    previous_count: u32,
}

fn weight_atlas_layout<'a>(
    root: &Root,
    patch: PageCoord,
    current: &[TerrainWeightSource<'a>],
    previous: &[TerrainWeightSource<'a>],
    max_active_layers: usize,
) -> crate::Result<WeightAtlasLayout<'a>> {
    if !(1..=4).contains(&max_active_layers) {
        return Err(invalid("unsupported terrain material layer profile"));
    }
    root.grid.validate()?;
    root.base_tile_bounds.validate()?;
    let bounds = patch.base_cell_bounds(&root.grid)?;
    let select = |field: &[TerrainWeightSource<'_>]| -> crate::Result<Vec<usize>> {
        let mut finest_inside = None;
        for source in field {
            let b = source.coord.base_cell_bounds(&root.grid)?;
            if b.min_x < bounds.max_x_exclusive
                && b.max_x_exclusive > bounds.min_x
                && b.min_z < bounds.max_z_exclusive
                && b.max_z_exclusive > bounds.min_z
            {
                finest_inside = Some(
                    finest_inside.map_or(source.coord.lod, |lod: u32| lod.min(source.coord.lod)),
                );
            }
        }
        let mut selected = Vec::new();
        for (index, source) in field.iter().enumerate() {
            let b = source.coord.base_cell_bounds(&root.grid)?;
            let inside = b.min_x < bounds.max_x_exclusive
                && b.max_x_exclusive > bounds.min_x
                && b.min_z < bounds.max_z_exclusive
                && b.max_z_exclusive > bounds.min_z;
            // A strictly finer exterior source cannot own a closed boundary:
            // every interior owner sorts before it. Nor can it correct an
            // interior owner, since the shader only walks to coarser sources.
            // Keep equal/coarser collars, including recursive corner correction.
            // This is independent of W: even W=1 retains its full wide collar.
            if !inside && finest_inside.is_some_and(|lod| source.coord.lod < lod) {
                continue;
            }
            // Retain corners and any source whose one-texel band can reach the
            // patch. This also covers a tiny patch inside a much coarser old field.
            let denominator = i128::from(root.grid.weight_cells);
            let band = (i128::from(b.max_x_exclusive) - i128::from(b.min_x) + denominator - 1)
                / denominator;
            if i128::from(b.min_x) <= i128::from(bounds.max_x_exclusive) + band
                && i128::from(b.max_x_exclusive) >= i128::from(bounds.min_x) - band
                && i128::from(b.min_z) <= i128::from(bounds.max_z_exclusive) + band
                && i128::from(b.max_z_exclusive) >= i128::from(bounds.min_z) - band
            {
                selected.push(index);
            }
        }
        selected.sort_by_key(|&i| (std::cmp::Reverse(field[i].coord.lod), field[i].coord));
        if selected
            .windows(2)
            .any(|pair| field[pair[0]].coord == field[pair[1]].coord)
        {
            return Err(invalid("duplicate terrain weight source"));
        }
        Ok(selected)
    };
    let current_ids = select(current)?;
    let previous_ids = select(previous)?;
    if current_ids.is_empty() || (!previous.is_empty() && previous_ids.is_empty()) {
        return Err(invalid("terrain weight field does not cover patch"));
    }
    let sources: Vec<_> = current_ids
        .iter()
        .map(|&i| current[i])
        .chain(previous_ids.iter().map(|&i| previous[i]))
        .collect();
    if sources.len() > TERRAIN_MAX_WEIGHT_SOURCES {
        return Err(Error::BudgetExceeded(
            "terrain weight source profile".into(),
        ));
    }
    let palette: Vec<_> = sources
        .iter()
        .flat_map(|s| s.weights.palette.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if palette.is_empty() || palette.len() > max_active_layers {
        return Err(Error::BudgetExceeded(
            "terrain transition active layer profile".into(),
        ));
    }
    if palette
        .iter()
        .any(|id| !root.layers.iter().any(|l| l.id == *id))
    {
        return Err(invalid("unknown terrain weight layer"));
    }
    let mut rects = Vec::with_capacity(sources.len());
    let mut lods = Vec::with_capacity(sources.len());
    let span = i128::from(bounds.max_x_exclusive) - i128::from(bounds.min_x);
    for source in &sources {
        let b = source.coord.base_cell_bounds(&root.grid)?;
        let x = |value: i64| {
            ((i128::from(value) - i128::from(bounds.min_x)) as f64 / span as f64) as f32
        };
        let z = |value: i64| {
            ((i128::from(value) - i128::from(bounds.min_z)) as f64 / span as f64) as f32
        };
        rects.push([
            x(b.min_x),
            z(b.min_z),
            x(b.max_x_exclusive),
            z(b.max_z_exclusive),
        ]);
        lods.push(source.coord.lod);
    }
    // Coarse geometry can extend beyond the dataset. Finer material pages do
    // not exist there and coverage has removed those triangles. Require the
    // complete in-domain rectangle, without requesting fictitious outside pages.
    let n = i128::from(root.grid.tile_cells);
    let relative = |tile: i64, minimum: i64| {
        (((i128::from(tile) * n - i128::from(minimum)) as f64 / span as f64) as f32).clamp(0., 1.)
    };
    let domain = [
        relative(root.base_tile_bounds.min_x, bounds.min_x),
        relative(root.base_tile_bounds.min_z, bounds.min_z),
        relative(root.base_tile_bounds.max_x_exclusive, bounds.min_x),
        relative(root.base_tile_bounds.max_z_exclusive, bounds.min_z),
    ];
    if domain[0] >= domain[2] || domain[1] >= domain[3] {
        return Err(invalid("terrain material patch is outside the dataset"));
    }
    // A missing in-domain quadrant must fail before publication, never default
    // to a layer. Subdivide at all source rectangle edges to test their union.
    for (start, count) in [
        (0, current_ids.len()),
        (current_ids.len(), previous_ids.len()),
    ] {
        if count == 0 {
            continue;
        }
        let field = &rects[start..start + count];
        let mut xs = vec![domain[0], domain[2]];
        let mut zs = vec![domain[1], domain[3]];
        for r in field {
            xs.extend([
                r[0].clamp(domain[0], domain[2]),
                r[2].clamp(domain[0], domain[2]),
            ]);
            zs.extend([
                r[1].clamp(domain[1], domain[3]),
                r[3].clamp(domain[1], domain[3]),
            ]);
        }
        xs.sort_by(f32::total_cmp);
        xs.dedup();
        zs.sort_by(f32::total_cmp);
        zs.dedup();
        for x in xs.windows(2) {
            for z in zs.windows(2) {
                let u = (x[0] + x[1]) * 0.5;
                let v = (z[0] + z[1]) * 0.5;
                if !field
                    .iter()
                    .any(|r| u >= r[0] && u <= r[2] && v >= r[1] && v <= r[3])
                {
                    return Err(invalid("terrain weight field has missing coverage"));
                }
            }
        }
    }
    Ok(WeightAtlasLayout {
        sources,
        palette,
        rects,
        lods,
        current_count: current_ids.len() as u32,
        previous_count: previous_ids.len() as u32,
    })
}
