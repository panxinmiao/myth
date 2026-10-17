use crate::{
    COVR, DirectoryEntry, Error, FourCc, HGHT, MAX_PAYLOAD_BYTES, PageKey, PageMetadata, REQUIRED,
    Result, Root, WGHT, sha256,
};
use crate::{
    error::invalid,
    format::{read_i64, read_u16, read_u32},
};
use std::io::{Cursor, Read};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeightPage {
    pub ticks: Vec<i64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Coverage {
    Solid = 0,
    Hole = 1,
    Outside = 2,
    Mixed = 3,
}
impl Coverage {
    #[must_use]
    pub fn reduce(children: [Self; 4]) -> Self {
        if children[0] != Self::Mixed && children.iter().all(|c| *c == children[0]) {
            children[0]
        } else {
            Self::Mixed
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoveragePage {
    pub cells: Vec<Coverage>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPage {
    pub palette: Vec<u32>,
    pub weights: Vec<u8>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PagePayload {
    Height(HeightPage),
    Coverage(CoveragePage),
    Weight(WeightPage),
}
impl PagePayload {
    #[must_use]
    pub fn kind(&self) -> FourCc {
        match self {
            Self::Height(_) => HGHT,
            Self::Coverage(_) => COVR,
            Self::Weight(_) => WGHT,
        }
    }
    pub fn validate(&self, root: &Root, key: PageKey) -> Result<()> {
        root.grid.validate()?;
        key.coord.validate(&root.grid)?;
        root.base_tile_bounds.validate()?;
        if self.kind() != key.kind || !root.contains_page(key.coord)? {
            return Err(invalid("payload kind or coordinate mismatch"));
        }
        match self {
            Self::Height(p) => {
                if p.ticks.len() != root.grid.height_sample_count() {
                    return Err(invalid("height sample count"));
                }
                for &tick in &p.ticks {
                    crate::schema::check_address(i128::from(tick))?;
                    if !(tick as f64 * root.grid.height_quantum_m).is_finite() {
                        return Err(invalid("non-finite reconstructed height"));
                    }
                }
                let min = *p.ticks.iter().min().expect("nonempty grid");
                let max = *p.ticks.iter().max().expect("nonempty grid");
                if i128::from(max) - i128::from(min) > i128::from(u32::MAX) {
                    return Err(invalid("height range exceeds u32 delta"));
                }
            }
            Self::Coverage(p) => {
                if p.cells.len() != root.grid.cell_count() {
                    return Err(invalid("coverage cell count"));
                }
                let bounds = key.coord.base_cell_bounds(&root.grid)?;
                let step = 1_i64 << key.coord.lod;
                let cell_count = i64::from(root.grid.tile_cells);
                let domain = [
                    root.base_tile_bounds.min_x * cell_count,
                    root.base_tile_bounds.min_z * cell_count,
                    root.base_tile_bounds.max_x_exclusive * cell_count,
                    root.base_tile_bounds.max_z_exclusive * cell_count,
                ];
                for (index, &state) in p.cells.iter().enumerate() {
                    if key.coord.lod == 0 && state == Coverage::Mixed {
                        return Err(invalid("LOD0 cannot contain MIXED coverage"));
                    }
                    let index = i64::try_from(index).expect("validated cell count");
                    let x = bounds.min_x + (index % cell_count) * step;
                    let z = bounds.min_z + (index / cell_count) * step;
                    let outside = x + step <= domain[0]
                        || z + step <= domain[1]
                        || x >= domain[2]
                        || z >= domain[3];
                    let partial = x < domain[0]
                        || z < domain[1]
                        || x + step > domain[2]
                        || z + step > domain[3];
                    if outside && state != Coverage::Outside {
                        return Err(invalid("outside-domain cell must be OUTSIDE"));
                    }
                    if partial && !outside && !matches!(state, Coverage::Outside | Coverage::Mixed)
                    {
                        return Err(invalid(
                            "partial-domain coarse cell cannot be SOLID or HOLE",
                        ));
                    }
                }
            }
            Self::Weight(p) => {
                let count = p.palette.len();
                let samples = root.grid.weight_sample_count();
                if !(1..=256).contains(&count)
                    || count > root.layers.len()
                    || !p.palette.windows(2).all(|p| p[0] < p[1])
                {
                    return Err(invalid("invalid weight palette"));
                }
                if p.weights.len() != count * samples
                    || 4 + count * 4 + p.weights.len() > MAX_PAYLOAD_BYTES as usize
                {
                    return Err(invalid("weight sample count or byte limit"));
                }
                for id in &p.palette {
                    if root.layers.binary_search_by_key(id, |l| l.id).is_err() {
                        return Err(invalid("weight palette references unknown layer"));
                    }
                }
                for sample in 0..samples {
                    let sum: u32 = (0..count)
                        .map(|l| u32::from(p.weights[l * samples + sample]))
                        .sum();
                    if sum != 255 {
                        return Err(invalid("weight sum must be 255 at every sample"));
                    }
                }
            }
        }
        Ok(())
    }
}
pub fn encode_page_payload(root: &Root, key: PageKey, payload: &PagePayload) -> Result<Vec<u8>> {
    payload.validate(root, key)?;
    let mut out = Vec::new();
    match payload {
        PagePayload::Height(p) => {
            let base = *p.ticks.iter().min().expect("validated");
            let max = *p.ticks.iter().max().expect("validated");
            let narrow = max - base <= i64::from(u16::MAX);
            out.extend_from_slice(&base.to_le_bytes());
            out.extend_from_slice(&(if narrow { 1_u32 } else { 2_u32 }).to_le_bytes());
            for tick in &p.ticks {
                let delta = (*tick - base) as u32;
                if narrow {
                    out.extend_from_slice(&(delta as u16).to_le_bytes());
                } else {
                    out.extend_from_slice(&delta.to_le_bytes());
                }
            }
        }
        PagePayload::Coverage(p) => {
            out.resize(p.cells.len().div_ceil(4), 0);
            for (i, state) in p.cells.iter().enumerate() {
                out[i / 4] |= (*state as u8) << (2 * (i % 4));
            }
        }
        PagePayload::Weight(p) => {
            out.extend_from_slice(&(p.palette.len() as u32).to_le_bytes());
            for id in &p.palette {
                out.extend_from_slice(&id.to_le_bytes());
            }
            out.extend_from_slice(&p.weights);
        }
    }
    if out.len() as u64 > MAX_PAYLOAD_BYTES {
        return Err(Error::BudgetExceeded("encoded payload".into()));
    }
    Ok(out)
}
pub fn decode_raw_page(root: &Root, key: PageKey, bytes: &[u8]) -> Result<PagePayload> {
    root.grid.validate()?;
    key.coord.validate(&root.grid)?;
    if bytes.len() as u64 > MAX_PAYLOAD_BYTES {
        return Err(Error::BudgetExceeded("decoded payload".into()));
    }
    let payload = match key.kind {
        HGHT => {
            let base = read_i64(bytes, 0)?;
            let encoding = read_u32(bytes, 8)?;
            let width = match encoding {
                1 => 2,
                2 => 4,
                _ => return Err(Error::Unsupported("height scalar encoding".into())),
            };
            let samples = root.grid.height_sample_count();
            if bytes.len() != 12 + samples * width {
                return Err(invalid("HGHT exact length"));
            }
            let mut ticks = Vec::with_capacity(samples);
            for i in 0..samples {
                let delta = if width == 2 {
                    u32::from(read_u16(bytes, 12 + i * 2)?)
                } else {
                    read_u32(bytes, 12 + i * 4)?
                };
                ticks.push(
                    base.checked_add(i64::from(delta))
                        .ok_or_else(|| invalid("height reconstruction overflow"))?,
                );
            }
            if ticks.iter().copied().min() != Some(base) {
                return Err(invalid("HGHT base is not minimum sample"));
            }
            if encoding == 2 && ticks.iter().all(|t| *t - base <= i64::from(u16::MAX)) {
                return Err(invalid("HGHT did not use smallest delta encoding"));
            }
            PagePayload::Height(HeightPage { ticks })
        }
        COVR => {
            let count = root.grid.cell_count();
            if bytes.len() != count.div_ceil(4) {
                return Err(invalid("COVR exact length"));
            }
            let cells = (0..count)
                .map(|i| match (bytes[i / 4] >> (2 * (i % 4))) & 3 {
                    0 => Coverage::Solid,
                    1 => Coverage::Hole,
                    2 => Coverage::Outside,
                    _ => Coverage::Mixed,
                })
                .collect();
            if !count.is_multiple_of(4)
                && bytes.last().is_some_and(|b| *b >> (2 * (count % 4)) != 0)
            {
                return Err(invalid("COVR trailing bits"));
            }
            PagePayload::Coverage(CoveragePage { cells })
        }
        WGHT => {
            let count = read_u32(bytes, 0)? as usize;
            if !(1..=256).contains(&count) {
                return Err(invalid("weight palette count"));
            }
            let expected = 4 + count * 4 + count * root.grid.weight_sample_count();
            if bytes.len() != expected {
                return Err(invalid("WGHT exact length"));
            }
            let mut palette = Vec::with_capacity(count);
            for i in 0..count {
                palette.push(read_u32(bytes, 4 + i * 4)?);
            }
            PagePayload::Weight(WeightPage {
                palette,
                weights: bytes[4 + count * 4..].to_vec(),
            })
        }
        other => return Err(Error::Unsupported(format!("payload kind {other}"))),
    };
    payload.validate(root, key)?;
    Ok(payload)
}

/// Decodes one independently compressed payload after the caller has validated its index.
pub fn decode_page(root: &Root, entry: &DirectoryEntry, stored: &[u8]) -> Result<PagePayload> {
    if entry.payload_schema != 1 || !entry.key.kind.is_core() {
        return Err(Error::Unsupported("payload kind/schema".into()));
    }
    if entry.flags != REQUIRED {
        return Err(invalid("core payload flags"));
    }
    if entry.decoded_bytes > MAX_PAYLOAD_BYTES || entry.stored_bytes > MAX_PAYLOAD_BYTES {
        return Err(Error::BudgetExceeded("page decode limit".into()));
    }
    if stored.len() as u64 != entry.stored_bytes {
        return Err(invalid("stored payload length"));
    }
    let raw = match entry.compression {
        0 => {
            if entry.stored_bytes != entry.decoded_bytes {
                return Err(invalid("RAW lengths"));
            }
            stored.to_vec()
        }
        1 => {
            // Check the frame boundary before decompression; no concatenation or trailing bytes.
            let size = zstd::zstd_safe::find_frame_compressed_size(stored)
                .map_err(|e| invalid(format!("invalid ZSTD frame: {e}")))?;
            if size != stored.len() {
                return Err(invalid("ZSTD concatenated frame or trailing bytes"));
            }
            if stored.get(0..4) != Some(&[0x28, 0xb5, 0x2f, 0xfd]) {
                return Err(invalid("ZSTD must be a normal frame"));
            }
            if zstd::zstd_safe::get_dict_id_from_frame(stored).is_some() {
                return Err(invalid("ZSTD dictionaries are prohibited"));
            }
            let mut decoder =
                zstd::stream::read::Decoder::with_buffer(Cursor::new(stored))?.single_frame();
            decoder.window_log_max(26)?;
            let mut output = Vec::with_capacity(entry.decoded_bytes as usize);
            decoder
                .take(entry.decoded_bytes + 1)
                .read_to_end(&mut output)?;
            if output.len() as u64 != entry.decoded_bytes {
                return Err(invalid("ZSTD decoded length mismatch"));
            }
            output
        }
        codec => return Err(Error::Unsupported(format!("compression {codec}"))),
    };
    if sha256(&raw) != entry.payload_sha256 {
        return Err(invalid("payload SHA-256 mismatch"));
    }
    let payload = decode_raw_page(root, entry.key, &raw)?;
    validate_page_metadata(root, entry.key, &payload, entry.metadata)?;
    Ok(payload)
}
pub fn validate_page_metadata(
    root: &Root,
    key: PageKey,
    payload: &PagePayload,
    metadata: PageMetadata,
) -> Result<()> {
    metadata.validate(key, &root.grid)?;
    if let PagePayload::Height(p) = payload
        && p.ticks
            .iter()
            .any(|h| *h < metadata.min_height_tick || *h > metadata.max_height_tick)
    {
        return Err(invalid("stored heights exceed directory bounds"));
    }
    if let PagePayload::Coverage(p) = payload
        && !p.cells.contains(&Coverage::Mixed)
        && metadata.coverage_error_m != 0.
    {
        return Err(invalid("coverage error without MIXED cells"));
    }
    Ok(())
}
