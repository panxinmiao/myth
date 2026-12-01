//! Lossless animation samples (`.myth-animation`). Clip/track descriptions and
//! scene bindings live in scene JSON. This format only owns sample arrays.
//!
//! Version 1: 24-byte header, 40-byte records, then contiguous little-endian
//! IEEE-754 f32 arrays. Records contain kind, width, key/row counts and absolute
//! offsets. Canonical contiguous ranges prevent aliasing and hidden payloads.

pub const MAX_NATIVE_ANIMATION_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_DECODED_ANIMATION_BYTES: u64 = 512 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"MYTHANIM";
const VERSION: u32 = 1;
const HEADER: usize = 24;
const RECORD: usize = 40;
const MAX_TRACKS: usize = 100_000;
const MAX_KEYS: u64 = 1_000_000;

#[derive(Debug, thiserror::Error)]
#[error("invalid native animation: {0}")]
pub struct NativeAnimationError(String);
type Result<T> = std::result::Result<T, NativeAnimationError>;

#[derive(Debug, Clone, PartialEq)]
pub enum NativeAnimationValues {
    Vector3(Vec<[f32; 3]>),
    Quaternion(Vec<[f32; 4]>),
    MorphWeights(Vec<Vec<f32>>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeAnimationTrack {
    pub times: Vec<f32>,
    pub values: NativeAnimationValues,
}

#[derive(Clone, Copy)]
pub enum NativeAnimationValuesRef<'a> {
    Vector3(&'a [[f32; 3]]),
    Quaternion(&'a [[f32; 4]]),
    MorphWeights(&'a [Vec<f32>]),
}

pub struct NativeAnimationTrackRef<'a> {
    pub times: &'a [f32],
    pub values: NativeAnimationValuesRef<'a>,
}

impl<'a> From<&'a NativeAnimationTrack> for NativeAnimationTrackRef<'a> {
    fn from(track: &'a NativeAnimationTrack) -> Self {
        Self {
            times: &track.times,
            values: match &track.values {
                NativeAnimationValues::Vector3(values) => NativeAnimationValuesRef::Vector3(values),
                NativeAnimationValues::Quaternion(values) => {
                    NativeAnimationValuesRef::Quaternion(values)
                }
                NativeAnimationValues::MorphWeights(values) => {
                    NativeAnimationValuesRef::MorphWeights(values)
                }
            },
        }
    }
}

fn invalid(message: impl Into<String>) -> NativeAnimationError {
    NativeAnimationError(message.into())
}

#[derive(Clone, Copy)]
struct Layout {
    kind: u32,
    width: u32,
    keys: u64,
    rows: u64,
    times: u64,
    values: u64,
}

impl Layout {
    fn sample_bytes(self) -> Result<u64> {
        self.rows
            .checked_mul(u64::from(self.width))
            .and_then(|value| value.checked_add(self.keys))
            .and_then(|value| value.checked_mul(4))
            .ok_or_else(|| invalid("sample size overflow"))
    }

    fn decoded_bytes(self) -> Result<u64> {
        let rows_overhead = if self.kind == 3 {
            self.rows
                .checked_mul(std::mem::size_of::<Vec<f32>>() as u64)
                .ok_or_else(|| invalid("Morph allocation size overflow"))?
        } else {
            0
        };
        self.sample_bytes()?
            .checked_add(rows_overhead)
            .and_then(|value| value.checked_add(std::mem::size_of::<NativeAnimationTrack>() as u64))
            .ok_or_else(|| invalid("decoded size overflow"))
    }

    fn validate(self) -> Result<()> {
        if self.keys == 0
            || self.keys > MAX_KEYS
            || (self.rows != self.keys && self.rows != self.keys * 3)
        {
            return Err(invalid("invalid sample counts"));
        }
        if !matches!((self.kind, self.width), (1, 3) | (2, 4) | (3, 1..)) {
            return Err(invalid("invalid value kind or width"));
        }
        Ok(())
    }
}

pub fn encode_animation(tracks: &[NativeAnimationTrack]) -> Result<Vec<u8>> {
    encode_animation_refs(
        &tracks
            .iter()
            .map(NativeAnimationTrackRef::from)
            .collect::<Vec<_>>(),
    )
}

/// Borrow input arrays while encoding; large authoring documents need no copy.
pub fn encode_animation_refs(tracks: &[NativeAnimationTrackRef<'_>]) -> Result<Vec<u8>> {
    if tracks.len() > MAX_TRACKS {
        return Err(invalid("too many tracks"));
    }
    let table_end = HEADER + tracks.len() * RECORD;
    let mut offset = table_end as u64;
    let mut decoded_bytes = 0_u64;
    let mut layouts = Vec::with_capacity(tracks.len());
    for track in tracks {
        if track.times.iter().any(|v| !v.is_finite() || *v < 0.0)
            || track.times.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid("times must be finite, nonnegative and increasing"));
        }
        let (kind, width, rows) = match track.values {
            NativeAnimationValuesRef::Vector3(values) => (1, 3, values.len()),
            NativeAnimationValuesRef::Quaternion(values) => (2, 4, values.len()),
            NativeAnimationValuesRef::MorphWeights(values) => {
                let width = values.first().map_or(0, Vec::len);
                if values.iter().any(|row| row.len() != width) {
                    return Err(invalid("inconsistent Morph width"));
                }
                (
                    3,
                    u32::try_from(width).map_err(|_| invalid("Morph width overflow"))?,
                    values.len(),
                )
            }
        };
        let layout = Layout {
            kind,
            width,
            keys: track.times.len() as u64,
            rows: rows as u64,
            times: offset,
            values: offset + track.times.len() as u64 * 4,
        };
        layout.validate()?;
        offset = offset
            .checked_add(layout.sample_bytes()?)
            .ok_or_else(|| invalid("file size overflow"))?;
        decoded_bytes = decoded_bytes
            .checked_add(layout.decoded_bytes()?)
            .ok_or_else(|| invalid("decoded size overflow"))?;
        if offset > MAX_NATIVE_ANIMATION_BYTES || decoded_bytes > MAX_DECODED_ANIMATION_BYTES {
            return Err(invalid(
                "animation exceeds its byte or decoded allocation budget",
            ));
        }
        layouts.push(layout);
    }
    let mut bytes =
        Vec::with_capacity(usize::try_from(offset).map_err(|_| invalid("host size overflow"))?);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(
        &u32::try_from(tracks.len())
            .expect("bounded tracks")
            .to_le_bytes(),
    );
    bytes.extend_from_slice(&offset.to_le_bytes());
    for layout in layouts {
        bytes.extend_from_slice(&layout.kind.to_le_bytes());
        bytes.extend_from_slice(&layout.width.to_le_bytes());
        for value in [layout.keys, layout.rows, layout.times, layout.values] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for track in tracks {
        append_floats(&mut bytes, track.times.iter().copied())?;
        match track.values {
            NativeAnimationValuesRef::Vector3(values) => {
                append_floats(&mut bytes, values.iter().flatten().copied())?;
            }
            NativeAnimationValuesRef::Quaternion(values) => {
                append_floats(&mut bytes, values.iter().flatten().copied())?;
            }
            NativeAnimationValuesRef::MorphWeights(values) => {
                append_floats(&mut bytes, values.iter().flatten().copied())?;
            }
        }
    }
    Ok(bytes)
}

fn append_floats(bytes: &mut Vec<u8>, values: impl Iterator<Item = f32>) -> Result<()> {
    for value in values {
        if !value.is_finite() {
            return Err(invalid("nonfinite sample"));
        }
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked header/table"),
    )
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked header/table"),
    )
}

fn layouts(bytes: &[u8]) -> Result<Vec<Layout>> {
    if bytes.len() < HEADER
        || bytes.len() as u64 > MAX_NATIVE_ANIMATION_BYTES
        || &bytes[..8] != MAGIC
        || u32_at(bytes, 8) != VERSION
        || u64_at(bytes, 16) != bytes.len() as u64
    {
        return Err(invalid("invalid header, version or file length"));
    }
    let count = u32_at(bytes, 12) as usize;
    if count > MAX_TRACKS || HEADER + count * RECORD > bytes.len() {
        return Err(invalid("invalid track table"));
    }
    let mut offset = (HEADER + count * RECORD) as u64;
    let mut decoded_bytes = 0_u64;
    let mut result = Vec::with_capacity(count);
    for index in 0..count {
        let at = HEADER + index * RECORD;
        let layout = Layout {
            kind: u32_at(bytes, at),
            width: u32_at(bytes, at + 4),
            keys: u64_at(bytes, at + 8),
            rows: u64_at(bytes, at + 16),
            times: u64_at(bytes, at + 24),
            values: u64_at(bytes, at + 32),
        };
        layout.validate()?;
        if layout.times != offset || layout.values != offset + layout.keys * 4 {
            return Err(invalid("noncanonical or overlapping sample ranges"));
        }
        offset = offset
            .checked_add(layout.sample_bytes()?)
            .ok_or_else(|| invalid("range overflow"))?;
        decoded_bytes = decoded_bytes
            .checked_add(layout.decoded_bytes()?)
            .ok_or_else(|| invalid("decoded size overflow"))?;
        if offset > bytes.len() as u64 || decoded_bytes > MAX_DECODED_ANIMATION_BYTES {
            return Err(invalid(
                "sample range or decoded allocation budget exceeded",
            ));
        }
        result.push(layout);
    }
    if offset != bytes.len() as u64 {
        return Err(invalid("unreferenced trailing sample bytes"));
    }
    Ok(result)
}

/// Allocation estimate includes Morph row-vector overhead, not only raw floats.
pub fn decoded_animation_bytes(bytes: &[u8]) -> Result<u64> {
    layouts(bytes)?
        .iter()
        .try_fold(0_u64, |sum, layout| Ok(sum + layout.decoded_bytes()?))
}

pub fn decode_animation(bytes: &[u8]) -> Result<Vec<NativeAnimationTrack>> {
    let layouts = layouts(bytes)?;
    let mut tracks = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let start = usize::try_from(layout.times).map_err(|_| invalid("host offset overflow"))?;
        let values_start =
            usize::try_from(layout.values).map_err(|_| invalid("host offset overflow"))?;
        let end = usize::try_from(layout.times + layout.sample_bytes()?)
            .map_err(|_| invalid("host offset overflow"))?;
        let times = floats(&bytes[start..values_start])?;
        if times.iter().any(|v| *v < 0.0) || times.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid("times must be nonnegative and strictly increasing"));
        }
        let rows = &bytes[values_start..end];
        let values = match layout.kind {
            1 => NativeAnimationValues::Vector3(
                rows.as_chunks::<12>()
                    .0
                    .iter()
                    .map(|row| float_array::<3>(row))
                    .collect::<Result<_>>()?,
            ),
            2 => NativeAnimationValues::Quaternion(
                rows.as_chunks::<16>()
                    .0
                    .iter()
                    .map(|row| float_array::<4>(row))
                    .collect::<Result<_>>()?,
            ),
            3 => NativeAnimationValues::MorphWeights(
                rows.chunks_exact(layout.width as usize * 4)
                    .map(floats)
                    .collect::<Result<_>>()?,
            ),
            _ => unreachable!("validated value kind"),
        };
        tracks.push(NativeAnimationTrack { times, values });
    }
    Ok(tracks)
}

fn float_array<const N: usize>(bytes: &[u8]) -> Result<[f32; N]> {
    let mut values = [0.0; N];
    for (value, &raw) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *value = f32::from_le_bytes(raw);
        if !value.is_finite() {
            return Err(invalid("nonfinite sample"));
        }
    }
    Ok(values)
}
fn floats(bytes: &[u8]) -> Result<Vec<f32>> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|raw| float_array::<1>(raw).map(|value| value[0]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_roundtrip_bit_exact_including_cubic_tangents_and_signed_zero() {
        let tracks = vec![
            NativeAnimationTrack {
                times: vec![-0.0, 0.1],
                values: NativeAnimationValues::Vector3(vec![[0.1, -0.0, f32::MIN_POSITIVE]; 2]),
            },
            NativeAnimationTrack {
                times: vec![0.0, 1.0],
                values: NativeAnimationValues::Quaternion(vec![[0.3, -0.2, 0.0, 0.0]; 6]),
            },
            NativeAnimationTrack {
                times: vec![0.0, 1.0],
                values: NativeAnimationValues::MorphWeights(vec![vec![0.1, -0.0, -0.3]; 6]),
            },
        ];
        let encoded = encode_animation(&tracks).unwrap();
        let decoded = decode_animation(&encoded).unwrap();
        assert_eq!(encode_animation(&decoded).unwrap(), encoded);
        assert_eq!(decoded[0].times[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(decoded, tracks);
    }

    #[test]
    fn malformed_tables_and_samples_are_rejected_before_unbounded_allocation() {
        let valid = encode_animation(&[NativeAnimationTrack {
            times: vec![0.0],
            values: NativeAnimationValues::Vector3(vec![[0.0; 3]]),
        }])
        .unwrap();
        for offset in [
            0,
            8,
            12,
            16,
            HEADER,
            HEADER + 4,
            HEADER + 8,
            HEADER + 16,
            HEADER + 24,
            HEADER + 32,
        ] {
            let mut bytes = valid.clone();
            bytes[offset..offset + 4].fill(255);
            assert!(decode_animation(&bytes).is_err(), "offset {offset}");
        }
        for len in [0, 7, HEADER - 1, valid.len() - 1] {
            assert!(decode_animation(&valid[..len]).is_err());
        }
        let mut nonfinite = valid;
        let end = nonfinite.len();
        nonfinite[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_animation(&nonfinite).is_err());
    }
}
