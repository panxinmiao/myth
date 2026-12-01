//! Lossless resident Gaussian assets (`.myth-gaussian`).
//!
//! Version 1 is little-endian binary: appearance settings and axis basis, shared
//! SH tables, then packed pages with optional SH indices. Dense data never enters
//! JSON. Source/GPU identities are regenerated. Streaming metadata and codebook
//! pages must retain their original source; this format never silently transcodes.

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec3;
use myth_resources::{
    GaussianAsset, GaussianAssetSettings, GaussianColorSpace, GaussianPackedV1Page,
    GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId, GaussianShTable,
    GaussianSourceBasis,
};

pub const MAX_NATIVE_GAUSSIAN_BYTES: u64 = 512 * 1024 * 1024;
const MAX_PAGES: usize = 65_536;
const MAGIC: &[u8; 8] = b"MYTHGS\0\0";
const VERSION: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum NativeGaussianError {
    #[error("invalid native Gaussian: {0}")]
    Invalid(String),
    #[error("unsupported native Gaussian: {0}")]
    Unsupported(String),
}

type Result<T> = std::result::Result<T, NativeGaussianError>;

fn invalid(message: impl std::fmt::Display) -> NativeGaussianError {
    NativeGaussianError::Invalid(message.to_string())
}

/// Encode exact packed words and table sharing without changing precision.
pub fn encode_gaussian(asset: &GaussianAsset) -> Result<Vec<u8>> {
    if asset.is_streaming_metadata() {
        return Err(NativeGaussianError::Unsupported(
            "streaming assets need their portable source".into(),
        ));
    }
    if asset.pages().is_empty() || asset.pages().len() > MAX_PAGES {
        return Err(invalid("asset needs 1..=65536 resident pages"));
    }
    let mut tables = Vec::new();
    let mut table_ids = HashMap::new();
    for page in asset.pages() {
        let GaussianPageEncoding::MythPackedV1(packed) = page.encoding() else {
            return Err(NativeGaussianError::Unsupported(
                "version 1 requires MythPackedV1 pages".into(),
            ));
        };
        table_ids
            .entry(packed.sh_table().identity())
            .or_insert_with(|| {
                let id = tables.len();
                tables.push(packed.sh_table());
                id
            });
    }
    let mut writer = Writer(Vec::new());
    writer.0.extend_from_slice(MAGIC);
    writer.word(VERSION)?;
    let settings = asset.settings();
    writer.word(u32::from(settings.mip_splatting))?;
    writer.word(settings.kernel_size.to_bits())?;
    let axes = asset.source_basis().signed_axes();
    writer.0.extend(axes.map(|axis| axis.to_le_bytes()[0]));
    writer.0.push(match settings.color_space {
        GaussianColorSpace::SrgbRec709Display => 0,
        GaussianColorSpace::LinRec709Display => 1,
    });
    writer.count(asset.pages().len())?;
    writer.count(tables.len())?;
    for table in &tables {
        writer.word(table.degree())?;
        writer.count(table.words().len())?;
        writer.words(table.words().iter().copied())?;
    }
    for page in asset.pages() {
        let GaussianPageEncoding::MythPackedV1(packed) = page.encoding() else {
            unreachable!()
        };
        writer.word(page.id().index())?;
        writer
            .0
            .extend_from_slice(&page.point_offset().to_le_bytes());
        writer.words(
            page.aabb_min()
                .to_array()
                .into_iter()
                .chain(page.aabb_max().to_array())
                .map(f32::to_bits),
        )?;
        writer.word(u32::from(page.lod()))?;
        writer.count(table_ids[&packed.sh_table().identity()])?;
        writer.count(packed.splats().len())?;
        writer.word(u32::from(packed.sh_indices().is_some()))?;
        writer.words(packed.splats().iter().flat_map(|splat| splat.words))?;
        if let Some(indices) = packed.sh_indices() {
            writer.words(indices.iter().copied())?;
        }
    }
    Ok(writer.0)
}

struct Writer(Vec<u8>);

impl Writer {
    fn word(&mut self, value: u32) -> Result<()> {
        if self.0.len() as u64 + 4 > MAX_NATIVE_GAUSSIAN_BYTES {
            return Err(invalid("file exceeds 512 MiB"));
        }
        self.0.extend_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn count(&mut self, value: usize) -> Result<()> {
        self.word(u32::try_from(value).map_err(invalid)?)
    }

    fn words(&mut self, words: impl Iterator<Item = u32>) -> Result<()> {
        for word in words {
            self.word(word)?;
        }
        Ok(())
    }
}

/// Decode with bounds and runtime semantic validation before publishing an asset.
pub fn decode_gaussian(bytes: &[u8]) -> Result<GaussianAsset> {
    if bytes.len() as u64 > MAX_NATIVE_GAUSSIAN_BYTES || bytes.len() < 32 || &bytes[..8] != MAGIC {
        return Err(invalid("invalid header or file size"));
    }
    let mut reader = Reader(&bytes[8..]);
    if reader.word()? != VERSION {
        return Err(invalid("unsupported version"));
    }
    let mip_splatting = reader.boolean()?;
    let kernel_size = f32::from_bits(reader.word()?);
    let basis_color = reader.take(4)?;
    let source_basis = GaussianSourceBasis::try_from_signed_axes([
        i8::from_le_bytes([basis_color[0]]),
        i8::from_le_bytes([basis_color[1]]),
        i8::from_le_bytes([basis_color[2]]),
    ])
    .map_err(invalid)?;
    let color_space = match basis_color[3] {
        0 => GaussianColorSpace::SrgbRec709Display,
        1 => GaussianColorSpace::LinRec709Display,
        _ => return Err(invalid("unknown color space")),
    };
    let page_count = reader.word()? as usize;
    let table_count = reader.word()? as usize;
    if page_count == 0 || page_count > MAX_PAGES || table_count == 0 || table_count > page_count {
        return Err(invalid("invalid page/table counts"));
    }
    if !kernel_size.is_finite() || kernel_size < 0.0 {
        return Err(invalid("kernel size must be finite and nonnegative"));
    }
    let mut tables = Vec::with_capacity(table_count);
    for _ in 0..table_count {
        let degree = reader.word()?;
        let count = reader.word()? as usize;
        let words = reader.words(count)?;
        tables.push(Arc::new(
            GaussianShTable::new(degree, words).map_err(invalid)?,
        ));
    }
    let mut pages = Vec::with_capacity(page_count);
    let mut used_tables = vec![false; table_count];
    for _ in 0..page_count {
        let id = GaussianPageId::new(reader.word()?);
        let offset = u64::from_le_bytes(reader.take(8)?.try_into().expect("eight bytes"));
        let minimum = reader.vector()?;
        let maximum = reader.vector()?;
        let lod = u16::try_from(reader.word()?).map_err(invalid)?;
        let table_id = reader.word()? as usize;
        let table = tables
            .get(table_id)
            .ok_or_else(|| invalid("SH table index out of range"))?;
        used_tables[table_id] = true;
        let count = reader.word()? as usize;
        let indexed = reader.boolean()?;
        if count == 0 || count > myth_resources::DEFAULT_GAUSSIAN_PAGE_SPLATS {
            return Err(invalid("invalid page splat count"));
        }
        let raw = reader.take(
            count
                .checked_mul(24)
                .ok_or_else(|| invalid("page length overflow"))?,
        )?;
        let splats = raw
            .as_chunks::<24>()
            .0
            .iter()
            .map(|record| {
                let mut words = [0; 6];
                for (word, &bytes) in words.iter_mut().zip(record.as_chunks::<4>().0) {
                    *word = u32::from_le_bytes(bytes);
                }
                GaussianPackedV1Splat { words }
            })
            .collect();
        let indices = indexed.then(|| reader.words(count)).transpose()?;
        let packed =
            GaussianPackedV1Page::new(splats, Arc::clone(table), indices).map_err(invalid)?;
        pages.push(
            GaussianPage::new(
                id,
                offset,
                minimum,
                maximum,
                lod,
                GaussianPageEncoding::MythPackedV1(packed),
            )
            .map_err(invalid)?,
        );
    }
    if !reader.0.is_empty() || used_tables.contains(&false) {
        return Err(invalid("trailing bytes or unreferenced SH tables"));
    }
    GaussianAsset::new(
        pages,
        source_basis,
        GaussianAssetSettings {
            mip_splatting,
            kernel_size,
            color_space,
        },
    )
    .map_err(invalid)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(length)
            .ok_or_else(|| invalid("truncated payload"))?;
        self.0 = tail;
        Ok(head)
    }

    fn word(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four bytes"),
        ))
    }

    fn boolean(&mut self) -> Result<bool> {
        match self.word()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("invalid boolean flags")),
        }
    }

    fn vector(&mut self) -> Result<Vec3> {
        Ok(Vec3::new(
            f32::from_bits(self.word()?),
            f32::from_bits(self.word()?),
            f32::from_bits(self.word()?),
        ))
    }

    fn words(&mut self, count: usize) -> Result<Vec<u32>> {
        let raw = self.take(
            count
                .checked_mul(4)
                .ok_or_else(|| invalid("word count overflow"))?,
        )?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset() -> GaussianAsset {
        let table = Arc::new(GaussianShTable::new(0, vec![0, 0, 0x3400_3800, 0]).unwrap());
        let pages = (0..2)
            .map(|index| {
                let splat = GaussianPackedV1Splat::try_from_components(
                    [-0.0, 1.0, 2.0],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.01, 0.02, 0.003],
                    0.94,
                )
                .unwrap();
                GaussianPage::new(
                    GaussianPageId::new(index),
                    u64::from(index),
                    Vec3::splat(-3.0),
                    Vec3::splat(3.0),
                    2,
                    GaussianPageEncoding::MythPackedV1(
                        GaussianPackedV1Page::new(
                            vec![splat],
                            Arc::clone(&table),
                            Some(vec![index]),
                        )
                        .unwrap(),
                    ),
                )
                .unwrap()
            })
            .collect();
        GaussianAsset::new(
            pages,
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings {
                mip_splatting: true,
                kernel_size: 0.17,
                color_space: GaussianColorSpace::LinRec709Display,
            },
        )
        .unwrap()
    }

    #[test]
    fn packed_words_shared_tables_and_asset_settings_roundtrip_exactly() {
        let original = asset();
        let bytes = encode_gaussian(&original).unwrap();
        let restored = decode_gaussian(&bytes).unwrap();
        assert_eq!(encode_gaussian(&restored).unwrap(), bytes);
        assert_eq!(restored.settings(), original.settings());
        assert_eq!(restored.source_basis(), original.source_basis());
        assert_ne!(restored.source_identity(), original.source_identity());
        let GaussianPageEncoding::MythPackedV1(first) = restored.pages()[0].encoding() else {
            panic!()
        };
        let GaussianPageEncoding::MythPackedV1(second) = restored.pages()[1].encoding() else {
            panic!()
        };
        assert!(Arc::ptr_eq(first.sh_table(), second.sh_table()));
        assert_eq!(first.splats()[0].words[0], (-0.0_f32).to_bits());
        assert_eq!(restored.pages()[1].lod(), 2);
    }

    #[test]
    fn truncated_trailing_unknown_flags_and_large_counts_are_rejected() {
        let bytes = encode_gaussian(&asset()).unwrap();
        for length in 0..bytes.len() {
            assert!(decode_gaussian(&bytes[..length]).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_gaussian(&trailing).is_err());
        for (offset, value) in [
            (8, 2),
            (12, 2),
            (24, u32::MAX),
            (28, u32::MAX),
            (36, u32::MAX),
        ] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(decode_gaussian(&corrupt).is_err(), "offset {offset}");
        }
    }

    #[test]
    fn invalid_basis_color_nonfinite_coefficients_and_geometry_are_rejected() {
        let bytes = encode_gaussian(&asset()).unwrap();
        for offset in [20, 23] {
            let mut corrupt = bytes.clone();
            corrupt[offset] = 7;
            assert!(decode_gaussian(&corrupt).is_err());
        }
        // Table words begin at 40; the first page begins at 56 and splat at 108.
        for (offset, value) in [
            (16, f32::NAN.to_bits()),
            (40, 0x7c00),
            (108, f32::INFINITY.to_bits()),
            (124, 0x7c00),
            (132, 99),
        ] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(decode_gaussian(&corrupt).is_err(), "offset {offset}");
        }
    }
}
