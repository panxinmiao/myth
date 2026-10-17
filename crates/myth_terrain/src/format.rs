use crate::error::invalid;
use crate::{
    COVR, ContainerLocation, ContainerRef, DIRECTORY_ENTRY_BYTES, Error, FourCc, Grid,
    HEADER_BYTES, HGHT, MAX_INDEX_BYTES, MAX_PAYLOAD_BYTES, PageCoord, PageKey, PagePayload,
    RequiredPayload, Result, Root, WGHT, encode_page_payload, parse_digest, sha256, sha256_hex,
    validate_page_metadata,
};
use std::collections::BTreeSet;

pub const MAGIC: &[u8; 8] = b"MYTHTRG\0";
pub const REQUIRED: u16 = 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Compression {
    Raw = 0,
    Zstd = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PageMetadata {
    pub min_height_tick: i64,
    pub max_height_tick: i64,
    pub height_error_m: f64,
    pub coverage_error_m: f64,
}
impl PageMetadata {
    pub fn validate(self, key: PageKey, grid: &Grid) -> Result<()> {
        if !self.height_error_m.is_finite()
            || self.height_error_m < 0.
            || !self.coverage_error_m.is_finite()
            || self.coverage_error_m < 0.
        {
            return Err(invalid("non-finite or negative page error"));
        }
        if key.kind == HGHT {
            crate::schema::check_address(i128::from(self.min_height_tick))?;
            crate::schema::check_address(i128::from(self.max_height_tick))?;
            if self.min_height_tick > self.max_height_tick
                || self.coverage_error_m != 0.
                || (key.coord.lod == 0 && self.height_error_m != 0.)
            {
                return Err(invalid("invalid HGHT metadata"));
            }
            for tick in [self.min_height_tick, self.max_height_tick] {
                if !(tick as f64 * grid.height_quantum_m).is_finite() {
                    return Err(invalid("non-finite metric height bound"));
                }
            }
            let b = key.coord.base_cell_bounds(grid)?;
            let dx = (b.max_x_exclusive - b.min_x) as f64 * grid.cell_size_m[0];
            let dz = (b.max_z_exclusive - b.min_z) as f64 * grid.cell_size_m[1];
            let dy = (self.max_height_tick - self.min_height_tick) as f64 * grid.height_quantum_m;
            if !dx.hypot(dz).hypot(dy).is_finite() {
                return Err(invalid("non-finite page AABB diameter"));
            }
        } else if key.kind == COVR {
            if self.min_height_tick != 0
                || self.max_height_tick != 0
                || self.height_error_m != 0.
                || (key.coord.lod == 0 && self.coverage_error_m != 0.)
            {
                return Err(invalid("invalid COVR metadata"));
            }
        } else if key.kind == WGHT
            && (self.min_height_tick != 0
                || self.max_height_tick != 0
                || self.height_error_m != 0.
                || self.coverage_error_m != 0.)
        {
            return Err(invalid("WGHT metadata must be zero"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectoryEntry {
    pub key: PageKey,
    pub payload_schema: u16,
    pub flags: u16,
    pub compression: u32,
    pub payload_offset: u64,
    pub stored_bytes: u64,
    pub decoded_bytes: u64,
    pub payload_sha256: [u8; 32],
    pub metadata: PageMetadata,
}
impl DirectoryEntry {
    #[must_use]
    pub fn is_required(&self) -> bool {
        self.flags & REQUIRED != 0
    }
    #[must_use]
    pub fn capability(&self) -> RequiredPayload {
        RequiredPayload {
            kind: self.key.kind,
            payload_schema: self.payload_schema,
            compression: self.compression,
        }
    }
    pub fn stored_range(&self) -> Result<std::ops::Range<u64>> {
        Ok(self.payload_offset
            ..self
                .payload_offset
                .checked_add(self.stored_bytes)
                .ok_or_else(|| invalid("payload range overflow"))?)
    }
}

#[derive(Clone, Debug)]
pub struct ContainerIndex {
    pub file_bytes: u64,
    pub entries: Vec<DirectoryEntry>,
}
impl ContainerIndex {
    /// Parses exactly the authenticated index prefix. No payload bytes are required.
    pub fn parse(
        bytes: &[u8],
        root: &Root,
        reference: &ContainerRef,
        location: ContainerLocation,
    ) -> Result<Self> {
        root.validate()?;
        reference.validate()?;
        if root.container(location) != Some(reference) {
            return Err(invalid(
                "container reference is not bound by this root/location",
            ));
        }
        if bytes.len() as u64 != reference.index_byte_length {
            return Err(invalid("index prefix length differs from root"));
        }
        if sha256(bytes) != parse_digest(&reference.index_sha256)? {
            return Err(invalid("index SHA-256 mismatch"));
        }
        if bytes.get(0..8) != Some(MAGIC.as_slice()) {
            return Err(invalid("container magic"));
        }
        if read_u16(bytes, 8)? != 0 || read_u16(bytes, 10)? != 1 {
            return Err(Error::Unsupported("container version".into()));
        }
        if read_u32(bytes, 12)? != 48 || read_u64(bytes, 16)? != 48 || read_u32(bytes, 28)? != 120 {
            return Err(invalid("container header layout"));
        }
        let count = u64::from(read_u32(bytes, 24)?);
        let directory_bytes = count
            .checked_mul(120)
            .ok_or_else(|| invalid("directory length overflow"))?;
        if read_u64(bytes, 40)? != directory_bytes
            || 48 + directory_bytes != reference.index_byte_length
        {
            return Err(invalid("directory count/length mismatch"));
        }
        let file_bytes = read_u64(bytes, 32)?;
        if file_bytes != reference.byte_length {
            return Err(invalid("container length differs from root"));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let b = &bytes[48 + i * 120..48 + (i + 1) * 120];
            let kind = FourCc(b[0..4].try_into().expect("fixed entry"));
            entries.push(DirectoryEntry {
                key: PageKey::new(kind, read_u32(b, 8)?, read_i64(b, 16)?, read_i64(b, 24)?),
                payload_schema: read_u16(b, 4)?,
                flags: read_u16(b, 6)?,
                compression: read_u32(b, 12)?,
                payload_offset: read_u64(b, 32)?,
                stored_bytes: read_u64(b, 40)?,
                decoded_bytes: read_u64(b, 48)?,
                payload_sha256: b[56..88].try_into().expect("fixed digest"),
                metadata: PageMetadata {
                    min_height_tick: read_i64(b, 88)?,
                    max_height_tick: read_i64(b, 96)?,
                    height_error_m: read_f64(b, 104)?,
                    coverage_error_m: read_f64(b, 112)?,
                },
            });
        }
        let index = Self {
            file_bytes,
            entries,
        };
        index.validate_entries(root, location, true)?;
        Ok(index)
    }
    #[must_use]
    pub fn entry(&self, key: PageKey) -> Option<&DirectoryEntry> {
        self.entries
            .binary_search_by_key(&key, |e| e.key)
            .ok()
            .map(|i| &self.entries[i])
    }
    #[must_use]
    pub fn index_byte_length(&self) -> u64 {
        HEADER_BYTES as u64 + self.entries.len() as u64 * DIRECTORY_ENTRY_BYTES as u64
    }
    fn validate_entries(
        &self,
        root: &Root,
        location: ContainerLocation,
        check_inventory: bool,
    ) -> Result<()> {
        root.grid.validate()?;
        root.base_tile_bounds.validate()?;
        if self.index_byte_length() > MAX_INDEX_BYTES {
            return Err(Error::BudgetExceeded("container index".into()));
        }
        let expected = expected_page_coords(root, location)?;
        let mut actual = BTreeSet::new();
        let mut previous = None;
        let mut previous_end = self.index_byte_length();
        for e in &self.entries {
            e.key.kind.validate()?;
            e.key.coord.validate(&root.grid)?;
            if previous.is_some_and(|key| key >= e.key) {
                return Err(invalid(
                    "directory is unsorted or contains duplicate PageKey",
                ));
            }
            previous = Some(e.key);
            if !root.contains_page(e.key.coord)? || e.key.coord.location(&root.grid) != location {
                return Err(invalid("page outside domain or wrong container routing"));
            }
            if e.flags & !REQUIRED != 0 {
                return Err(invalid("unknown directory flags"));
            }
            if e.key.kind.is_core() && !e.is_required() {
                return Err(invalid("core page marked optional"));
            }
            if e.is_required() {
                let cap = e.capability();
                if !cap.is_supported() {
                    return Err(Error::Unsupported(format!(
                        "required page {}/{}/{}",
                        cap.kind, cap.payload_schema, cap.compression
                    )));
                }
                if check_inventory && root.required_payloads.binary_search(&cap).is_err() {
                    return Err(invalid(
                        "required page capability absent from root inventory",
                    ));
                }
            }
            if e.stored_bytes > MAX_PAYLOAD_BYTES || e.decoded_bytes > MAX_PAYLOAD_BYTES {
                return Err(Error::BudgetExceeded("page payload".into()));
            }
            if e.compression == 0 && e.stored_bytes != e.decoded_bytes {
                return Err(invalid("RAW byte counts differ"));
            }
            let aligned_end = previous_end
                .checked_add(7)
                .ok_or_else(|| invalid("payload alignment overflow"))?
                & !7;
            if e.payload_offset != aligned_end {
                return Err(invalid("payload offset is not the next 8-byte boundary"));
            }
            previous_end = e.stored_range()?.end;
            if previous_end > self.file_bytes {
                return Err(invalid("payload exceeds container length"));
            }
            e.metadata.validate(e.key, &root.grid)?;
            if e.key.kind.is_core() {
                validate_decoded_size(root, e)?;
                actual.insert(e.key);
            }
        }
        if previous_end != self.file_bytes {
            return Err(invalid("unreferenced container tail"));
        }
        if actual.len() != expected.len() * 3 {
            return Err(invalid("missing or extra core directory entries"));
        }
        for coord in expected {
            for kind in [HGHT, COVR, WGHT] {
                if !actual.contains(&PageKey { kind, coord }) {
                    return Err(invalid("missing required core page"));
                }
            }
        }
        Ok(())
    }
    /// Full-file validation additionally checks the zero padding skipped by Range reads.
    pub fn validate_padding(&self, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 != self.file_bytes {
            return Err(invalid("full container length mismatch"));
        }
        let mut end = self.index_byte_length() as usize;
        for e in &self.entries {
            let start = usize::try_from(e.payload_offset)
                .map_err(|_| invalid("offset does not fit host"))?;
            if start < end || start > bytes.len() {
                return Err(invalid("invalid padding range"));
            }
            if bytes[end..start].iter().any(|b| *b != 0) {
                return Err(invalid("nonzero container padding"));
            }
            end = usize::try_from(e.stored_range()?.end)
                .map_err(|_| invalid("range does not fit host"))?;
            if end > bytes.len() {
                return Err(invalid("payload exceeds full file"));
            }
        }
        Ok(())
    }
}

pub fn expected_page_coords(root: &Root, location: ContainerLocation) -> Result<Vec<PageCoord>> {
    root.grid.validate()?;
    root.base_tile_bounds.validate()?;
    let mut ranges = Vec::new();
    let mut total = 0_u64;
    for lod in 0..=root.grid.max_lod {
        let mut b = root.base_tile_bounds.at_lod(lod)?;
        match location {
            ContainerLocation::Overview => {
                if lod <= root.grid.region_lod {
                    continue;
                }
            }
            ContainerLocation::Region { x, z } => {
                if lod > root.grid.region_lod {
                    continue;
                }
                let d = 1_i128 << (root.grid.region_lod - lod);
                let x0 = i128::from(x) * d;
                let z0 = i128::from(z) * d;
                b.min_x = i64::try_from(i128::from(b.min_x).max(x0))
                    .map_err(|_| invalid("region coordinate overflow"))?;
                b.min_z = i64::try_from(i128::from(b.min_z).max(z0))
                    .map_err(|_| invalid("region coordinate overflow"))?;
                b.max_x_exclusive = i64::try_from(i128::from(b.max_x_exclusive).min(x0 + d))
                    .map_err(|_| invalid("region coordinate overflow"))?;
                b.max_z_exclusive = i64::try_from(i128::from(b.max_z_exclusive).min(z0 + d))
                    .map_err(|_| invalid("region coordinate overflow"))?;
            }
        }
        if b.min_x >= b.max_x_exclusive || b.min_z >= b.max_z_exclusive {
            continue;
        }
        total = total
            .checked_add(b.count()?)
            .ok_or_else(|| invalid("page count overflow"))?;
        if total > (MAX_INDEX_BYTES - 48) / (120 * 3) {
            return Err(Error::BudgetExceeded(
                "core pages cannot fit container index limit".into(),
            ));
        }
        ranges.push((lod, b));
    }
    if total == 0 {
        return Err(invalid("container has no pages in terrain domain"));
    }
    let mut out = Vec::with_capacity(total as usize);
    for (lod, b) in ranges {
        for z in b.min_z..b.max_z_exclusive {
            for x in b.min_x..b.max_x_exclusive {
                out.push(PageCoord { lod, x, z });
            }
        }
    }
    Ok(out)
}
fn validate_decoded_size(root: &Root, e: &DirectoryEntry) -> Result<()> {
    let n = root.grid.height_sample_count() as u64;
    if e.key.kind == HGHT && e.decoded_bytes != 12 + n * 2 && e.decoded_bytes != 12 + n * 4 {
        return Err(invalid("HGHT decoded byte count"));
    }
    if e.key.kind == COVR && e.decoded_bytes != (root.grid.cell_count() as u64).div_ceil(4) {
        return Err(invalid("COVR decoded byte count"));
    }
    if e.key.kind == WGHT {
        let per_layer = 4 + root.grid.weight_sample_count() as u64;
        if e.decoded_bytes < 4 || !(e.decoded_bytes - 4).is_multiple_of(per_layer) {
            return Err(invalid("WGHT decoded byte count"));
        }
        let count = (e.decoded_bytes - 4) / per_layer;
        if !(1..=256).contains(&count) || count > root.layers.len() as u64 {
            return Err(invalid("WGHT layer count inferred from length"));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct PageInput {
    pub key: PageKey,
    pub payload: PagePayload,
    pub metadata: PageMetadata,
    pub compression: Compression,
}
#[derive(Clone, Debug)]
pub struct EncodedContainer {
    pub bytes: Vec<u8>,
    pub index: ContainerIndex,
}
impl EncodedContainer {
    pub fn reference(&self, uri: impl Into<String>) -> ContainerRef {
        let len = self.index.index_byte_length();
        ContainerRef {
            uri: uri.into(),
            byte_length: self.bytes.len() as u64,
            index_byte_length: len,
            index_sha256: sha256_hex(&self.bytes[..len as usize]),
        }
    }
}
/// Root references may still be under construction; complete root validation follows publication assembly.
pub fn encode_container(
    root: &Root,
    location: ContainerLocation,
    pages: &[PageInput],
    zstd_level: i32,
) -> Result<EncodedContainer> {
    root.grid.validate()?;
    root.base_tile_bounds.validate()?;
    let prefix = 48_usize
        .checked_add(
            pages
                .len()
                .checked_mul(120)
                .ok_or_else(|| invalid("directory size overflow"))?,
        )
        .ok_or_else(|| invalid("directory size overflow"))?;
    if prefix as u64 > MAX_INDEX_BYTES {
        return Err(Error::BudgetExceeded("index byte limit".into()));
    }
    let mut sorted: Vec<_> = pages.iter().collect();
    sorted.sort_by_key(|p| p.key);
    let mut bytes = vec![0; prefix];
    let mut entries = Vec::with_capacity(pages.len());
    for p in sorted {
        p.metadata.validate(p.key, &root.grid)?;
        let raw = encode_page_payload(root, p.key, &p.payload)?;
        validate_page_metadata(root, p.key, &p.payload, p.metadata)?;
        let stored = match p.compression {
            Compression::Raw => raw.clone(),
            Compression::Zstd => zstd::bulk::compress(&raw, zstd_level)?,
        };
        if stored.len() as u64 > MAX_PAYLOAD_BYTES {
            return Err(Error::BudgetExceeded("compressed page limit".into()));
        }
        let aligned = bytes
            .len()
            .checked_add(7)
            .ok_or_else(|| invalid("container length overflow"))?
            & !7;
        bytes.resize(aligned, 0);
        let entry = DirectoryEntry {
            key: p.key,
            payload_schema: 1,
            flags: REQUIRED,
            compression: p.compression as u32,
            payload_offset: aligned as u64,
            stored_bytes: stored.len() as u64,
            decoded_bytes: raw.len() as u64,
            payload_sha256: sha256(&raw),
            metadata: p.metadata,
        };
        bytes.extend_from_slice(&stored);
        entries.push(entry);
    }
    let index = ContainerIndex {
        file_bytes: bytes.len() as u64,
        entries,
    };
    index.validate_entries(root, location, false)?;
    bytes[0..8].copy_from_slice(MAGIC);
    put_u16(&mut bytes, 8, 0);
    put_u16(&mut bytes, 10, 1);
    put_u32(&mut bytes, 12, 48);
    put_u64(&mut bytes, 16, 48);
    put_u32(&mut bytes, 24, index.entries.len() as u32);
    put_u32(&mut bytes, 28, 120);
    put_u64(&mut bytes, 32, index.file_bytes);
    put_u64(&mut bytes, 40, index.entries.len() as u64 * 120);
    for (i, e) in index.entries.iter().enumerate() {
        let b = &mut bytes[48 + i * 120..48 + (i + 1) * 120];
        b[0..4].copy_from_slice(&e.key.kind.0);
        put_u16(b, 4, e.payload_schema);
        put_u16(b, 6, e.flags);
        put_u32(b, 8, e.key.coord.lod);
        put_u32(b, 12, e.compression);
        put_i64(b, 16, e.key.coord.x);
        put_i64(b, 24, e.key.coord.z);
        put_u64(b, 32, e.payload_offset);
        put_u64(b, 40, e.stored_bytes);
        put_u64(b, 48, e.decoded_bytes);
        b[56..88].copy_from_slice(&e.payload_sha256);
        put_i64(b, 88, e.metadata.min_height_tick);
        put_i64(b, 96, e.metadata.max_height_tick);
        put_f64(b, 104, e.metadata.height_error_m);
        put_f64(b, 112, e.metadata.coverage_error_m);
    }
    Ok(EncodedContainer { bytes, index })
}
pub(crate) fn read_u16(b: &[u8], o: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        b.get(o..o + 2)
            .ok_or_else(|| invalid("truncated u16"))?
            .try_into()
            .expect("length checked"),
    ))
}
pub(crate) fn read_u32(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        b.get(o..o + 4)
            .ok_or_else(|| invalid("truncated u32"))?
            .try_into()
            .expect("length checked"),
    ))
}
pub(crate) fn read_u64(b: &[u8], o: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        b.get(o..o + 8)
            .ok_or_else(|| invalid("truncated u64"))?
            .try_into()
            .expect("length checked"),
    ))
}
pub(crate) fn read_i64(b: &[u8], o: usize) -> Result<i64> {
    Ok(i64::from_le_bytes(
        b.get(o..o + 8)
            .ok_or_else(|| invalid("truncated i64"))?
            .try_into()
            .expect("length checked"),
    ))
}
pub(crate) fn read_f64(b: &[u8], o: usize) -> Result<f64> {
    Ok(f64::from_bits(read_u64(b, o)?))
}
fn put_u16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_i64(b: &mut [u8], o: usize, v: i64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_f64(b: &mut [u8], o: usize, v: f64) {
    put_u64(b, o, if v == 0. { 0 } else { v.to_bits() });
}
