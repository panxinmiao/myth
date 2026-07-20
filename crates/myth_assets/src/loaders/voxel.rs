//! Strict PlayCanvas/SplatTransform voxel collision 1.1 decoding.

use std::io::{Read, Seek, SeekFrom};

use glam::Vec3;
use myth_core::{AssetError, Error, Result};
use myth_resources::{
    BoundingBox, MAX_VOXEL_TREE_ITEMS, PLAYCANVAS_VOXEL_VERSION, VoxelCollisionAsset,
    VoxelCollisionDescriptor,
};
use serde::Deserialize;

/// Metadata is tiny in official output. This bound prevents an unrelated JSON
/// document from being buffered through the companion-asset entry point.
pub(crate) const MAX_VOXEL_METADATA_BYTES: u64 = 512 * 1024;
#[allow(clippy::cast_lossless)] // `From::from` is not yet const-stable for this expression.
pub(crate) const MAX_VOXEL_ARCHIVE_BYTES: u64 =
    // nodeCount may reach 2^24 words, while leafDataCount is two words for
    // each of up to 2^24 mixed leaves.
    MAX_VOXEL_TREE_ITEMS as u64 * size_of::<u32>() as u64 * 3
            + MAX_VOXEL_METADATA_BYTES
            + 1024 * 1024;
const MAX_VOXEL_ARCHIVE_ENTRIES: usize = 16;
const ZIP_EOCD_FIXED_BYTES: usize = 22;
const ZIP_MAX_COMMENT_BYTES: usize = u16::MAX as usize;
const ZIP_EOCD_SIGNATURE: [u8; 4] = 0x0605_4b50_u32.to_le_bytes();
const VOXEL_JSON_SUFFIX: &str = ".voxel.json";
const VOXEL_BINARY_SUFFIX: &str = ".voxel.bin";

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawVoxelMetadata {
    version: String,
    asset: Option<RawAssetMetadata>,
    grid_bounds: RawBounds,
    scene_bounds: RawBounds,
    voxel_resolution: f32,
    leaf_size: u32,
    tree_depth: u32,
    num_interior_nodes: u32,
    num_mixed_leaves: u32,
    node_count: u32,
    leaf_data_count: u32,
}

#[derive(Debug, Deserialize)]
struct RawAssetMetadata {
    generator: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawBounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl RawBounds {
    fn into_bounds(self) -> BoundingBox {
        BoundingBox {
            min: Vec3::from_array(self.min),
            max: Vec3::from_array(self.max),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParsedVoxelMetadata {
    descriptor: VoxelCollisionDescriptor,
    binary_byte_len: u64,
}

/// Final-format word storage populated directly by bounded transport chunks.
///
/// Keeping the two vectors separate preserves `VoxelCollisionAsset`'s compact
/// query layout while avoiding a complete encoded `.voxel.bin` allocation in
/// the source-loader path.
pub(crate) struct VoxelBinarySink {
    metadata: ParsedVoxelMetadata,
    nodes: Vec<u32>,
    leaf_data: Vec<u32>,
    node_byte_len: usize,
    expected_byte_len: usize,
    written: usize,
}

impl VoxelBinarySink {
    pub(crate) fn new(metadata: ParsedVoxelMetadata) -> Result<Self> {
        let node_count = metadata.descriptor.node_count as usize;
        let leaf_data_count = metadata.descriptor.leaf_data_count as usize;
        let node_byte_len = node_count.checked_mul(size_of::<u32>()).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "voxel node byte length overflowed usize".to_string(),
            ))
        })?;
        let expected_byte_len = usize::try_from(metadata.binary_byte_len).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "voxel binary byte length does not fit in usize".to_string(),
            ))
        })?;

        Ok(Self {
            metadata,
            nodes: allocate_words(node_count)?,
            leaf_data: allocate_words(leaf_data_count)?,
            node_byte_len,
            expected_byte_len,
            written: 0,
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let next = self.written.checked_add(bytes.len()).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "voxel binary byte length overflowed usize".to_string(),
            ))
        })?;
        if next > self.expected_byte_len {
            return Err(Error::Asset(AssetError::Format(format!(
                "voxel binary has at least {next} bytes; metadata requires exactly {}",
                self.expected_byte_len
            ))));
        }

        let mut source = bytes;
        let mut destination_offset = self.written;
        if destination_offset < self.node_byte_len {
            let copy_len = source.len().min(self.node_byte_len - destination_offset);
            let node_bytes = bytemuck::cast_slice_mut(&mut self.nodes);
            node_bytes[destination_offset..destination_offset + copy_len]
                .copy_from_slice(&source[..copy_len]);
            source = &source[copy_len..];
            destination_offset += copy_len;
        }
        if !source.is_empty() {
            let leaf_offset = destination_offset - self.node_byte_len;
            let leaf_bytes = bytemuck::cast_slice_mut(&mut self.leaf_data);
            leaf_bytes[leaf_offset..leaf_offset + source.len()].copy_from_slice(source);
        }
        self.written = next;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<VoxelCollisionAsset> {
        if self.written != self.expected_byte_len {
            return Err(Error::Asset(AssetError::Format(format!(
                "voxel binary has {} bytes; metadata requires exactly {}",
                self.written, self.expected_byte_len
            ))));
        }

        normalize_little_endian_words(&mut self.nodes);
        normalize_little_endian_words(&mut self.leaf_data);
        VoxelCollisionAsset::from_raw_parts(
            self.metadata.descriptor,
            self.nodes.into_boxed_slice(),
            self.leaf_data.into_boxed_slice(),
        )
        .map_err(|error| Error::Asset(AssetError::Format(error.to_string())))
    }
}

impl crate::io::AssetReadSink for VoxelBinarySink {
    fn write_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        self.write_bytes(chunk)
    }
}

impl ParsedVoxelMetadata {
    #[inline]
    pub(crate) const fn binary_byte_len(&self) -> u64 {
        self.binary_byte_len
    }
}

/// Parses and validates the JSON half of a voxel 1.1 companion asset.
pub(crate) fn parse_voxel_collision_metadata(bytes: &[u8]) -> Result<ParsedVoxelMetadata> {
    let raw: RawVoxelMetadata = serde_json::from_slice(bytes).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "invalid voxel metadata JSON: {error}"
        )))
    })?;
    if raw.version != PLAYCANVAS_VOXEL_VERSION {
        return Err(Error::Asset(AssetError::Format(format!(
            "unsupported voxel version '{}'; expected {PLAYCANVAS_VOXEL_VERSION}",
            raw.version
        ))));
    }

    let descriptor = VoxelCollisionDescriptor {
        generator: raw.asset.and_then(|asset| asset.generator),
        grid_bounds: raw.grid_bounds.into_bounds(),
        scene_bounds: raw.scene_bounds.into_bounds(),
        voxel_resolution: raw.voxel_resolution,
        leaf_size: raw.leaf_size,
        tree_depth: raw.tree_depth,
        num_interior_nodes: raw.num_interior_nodes,
        num_mixed_leaves: raw.num_mixed_leaves,
        node_count: raw.node_count,
        leaf_data_count: raw.leaf_data_count,
    };
    let binary_byte_len = descriptor
        .binary_byte_len()
        .map_err(|error| Error::Asset(AssetError::Format(error.to_string())))?;
    Ok(ParsedVoxelMetadata {
        descriptor,
        binary_byte_len,
    })
}

/// Decodes an already-read metadata/binary pair.
pub fn decode_voxel_collision(
    metadata_bytes: &[u8],
    binary_bytes: &[u8],
) -> Result<VoxelCollisionAsset> {
    let metadata = parse_voxel_collision_metadata(metadata_bytes)?;
    decode_parsed_voxel_collision(metadata, binary_bytes)
}

/// Decodes a distribution `.voxel.zip` containing one strict metadata/binary pair.
///
/// The archive is a transport convenience rather than a second runtime layout:
/// the binary entry is streamed directly into final SVO word storage. Paths must
/// be enclosed, and exactly one same-directory, same-stem `.voxel.json` /
/// `.voxel.bin` pair is accepted.
pub fn decode_voxel_collision_archive<R>(mut reader: R) -> Result<VoxelCollisionAsset>
where
    R: Read + Seek,
{
    let declared_entries = preflight_voxel_archive(&mut reader)?;
    let mut archive = zip::ZipArchive::new(reader).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "invalid voxel ZIP archive: {error}"
        )))
    })?;
    if archive.len() != declared_entries {
        return Err(Error::Asset(AssetError::Format(format!(
            "voxel ZIP central directory declares {declared_entries} entries but exposes {}; duplicate names are unsupported",
            archive.len()
        ))));
    }
    if archive.len() > MAX_VOXEL_ARCHIVE_ENTRIES {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "voxel ZIP contains {} entries, exceeding the {MAX_VOXEL_ARCHIVE_ENTRIES} entry limit",
            archive.len()
        ))));
    }

    let mut files = Vec::new();
    for index in 0..archive.len() {
        let entry = archive.by_index(index).map_err(|error| {
            Error::Asset(AssetError::Format(format!(
                "failed to inspect voxel ZIP entry {index}: {error}"
            )))
        })?;
        let path = entry.enclosed_name().ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(format!(
                "voxel ZIP entry has an unsafe path: {:?}",
                entry.name()
            )))
        })?;
        if !entry.is_dir() {
            files.push((
                index,
                path.to_string_lossy().replace('\\', "/"),
                entry.size(),
            ));
        }
    }
    if files.len() != 2 {
        return Err(Error::Asset(AssetError::Format(format!(
            "voxel ZIP must contain exactly one metadata/binary pair, found {} files",
            files.len()
        ))));
    }

    let metadata_files = files
        .iter()
        .filter(|(_, name, _)| ends_with_ignore_ascii_case(name, VOXEL_JSON_SUFFIX))
        .collect::<Vec<_>>();
    let binary_files = files
        .iter()
        .filter(|(_, name, _)| ends_with_ignore_ascii_case(name, VOXEL_BINARY_SUFFIX))
        .collect::<Vec<_>>();
    if metadata_files.len() != 1 || binary_files.len() != 1 {
        return Err(Error::Asset(AssetError::Format(
            "voxel ZIP must contain one '.voxel.json' and one '.voxel.bin' file".into(),
        )));
    }
    let &(metadata_index, ref metadata_name, metadata_size) = metadata_files[0];
    let &(binary_index, ref binary_name, binary_size) = binary_files[0];
    let metadata_stem = &metadata_name[..metadata_name.len() - VOXEL_JSON_SUFFIX.len()];
    let binary_stem = &binary_name[..binary_name.len() - VOXEL_BINARY_SUFFIX.len()];
    if !metadata_stem.eq_ignore_ascii_case(binary_stem) {
        return Err(Error::Asset(AssetError::Format(format!(
            "voxel ZIP metadata and binary do not share a path/stem: '{metadata_name}' vs '{binary_name}'"
        ))));
    }
    if metadata_size > MAX_VOXEL_METADATA_BYTES {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "voxel ZIP metadata has {metadata_size} bytes, exceeding the {MAX_VOXEL_METADATA_BYTES} byte limit"
        ))));
    }

    let mut metadata_bytes = Vec::new();
    metadata_bytes
        .try_reserve_exact(metadata_size as usize)
        .map_err(|error| {
            Error::Asset(AssetError::InvalidData(format!(
                "unable to allocate voxel ZIP metadata: {error}"
            )))
        })?;
    let metadata_entry = archive.by_index(metadata_index).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "failed to open voxel ZIP metadata '{metadata_name}': {error}"
        )))
    })?;
    metadata_entry
        .take(MAX_VOXEL_METADATA_BYTES + 1)
        .read_to_end(&mut metadata_bytes)
        .map_err(|error| {
            Error::Asset(AssetError::Format(format!(
                "failed to read voxel ZIP metadata '{metadata_name}': {error}"
            )))
        })?;
    if metadata_bytes.len() as u64 > MAX_VOXEL_METADATA_BYTES {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "voxel ZIP metadata exceeds the {MAX_VOXEL_METADATA_BYTES} byte limit"
        ))));
    }
    let metadata = parse_voxel_collision_metadata(&metadata_bytes)?;
    if binary_size != metadata.binary_byte_len() {
        return Err(Error::Asset(AssetError::Format(format!(
            "voxel ZIP binary '{binary_name}' has {binary_size} bytes; metadata requires exactly {}",
            metadata.binary_byte_len()
        ))));
    }

    let mut sink = VoxelBinarySink::new(metadata)?;
    let mut binary = archive.by_index(binary_index).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "failed to open voxel ZIP binary '{binary_name}': {error}"
        )))
    })?;
    let mut chunk = vec![0_u8; 64 * 1024];
    loop {
        let read = binary.read(&mut chunk).map_err(|error| {
            Error::Asset(AssetError::Format(format!(
                "failed to read voxel ZIP binary '{binary_name}': {error}"
            )))
        })?;
        if read == 0 {
            break;
        }
        sink.write_bytes(&chunk[..read])?;
    }
    drop(binary);
    sink.finish()
}

/// Rejects oversized and high-entry-count archives before `zip` allocates its
/// central-directory table. Voxel bundles never require ZIP64: the format's
/// own 24-bit limits keep both entries and the complete archive below 4 GiB.
fn preflight_voxel_archive<R>(reader: &mut R) -> Result<usize>
where
    R: Read + Seek,
{
    let archive_bytes = reader.seek(SeekFrom::End(0)).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "failed to inspect voxel ZIP length: {error}"
        )))
    })?;
    if archive_bytes > MAX_VOXEL_ARCHIVE_BYTES {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "voxel ZIP has {archive_bytes} bytes, exceeding the {MAX_VOXEL_ARCHIVE_BYTES} byte limit"
        ))));
    }
    if archive_bytes < ZIP_EOCD_FIXED_BYTES as u64 {
        return Err(Error::Asset(AssetError::Format(
            "voxel ZIP is too short to contain an end-of-central-directory record".into(),
        )));
    }

    let tail_len =
        usize::try_from(archive_bytes.min((ZIP_EOCD_FIXED_BYTES + ZIP_MAX_COMMENT_BYTES) as u64))
            .map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "voxel ZIP tail length does not fit in usize".into(),
            ))
        })?;
    let tail_offset = archive_bytes - tail_len as u64;
    reader.seek(SeekFrom::Start(tail_offset)).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "failed to seek voxel ZIP end record: {error}"
        )))
    })?;
    let mut tail = vec![0_u8; tail_len];
    reader.read_exact(&mut tail).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "failed to read voxel ZIP end record: {error}"
        )))
    })?;

    let eocd_offset = (0..=tail.len() - ZIP_EOCD_FIXED_BYTES)
        .rev()
        .find(|&offset| {
            tail[offset..offset + 4] == ZIP_EOCD_SIGNATURE
                && offset
                    + ZIP_EOCD_FIXED_BYTES
                    + usize::from(u16::from_le_bytes([tail[offset + 20], tail[offset + 21]]))
                    <= tail.len()
        })
        .ok_or_else(|| {
            Error::Asset(AssetError::Format(
                "voxel ZIP has no bounded end-of-central-directory record".into(),
            ))
        })?;
    let eocd = &tail[eocd_offset..eocd_offset + ZIP_EOCD_FIXED_BYTES];
    let disk = u16::from_le_bytes([eocd[4], eocd[5]]);
    let central_disk = u16::from_le_bytes([eocd[6], eocd[7]]);
    let disk_entries = u16::from_le_bytes([eocd[8], eocd[9]]);
    let total_entries = u16::from_le_bytes([eocd[10], eocd[11]]);
    let central_bytes = u32::from_le_bytes([eocd[12], eocd[13], eocd[14], eocd[15]]);
    let central_offset = u32::from_le_bytes([eocd[16], eocd[17], eocd[18], eocd[19]]);
    if disk == u16::MAX
        || central_disk == u16::MAX
        || disk_entries == u16::MAX
        || total_entries == u16::MAX
        || central_bytes == u32::MAX
        || central_offset == u32::MAX
    {
        return Err(Error::Asset(AssetError::Format(
            "voxel ZIP64 archives are unsupported and unnecessary for the voxel 1.1 limits".into(),
        )));
    }
    if disk != 0 || central_disk != 0 || disk_entries != total_entries {
        return Err(Error::Asset(AssetError::Format(
            "voxel ZIP must be a single-disk archive".into(),
        )));
    }
    if usize::from(total_entries) > MAX_VOXEL_ARCHIVE_ENTRIES {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "voxel ZIP declares {total_entries} entries, exceeding the {MAX_VOXEL_ARCHIVE_ENTRIES} entry limit"
        ))));
    }
    reader.seek(SeekFrom::Start(0)).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "failed to rewind voxel ZIP: {error}"
        )))
    })?;
    Ok(usize::from(total_entries))
}

fn ends_with_ignore_ascii_case(value: &str, suffix: &str) -> bool {
    value
        .get(value.len().saturating_sub(suffix.len())..)
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(suffix))
}

pub(crate) fn decode_parsed_voxel_collision(
    metadata: ParsedVoxelMetadata,
    binary_bytes: &[u8],
) -> Result<VoxelCollisionAsset> {
    if binary_bytes.len() as u64 != metadata.binary_byte_len {
        return Err(Error::Asset(AssetError::Format(format!(
            "voxel binary has {} bytes; metadata requires exactly {}",
            binary_bytes.len(),
            metadata.binary_byte_len
        ))));
    }

    let mut sink = VoxelBinarySink::new(metadata)?;
    sink.write_bytes(binary_bytes)?;
    sink.finish()
}

fn allocate_words(count: usize) -> Result<Vec<u32>> {
    let mut words = Vec::new();
    words.try_reserve_exact(count).map_err(|error| {
        Error::Asset(AssetError::InvalidData(format!(
            "unable to allocate voxel word storage: {error}"
        )))
    })?;
    words.resize(count, 0);
    Ok(words)
}

fn normalize_little_endian_words(words: &mut [u32]) {
    #[cfg(target_endian = "big")]
    for word in words {
        *word = u32::from_le(*word);
    }

    #[cfg(target_endian = "little")]
    let _ = words;
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};

    use myth_resources::CollisionQuery;
    use zip::write::SimpleFileOptions;

    use super::*;

    const METADATA: &[u8] = br#"{
        "version":"1.1",
        "asset":{"generator":"SplatTransform"},
        "gridBounds":{"min":[0,0,0],"max":[8,8,8]},
        "sceneBounds":{"min":[0,0,0],"max":[8,8,8]},
        "voxelResolution":1,
        "leafSize":4,
        "treeDepth":1,
        "numInteriorNodes":1,
        "numMixedLeaves":1,
        "nodeCount":3,
        "leafDataCount":2
    }"#;

    fn fixture_binary() -> Vec<u8> {
        [(0b0000_0011 << 24) | 1, 0, 0xff00_0000, 0, 1 << 25]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    #[test]
    fn strict_pair_decode_preserves_official_tree_words() {
        let binary = fixture_binary();
        let collision = decode_voxel_collision(METADATA, &binary).unwrap();
        assert_eq!(
            collision.nodes(),
            &[(0b0000_0011 << 24) | 1, 0, 0xff00_0000]
        );
        assert!(collision.is_solid_at(Vec3::new(1.5, 2.5, 3.5)));

        let metadata = parse_voxel_collision_metadata(METADATA).unwrap();
        let mut streamed = VoxelBinarySink::new(metadata).unwrap();
        for chunk in binary.chunks(3) {
            streamed.write_bytes(chunk).unwrap();
        }
        let streamed = streamed.finish().unwrap();
        assert_eq!(streamed.nodes(), collision.nodes());
        assert_eq!(streamed.leaf_data(), collision.leaf_data());

        let mut trailing_byte = binary;
        trailing_byte.push(0);
        assert!(decode_voxel_collision(METADATA, &trailing_byte).is_err());

        let old_version = String::from_utf8(METADATA.to_vec())
            .unwrap()
            .replace("\"1.1\"", "\"1.0\"");
        assert!(decode_voxel_collision(old_version.as_bytes(), &[]).is_err());

        let cursor = Cursor::new(Vec::new());
        let mut archive = zip::ZipWriter::new(cursor);
        archive
            .start_file("fixture.voxel.json", SimpleFileOptions::default())
            .unwrap();
        archive.write_all(METADATA).unwrap();
        archive
            .start_file("fixture.voxel.bin", SimpleFileOptions::default())
            .unwrap();
        archive.write_all(&fixture_binary()).unwrap();
        let archive = archive.finish().unwrap().into_inner();
        let collision = decode_voxel_collision_archive(Cursor::new(archive)).unwrap();
        assert_eq!(
            collision.nodes(),
            &[(0b0000_0011 << 24) | 1, 0, 0xff00_0000]
        );
    }
}
