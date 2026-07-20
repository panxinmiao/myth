//! Strict PlayCanvas/SplatTransform voxel collision 1.1 decoding.

use glam::Vec3;
use myth_core::{AssetError, Error, Result};
use myth_resources::{
    BoundingBox, PLAYCANVAS_VOXEL_VERSION, VoxelCollisionAsset, VoxelCollisionDescriptor,
};
use serde::Deserialize;

/// Metadata is tiny in official output. This bound prevents an unrelated JSON
/// document from being buffered through the companion-asset entry point.
pub(crate) const MAX_VOXEL_METADATA_BYTES: u64 = 512 * 1024;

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

    let node_bytes = metadata.descriptor.node_count as usize * 4;
    let nodes = decode_words(&binary_bytes[..node_bytes])?;
    let leaf_data = decode_words(&binary_bytes[node_bytes..])?;
    VoxelCollisionAsset::from_raw_parts(
        metadata.descriptor,
        nodes.into_boxed_slice(),
        leaf_data.into_boxed_slice(),
    )
    .map_err(|error| Error::Asset(AssetError::Format(error.to_string())))
}

fn decode_words(bytes: &[u8]) -> Result<Vec<u32>> {
    debug_assert_eq!(bytes.len() % 4, 0);
    let mut words = Vec::new();
    words.try_reserve_exact(bytes.len() / 4).map_err(|error| {
        Error::Asset(AssetError::InvalidData(format!(
            "unable to allocate voxel word storage: {error}"
        )))
    })?;
    words.extend(
        bytes
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
    );
    Ok(words)
}

#[cfg(test)]
mod tests {
    use myth_resources::CollisionQuery;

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

        let mut trailing_byte = binary;
        trailing_byte.push(0);
        assert!(decode_voxel_collision(METADATA, &trailing_byte).is_err());

        let old_version = String::from_utf8(METADATA.to_vec())
            .unwrap()
            .replace("\"1.1\"", "\"1.0\"");
        assert!(decode_voxel_collision(old_version.as_bytes(), &[]).is_err());
    }
}
