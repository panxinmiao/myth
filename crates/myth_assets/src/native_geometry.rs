//! Lossless CPU geometry assets (`.myth-geometry`).
//!
//! Version 1 uses a 24-byte little-endian header, bounded JSON layout metadata,
//! and contiguous raw byte blobs. Attribute formats have explicit stable names;
//! runtime UUIDs and version counters are intentionally regenerated. GPU buffer
//! sharing and shared CPU attribute allocations within one geometry are retained.
//! Aliases across distinct geometry files are outside this format. GPU-only data must
//! be read back by the application before encoding. Raw GPU bytes are currently
//! supported on little-endian hosts only.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::Vec3;
use myth_resources::buffer::BufferRef;
use myth_resources::geometry::{Attribute, BoundingBox, BoundingSphere, Geometry, IndexAttribute};
use serde::{Deserialize, Serialize};
use wgpu::{BufferUsages, IndexFormat, PrimitiveTopology, VertexFormat, VertexStepMode};

/// Maximum complete native geometry file size, including metadata and header.
pub const MAX_NATIVE_GEOMETRY_BYTES: u64 = 512 * 1024 * 1024;
const MAX_METADATA_BYTES: usize = 8 * 1024 * 1024;
const MAX_RECORDS: usize = 65_536;
const MAGIC: &[u8; 8] = b"MYTHGEO\0";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 24;

#[derive(Debug, thiserror::Error)]
pub enum NativeGeometryError {
    #[error("invalid native geometry: {0}")]
    Invalid(String),
    #[error("unsupported native geometry: {0}")]
    Unsupported(String),
    #[error("native geometry metadata: {0}")]
    Json(#[from] serde_json::Error),
}

type Result<T> = std::result::Result<T, NativeGeometryError>;

fn invalid(message: impl Into<String>) -> NativeGeometryError {
    NativeGeometryError::Invalid(message.into())
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    blobs: Vec<Blob>,
    buffers: Vec<Buffer>,
    attributes: Vec<NamedAttribute>,
    indices: Option<Indices>,
    morph_attributes: Vec<MorphAttributes>,
    morph_names: Vec<String>,
    morph: Morph,
    topology: String,
    draw_range: [u32; 2],
    // IEEE bit patterns retain infinite bounds and signed zero without relying
    // on JSON's unsupported non-finite number representation.
    bounds: [u32; 10],
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Blob {
    offset: u64,
    length: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Buffer {
    blob: usize,
    size: u64,
    usage: u32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedAttribute {
    name: String,
    attribute: AttributeRecord,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AttributeRecord {
    buffer: usize,
    format: String,
    offset: u64,
    count: u32,
    stride: u64,
    instance: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Indices {
    buffer: usize,
    format: String,
    count: u32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MorphAttributes {
    name: String,
    attributes: Vec<AttributeRecord>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Morph {
    targets: u32,
    vertices: u32,
    position: Option<usize>,
    normal: Option<usize>,
    tangent: Option<usize>,
}

macro_rules! vertex_formats {
    ($($variant:ident),+ $(,)?) => {
        fn vertex_name(format: VertexFormat) -> &'static str {
            match format { $(VertexFormat::$variant => stringify!($variant)),+ }
        }
        fn vertex_format(name: &str) -> Result<VertexFormat> {
            match name {
                $(stringify!($variant) => Ok(VertexFormat::$variant)),+,
                _ => Err(invalid(format!("unknown vertex format '{name}'"))),
            }
        }
    };
}

vertex_formats!(
    Uint8,
    Uint8x2,
    Uint8x4,
    Sint8,
    Sint8x2,
    Sint8x4,
    Unorm8,
    Unorm8x2,
    Unorm8x4,
    Snorm8,
    Snorm8x2,
    Snorm8x4,
    Uint16,
    Uint16x2,
    Uint16x4,
    Sint16,
    Sint16x2,
    Sint16x4,
    Unorm16,
    Unorm16x2,
    Unorm16x4,
    Snorm16,
    Snorm16x2,
    Snorm16x4,
    Float16,
    Float16x2,
    Float16x4,
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    Sint32,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    Float64,
    Float64x2,
    Float64x3,
    Float64x4,
    Unorm10_10_10_2,
    Unorm8x4Bgra,
);

fn topology_name(topology: PrimitiveTopology) -> &'static str {
    match topology {
        PrimitiveTopology::PointList => "point_list",
        PrimitiveTopology::LineList => "line_list",
        PrimitiveTopology::LineStrip => "line_strip",
        PrimitiveTopology::TriangleList => "triangle_list",
        PrimitiveTopology::TriangleStrip => "triangle_strip",
    }
}

fn topology(name: &str) -> Result<PrimitiveTopology> {
    match name {
        "point_list" => Ok(PrimitiveTopology::PointList),
        "line_list" => Ok(PrimitiveTopology::LineList),
        "line_strip" => Ok(PrimitiveTopology::LineStrip),
        "triangle_list" => Ok(PrimitiveTopology::TriangleList),
        "triangle_strip" => Ok(PrimitiveTopology::TriangleStrip),
        _ => Err(invalid("unknown primitive topology")),
    }
}

#[derive(Default)]
struct Encoder<'a> {
    buffers: Vec<Buffer>,
    blobs: Vec<&'a [u8]>,
    buffer_ids: BTreeMap<u64, usize>,
    allocation_ids: BTreeMap<usize, usize>,
    payload_length: u64,
}

impl<'a> Encoder<'a> {
    fn buffer(
        &mut self,
        buffer: &BufferRef,
        data: Option<&'a [u8]>,
        allocation: Option<usize>,
    ) -> Result<usize> {
        let data = data.ok_or_else(|| {
            NativeGeometryError::Unsupported(
                "buffer has no CPU data; GPU readback is required".into(),
            )
        })?;
        if let Some(&index) = self.buffer_ids.get(&buffer.id) {
            let existing = &self.buffers[index];
            if existing.size != buffer.size as u64
                || existing.usage != buffer.usage.bits()
                || self.blobs[existing.blob] != data
            {
                return Err(invalid(
                    "shared buffer identity has conflicting data or metadata",
                ));
            }
            return Ok(index);
        }
        if self.buffers.len() >= MAX_RECORDS {
            return Err(invalid("too many buffers"));
        }
        let blob = if let Some(index) = allocation.and_then(|id| self.allocation_ids.get(&id)) {
            *index
        } else {
            self.payload_length = self
                .payload_length
                .checked_add(data.len() as u64)
                .filter(|length| *length <= MAX_NATIVE_GEOMETRY_BYTES)
                .ok_or_else(|| invalid("geometry payload exceeds size limit"))?;
            let index = self.blobs.len();
            self.blobs.push(data);
            if let Some(allocation) = allocation {
                self.allocation_ids.insert(allocation, index);
            }
            index
        };
        let index = self.buffers.len();
        self.buffers.push(Buffer {
            blob,
            size: buffer.size as u64,
            usage: buffer.usage.bits(),
        });
        self.buffer_ids.insert(buffer.id, index);
        Ok(index)
    }

    fn attribute(&mut self, attribute: &'a Attribute) -> Result<AttributeRecord> {
        let buffer = self.buffer(
            &attribute.buffer,
            attribute.data.as_ref().map(|data| data.as_slice()),
            attribute
                .data
                .as_ref()
                .map(|data| Arc::as_ptr(data) as usize),
        )?;
        Ok(AttributeRecord {
            buffer,
            format: vertex_name(attribute.format).into(),
            offset: attribute.offset,
            count: attribute.count,
            stride: attribute.stride,
            instance: attribute.step_mode == VertexStepMode::Instance,
        })
    }

    fn morph(
        &mut self,
        buffer: Option<&BufferRef>,
        data: Option<&'a [u8]>,
    ) -> Result<Option<usize>> {
        match (buffer, data) {
            (None, None) => Ok(None),
            (Some(buffer), data) => self.buffer(buffer, data, None).map(Some),
            (None, Some(_)) => Err(invalid("morph CPU data has no corresponding buffer")),
        }
    }
}

/// Encodes authored geometry and CPU buffers. No source files are modified.
pub fn encode_geometry(geometry: &Geometry) -> Result<Vec<u8>> {
    check_endian()?;
    let mut encoder = Encoder::default();
    let sorted: BTreeMap<_, _> = geometry.attributes().iter().collect();
    let attributes = sorted
        .into_iter()
        .map(|(name, attribute)| {
            Ok(NamedAttribute {
                name: name.clone(),
                attribute: encoder.attribute(attribute)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let indices = geometry
        .index_attribute()
        .map(|indices| {
            Ok::<_, NativeGeometryError>(Indices {
                buffer: encoder.buffer(
                    &indices.buffer,
                    indices.data.as_ref().map(|data| data.as_slice()),
                    indices.data.as_ref().map(|data| Arc::as_ptr(data) as usize),
                )?,
                format: match indices.format {
                    IndexFormat::Uint16 => "uint16",
                    IndexFormat::Uint32 => "uint32",
                }
                .into(),
                count: indices.count,
            })
        })
        .transpose()?;
    let sorted: BTreeMap<_, _> = geometry.morph_attributes.iter().collect();
    let morph_attributes = sorted
        .into_iter()
        .map(|(name, attributes)| {
            Ok(MorphAttributes {
                name: name.clone(),
                attributes: attributes
                    .iter()
                    .map(|attribute| encoder.attribute(attribute))
                    .collect::<Result<_>>()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let morph = Morph {
        targets: geometry.morph_target_count(),
        vertices: geometry.morph_vertex_count(),
        position: encoder.morph(
            geometry.morph_position_buffer.as_ref(),
            geometry.morph_position_bytes(),
        )?,
        normal: encoder.morph(
            geometry.morph_normal_buffer.as_ref(),
            geometry.morph_normal_bytes(),
        )?,
        tangent: encoder.morph(
            geometry.morph_tangent_buffer.as_ref(),
            geometry.morph_tangent_bytes(),
        )?,
    };
    let mut offset = 0;
    let blobs = encoder
        .blobs
        .iter()
        .map(|bytes| {
            let blob = Blob {
                offset,
                length: bytes.len() as u64,
            };
            offset += blob.length;
            blob
        })
        .collect();
    let mut bounds = [0; 10];
    for (target, value) in bounds.iter_mut().zip(
        geometry
            .bounding_box
            .min
            .to_array()
            .into_iter()
            .chain(geometry.bounding_box.max.to_array())
            .chain(geometry.bounding_sphere.center.to_array())
            .chain([geometry.bounding_sphere.radius]),
    ) {
        *target = value.to_bits();
    }
    let document = Document {
        blobs,
        buffers: encoder.buffers,
        attributes,
        indices,
        morph_attributes,
        morph_names: geometry.morph_target_names().to_vec(),
        morph,
        topology: topology_name(geometry.topology).into(),
        draw_range: [geometry.draw_range.start, geometry.draw_range.end],
        bounds,
    };
    validate(&document, &encoder.blobs, encoder.payload_length)?;
    let metadata = serde_json::to_vec(&document)?;
    if metadata.len() > MAX_METADATA_BYTES
        || HEADER_BYTES as u64 + metadata.len() as u64 + encoder.payload_length
            > MAX_NATIVE_GEOMETRY_BYTES
    {
        return Err(invalid("geometry file exceeds size limit"));
    }
    let mut result =
        Vec::with_capacity(HEADER_BYTES + metadata.len() + encoder.payload_length as usize);
    result.extend_from_slice(MAGIC);
    result.extend_from_slice(&VERSION.to_le_bytes());
    result.extend_from_slice(&(metadata.len() as u32).to_le_bytes());
    result.extend_from_slice(&encoder.payload_length.to_le_bytes());
    result.extend_from_slice(&metadata);
    for blob in encoder.blobs {
        result.extend_from_slice(blob);
    }
    Ok(result)
}

fn check_endian() -> Result<()> {
    if cfg!(target_endian = "big") {
        Err(NativeGeometryError::Unsupported(
            "raw GPU byte assets require a little-endian host".into(),
        ))
    } else {
        Ok(())
    }
}

fn check_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 4096 {
        Err(invalid("attribute name is empty or too long"))
    } else {
        Ok(())
    }
}

fn validate(document: &Document, data: &[&[u8]], payload_length: u64) -> Result<()> {
    if document.blobs.len() > MAX_RECORDS
        || document.buffers.len() > MAX_RECORDS
        || document.attributes.len() > MAX_RECORDS
        || document.morph_attributes.len() > MAX_RECORDS
        || document.morph_names.len() > MAX_RECORDS
    {
        return Err(invalid("too many geometry records"));
    }
    let mut offset = 0_u64;
    for (blob, bytes) in document.blobs.iter().zip(data) {
        if blob.offset != offset || blob.length != bytes.len() as u64 {
            return Err(invalid("non-contiguous or invalid blob range"));
        }
        offset = offset
            .checked_add(blob.length)
            .ok_or_else(|| invalid("blob range overflow"))?;
    }
    if offset != payload_length || data.len() != document.blobs.len() {
        return Err(invalid("payload size does not match blob table"));
    }
    let mut used_blobs = BTreeSet::new();
    let mut buffer_allocation = 0_u64;
    for buffer in &document.buffers {
        if buffer.blob >= data.len()
            || buffer.size > MAX_NATIVE_GEOMETRY_BYTES
            || BufferUsages::from_bits(buffer.usage).is_none()
            || buffer.usage == 0
        {
            return Err(invalid("invalid buffer metadata"));
        }
        buffer_allocation = buffer_allocation
            .checked_add(buffer.size.max(data[buffer.blob].len() as u64))
            .filter(|size| *size <= MAX_NATIVE_GEOMETRY_BYTES)
            .ok_or_else(|| invalid("decoded buffer allocation exceeds size limit"))?;
        used_blobs.insert(buffer.blob);
    }
    if used_blobs.len() != data.len() {
        return Err(invalid("unreferenced blob"));
    }
    let mut used_buffers = BTreeSet::new();
    let buffer_data = |index: usize, required: BufferUsages| -> Result<&[u8]> {
        let buffer = document
            .buffers
            .get(index)
            .ok_or_else(|| invalid("buffer reference is out of range"))?;
        if buffer.usage & required.bits() == 0 {
            return Err(invalid("buffer usage is incompatible with its role"));
        }
        Ok(data[buffer.blob])
    };
    let validate_attribute = |attribute: &AttributeRecord| -> Result<()> {
        let bytes = buffer_data(attribute.buffer, BufferUsages::VERTEX)?;
        let size = vertex_format(&attribute.format)?.size();
        // WGPU attribute offsets are aligned to min(format size, 4). A zero
        // stride is valid and represents a constant attribute.
        if !attribute.offset.is_multiple_of(size.min(4))
            || !attribute.stride.is_multiple_of(4)
            || (attribute.stride != 0
                && attribute
                    .offset
                    .checked_add(size)
                    .is_none_or(|end| end > attribute.stride))
            || attribute.count > MAX_NATIVE_GEOMETRY_BYTES as u32
        {
            return Err(invalid("invalid attribute alignment, stride or count"));
        }
        let end = if attribute.count == 0 {
            attribute.offset
        } else {
            u64::from(attribute.count - 1)
                .checked_mul(attribute.stride)
                .and_then(|size| size.checked_add(attribute.offset))
                .and_then(|end| end.checked_add(size))
                .ok_or_else(|| invalid("attribute range overflow"))?
        };
        if end > bytes.len() as u64 {
            return Err(invalid("attribute range exceeds CPU buffer"));
        }
        Ok(())
    };
    let mut names = BTreeSet::new();
    for entry in &document.attributes {
        check_name(&entry.name)?;
        if !names.insert(&entry.name) {
            return Err(invalid("duplicate attribute name"));
        }
        validate_attribute(&entry.attribute)?;
        used_buffers.insert(entry.attribute.buffer);
    }
    names.clear();
    let mut morph_attribute_count = 0;
    for entry in &document.morph_attributes {
        check_name(&entry.name)?;
        if !names.insert(&entry.name) {
            return Err(invalid("duplicate morph attribute name"));
        }
        morph_attribute_count += entry.attributes.len();
        if morph_attribute_count > MAX_RECORDS {
            return Err(invalid("too many morph attributes"));
        }
        for attribute in &entry.attributes {
            validate_attribute(attribute)?;
            used_buffers.insert(attribute.buffer);
        }
    }
    let topology = topology(&document.topology)?;
    let vertex_count = document
        .attributes
        .iter()
        .filter(|entry| !entry.attribute.instance)
        .map(|entry| entry.attribute.count)
        .min();
    let mut draw_count = vertex_count;
    if let Some(indices) = &document.indices {
        let bytes = buffer_data(indices.buffer, BufferUsages::INDEX)?;
        used_buffers.insert(indices.buffer);
        let size = match indices.format.as_str() {
            "uint16" => 2,
            "uint32" => 4,
            _ => return Err(invalid("unknown index format")),
        };
        let length = u64::from(indices.count) * size;
        if length > bytes.len() as u64 {
            return Err(invalid("index range exceeds CPU buffer"));
        }
        let restart = matches!(
            topology,
            PrimitiveTopology::LineStrip | PrimitiveTopology::TriangleStrip
        );
        if let Some(vertices) = vertex_count {
            for bytes in bytes[..length as usize].chunks_exact(size as usize) {
                let index = if size == 2 {
                    u32::from(u16::from_le_bytes([bytes[0], bytes[1]]))
                } else {
                    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                };
                let is_restart = restart
                    && index
                        == if size == 2 {
                            u32::from(u16::MAX)
                        } else {
                            u32::MAX
                        };
                if index >= vertices && !is_restart {
                    return Err(invalid("index references a missing vertex"));
                }
            }
        }
        draw_count = Some(indices.count);
    }
    let [start, end] = document.draw_range;
    if start > end
        || draw_count.is_some_and(|count| start > count || (end != u32::MAX && end > count))
    {
        return Err(invalid("draw range exceeds geometry"));
    }
    let expected = u64::from(document.morph.targets)
        .checked_mul(u64::from(document.morph.vertices))
        .and_then(|count| count.checked_mul(12))
        .ok_or_else(|| invalid("morph storage size overflow"))?;
    if (document.morph.targets == 0) != (document.morph.vertices == 0)
        || (expected > 0 && document.morph.position.is_none())
        || expected > MAX_NATIVE_GEOMETRY_BYTES
    {
        return Err(invalid("inconsistent morph storage counts"));
    }
    for index in [
        document.morph.position,
        document.morph.normal,
        document.morph.tangent,
    ]
    .into_iter()
    .flatten()
    {
        let bytes = buffer_data(index, BufferUsages::STORAGE)?;
        used_buffers.insert(index);
        if expected == 0 || bytes.len() as u64 != expected {
            return Err(invalid("invalid morph storage byte length"));
        }
        for bytes in bytes.chunks_exact(4) {
            if !f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).is_finite() {
                return Err(invalid("non-finite morph displacement"));
            }
        }
    }
    if used_buffers.len() != document.buffers.len() {
        return Err(invalid("unreferenced buffer"));
    }
    let named_targets = if document.morph.targets == 0 {
        document
            .morph_attributes
            .iter()
            .map(|entry| entry.attributes.len())
            .max()
            .unwrap_or(0)
    } else {
        document.morph.targets as usize
    };
    if document.morph_names.iter().any(|name| name.len() > 4096)
        || (!document.morph_names.is_empty() && document.morph_names.len() != named_targets)
    {
        return Err(invalid("invalid morph target names"));
    }
    let bounds = document.bounds.map(f32::from_bits);
    if bounds.iter().any(|value| value.is_nan())
        || bounds[9] < 0.0
        || (0..3).any(|axis| bounds[axis] > bounds[axis + 3])
        || bounds[6..9].iter().any(|value| !value.is_finite())
    {
        return Err(invalid("invalid bounding volume"));
    }
    Ok(())
}

/// Decodes and validates a native geometry asset without creating GPU objects.
pub fn decode_geometry(bytes: &[u8]) -> Result<Geometry> {
    check_endian()?;
    if bytes.len() < HEADER_BYTES
        || bytes.len() as u64 > MAX_NATIVE_GEOMETRY_BYTES
        || bytes.get(..8) != Some(MAGIC.as_slice())
    {
        return Err(invalid("invalid geometry header or file size"));
    }
    let u32_at = |offset| {
        u32::from_le_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .expect("checked header"),
        )
    };
    if u32_at(8) != VERSION {
        return Err(NativeGeometryError::Unsupported(
            "geometry version is not supported".into(),
        ));
    }
    let metadata_length = u32_at(12) as usize;
    let payload_length = u64::from_le_bytes(bytes[16..24].try_into().expect("checked header"));
    if metadata_length > MAX_METADATA_BYTES
        || (HEADER_BYTES as u64)
            .checked_add(metadata_length as u64)
            .and_then(|length| length.checked_add(payload_length))
            != Some(bytes.len() as u64)
    {
        return Err(invalid("invalid geometry section lengths"));
    }
    let payload_start = HEADER_BYTES + metadata_length;
    let document: Document = serde_json::from_slice(&bytes[HEADER_BYTES..payload_start])?;
    let payload = &bytes[payload_start..];
    let mut blobs = Vec::with_capacity(document.blobs.len().min(MAX_RECORDS));
    if document.blobs.len() > MAX_RECORDS {
        return Err(invalid("too many blobs"));
    }
    for blob in &document.blobs {
        let end = blob
            .offset
            .checked_add(blob.length)
            .filter(|end| *end <= payload_length)
            .ok_or_else(|| invalid("blob range exceeds payload"))?;
        blobs.push(
            payload
                .get(blob.offset as usize..end as usize)
                .ok_or_else(|| invalid("invalid blob range"))?,
        );
    }
    validate(&document, &blobs, payload_length)?;
    // All ranges, references and lengths are validated before payload allocation.
    let data: Vec<_> = blobs.iter().map(|bytes| Arc::new(bytes.to_vec())).collect();
    let buffers: Vec<_> = document
        .buffers
        .iter()
        .map(|buffer| {
            BufferRef::new(
                buffer.size as usize,
                BufferUsages::from_bits_retain(buffer.usage),
                Some("NativeGeometry"),
            )
        })
        .collect();
    let restore_attribute = |attribute: &AttributeRecord| -> Result<Attribute> {
        Ok(Attribute {
            buffer: buffers[attribute.buffer].clone(),
            data: Some(data[document.buffers[attribute.buffer].blob].clone()),
            format: vertex_format(&attribute.format)?,
            offset: attribute.offset,
            count: attribute.count,
            stride: attribute.stride,
            step_mode: if attribute.instance {
                VertexStepMode::Instance
            } else {
                VertexStepMode::Vertex
            },
        })
    };
    let mut geometry = Geometry::new();
    for entry in &document.attributes {
        let mut attribute = restore_attribute(&entry.attribute)?;
        // Bounds are authored metadata. Avoid recalculating them (or iterating
        // a large constant/zero-stride attribute) while installing CPU data.
        let cpu_data = attribute.data.take();
        geometry.set_attribute(&entry.name, attribute);
        geometry
            .get_attribute_mut(&entry.name)
            .expect("just inserted attribute")
            .data = cpu_data;
    }
    if let Some(indices) = &document.indices {
        *geometry.index_attribute_mut() = Some(IndexAttribute {
            buffer: buffers[indices.buffer].clone(),
            data: Some(data[document.buffers[indices.buffer].blob].clone()),
            format: if indices.format == "uint16" {
                IndexFormat::Uint16
            } else {
                IndexFormat::Uint32
            },
            count: indices.count,
        });
    }
    for entry in &document.morph_attributes {
        geometry.morph_attributes.insert(
            entry.name.clone(),
            entry
                .attributes
                .iter()
                .map(restore_attribute)
                .collect::<Result<_>>()?,
        );
    }
    let restore_morph = |index: Option<usize>| {
        index.map(|index| {
            blobs[document.buffers[index].blob]
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect()
        })
    };
    geometry
        .set_morph_storage_data(
            document.morph.targets,
            document.morph.vertices,
            restore_morph(document.morph.position),
            restore_morph(document.morph.normal),
            restore_morph(document.morph.tangent),
        )
        .map_err(invalid)?;
    geometry.morph_position_buffer = document.morph.position.map(|index| buffers[index].clone());
    geometry.morph_normal_buffer = document.morph.normal.map(|index| buffers[index].clone());
    geometry.morph_tangent_buffer = document.morph.tangent.map(|index| buffers[index].clone());
    geometry.set_morph_target_names(document.morph_names);
    geometry.topology = topology(&document.topology)?;
    geometry.draw_range = document.draw_range[0]..document.draw_range[1];
    let bounds = document.bounds.map(f32::from_bits);
    geometry.bounding_box = BoundingBox {
        min: Vec3::new(bounds[0], bounds[1], bounds[2]),
        max: Vec3::new(bounds[3], bounds[4], bounds[5]),
    };
    geometry.bounding_sphere = BoundingSphere {
        center: Vec3::new(bounds[6], bounds[7], bounds[8]),
        radius: bounds[9],
    };
    Ok(geometry)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn authored_geometry() -> Geometry {
        let mut geometry = Geometry::new();
        let interleaved: [[f32; 6]; 3] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ];
        geometry.set_interleaved_attributes(
            bytemuck::cast_slice(&interleaved).to_vec(),
            24,
            vec![
                ("position", VertexFormat::Float32x3, 0),
                ("normal", VertexFormat::Float32x3, 12),
            ],
        );
        geometry.set_indices(&[0, 1, 2]);
        geometry.set_attribute(
            "joints",
            Attribute::new_planar(&[[0_u16, 1, 2, 3]; 3], VertexFormat::Uint16x4),
        );
        geometry.set_attribute(
            "weights",
            Attribute::new_planar(&[[32767_u16, 32768, 0, 0]; 3], VertexFormat::Unorm16x4),
        );
        geometry.set_attribute(
            "quantized",
            Attribute::new_planar(&[[0_i16, 1, 2, 0]; 3], VertexFormat::Snorm16x4),
        );
        geometry.set_attribute(
            "instance_color",
            Attribute::new_instanced(&[[1.0_f32; 4]; 2], VertexFormat::Float32x4),
        );
        for delta in [0.1_f32, 0.3] {
            geometry.add_morph_attribute(
                "position",
                Attribute::new_planar(&[[delta, 0.0, 0.0]; 3], VertexFormat::Float32x3),
            );
            geometry.add_morph_attribute(
                "normal",
                Attribute::new_planar(&[[0.0_f32, delta, 0.0]; 3], VertexFormat::Float32x3),
            );
        }
        geometry.build_morph_storage_buffers();
        geometry.set_morph_target_names(vec!["Smile".into(), "Blink".into()]);
        geometry.draw_range = 1..3;
        geometry.bounding_box = BoundingBox::infinite();
        geometry.bounding_sphere = BoundingSphere {
            center: Vec3::new(1.0, 2.0, 3.0),
            radius: f32::INFINITY,
        };
        geometry
    }

    fn rewrite_metadata(encoded: &[u8], edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
        let metadata_length = u32::from_le_bytes(encoded[12..16].try_into().unwrap()) as usize;
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&encoded[HEADER_BYTES..HEADER_BYTES + metadata_length]).unwrap();
        edit(&mut metadata);
        let metadata = serde_json::to_vec(&metadata).unwrap();
        let mut result = encoded[..HEADER_BYTES].to_vec();
        result[12..16].copy_from_slice(&(metadata.len() as u32).to_le_bytes());
        result.extend_from_slice(&metadata);
        result.extend_from_slice(&encoded[HEADER_BYTES + metadata_length..]);
        result
    }

    #[test]
    fn interleaved_skin_quantization_instances_and_morph_roundtrip() {
        let geometry = authored_geometry();
        let encoded = encode_geometry(&geometry).unwrap();
        let decoded = decode_geometry(&encoded).unwrap();
        assert_ne!(geometry.uuid(), decoded.uuid());
        assert_eq!(encode_geometry(&decoded).unwrap(), encoded);
        let position = decoded.get_attribute("position").unwrap();
        let normal = decoded.get_attribute("normal").unwrap();
        assert_eq!(position.buffer.id, normal.buffer.id);
        assert!(Arc::ptr_eq(
            position.data.as_ref().unwrap(),
            normal.data.as_ref().unwrap()
        ));
        assert_ne!(
            position.buffer.id,
            geometry.get_attribute("position").unwrap().buffer.id
        );
        assert_eq!(
            decoded.morph_position_bytes(),
            geometry.morph_position_bytes()
        );
        assert_eq!(decoded.morph_normal_bytes(), geometry.morph_normal_bytes());
        assert_eq!(decoded.morph_target_names(), &["Smile", "Blink"]);
        assert_eq!(decoded.morph_target_count(), 2);
        assert_eq!(decoded.morph_vertex_count(), 3);
        assert_eq!(decoded.draw_range, 1..3);
        assert_eq!(
            decoded.bounding_sphere.radius.to_bits(),
            f32::INFINITY.to_bits()
        );
        assert_eq!(
            decoded.get_attribute("instance_color").unwrap().step_mode,
            VertexStepMode::Instance
        );
        assert_eq!(
            decoded.get_attribute("quantized").unwrap().format,
            VertexFormat::Snorm16x4
        );
        assert_eq!(decoded.shader_defines(), geometry.shader_defines());
    }

    #[test]
    fn distinct_gpu_buffers_can_share_one_cpu_allocation() {
        let mut geometry = Geometry::new();
        let first = Attribute::new_planar(&[[0.0_f32; 4]; 3], VertexFormat::Float32x4);
        let mut second = first.clone();
        second.buffer = BufferRef::new(first.buffer.size, first.buffer.usage, None);
        geometry.set_attribute("a", first);
        geometry.set_attribute("b", second);
        let encoded = encode_geometry(&geometry).unwrap();
        let decoded = decode_geometry(&encoded).unwrap();
        let first = decoded.get_attribute("a").unwrap();
        let second = decoded.get_attribute("b").unwrap();
        assert_ne!(first.buffer.id, second.buffer.id);
        assert!(Arc::ptr_eq(
            first.data.as_ref().unwrap(),
            second.data.as_ref().unwrap()
        ));
        assert_eq!(encode_geometry(&decoded).unwrap(), encoded);
    }

    #[test]
    fn preserves_unbuilt_morph_authoring_data_and_names() {
        let mut geometry = Geometry::new();
        geometry
            .morph_attributes
            .insert("normal".into(), Vec::new());
        geometry.add_morph_attribute(
            "position",
            Attribute::new_planar(&[[0.1_f32, 0.0, 0.0]], VertexFormat::Float32x3),
        );
        geometry.set_morph_target_names(vec!["Unbuilt".into()]);
        let encoded = encode_geometry(&geometry).unwrap();
        let decoded = decode_geometry(&encoded).unwrap();
        assert!(!decoded.has_morph_targets());
        assert!(decoded.morph_attributes["normal"].is_empty());
        assert_eq!(decoded.morph_attributes["position"].len(), 1);
        assert_eq!(decoded.morph_target_names(), &["Unbuilt"]);
        assert_eq!(encode_geometry(&decoded).unwrap(), encoded);
    }

    #[test]
    fn strips_allow_restart_indices_and_uint32_roundtrip() {
        let mut geometry = Geometry::new();
        geometry.set_attribute(
            "position",
            Attribute::new_planar(&[[0.0_f32; 3]; 3], VertexFormat::Float32x3),
        );
        geometry.set_indices_u32(&[0, 1, u32::MAX, 1, 2]);
        geometry.topology = PrimitiveTopology::LineStrip;
        let encoded = encode_geometry(&geometry).unwrap();
        assert_eq!(
            encode_geometry(&decode_geometry(&encoded).unwrap()).unwrap(),
            encoded
        );
        geometry.topology = PrimitiveTopology::LineList;
        assert!(encode_geometry(&geometry).is_err());
    }

    #[test]
    fn rejects_missing_cpu_data_and_conflicting_shared_buffers() {
        let mut geometry = authored_geometry();
        geometry.get_attribute_mut("position").unwrap().data = None;
        assert!(matches!(
            encode_geometry(&geometry),
            Err(NativeGeometryError::Unsupported(_))
        ));
        let mut geometry = authored_geometry();
        let attribute = geometry.get_attribute_mut("normal").unwrap();
        Arc::make_mut(attribute.data.as_mut().unwrap())[0] = 7;
        assert!(
            encode_geometry(&geometry)
                .unwrap_err()
                .to_string()
                .contains("conflicting")
        );
    }

    #[test]
    fn rejects_truncated_headers_unknown_versions_and_bad_lengths() {
        let encoded = encode_geometry(&authored_geometry()).unwrap();
        for length in 0..HEADER_BYTES {
            assert!(decode_geometry(&encoded[..length]).is_err());
        }
        let mut bytes = encoded.clone();
        bytes[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_geometry(&bytes),
            Err(NativeGeometryError::Unsupported(_))
        ));
        let mut bytes = encoded.clone();
        bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_geometry(&bytes).is_err());
        let mut bytes = encoded.clone();
        bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode_geometry(&bytes).is_err());
        assert!(decode_geometry(&encoded[..encoded.len() - 1]).is_err());
        let mut bytes = encoded;
        bytes.push(0);
        assert!(decode_geometry(&bytes).is_err());
    }

    #[test]
    fn rejects_bad_references_ranges_formats_duplicate_names_and_morph_sizes() {
        let encoded = encode_geometry(&authored_geometry()).unwrap();
        for mutate in [
            |value: &mut serde_json::Value| value["buffers"][0]["blob"] = 999_999.into(),
            |value: &mut serde_json::Value| {
                value["buffers"][0]["size"] = MAX_NATIVE_GEOMETRY_BYTES.into();
                value["buffers"][1]["size"] = MAX_NATIVE_GEOMETRY_BYTES.into();
            },
            |value: &mut serde_json::Value| value["blobs"][0]["offset"] = u64::MAX.into(),
            |value: &mut serde_json::Value| {
                value["attributes"][0]["attribute"]["buffer"] = 999_999.into();
            },
            |value: &mut serde_json::Value| {
                value["attributes"][0]["attribute"]["count"] = u32::MAX.into();
            },
            |value: &mut serde_json::Value| {
                value["attributes"][0]["attribute"]["stride"] = u64::MAX.into();
            },
            |value: &mut serde_json::Value| {
                value["attributes"][0]["attribute"]["format"] = "FutureFormat".into();
            },
            |value: &mut serde_json::Value| {
                value["attributes"][1]["name"] = value["attributes"][0]["name"].clone();
            },
            |value: &mut serde_json::Value| value["morph"]["targets"] = u32::MAX.into(),
            |value: &mut serde_json::Value| value["bounds"][0] = f32::NAN.to_bits().into(),
        ] {
            assert!(decode_geometry(&rewrite_metadata(&encoded, mutate)).is_err());
        }
    }

    #[test]
    fn rejects_payload_index_outside_vertex_range() {
        let encoded = encode_geometry(&authored_geometry()).unwrap();
        let metadata_length = u32::from_le_bytes(encoded[12..16].try_into().unwrap()) as usize;
        let document: Document =
            serde_json::from_slice(&encoded[HEADER_BYTES..HEADER_BYTES + metadata_length]).unwrap();
        let indices = document.indices.unwrap();
        let offset = document.blobs[document.buffers[indices.buffer].blob].offset as usize;
        let mut corrupted = encoded;
        let start = HEADER_BYTES + metadata_length + offset;
        corrupted[start..start + 2].copy_from_slice(&99_u16.to_le_bytes());
        assert!(
            decode_geometry(&corrupted)
                .unwrap_err()
                .to_string()
                .contains("missing vertex")
        );
    }
}
