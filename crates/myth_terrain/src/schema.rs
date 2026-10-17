use crate::{Error, Result, error::invalid};
use serde::{Deserialize, Serialize, de::DeserializeSeed};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

pub const MAX_ROOT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_INDEX_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_ADDRESS: i64 = 1 << 50;
pub const HEADER_BYTES: usize = 48;
pub const DIRECTORY_ENTRY_BYTES: usize = 120;

#[must_use]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_digest(&sha256(bytes))
}
#[must_use]
pub fn hex_digest(digest: &[u8; 32]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for byte in digest {
        write!(&mut out, "{byte:02x}").expect("String write");
    }
    out
}
pub fn parse_digest(value: &str) -> Result<[u8; 32]> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(invalid(
            "SHA-256 must be 64 lowercase hexadecimal characters",
        ));
    }
    let mut digest = [0; 32];
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[i * 2..i * 2 + 2], 16)
            .map_err(|_| invalid("invalid digest"))?;
    }
    Ok(digest)
}

/// Four printable ASCII bytes. JSON representation is a four-character string.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FourCc(pub [u8; 4]);
pub const HGHT: FourCc = FourCc(*b"HGHT");
pub const COVR: FourCc = FourCc(*b"COVR");
pub const WGHT: FourCc = FourCc(*b"WGHT");
impl FourCc {
    #[must_use]
    pub fn is_core(self) -> bool {
        matches!(self, HGHT | COVR | WGHT)
    }
    pub fn validate(self) -> Result<()> {
        if self.0.iter().all(|b| (0x20..=0x7e).contains(b)) {
            Ok(())
        } else {
            Err(invalid("FourCC must be printable ASCII"))
        }
    }
}
impl fmt::Display for FourCc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", String::from_utf8_lossy(&self.0))
    }
}
impl Serialize for FourCc {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        let value = std::str::from_utf8(&self.0).map_err(serde::ser::Error::custom)?;
        s.serialize_str(value)
    }
}
impl<'de> Deserialize<'de> for FourCc {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        let bytes: [u8; 4] = s
            .as_bytes()
            .try_into()
            .map_err(|_| serde::de::Error::custom("FourCC length"))?;
        let value = Self(bytes);
        value.validate().map_err(serde::de::Error::custom)?;
        Ok(value)
    }
}

pub mod decimal_i64 {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &i64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&v.to_string())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<i64, D::Error> {
        let s = String::deserialize(d)?;
        let n = s.parse::<i64>().map_err(serde::de::Error::custom)?;
        if n.to_string() != s {
            return Err(serde::de::Error::custom("noncanonical decimal i64"));
        }
        Ok(n)
    }
}
pub mod decimal_u64 {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &u64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&v.to_string())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
        let s = String::deserialize(d)?;
        let n = s.parse::<u64>().map_err(serde::de::Error::custom)?;
        if n.to_string() != s {
            return Err(serde::de::Error::custom("noncanonical decimal u64"));
        }
        Ok(n)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FormatVersion {
    pub major: u16,
    pub minor: u16,
}
impl Default for FormatVersion {
    fn default() -> Self {
        Self { major: 0, minor: 1 }
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    Source,
    Cooked,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub tile_cells: u32,
    pub weight_cells: u32,
    pub cell_size_m: [f64; 2],
    pub height_quantum_m: f64,
    pub region_lod: u32,
    pub max_lod: u32,
}
impl Grid {
    pub fn validate(&self) -> Result<()> {
        if !(32..=1024).contains(&self.tile_cells) || !self.tile_cells.is_power_of_two() {
            return Err(invalid("tile_cells must be a power of two in 32..=1024"));
        }
        if !(1..=2048).contains(&self.weight_cells) || !self.weight_cells.is_power_of_two() {
            return Err(invalid("weight_cells must be a power of two in 1..=2048"));
        }
        if self
            .cell_size_m
            .iter()
            .chain([&self.height_quantum_m])
            .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err(invalid("grid metric scales must be positive and finite"));
        }
        if self.region_lod > 10 || self.max_lod > 30 {
            return Err(invalid("LOD outside format domain"));
        }
        Ok(())
    }
    #[must_use]
    pub fn height_sample_count(&self) -> usize {
        (self.tile_cells as usize + 1).pow(2)
    }
    #[must_use]
    pub fn weight_sample_count(&self) -> usize {
        (self.weight_cells as usize + 1).pow(2)
    }
    #[must_use]
    pub fn cell_count(&self) -> usize {
        (self.tile_cells as usize).pow(2)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TileBounds {
    #[serde(with = "decimal_i64")]
    pub min_x: i64,
    #[serde(with = "decimal_i64")]
    pub min_z: i64,
    #[serde(with = "decimal_i64")]
    pub max_x_exclusive: i64,
    #[serde(with = "decimal_i64")]
    pub max_z_exclusive: i64,
}
impl TileBounds {
    pub fn validate(&self) -> Result<()> {
        if self.min_x >= self.max_x_exclusive || self.min_z >= self.max_z_exclusive {
            return Err(invalid("bounds must be nonempty"));
        }
        for v in [
            self.min_x,
            self.min_z,
            self.max_x_exclusive,
            self.max_z_exclusive,
        ] {
            check_address(i128::from(v))?;
        }
        Ok(())
    }
    #[must_use]
    pub fn contains(&self, x: i64, z: i64) -> bool {
        x >= self.min_x && x < self.max_x_exclusive && z >= self.min_z && z < self.max_z_exclusive
    }
    pub fn at_lod(&self, lod: u32) -> Result<Self> {
        self.validate()?;
        if lod > 30 {
            return Err(invalid("LOD exceeds 30"));
        }
        let d = 1_i64 << lod;
        Ok(Self {
            min_x: self.min_x.div_euclid(d),
            min_z: self.min_z.div_euclid(d),
            max_x_exclusive: (self.max_x_exclusive - 1).div_euclid(d) + 1,
            max_z_exclusive: (self.max_z_exclusive - 1).div_euclid(d) + 1,
        })
    }
    pub fn count(&self) -> Result<u64> {
        let n = (i128::from(self.max_x_exclusive) - i128::from(self.min_x))
            * (i128::from(self.max_z_exclusive) - i128::from(self.min_z));
        u64::try_from(n).map_err(|_| invalid("bounds count overflow"))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ContainerRef {
    pub uri: String,
    #[serde(with = "decimal_u64")]
    pub byte_length: u64,
    #[serde(with = "decimal_u64")]
    pub index_byte_length: u64,
    pub index_sha256: String,
}
impl ContainerRef {
    pub fn validate(&self) -> Result<()> {
        if self.uri.is_empty() || self.uri.len() > 16384 {
            return Err(invalid("container URI is empty or too long"));
        }
        if self.index_byte_length < HEADER_BYTES as u64
            || self.index_byte_length > MAX_INDEX_BYTES
            || self.index_byte_length > self.byte_length
            || !(self.index_byte_length - HEADER_BYTES as u64)
                .is_multiple_of(DIRECTORY_ENTRY_BYTES as u64)
        {
            return Err(invalid("invalid container index/total lengths"));
        }
        parse_digest(&self.index_sha256)?;
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RegionRef {
    #[serde(with = "decimal_i64")]
    pub x: i64,
    #[serde(with = "decimal_i64")]
    pub z: i64,
    pub container: ContainerRef,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub id: u32,
    pub name: String,
    pub material_slot: String,
    pub uv_period_m: [f64; 2],
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BuildInfo {
    pub source_root_sha256: String,
    pub cooker: String,
    pub cooker_version: String,
    pub recipe_sha256: String,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
pub struct RequiredPayload {
    pub kind: FourCc,
    pub payload_schema: u16,
    pub compression: u32,
}
impl RequiredPayload {
    #[must_use]
    pub fn is_supported(&self) -> bool {
        self.kind.is_core() && self.payload_schema == 1 && self.compression <= 1
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ContentRef {
    pub id: String,
    pub kind: String,
    pub version: u32,
    pub required: bool,
    pub uri: String,
    pub sha256: String,
    pub bounds_base_cells: TileBounds,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Extension {
    pub version: u32,
    pub required: bool,
    pub data: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Root {
    pub format: String,
    pub version: FormatVersion,
    pub profile: Profile,
    pub dataset_id: String,
    pub revision_id: String,
    pub grid_id: String,
    pub grid: Grid,
    pub base_tile_bounds: TileBounds,
    pub layers: Vec<Layer>,
    pub regions: Vec<RegionRef>,
    pub overview: Option<ContainerRef>,
    pub build: Option<BuildInfo>,
    pub required_payloads: Vec<RequiredPayload>,
    pub content_refs: Vec<ContentRef>,
    pub extensions: BTreeMap<String, Extension>,
}
impl Root {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_ROOT_BYTES {
            return Err(Error::BudgetExceeded("root exceeds 16 MiB".into()));
        }
        // This pass rejects duplicate keys even in arbitrary extension objects.
        let mut deserializer = serde_json::Deserializer::from_slice(bytes);
        let value = JsonSeed {
            depth: 0,
            budget: std::rc::Rc::new(std::cell::Cell::new(64 * 1024 * 1024)),
        }
        .deserialize(&mut deserializer)?;
        deserializer.end()?;
        let object = value
            .as_object()
            .ok_or_else(|| invalid("root must be an object"))?;
        for field in [
            "format",
            "version",
            "profile",
            "dataset_id",
            "revision_id",
            "grid_id",
            "grid",
            "base_tile_bounds",
            "layers",
            "regions",
            "overview",
            "build",
            "required_payloads",
            "content_refs",
            "extensions",
        ] {
            if !object.contains_key(field) {
                return Err(invalid(format!("missing root field {field}")));
            }
        }
        let root: Self = serde_json::from_value(value)?;
        root.validate()?;
        Ok(root)
    }
    pub fn to_json(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        if bytes.len() > MAX_ROOT_BYTES {
            return Err(Error::BudgetExceeded("root exceeds 16 MiB".into()));
        }
        // Typed callers can construct extension trees and strings without using
        // the bounded JSON reader. Never emit a root that reader must reject.
        Self::from_json(&bytes)?;
        Ok(bytes)
    }
    pub fn validate(&self) -> Result<()> {
        if self.format != "myth-terrain" {
            return Err(invalid("wrong root format"));
        }
        if self.version != FormatVersion::default() {
            return Err(Error::Unsupported("root version".into()));
        }
        for id in [&self.dataset_id, &self.revision_id, &self.grid_id] {
            validate_uuid(id)?;
        }
        self.grid.validate()?;
        self.base_tile_bounds.validate()?;
        if self.profile == Profile::Source && (self.grid.max_lod != 0 || self.build.is_some()) {
            return Err(invalid("source requires max_lod=0 and null build"));
        }
        if self.profile == Profile::Cooked && self.build.is_none() {
            return Err(invalid("cooked root requires build identity"));
        }
        if let Some(b) = &self.build {
            parse_digest(&b.source_root_sha256)?;
            parse_digest(&b.recipe_sha256)?;
            if b.cooker.is_empty() || b.cooker_version.is_empty() {
                return Err(invalid("empty cooker identity"));
            }
        }
        for lod in 0..=self.grid.max_lod {
            let bounds = self.base_tile_bounds.at_lod(lod)?;
            for (x, z) in [
                (bounds.min_x, bounds.min_z),
                (bounds.max_x_exclusive - 1, bounds.max_z_exclusive - 1),
            ] {
                PageCoord { lod, x, z }.validate(&self.grid)?;
            }
        }
        if self.layers.is_empty() || self.layers.len() > 65536 {
            return Err(invalid("layer count outside 1..=65536"));
        }
        if !self.layers.windows(2).all(|p| p[0].id < p[1].id) {
            return Err(invalid("layer IDs must be sorted and unique"));
        }
        for l in &self.layers {
            if l.material_slot.is_empty()
                || l.uv_period_m.iter().any(|v| !v.is_finite() || *v <= 0.)
            {
                return Err(invalid("invalid material binding or UV scale"));
            }
        }
        let rb = self.base_tile_bounds.at_lod(self.grid.region_lod)?;
        if rb.count()? > 65536 || self.regions.len() as u64 != rb.count()? {
            return Err(invalid("RegionRef list must exactly cover base bounds"));
        }
        let mut previous = None;
        for r in &self.regions {
            let key = (r.z, r.x);
            if previous.is_some_and(|p| p >= key) || !rb.contains(r.x, r.z) {
                return Err(invalid(
                    "region references must be unique, ordered, and in bounds",
                ));
            }
            previous = Some(key);
            r.container.validate()?;
        }
        let need_overview =
            self.profile == Profile::Cooked && self.grid.max_lod > self.grid.region_lod;
        if self.overview.is_some() != need_overview {
            return Err(invalid("incorrect overview presence"));
        }
        if let Some(r) = &self.overview {
            r.validate()?;
        }
        if self.required_payloads.len() > 4096
            || !self.required_payloads.windows(2).all(|p| p[0] < p[1])
        {
            return Err(invalid(
                "required payload inventory must be sorted, unique, and bounded",
            ));
        }
        for p in &self.required_payloads {
            p.kind.validate()?;
            if !p.is_supported() {
                return Err(Error::Unsupported(format!(
                    "required {}/{}/{}",
                    p.kind, p.payload_schema, p.compression
                )));
            }
        }
        for kind in [HGHT, COVR, WGHT] {
            if !self.required_payloads.iter().any(|p| p.kind == kind) {
                return Err(invalid("required inventory omits a core kind"));
            }
        }
        if self.content_refs.len() > 65536 {
            return Err(Error::BudgetExceeded("content reference count".into()));
        }
        let mut ids = BTreeSet::new();
        for c in &self.content_refs {
            validate_uuid(&c.id)?;
            if !ids.insert(&c.id) || !namespaced(&c.kind) || c.version == 0 || c.uri.is_empty() {
                return Err(invalid("invalid external content identity"));
            }
            parse_digest(&c.sha256)?;
            c.bounds_base_cells.validate()?;
            if c.required
                && !((c.kind == crate::content::CONTENT_REF_KIND
                    && c.version == crate::content::CONTENT_VERSION)
                    || (c.kind == crate::linear_content::LINEAR_CONTENT_REF_KIND
                        && c.version == crate::linear_content::LINEAR_CONTENT_VERSION))
            {
                return Err(Error::Unsupported(format!(
                    "required external content {}",
                    c.kind
                )));
            }
        }
        for (name, e) in &self.extensions {
            if !namespaced(name) || e.version == 0 {
                return Err(invalid("invalid extension identity"));
            }
            if e.required {
                return Err(Error::Unsupported(format!("required extension {name}")));
            }
        }
        Ok(())
    }
    #[must_use]
    pub fn container(&self, location: ContainerLocation) -> Option<&ContainerRef> {
        match location {
            ContainerLocation::Overview => self.overview.as_ref(),
            ContainerLocation::Region { x, z } => self
                .regions
                .binary_search_by_key(&(z, x), |r| (r.z, r.x))
                .ok()
                .map(|i| &self.regions[i].container),
        }
    }
    pub fn contains_page(&self, coord: PageCoord) -> Result<bool> {
        if coord.lod > self.grid.max_lod {
            return Ok(false);
        }
        Ok(self
            .base_tile_bounds
            .at_lod(coord.lod)?
            .contains(coord.x, coord.z))
    }
}
fn validate_uuid(s: &str) -> Result<()> {
    let id = uuid::Uuid::parse_str(s).map_err(|_| invalid("invalid UUID"))?;
    if id.hyphenated().to_string() != s {
        return Err(invalid("UUID must be lowercase hyphenated"));
    }
    Ok(())
}
fn namespaced(s: &str) -> bool {
    s.split_once(':')
        .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty())
        || s.split_once('.')
            .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty())
}
pub(crate) fn check_address(v: i128) -> Result<i64> {
    if v < -i128::from(MAX_ADDRESS) || v > i128::from(MAX_ADDRESS) {
        Err(invalid("integer sample/tick outside +/-2^50"))
    } else {
        Ok(v as i64)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PageCoord {
    pub lod: u32,
    pub x: i64,
    pub z: i64,
}
impl Ord for PageCoord {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.lod, self.z, self.x).cmp(&(other.lod, other.z, other.x))
    }
}
impl PartialOrd for PageCoord {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl PageCoord {
    pub fn validate(self, grid: &Grid) -> Result<()> {
        grid.validate()?;
        if self.lod > grid.max_lod {
            return Err(invalid("page LOD outside root"));
        }
        for size in [grid.tile_cells, grid.weight_cells] {
            for v in [self.x, self.z] {
                check_address(i128::from(v) * i128::from(size) * (1_i128 << self.lod))?;
                check_address((i128::from(v) + 1) * i128::from(size) * (1_i128 << self.lod))?;
            }
        }
        let b = self.base_cell_bounds(grid)?;
        for (v, scale) in [
            (b.min_x, grid.cell_size_m[0]),
            (b.max_x_exclusive, grid.cell_size_m[0]),
            (b.min_z, grid.cell_size_m[1]),
            (b.max_z_exclusive, grid.cell_size_m[1]),
        ] {
            if !(v as f64 * scale).is_finite() {
                return Err(invalid("non-finite metric page coordinate"));
            }
        }
        Ok(())
    }
    pub fn base_cell_bounds(self, grid: &Grid) -> Result<TileBounds> {
        if self.lod > 30 {
            return Err(invalid("LOD exceeds 30"));
        }
        let s = i128::from(grid.tile_cells) * (1_i128 << self.lod);
        Ok(TileBounds {
            min_x: check_address(i128::from(self.x) * s)?,
            min_z: check_address(i128::from(self.z) * s)?,
            max_x_exclusive: check_address((i128::from(self.x) + 1) * s)?,
            max_z_exclusive: check_address((i128::from(self.z) + 1) * s)?,
        })
    }
    #[must_use]
    pub fn location(self, grid: &Grid) -> ContainerLocation {
        if self.lod > grid.region_lod {
            ContainerLocation::Overview
        } else {
            let d = 1_i64 << (grid.region_lod - self.lod);
            ContainerLocation::Region {
                x: self.x.div_euclid(d),
                z: self.z.div_euclid(d),
            }
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PageKey {
    pub kind: FourCc,
    pub coord: PageCoord,
}
impl PageKey {
    #[must_use]
    pub const fn new(kind: FourCc, lod: u32, x: i64, z: i64) -> Self {
        Self {
            kind,
            coord: PageCoord { lod, x, z },
        }
    }
}
impl Ord for PageKey {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (self.coord, self.kind).cmp(&(o.coord, o.kind))
    }
}
impl PartialOrd for PageKey {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ContainerLocation {
    Region { x: i64, z: i64 },
    Overview,
}

// A bounded preliminary JSON parser retains duplicate-key rejection in extensions.
struct JsonSeed {
    depth: usize,
    budget: std::rc::Rc<std::cell::Cell<usize>>,
}
impl JsonSeed {
    fn charge<E: serde::de::Error>(&self, n: usize) -> std::result::Result<(), E> {
        let b = self.budget.get();
        if n > b {
            return Err(E::custom("JSON metadata allocation limit"));
        }
        self.budget.set(b - n);
        Ok(())
    }
    fn child(&self) -> Self {
        Self {
            depth: self.depth + 1,
            budget: self.budget.clone(),
        }
    }
}
impl<'de> serde::de::DeserializeSeed<'de> for JsonSeed {
    type Value = serde_json::Value;
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        d: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        if self.depth > 32 {
            return Err(serde::de::Error::custom("JSON depth exceeds 32"));
        }
        self.charge::<D::Error>(64)?;
        d.deserialize_any(self)
    }
}
impl<'de> serde::de::Visitor<'de> for JsonSeed {
    type Value = serde_json::Value;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("bounded JSON")
    }
    fn visit_bool<E: serde::de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: serde::de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
        serde_json::Number::from_f64(v)
            .map(serde_json::Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON"))
    }
    fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
        if v.len() > 16384 {
            return Err(E::custom("JSON string exceeds 16 KiB"));
        }
        self.charge::<E>(v.len())?;
        Ok(v.into())
    }
    fn visit_string<E: serde::de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
        self.visit_str(&v)
    }
    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(serde_json::Value::Null)
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut a: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut v = Vec::new();
        while let Some(x) = a.next_element_seed(self.child())? {
            v.push(x);
        }
        Ok(v.into())
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut a: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut m = serde_json::Map::new();
        while let Some(k) = a.next_key::<String>()? {
            if k.len() > 16384 || m.contains_key(&k) {
                return Err(serde::de::Error::custom("duplicate or oversized JSON key"));
            }
            self.charge::<A::Error>(k.len() + 32)?;
            m.insert(k, a.next_value_seed(self.child())?);
        }
        Ok(m.into())
    }
}
