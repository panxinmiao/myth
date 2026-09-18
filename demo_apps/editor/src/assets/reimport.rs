//! Reviewed three-way source merges. Names below identify *source* objects only;
//! authoring names and importer array indices are never used for matching.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationDocument, AnimationProperty,
    AnimationTrackDocument, AssetDocument, MaterialDocument, NodeDocument, Result, SceneDocument,
    SceneIoError,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const METADATA_KEY: &str = "myth.reimport.v1";
const MAX_BASELINE_BYTES: usize = 64 * 1024 * 1024;
const MAX_COMPRESSED_BASELINE_BYTES: usize = MAX_BASELINE_BYTES + 1024 * 1024;
const MAX_ENCODED_BASELINE_BYTES: usize = MAX_COMPRESSED_BASELINE_BYTES.div_ceil(3) * 4;
const BASELINE_ENCODING: &str = "zstd+base64+typed-json";

#[derive(Clone, Debug)]
struct ImportRecord {
    root: String,
    source: PathBuf,
    source_layout_signature: Option<String>,
    baseline: SceneDocument,
    curve_hashes: BTreeMap<String, Vec<String>>,
    unsupported_reason: Option<String>,
}

/// Summaries and layout guards only read these fields. Deserializing from a
/// borrowed Value skips the opaque baseline without cloning or decoding it.
#[derive(Debug, Serialize, Deserialize)]
struct ImportHeader {
    version: u32,
    root: String,
    source: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_layout_signature: Option<String>,
    unsupported_reason: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BaselineEnvelope<'a> {
    encoding: &'a str,
    uncompressed_bytes: u64,
    sha256: &'a str,
    data: &'a str,
}

#[derive(Clone, Debug)]
pub struct ImportSummary {
    pub root: String,
    pub source: PathBuf,
    pub unsupported_reason: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ReimportPlan {
    pub root: String,
    pub source: PathBuf,
    pub added_nodes: Vec<String>,
    pub removed_nodes: Vec<String>,
    pub updated_nodes: Vec<String>,
    pub added_clips: Vec<String>,
    pub removed_clips: Vec<String>,
    pub updated_clips: Vec<String>,
    pub changed_assets: Vec<String>,
    pub preserved_overrides: Vec<String>,
    pub conflicts: Vec<String>,
    original: SceneDocument,
    candidate: Option<SceneDocument>,
    source_fingerprint: String,
    asset_base: PathBuf,
}

impl ReimportPlan {
    #[must_use]
    pub fn node_label(&self, id: &str) -> String {
        let node = self
            .candidate
            .as_ref()
            .and_then(|doc| doc.nodes.iter().find(|node| node.id == id))
            .or_else(|| self.original.nodes.iter().find(|node| node.id == id));
        crate::ui::display_name::node_name(node.and_then(|node| node.name.as_deref()), id)
    }

    #[must_use]
    pub fn clip_label(&self, id: &str) -> String {
        let clip = self
            .candidate
            .as_ref()
            .and_then(|doc| doc.animation.clips.get(id))
            .or_else(|| self.original.animation.clips.get(id));
        crate::ui::display_name::node_name(clip.map(|clip| clip.name.as_str()), id)
    }

    #[must_use]
    pub fn can_apply(&self) -> bool {
        self.conflicts.is_empty() && self.candidate.is_some()
    }

    /// The review is invalidated by either authoring edits or changed source
    /// bytes (including local glTF buffer/image sidecars).
    pub fn apply(&self, current: &SceneDocument) -> Result<SceneDocument> {
        if current != &self.original {
            return Err(invalid("the scene changed after this reimport review"));
        }
        if !self.can_apply() {
            return Err(invalid("resolve reimport conflicts before applying"));
        }
        require_reimport_unlocked(current, &self.root, &self.source, &self.asset_base)?;
        if source_fingerprint(&self.source)? != self.source_fingerprint {
            return Err(invalid("source files changed after this reimport review"));
        }
        Ok(self.candidate.as_ref().expect("reviewed candidate").clone())
    }
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Model reimport: {message}"))
}

fn metadata_records(document: &SceneDocument) -> Result<Option<&serde_json::Map<String, Value>>> {
    document
        .editor_metadata
        .get(METADATA_KEY)
        .map(|value| {
            value
                .as_object()
                .ok_or_else(|| invalid("import metadata must be an object"))
        })
        .transpose()
}

fn read_header(root: &str, value: &Value) -> Result<ImportHeader> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid("import record must be an object"))?;
    if object.keys().any(|key| {
        !matches!(
            key.as_str(),
            "version"
                | "root"
                | "source"
                | "source_layout_signature"
                | "baseline"
                | "curve_hashes"
                | "unsupported_reason"
        )
    }) {
        return Err(invalid("unknown import baseline metadata field"));
    }
    let header = ImportHeader::deserialize(value)?;
    if !matches!(header.version, 1..=3) || header.root != root {
        return Err(invalid(
            "unsupported or inconsistent import baseline metadata",
        ));
    }
    Ok(header)
}

fn headers(document: &SceneDocument) -> Result<Vec<ImportHeader>> {
    metadata_records(document)?
        .into_iter()
        .flatten()
        .map(|(root, value)| read_header(root, value))
        .collect()
}

fn decode_baseline(value: &Value) -> Result<SceneDocument> {
    let envelope = BaselineEnvelope::deserialize(value)?;
    if envelope.encoding != BASELINE_ENCODING {
        return Err(invalid("unsupported baseline encoding"));
    }
    if envelope.uncompressed_bytes == 0
        || envelope.uncompressed_bytes > MAX_BASELINE_BYTES as u64
        || envelope.data.len() > MAX_ENCODED_BASELINE_BYTES
    {
        return Err(invalid(
            "import baseline exceeds its decoded or encoded size limit",
        ));
    }
    if envelope.sha256.len() != 64 || !envelope.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(invalid("invalid baseline content digest"));
    }
    let compressed = BASE64
        .decode(envelope.data)
        .map_err(|error| invalid(format!("invalid baseline base64: {error}")))?;
    if compressed.len() > MAX_COMPRESSED_BASELINE_BYTES {
        return Err(invalid("compressed import baseline exceeds its size limit"));
    }
    let mut decoder = zstd::stream::read::Decoder::new(compressed.as_slice())
        .map_err(|error| invalid(format!("invalid baseline compression: {error}")))?;
    // Bound the decoder's internal window as well as its output. A malicious
    // frame must not allocate a huge history buffer before producing one byte.
    decoder.window_log_max(26)?;
    let mut bytes = Vec::new();
    decoder
        .take(envelope.uncompressed_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| invalid(format!("invalid baseline compression: {error}")))?;
    if bytes.len() as u64 != envelope.uncompressed_bytes {
        return Err(invalid(
            "baseline decoded length does not match its envelope",
        ));
    }
    if format!("{:x}", Sha256::digest(&bytes)) != envelope.sha256 {
        return Err(invalid("baseline content digest does not match"));
    }
    // Deserialize typed JSON directly: routing f32 curves through Value would
    // expand their decimal representation to f64 before the next serialization.
    Ok(serde_json::from_slice(&bytes)?)
}

fn records(document: &SceneDocument) -> Result<BTreeMap<String, ImportRecord>> {
    metadata_records(document)?
        .into_iter()
        .flatten()
        .map(|(root, value)| {
            let header = read_header(root, value)?;
            let payload = value
                .get("baseline")
                .ok_or_else(|| invalid("import record has no baseline"))?;
            let baseline = if header.version == 2 {
                decode_baseline(payload)?
            } else {
                // Legacy scenes already contain the original source values;
                // never regenerate this baseline from current edits or sources.
                SceneDocument::deserialize(payload)?
            };
            let mut record = ImportRecord {
                root: header.root,
                source: header.source,
                source_layout_signature: header.source_layout_signature,
                baseline,
                curve_hashes: if header.version == 3 {
                    serde_json::from_value(
                        value
                            .get("curve_hashes")
                            .cloned()
                            .ok_or_else(|| invalid("missing baseline curve fingerprints"))?,
                    )?
                } else {
                    BTreeMap::new()
                },
                unsupported_reason: header.unsupported_reason,
            };
            if header.version < 3 {
                compact_record(&mut record);
            }
            validate_curve_hashes(&record)?;
            Ok((root.clone(), record))
        })
        .collect()
}

fn store_records(
    document: &mut SceneDocument,
    records: &BTreeMap<String, ImportRecord>,
) -> Result<()> {
    let mut encoded_records = serde_json::Map::new();
    for (root, record) in records {
        validate_curve_hashes(record)?;
        encoded_records.insert(
            root.clone(),
            serde_json::json!({
                "version": 3,
                "root": record.root,
                "source": record.source,
                "source_layout_signature": record.source_layout_signature,
                "unsupported_reason": record.unsupported_reason,
                "baseline": record.baseline,
                "curve_hashes": record.curve_hashes,
            }),
        );
    }
    document
        .editor_metadata
        .insert(METADATA_KEY.into(), Value::Object(encoded_records));
    Ok(())
}

/// Upgrade actual historical source values, never the current authored curves.
/// The operation is transactional and does not read the original source files.
pub fn compact_baselines(document: &mut SceneDocument) -> Result<bool> {
    if headers(document)?.iter().all(|header| header.version == 3) {
        return Ok(false);
    }
    let records = records(document)?;
    store_records(document, &records)?;
    Ok(true)
}

fn track_digest(track: &AnimationTrackDocument) -> String {
    use myth_scene_io::AnimationValues;
    fn values(hash: &mut Sha256, values: &[f32]) {
        hash.update((values.len() as u64).to_le_bytes());
        for &value in values {
            // Rust's PartialEq treats signed zero as equal, as the original
            // three-way merge did. Keep that behavior across the digest format.
            hash.update(if value == 0.0 { 0_u32 } else { value.to_bits() }.to_le_bytes());
        }
    }
    let mut hash = Sha256::new();
    hash.update(b"myth-source-track-v1\0");
    hash.update(
        serde_json::to_vec(&(track.property, &track.source_path, track.interpolation))
            .expect("track metadata serializes"),
    );
    values(&mut hash, &track.times);
    match &track.values {
        AnimationValues::Vector3(rows) => {
            hash.update(b"vec3");
            hash.update((rows.len() as u64).to_le_bytes());
            for row in rows {
                values(&mut hash, row);
            }
        }
        AnimationValues::Quaternion(rows) => {
            hash.update(b"quat");
            hash.update((rows.len() as u64).to_le_bytes());
            for row in rows {
                values(&mut hash, row);
            }
        }
        AnimationValues::MorphWeights(rows) => {
            hash.update(b"morph");
            hash.update((rows.len() as u64).to_le_bytes());
            for row in rows {
                values(&mut hash, row);
            }
        }
    }
    format!("{:x}", hash.finalize())
}

fn compact_record(record: &mut ImportRecord) {
    use myth_scene_io::{AnimationInterpolation, AnimationValues};
    record.curve_hashes.clear();
    for (id, clip) in &mut record.baseline.animation.clips {
        record
            .curve_hashes
            .insert(id.clone(), clip.tracks.iter().map(track_digest).collect());
        for track in &mut clip.tracks {
            // One valid key retains the shape/source descriptors needed for
            // identity checks. These sentinel values are never sampled or used
            // for curve comparison: curve_hashes is authoritative for merging.
            track.times = vec![0.0];
            let count = if track.interpolation == AnimationInterpolation::CubicSpline {
                3
            } else {
                1
            };
            match &mut track.values {
                AnimationValues::Vector3(values) => values.truncate(count),
                AnimationValues::Quaternion(values) => values.truncate(count),
                AnimationValues::MorphWeights(values) => values.truncate(count),
            }
        }
    }
}

fn validate_curve_hashes(record: &ImportRecord) -> Result<()> {
    if record.curve_hashes.len() != record.baseline.animation.clips.len() {
        return Err(invalid("baseline clip fingerprints do not match clips"));
    }
    for (id, clip) in &record.baseline.animation.clips {
        let Some(hashes) = record.curve_hashes.get(id) else {
            return Err(invalid("missing baseline clip fingerprints"));
        };
        if hashes.len() != clip.tracks.len()
            || hashes
                .iter()
                .any(|hash| hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(invalid("invalid baseline track fingerprints"));
        }
    }
    Ok(())
}

#[allow(
    clippy::float_cmp,
    reason = "Even tiny authored edits must be preserved during source merging"
)]
fn clip_matches(
    before: &AnimationClipDocument,
    hashes: &[String],
    now: &AnimationClipDocument,
) -> bool {
    before.name == now.name
        && before.duration == now.duration
        && before.events == now.events
        && hashes.len() == now.tracks.len()
        && hashes
            .iter()
            .zip(&now.tracks)
            .all(|(hash, track)| hash == &track_digest(track))
}

#[must_use]
pub fn imports(document: &SceneDocument) -> Vec<ImportSummary> {
    headers(document)
        .unwrap_or_default()
        .into_iter()
        .map(|record| ImportSummary {
            root: record.root,
            source: record.source,
            unsupported_reason: record.unsupported_reason,
        })
        .collect()
}

/// Removing an entire import removes its provenance in the same authoring
/// transaction. Child deletions retain the baseline for later three-way merges.
pub fn prune_missing_imports(document: &mut SceneDocument) -> Result<()> {
    let Some(value) = document.editor_metadata.get(METADATA_KEY) else {
        return Ok(());
    };
    let object = value
        .as_object()
        .ok_or_else(|| invalid("import metadata must be an object"))?;
    let nodes: BTreeSet<_> = document.nodes.iter().map(|node| node.id.as_str()).collect();
    if object.keys().all(|root| nodes.contains(root.as_str())) {
        return Ok(());
    }
    let mut imports = records(document)?;
    let before = imports.len();
    imports.retain(|root, _| document.nodes.iter().any(|node| &node.id == root));
    if imports.len() == before {
        return Ok(());
    }
    if imports.is_empty() {
        document.editor_metadata.remove(METADATA_KEY);
    } else {
        store_records(document, &imports)?;
    }
    Ok(())
}

/// Call immediately after first import and material resolution, before the user
/// can edit the imported objects. Unsupported identities are recorded explicitly.
pub fn record_import(
    document: &mut SceneDocument,
    root: &str,
    source: &Path,
    base: &Path,
) -> Result<()> {
    let mut records = records(document)?;
    if records.contains_key(root) {
        return Err(invalid(
            "an existing baseline cannot be replaced by current authoring values",
        ));
    }
    let baseline = extract_import(document, root, base)?;
    let mut unsupported_reason = identities(&baseline, root)
        .err()
        .map(|error| error.to_string());
    let source = absolute_source(base, source)?;
    if unsupported_reason.is_none() {
        unsupported_reason = raw_identity_reason(&source)?;
    }
    let source_layout_signature = source_layout_signature(&source)?;
    let mut record = ImportRecord {
        root: root.into(),
        source,
        source_layout_signature,
        baseline,
        curve_hashes: BTreeMap::new(),
        unsupported_reason,
    };
    compact_record(&mut record);
    records.insert(root.into(), record);
    store_records(document, &records)
}

/// Editors must not reconstruct historical glTF index locators against a new
/// source layout. Parameter/buffer/image changes keep the same layout and are
/// still reloadable; Undo never rolls back those external source bytes.
pub fn validate_source_layout(document: &SceneDocument) -> Result<()> {
    let mut checked = BTreeMap::new();
    for record in headers(document)? {
        if let Some(expected) = &record.source_layout_signature {
            let signature = checked
                .entry(record.source.clone())
                .or_insert_with(|| source_layout_signature(&record.source));
            if signature.as_ref().map_err(invalid)?.as_ref() != Some(expected) {
                return Err(invalid(format!(
                    "Source layout changed for '{}'. Review model reimport or restore the original source layout before loading these historical bindings. Undo does not roll back external source files.",
                    record.source.display()
                )));
            }
        }
    }
    Ok(())
}

/// Relinking changes locators, never the imported baseline's authoring values.
pub fn relink_sources(
    document: &mut SceneDocument,
    old_uri: &str,
    new_path: &Path,
    base: &Path,
) -> Result<()> {
    let old = relink_source_key(base, Path::new(old_uri))?;
    let new = absolute_source(base, new_path)?;
    let mut imports = records(document)?;
    for record in imports.values_mut() {
        if relink_source_key(base, &record.source)? == old {
            record.source.clone_from(&new);
        }
        for asset in record.baseline.assets.values_mut() {
            asset.visit_uris_mut(&mut |uri| {
                if relink_source_key(base, Path::new(uri)).is_ok_and(|path| path == old) {
                    *uri = new.to_string_lossy().replace('\\', "/");
                }
            });
        }
    }
    if !imports.is_empty() {
        store_records(document, &imports)?;
    }
    Ok(())
}

pub async fn prepare(document: &SceneDocument, root: &str, base: &Path) -> Result<ReimportPlan> {
    let record = records(document)?.remove(root).ok_or_else(|| {
        invalid("this import has no baseline; import it again to enable structural reimport")
    })?;
    require_reimport_unlocked(document, root, &record.source, base)?;
    if let Some(reason) = record.unsupported_reason {
        return Err(invalid(reason));
    }
    let before = source_fingerprint(&record.source)?;
    let mut incoming = SceneDocument::new();
    incoming
        .import_gltf(
            record.source.to_string_lossy().replace('\\', "/"),
            base,
            root,
        )
        .await?;
    let mut loaded = crate::scene::workflow::instantiate_document(&incoming, base).await?;
    crate::scene::workflow::resolve_inspector_assets(&mut incoming, &mut loaded)?;
    let plan = plan_from_import(document, root, &incoming, base)?;
    if before != plan.source_fingerprint {
        return Err(invalid("source files changed while preparing the reimport"));
    }
    Ok(plan)
}

/// Pure document merge entry point after the caller has freshly imported and
/// resolved source materials. `prepare` additionally verifies the I/O interval.
pub fn plan_from_import(
    current: &SceneDocument,
    root: &str,
    imported: &SceneDocument,
    base: &Path,
) -> Result<ReimportPlan> {
    current.validate()?;
    let mut all_records = records(current)?;
    let record = all_records.get(root).cloned().ok_or_else(|| {
        invalid("this import has no baseline; legacy imports cannot be matched by indices")
    })?;
    require_reimport_unlocked(current, root, &record.source, base)?;
    let mut plan = ReimportPlan {
        root: root.into(),
        source: record.source.clone(),
        added_nodes: Vec::new(),
        removed_nodes: Vec::new(),
        updated_nodes: Vec::new(),
        added_clips: Vec::new(),
        removed_clips: Vec::new(),
        updated_clips: Vec::new(),
        changed_assets: Vec::new(),
        preserved_overrides: Vec::new(),
        conflicts: Vec::new(),
        original: current.clone(),
        candidate: None,
        source_fingerprint: source_fingerprint(&record.source)?,
        asset_base: base.to_path_buf(),
    };
    if let Some(reason) = &record.unsupported_reason {
        plan.conflicts.push(reason.clone());
        return Ok(plan);
    }
    if let Some(reason) = raw_identity_reason(&record.source)? {
        plan.conflicts.push(reason);
        return Ok(plan);
    }
    let baseline = &record.baseline;
    let owned: BTreeSet<_> = baseline.nodes.iter().map(|node| node.id.as_str()).collect();
    if current
        .animation
        .morph_weights
        .keys()
        .any(|id| owned.contains(id.as_str()))
    {
        plan.conflicts.push("Morph target identities are not persisted by the importer; structural reimport of authored Morph values is not yet supported".into());
        return Ok(plan);
    }
    let mut incoming = extract_import(imported, root, base)?;
    let old_identity = identities(baseline, root)?;
    let new_identity = match identities(&incoming, root) {
        Ok(value) => value,
        Err(error) => {
            plan.conflicts.push(error.to_string());
            return Ok(plan);
        }
    };
    if let Err(error) = remap_import(&mut incoming, &old_identity, &new_identity, root) {
        plan.conflicts.push(error.to_string());
        return Ok(plan);
    }
    let mut candidate = current.clone();
    normalize_assets(&mut candidate, base)?;
    let before_assets = candidate.assets.clone();
    merge_nodes(baseline, &mut candidate, &incoming, &mut plan)?;
    merge_assets(baseline, &mut candidate, &incoming, &mut plan)?;
    if let Err(error) = merge_animation(
        baseline,
        &record.curve_hashes,
        &mut candidate,
        &incoming,
        root,
        &mut plan,
    ) {
        plan.conflicts.push(error.to_string());
    }
    plan.updated_nodes = candidate
        .nodes
        .iter()
        .filter(|node| {
            current
                .nodes
                .iter()
                .any(|before| before.id == node.id && before != *node)
        })
        .map(|node| node.id.clone())
        .collect();
    plan.updated_clips = candidate
        .animation
        .clips
        .iter()
        .filter(|(id, clip)| {
            current
                .animation
                .clips
                .get(*id)
                .is_some_and(|before| before != *clip)
        })
        .map(|(id, _)| id.clone())
        .collect();
    let asset_ids: BTreeSet<_> = before_assets
        .keys()
        .chain(candidate.assets.keys())
        .cloned()
        .collect();
    plan.changed_assets = asset_ids
        .into_iter()
        .filter(|id| before_assets.get(id) != candidate.assets.get(id))
        .collect();
    if let Err(error) = candidate.validate() {
        plan.conflicts.push(format!(
            "Removing or rebinding source data would break a scene reference: {error}"
        ));
    }
    if plan.conflicts.is_empty() {
        let mut next_record = ImportRecord {
            baseline: incoming,
            source_layout_signature: source_layout_signature(&record.source)?,
            ..record
        };
        compact_record(&mut next_record);
        all_records.insert(root.into(), next_record);
        store_records(&mut candidate, &all_records)?;
        candidate.rebase_assets(base, base)?;
        // URI normalization must not turn an unrelated locked resource into an
        // authored edit. Keep its original spelling when its value did not change.
        for id in crate::scene::node_policy::protected_asset_ids(current)? {
            if !plan.changed_assets.contains(&id)
                && let Some(asset) = current.assets.get(&id)
            {
                candidate.assets.insert(id, asset.clone());
            }
        }
        // Normalize removed-node policy records and apply the same lock guard
        // as the eventual transaction before exposing or loading a candidate.
        let mut validated = crate::scene::session::EditorSession::from_document(
            current.clone(),
            base.to_path_buf(),
            None,
        )?;
        match validated.apply_document("Reimport model structure", candidate) {
            Ok(_) => plan.candidate = Some(validated.document),
            Err(error) => plan.conflicts.push(error.to_string()),
        }
    }
    Ok(plan)
}

fn relink_source_key(base: &Path, path: &Path) -> Result<String> {
    let path = absolute_source(base, path)?;
    let path = crate::project::assets::canonicalize_existing_ancestor(path);
    let key = crate::project::assets::ordinary_path(path)
        .to_string_lossy()
        .replace('\\', "/");
    #[cfg(target_os = "windows")]
    let key = key.to_lowercase();
    Ok(key)
}

/// Reloading an unchanged source locator can still replace its mesh/texture
/// bytes. Compare source identities as well as the normal authored-data guard.
fn require_reimport_unlocked(
    document: &SceneDocument,
    root: &str,
    source: &Path,
    base: &Path,
) -> Result<()> {
    let policy = crate::scene::node_policy::PolicyIndex::new(document)?;
    if let Some(lock) = policy.transform_lock_source(root) {
        return Err(invalid(format!(
            "cannot reimport '{root}': editing lock on '{lock}' protects this hierarchy"
        )));
    }
    let protected = crate::scene::node_policy::protected_asset_ids(document)?;
    if protected.is_empty() {
        return Ok(());
    }
    let sources = source_path_keys(base, source)?;
    for id in protected {
        let Some(asset) = document.assets.get(&id) else {
            continue;
        };
        let expand_gltf = matches!(
            asset,
            AssetDocument::Geometry(myth_scene_io::GeometryDocument::GltfPrimitive { .. })
                | AssetDocument::Material(MaterialDocument::Gltf { .. })
                | AssetDocument::Texture(myth_scene_io::TextureDocument::Gltf { .. })
        );
        let mut paths = BTreeSet::new();
        let mut error = None;
        asset.clone().visit_uris_mut(&mut |uri| {
            if uri.contains("://") || uri.starts_with("data:") {
                return;
            }
            match absolute_source(base, Path::new(uri)) {
                Ok(path) => {
                    paths.insert(path);
                }
                Err(failure) => {
                    error = Some(failure);
                }
            }
        });
        if let Some(error) = error {
            return Err(error);
        }
        for path in paths {
            let mut keys = BTreeSet::from([source_path_key(base, &path)?]);
            // Other imported instances may refer to another glTF file while
            // sharing one of the same local buffer/image sidecars.
            if expand_gltf && path.is_file() {
                keys.extend(source_path_keys(base, &path)?);
            }
            if !keys.is_disjoint(&sources) {
                return Err(invalid(format!(
                    "cannot reload this source: shared asset '{id}' is used by a locked node; unlock its owner before reimporting"
                )));
            }
        }
    }
    Ok(())
}

fn source_path_key(base: &Path, path: &Path) -> Result<String> {
    let path = absolute_source(base, path)?;
    let path = std::fs::canonicalize(&path).unwrap_or(path);
    let key = crate::project::assets::ordinary_path(path)
        .to_string_lossy()
        .replace('\\', "/");
    #[cfg(target_os = "windows")]
    let key = key.to_lowercase();
    Ok(key)
}

fn source_path_keys(base: &Path, path: &Path) -> Result<BTreeSet<String>> {
    let path = absolute_source(base, path)?;
    let bytes = std::fs::read(&path)?;
    let mut keys = BTreeSet::from([source_path_key(base, &path)?]);
    if let Some(json) = source_json(&bytes) {
        for kind in ["buffers", "images"] {
            for entry in json
                .get(kind)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(uri) = entry.get("uri").and_then(Value::as_str)
                    && !uri.starts_with("data:")
                    && !uri.contains("://")
                {
                    keys.insert(source_path_key(
                        path.parent().unwrap_or(base),
                        Path::new(uri),
                    )?);
                }
            }
        }
    }
    Ok(keys)
}

fn absolute_source(base: &Path, source: &Path) -> Result<PathBuf> {
    let joined = if source.is_absolute() {
        source.to_owned()
    } else {
        std::path::absolute(base)?.join(source)
    };
    let mut result = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                result.pop();
            }
            _ => result.push(component.as_os_str()),
        }
    }
    Ok(result)
}

fn normalize_assets(document: &mut SceneDocument, base: &Path) -> Result<()> {
    for asset in document.assets.values_mut() {
        let mut failure = None;
        asset.visit_uris_mut(&mut |uri| {
            if uri.starts_with("http://") || uri.starts_with("https://") {
                return;
            }
            match absolute_source(base, Path::new(uri)) {
                Ok(path) => *uri = path.to_string_lossy().replace('\\', "/"),
                Err(error) => failure = Some(error),
            }
        });
        if let Some(error) = failure {
            return Err(error);
        }
    }
    Ok(())
}

fn source_json(bytes: &[u8]) -> Option<Value> {
    if bytes.starts_with(b"glTF") && bytes.len() >= 20 {
        let length = u32::from_le_bytes(bytes[12..16].try_into().expect("chunk length")) as usize;
        bytes
            .get(20..20 + length)
            .and_then(|json| serde_json::from_slice::<Value>(json).ok())
    } else {
        serde_json::from_slice::<Value>(bytes).ok()
    }
}

fn raw_identity_reason(source: &Path) -> Result<Option<String>> {
    let bytes = std::fs::read(source)?;
    let Some(json) = source_json(&bytes)
        .filter(|json| json.pointer("/asset/version").and_then(Value::as_str) == Some("2.0"))
    else {
        return Ok(None);
    };
    // The loader supplies "anim" / "Skeleton" for unnamed source records.
    // Those display fallbacks must never become persistent matching keys.
    for kind in ["animations", "skins"] {
        if json
            .get(kind)
            .and_then(Value::as_array)
            .is_some_and(|entries| {
                entries.iter().any(|entry| {
                    entry
                        .get("name")
                        .and_then(Value::as_str)
                        .is_none_or(|name| name.trim().is_empty())
                })
            })
        {
            return Ok(Some(format!(
                "Source {kind} require explicit stable names; importer fallback labels cannot identify source objects"
            )));
        }
    }
    if json
        .get("meshes")
        .and_then(Value::as_array)
        .is_some_and(|meshes| {
            meshes.iter().any(|mesh| {
                mesh.get("primitives")
                    .and_then(Value::as_array)
                    .is_some_and(|primitives| {
                        primitives.iter().any(|primitive| {
                            primitive
                                .get("targets")
                                .and_then(Value::as_array)
                                .is_some_and(|targets| !targets.is_empty())
                        })
                    })
            })
        })
    {
        return Ok(Some("Morph target identities are not persisted by the importer; structural reimport of Morph models is not yet supported".into()));
    }
    Ok(None)
}

fn source_layout_signature(path: &Path) -> Result<Option<String>> {
    fn entries(value: &Value, key: &str, project: impl Fn(&Value) -> Value) -> Vec<Value> {
        value
            .get(key)
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |items| items.iter().map(project).collect())
    }
    let bytes = std::fs::read(path)?;
    let Some(json) = source_json(&bytes)
        .filter(|json| json.pointer("/asset/version").and_then(Value::as_str) == Some("2.0"))
    else {
        // Old metadata and pure document-merge fixtures have no source-layout
        // signature. They remain readable without inferring source identities.
        return Ok(None);
    };
    let layout = serde_json::json!({
        "scene": json.get("scene"),
        "scenes": entries(&json, "scenes", |scene| serde_json::json!({ "nodes": scene.get("nodes") })),
        "nodes": entries(&json, "nodes", |node| serde_json::json!({
            "name": node.get("name"), "children": node.get("children"),
            "mesh": node.get("mesh"), "skin": node.get("skin"),
        })),
        "meshes": entries(&json, "meshes", |mesh| serde_json::json!({
            "name": mesh.get("name"),
            "targetNames": mesh.pointer("/extras/targetNames"),
            "primitives": entries(mesh, "primitives", |primitive| serde_json::json!({
                "material": primitive.get("material"),
                "targets": primitive.get("targets"),
            })),
        })),
        "skins": entries(&json, "skins", |skin| serde_json::json!({
            "name": skin.get("name"), "joints": skin.get("joints"),
            "skeleton": skin.get("skeleton"), "inverseBindMatrices": skin.get("inverseBindMatrices"),
        })),
        "animations": entries(&json, "animations", |animation| serde_json::json!({
            "name": animation.get("name"),
            "channels": entries(animation, "channels", |channel| channel.get("target").cloned().unwrap_or(Value::Null)),
        })),
    });
    Ok(Some(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&layout)?)
    )))
}

fn source_fingerprint(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    let mut hash = Sha256::new();
    hash.update(&bytes);
    for uri in source_sidecars(&bytes)? {
        let sidecar = std::fs::read(path.parent().unwrap_or(Path::new(".")).join(&uri))?;
        hash.update((uri.len() as u64).to_le_bytes());
        hash.update(uri.as_bytes());
        hash.update((sidecar.len() as u64).to_le_bytes());
        hash.update(sidecar);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn source_sidecars(bytes: &[u8]) -> Result<BTreeSet<String>> {
    let mut sources = BTreeSet::new();
    if let Some(json) = source_json(bytes) {
        for kind in ["buffers", "images"] {
            if let Some(entries) = json.get(kind).and_then(Value::as_array) {
                for entry in entries {
                    if let Some(uri) = entry.get("uri").and_then(Value::as_str) {
                        if uri.starts_with("data:") {
                            continue;
                        }
                        if uri.contains("://") || uri.contains('%') {
                            return Err(invalid(
                                "reimport fingerprint requires local, unescaped source sidecar paths",
                            ));
                        }
                        sources.insert(uri.to_owned());
                    }
                }
            }
        }
    }
    Ok(sources)
}

fn visit_material_refs(material: &mut MaterialDocument, visitor: &mut impl FnMut(&mut String)) {
    fn data<P: Default>(
        value: &mut myth_scene_io::MaterialData<P>,
        visitor: &mut impl FnMut(&mut String),
    ) {
        for slot in value.textures.values_mut() {
            if let Some(id) = &mut slot.asset {
                visitor(id);
            }
        }
    }
    match material {
        MaterialDocument::Unlit(value) => data(value, visitor),
        MaterialDocument::Phong(value) => data(value, visitor),
        MaterialDocument::Physical(value) => {
            data(&mut value.data, visitor);
            if let Some(id) = &mut value.sss_profile {
                visitor(id);
            }
        }
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => visit_material_refs(value, visitor),
        MaterialDocument::Custom(value) => {
            value.texture_assets = std::mem::take(&mut value.texture_assets)
                .into_iter()
                .map(|mut id| {
                    visitor(&mut id);
                    id
                })
                .collect();
        }
        MaterialDocument::Gltf {
            overrides: None, ..
        } => {}
    }
}

fn material_roles(material: &MaterialDocument) -> Result<BTreeMap<String, String>> {
    fn slots<P: Default>(data: &myth_scene_io::MaterialData<P>) -> BTreeMap<String, String> {
        data.textures
            .iter()
            .filter_map(|(slot, value)| {
                value
                    .asset
                    .as_ref()
                    .map(|id| (format!("texture/{slot}"), id.clone()))
            })
            .collect()
    }
    Ok(match material {
        MaterialDocument::Unlit(value) => slots(value),
        MaterialDocument::Phong(value) => slots(value),
        MaterialDocument::Physical(value) => {
            let mut roles = slots(&value.data);
            if let Some(id) = &value.sss_profile {
                roles.insert("sss-profile".into(), id.clone());
            }
            roles
        }
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => material_roles(value)?,
        MaterialDocument::Gltf {
            overrides: None, ..
        } => {
            return Err(invalid(
                "resolve source materials before recording an import baseline",
            ));
        }
        MaterialDocument::Custom(_) => {
            return Err(invalid(
                "custom source materials do not expose stable texture-slot identities",
            ));
        }
    })
}

fn extract_import(document: &SceneDocument, root: &str, base: &Path) -> Result<SceneDocument> {
    let nodes: BTreeMap<_, _> = document
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    let mut owned = BTreeSet::new();
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        if !owned.insert(id) {
            continue;
        }
        let node = nodes
            .get(id)
            .ok_or_else(|| invalid(format!("import node '{id}' is missing")))?;
        pending.extend(node.children.iter().map(String::as_str));
    }
    let mut result = SceneDocument::new();
    result.roots.push(root.into());
    result.nodes = document
        .nodes
        .iter()
        .filter(|node| owned.contains(node.id.as_str()))
        .cloned()
        .collect();
    let mut asset_ids = BTreeSet::new();
    for node in &result.nodes {
        if let Some(mesh) = &node.mesh {
            asset_ids.extend([mesh.geometry.clone(), mesh.material.clone()]);
        }
    }
    let mut pending: Vec<_> = asset_ids.iter().cloned().collect();
    while let Some(id) = pending.pop() {
        let mut asset = document
            .assets
            .get(&id)
            .ok_or_else(|| invalid(format!("missing imported asset '{id}'")))?
            .clone();
        if let AssetDocument::Material(material) = &mut asset {
            visit_material_refs(material, &mut |id| {
                if asset_ids.insert(id.clone()) {
                    pending.push(id.clone());
                }
            });
        }
        result.assets.insert(id, asset);
    }
    result.animation = document.animation.clone();
    // Scene-wide schedules are not owned by an individual imported subtree.
    result.animation.sequences.clear();
    result.animation.active_sequence = None;
    result
        .animation
        .players
        .retain(|id, _| owned.contains(id.as_str()));
    let clips: BTreeSet<_> = result
        .animation
        .players
        .values()
        .flat_map(|p| p.actions.values().map(|a| a.clip.clone()))
        .collect();
    result.animation.clips.retain(|id, _| clips.contains(id));
    result
        .animation
        .skins
        .retain(|id, _| owned.contains(id.as_str()));
    let skins: BTreeSet<_> = result
        .animation
        .skins
        .values()
        .map(|skin| skin.skeleton.clone())
        .collect();
    result
        .animation
        .skeletons
        .retain(|id, _| skins.contains(id));
    result
        .animation
        .morph_weights
        .retain(|id, _| owned.contains(id.as_str()));
    result
        .animation
        .rest_transforms
        .retain(|id, _| owned.contains(id.as_str()));
    normalize_assets(&mut result, base)?;
    result.validate()?;
    Ok(result)
}

#[derive(Default)]
struct Identities {
    nodes: BTreeMap<String, String>,
    clips: BTreeMap<String, String>,
    skeletons: BTreeMap<String, String>,
    assets: BTreeMap<String, String>,
}

fn named(
    map: &mut BTreeMap<String, String>,
    name: Option<&str>,
    id: &str,
    kind: &str,
) -> Result<()> {
    let name = name
        .filter(|name| !name.trim().is_empty())
        .ok_or_else(|| invalid(format!("{kind} '{id}' has no stable source name")))?;
    if map.insert(name.into(), id.into()).is_some() {
        return Err(invalid(format!(
            "ambiguous duplicate source {kind} name '{name}'"
        )));
    }
    Ok(())
}

fn identities(document: &SceneDocument, root: &str) -> Result<Identities> {
    if !document.animation.morph_weights.is_empty()
        || document.animation.clips.values().any(|clip| {
            clip.tracks
                .iter()
                .any(|track| track.property == AnimationProperty::Weights)
        })
    {
        return Err(invalid(
            "Morph target identities are not persisted by the importer; structural reimport of Morph models is not yet supported",
        ));
    }
    let mut result = Identities::default();
    for node in &document.nodes {
        if node.id == root {
            continue;
        }
        if node.split_primitive {
            return Err(invalid(
                "split primitives have generated index identities; structural reimport is not yet supported",
            ));
        }
        named(&mut result.nodes, node.name.as_deref(), &node.id, "node")?;
        if let Some(mesh) = &node.mesh {
            let name = node.name.as_deref().expect("named source");
            result
                .assets
                .insert(format!("node/{name}/geometry"), mesh.geometry.clone());
            result
                .assets
                .insert(format!("node/{name}/material"), mesh.material.clone());
            if let Some(AssetDocument::Material(material)) = document.assets.get(&mesh.material) {
                for (role, id) in material_roles(material)? {
                    result
                        .assets
                        .insert(format!("node/{name}/material-reference/{role}"), id);
                }
            }
        }
    }
    for (id, clip) in &document.animation.clips {
        named(&mut result.clips, Some(&clip.name), id, "clip")?;
    }
    for (id, skeleton) in &document.animation.skeletons {
        named(&mut result.skeletons, Some(&skeleton.name), id, "skeleton")?;
    }
    Ok(result)
}

fn identity_map(
    old: &BTreeMap<String, String>,
    new: &BTreeMap<String, String>,
    root: &str,
    kind: &str,
) -> Result<BTreeMap<String, String>> {
    let mut mapped = BTreeMap::new();
    let mut reverse = BTreeMap::new();
    for (identity, new_id) in new {
        if let Some(old_id) = old.get(identity)
            && (mapped
                .insert(new_id.clone(), old_id.clone())
                .is_some_and(|prior| prior != *old_id)
                || reverse
                    .insert(old_id.clone(), new_id.clone())
                    .is_some_and(|prior| prior != *new_id))
        {
            return Err(invalid(format!(
                "source {kind} sharing changed ambiguously at '{identity}'"
            )));
        }
    }
    for id in new.values() {
        mapped
            .entry(id.clone())
            .or_insert_with(|| format!("{root}/reimport/{kind}/{}", uuid::Uuid::new_v4()));
    }
    Ok(mapped)
}

fn remap_import(
    incoming: &mut SceneDocument,
    old: &Identities,
    new: &Identities,
    root: &str,
) -> Result<()> {
    let mut nodes = identity_map(&old.nodes, &new.nodes, root, "node")?;
    nodes.insert(root.into(), root.into());
    let assets = identity_map(&old.assets, &new.assets, root, "asset")?;
    let clips = identity_map(&old.clips, &new.clips, root, "clip")?;
    let skeletons = identity_map(&old.skeletons, &new.skeletons, root, "skeleton")?;
    let replace = |id: &mut String, map: &BTreeMap<String, String>| -> Result<()> {
        *id = map
            .get(id)
            .cloned()
            .ok_or_else(|| invalid(format!("source reference '{id}' has no stable identity")))?;
        Ok(())
    };
    for node in &mut incoming.nodes {
        replace(&mut node.id, &nodes)?;
        for child in &mut node.children {
            replace(child, &nodes)?;
        }
        if let Some(mesh) = &mut node.mesh {
            replace(&mut mesh.geometry, &assets)?;
            replace(&mut mesh.material, &assets)?;
        }
    }
    for asset in incoming.assets.values_mut() {
        if let AssetDocument::Material(material) = asset {
            let mut error = None;
            visit_material_refs(material, &mut |id| {
                if let Err(problem) = replace(id, &assets) {
                    error = Some(problem);
                }
            });
            if let Some(error) = error {
                return Err(error);
            }
        }
    }
    incoming.assets = std::mem::take(&mut incoming.assets)
        .into_iter()
        .map(|(id, value)| {
            Ok((
                assets
                    .get(&id)
                    .cloned()
                    .ok_or_else(|| invalid("unmapped source asset"))?,
                value,
            ))
        })
        .collect::<Result<_>>()?;
    incoming.animation.clips = std::mem::take(&mut incoming.animation.clips)
        .into_iter()
        .map(|(id, value)| (clips[&id].clone(), value))
        .collect();
    incoming.animation.skeletons = std::mem::take(&mut incoming.animation.skeletons)
        .into_iter()
        .map(|(id, mut value)| {
            for bone in &mut value.bones {
                replace(bone, &nodes)?;
            }
            Ok((skeletons[&id].clone(), value))
        })
        .collect::<Result<_>>()?;
    incoming.animation.skins = std::mem::take(&mut incoming.animation.skins)
        .into_iter()
        .map(|(id, mut value)| {
            replace(&mut value.skeleton, &skeletons)?;
            Ok((nodes[&id].clone(), value))
        })
        .collect::<Result<_>>()?;
    incoming.animation.morph_weights = std::mem::take(&mut incoming.animation.morph_weights)
        .into_iter()
        .map(|(id, value)| (nodes[&id].clone(), value))
        .collect();
    incoming.animation.rest_transforms = std::mem::take(&mut incoming.animation.rest_transforms)
        .into_iter()
        .map(|(id, value)| (nodes[&id].clone(), value))
        .collect();
    incoming.animation.players = std::mem::take(&mut incoming.animation.players)
        .into_iter()
        .map(|(id, mut value)| {
            for action in value.actions.values_mut() {
                replace(&mut action.clip, &clips)?;
                for target in &mut action.targets {
                    replace(target, &nodes)?;
                }
            }
            Ok((nodes[&id].clone(), value))
        })
        .collect::<Result<_>>()?;
    incoming.validate()
}

fn merge_value(
    base: &Value,
    current: &Value,
    incoming: &Value,
    path: &str,
    preserved: &mut Vec<String>,
) -> Value {
    if current == base {
        return incoming.clone();
    }
    if current == incoming {
        return current.clone();
    }
    if let (Some(base), Some(current), Some(incoming)) =
        (base.as_object(), current.as_object(), incoming.as_object())
    {
        if ["type", "kind", "mode"]
            .iter()
            .any(|tag| base.get(*tag) != current.get(*tag) || base.get(*tag) != incoming.get(*tag))
        {
            preserved.push(path.into());
            return Value::Object(current.clone());
        }
        let keys: BTreeSet<_> = base
            .keys()
            .chain(current.keys())
            .chain(incoming.keys())
            .collect();
        let mut result = serde_json::Map::new();
        for key in keys {
            let field = format!("{path}/{key}");
            let value = if current.get(key) == base.get(key) {
                incoming.get(key).cloned()
            } else if let (Some(before), Some(now), Some(source)) =
                (base.get(key), current.get(key), incoming.get(key))
            {
                Some(merge_value(before, now, source, &field, preserved))
            } else {
                preserved.push(field);
                current.get(key).cloned()
            };
            if let Some(value) = value {
                result.insert(key.clone(), value);
            }
        }
        return Value::Object(result);
    }
    preserved.push(path.into());
    current.clone()
}

fn merge<T: Serialize + for<'de> Deserialize<'de>>(
    base: &T,
    current: &T,
    incoming: &T,
    path: &str,
    plan: &mut ReimportPlan,
) -> Result<T> {
    Ok(serde_json::from_value(merge_value(
        &serde_json::to_value(base)?,
        &serde_json::to_value(current)?,
        &serde_json::to_value(incoming)?,
        path,
        &mut plan.preserved_overrides,
    ))?)
}

fn parent_map(document: &SceneDocument) -> BTreeMap<String, Option<String>> {
    document
        .roots
        .iter()
        .map(|id| (id.clone(), None))
        .chain(document.nodes.iter().flat_map(|node| {
            node.children
                .iter()
                .map(|id| (id.clone(), Some(node.id.clone())))
        }))
        .collect()
}

fn merge_nodes(
    base: &SceneDocument,
    current: &mut SceneDocument,
    incoming: &SceneDocument,
    plan: &mut ReimportPlan,
) -> Result<()> {
    let base_nodes: BTreeMap<_, _> = base
        .nodes
        .iter()
        .map(|n| (n.id.clone(), n.clone()))
        .collect();
    let new_nodes: BTreeMap<_, _> = incoming
        .nodes
        .iter()
        .map(|n| (n.id.clone(), n.clone()))
        .collect();
    let mut nodes: BTreeMap<_, _> = current
        .nodes
        .iter()
        .map(|n| (n.id.clone(), n.clone()))
        .collect();
    let before_parents = parent_map(current);
    let base_parents = parent_map(base);
    let new_parents = parent_map(incoming);
    let mut parents = before_parents.clone();
    for (id, before) in &base_nodes {
        let Some(now) = nodes.get(id).cloned() else {
            plan.preserved_overrides.push(format!("deleted node/{id}"));
            continue;
        };
        if let Some(source) = new_nodes.get(id) {
            let mut b = before.clone();
            let mut c = now.clone();
            let mut n = source.clone();
            b.children.clear();
            c.children.clear();
            n.children.clear();
            let mut merged: NodeDocument = merge(&b, &c, &n, &format!("node/{id}"), plan)?;
            merged.children.clone_from(&now.children);
            if merged != now {
                plan.updated_nodes.push(id.clone());
            }
            nodes.insert(id.clone(), merged);
            if id != &plan.root {
                if before_parents.get(id) == base_parents.get(id) {
                    parents.insert(id.clone(), new_parents[id].clone());
                } else {
                    plan.preserved_overrides.push(format!("node/{id}/parent"));
                }
            }
        } else {
            if now != *before || before_parents.get(id) != base_parents.get(id) {
                plan.conflicts.push(format!(
                    "Source removed node '{id}', but it has authored changes or children"
                ));
            }
            nodes.remove(id);
            parents.remove(id);
            plan.removed_nodes.push(id.clone());
        }
    }
    for (id, source) in &new_nodes {
        if base_nodes.contains_key(id) {
            continue;
        }
        if nodes.insert(id.clone(), source.clone()).is_some() {
            plan.conflicts
                .push(format!("New source node ID '{id}' collides with authoring"));
        }
        parents.insert(id.clone(), new_parents[id].clone());
        plan.added_nodes.push(id.clone());
    }
    for (id, parent) in &parents {
        if let Some(parent) = parent
            && !nodes.contains_key(parent)
        {
            plan.conflicts
                .push(format!("Node '{id}' refers to removed parent '{parent}'"));
        }
    }
    // Keep authoring sibling order, remove old source edges, then append newly
    // introduced/reparented source children in source order.
    for node in nodes.values_mut() {
        if let (Some(before), Some(source)) = (base_nodes.get(&node.id), new_nodes.get(&node.id))
            && node.children == before.children
        {
            node.children.clone_from(&source.children);
        }
        node.children
            .retain(|child| parents.get(child) == Some(&Some(node.id.clone())));
        if let Some(source) = new_nodes.get(&node.id) {
            for child in &source.children {
                if parents.get(child) == Some(&Some(node.id.clone()))
                    && !node.children.contains(child)
                {
                    node.children.push(child.clone());
                }
            }
        }
    }
    current
        .roots
        .retain(|id| nodes.contains_key(id) && parents.get(id) == Some(&None));
    for (id, parent) in &parents {
        if parent.is_none() && !current.roots.contains(id) {
            current.roots.push(id.clone());
        }
    }
    current.nodes.retain(|node| nodes.contains_key(&node.id));
    for node in &mut current.nodes {
        *node = nodes.remove(&node.id).expect("retained node");
    }
    current.nodes.extend(nodes.into_values());
    Ok(())
}

fn merge_assets(
    base: &SceneDocument,
    current: &mut SceneDocument,
    incoming: &SceneDocument,
    plan: &mut ReimportPlan,
) -> Result<()> {
    for (id, before) in &base.assets {
        if incoming.assets.get(id) != Some(before)
            && external_asset_reference(current, base, incoming, id)
        {
            plan.conflicts.push(format!("Source asset '{id}' is also referenced outside this import; its change needs a joint review"));
        }
    }
    merge_map(
        &base.assets,
        &mut current.assets,
        &incoming.assets,
        "asset",
        plan,
    )?;
    // Source addresses are locators, not authoring overrides. Keep them fresh
    // after field-level material merging (which preserves colors and settings).
    for (id, source) in &incoming.assets {
        if let (
            Some(AssetDocument::Material(MaterialDocument::Gltf {
                uri, node_index, ..
            })),
            AssetDocument::Material(MaterialDocument::Gltf {
                uri: new_uri,
                node_index: new_index,
                ..
            }),
        ) = (current.assets.get_mut(id), source)
        {
            uri.clone_from(new_uri);
            *node_index = *new_index;
        }
    }
    Ok(())
}

fn external_asset_reference(
    document: &SceneDocument,
    baseline: &SceneDocument,
    incoming: &SceneDocument,
    id: &str,
) -> bool {
    fn contains(value: &Value, id: &str) -> bool {
        match value {
            Value::String(value) => value == id,
            Value::Array(values) => values.iter().any(|value| contains(value, id)),
            Value::Object(values) => values.values().any(|value| contains(value, id)),
            _ => false,
        }
    }
    let owned: BTreeSet<_> = baseline
        .nodes
        .iter()
        .chain(&incoming.nodes)
        .map(|node| node.id.as_str())
        .collect();
    if document
        .nodes
        .iter()
        .filter(|node| !owned.contains(node.id.as_str()))
        .any(|node| {
            node.mesh
                .as_ref()
                .is_some_and(|mesh| mesh.geometry == id || mesh.material == id)
                || node
                    .gaussian
                    .as_ref()
                    .is_some_and(|gaussian| gaussian.asset == id)
        })
    {
        return true;
    }
    for (asset_id, asset) in &document.assets {
        if baseline.assets.contains_key(asset_id) {
            continue;
        }
        if let AssetDocument::Material(material) = asset {
            let mut found = false;
            visit_material_refs(&mut material.clone(), &mut |reference| {
                found |= reference == id;
            });
            if found {
                return true;
            }
        }
    }
    if document.behaviors.iter().any(|behavior| {
        behavior
            .asset_refs
            .values()
            .any(|reference| reference.asset == id)
    }) {
        return true;
    }
    // These settings and marker DTOs only use strings for asset references and
    // enum labels; source-generated IDs cannot equal their enum discriminants.
    contains(
        &serde_json::to_value((&document.settings, &document.world_markers))
            .expect("scene settings serialize"),
        id,
    )
}

fn merge_map<T: Clone + PartialEq + Serialize + for<'de> Deserialize<'de>>(
    base: &BTreeMap<String, T>,
    current: &mut BTreeMap<String, T>,
    incoming: &BTreeMap<String, T>,
    kind: &str,
    plan: &mut ReimportPlan,
) -> Result<()> {
    for (id, before) in base {
        if let Some(now) = current.get(id).cloned() {
            if let Some(source) = incoming.get(id) {
                current.insert(
                    id.clone(),
                    merge(before, &now, source, &format!("{kind}/{id}"), plan)?,
                );
            } else {
                if now != *before {
                    plan.conflicts.push(format!(
                        "Source removed {kind} '{id}', but it has authored changes"
                    ));
                }
                current.remove(id);
            }
        } else {
            plan.preserved_overrides
                .push(format!("deleted {kind}/{id}"));
        }
    }
    for (id, source) in incoming {
        if !base.contains_key(id) && current.insert(id.clone(), source.clone()).is_some() {
            plan.conflicts
                .push(format!("New source {kind} '{id}' collides with authoring"));
        }
    }
    Ok(())
}

type TrackKey = (String, AnimationProperty);

fn track_map(
    clip: &AnimationClipDocument,
    targets: &[String],
) -> Result<(Vec<TrackKey>, BTreeMap<TrackKey, AnimationTrackDocument>)> {
    if clip.tracks.len() != targets.len() {
        return Err(invalid("track bindings do not match clip tracks"));
    }
    let mut order = Vec::new();
    let mut tracks = BTreeMap::new();
    for (target, track) in targets.iter().zip(&clip.tracks) {
        let key = (target.clone(), track.property);
        if tracks.insert(key.clone(), track.clone()).is_some() {
            return Err(invalid("ambiguous duplicate target/property tracks"));
        }
        order.push(key);
    }
    Ok((order, tracks))
}

fn clip_action<'a>(
    animation: &'a AnimationDocument,
    root: &str,
    clip: &str,
) -> Option<(&'a str, &'a AnimationActionDocument)> {
    animation
        .players
        .get(root)?
        .actions
        .iter()
        .find(|(_, action)| action.clip == clip)
        .map(|(name, action)| (name.as_str(), action))
}

fn current_targets(
    animation: &AnimationDocument,
    root: &str,
    clip: &str,
    name: &str,
    baseline: &AnimationActionDocument,
) -> Result<Vec<String>> {
    let Some(player) = animation.players.get(root) else {
        return Ok(baseline.targets.clone());
    };
    if let Some(action) = player
        .actions
        .get(name)
        .filter(|action| action.clip == clip)
    {
        return Ok(action.targets.clone());
    }
    let mut targets = player
        .actions
        .values()
        .filter(|action| action.clip == clip)
        .map(|action| &action.targets);
    let Some(first) = targets.next() else {
        return Ok(baseline.targets.clone());
    };
    if targets.any(|value| value != first) {
        return Err(invalid(format!(
            "Clip '{clip}' lost its original action and has ambiguous retargeted bindings"
        )));
    }
    Ok(first.clone())
}

fn merge_animation(
    base: &SceneDocument,
    curve_hashes: &BTreeMap<String, Vec<String>>,
    current: &mut SceneDocument,
    incoming: &SceneDocument,
    root: &str,
    plan: &mut ReimportPlan,
) -> Result<()> {
    for (id, before) in &base.animation.clips {
        let Some((base_name, base_action)) = clip_action(&base.animation, root, id) else {
            return Err(invalid("baseline clip has no source action"));
        };
        let Some(now) = current.animation.clips.get(id).cloned() else {
            continue;
        };
        let Some(source) = incoming.animation.clips.get(id) else {
            if !clip_matches(before, &curve_hashes[id], &now) {
                plan.conflicts.push(format!(
                    "Source removed clip '{id}', but its curve was authored"
                ));
            }
            if let Some(player) = current.animation.players.get_mut(root)
                && let Some(action) = player.actions.get(base_name)
            {
                if action != base_action {
                    plan.conflicts.push(format!("Source removed action '{base_name}', but its startup or binding was authored"));
                }
                player.actions.remove(base_name);
            }
            current.animation.clips.remove(id);
            plan.removed_clips.push(id.clone());
            continue;
        };
        let (_, new_action) = clip_action(&incoming.animation, root, id)
            .ok_or_else(|| invalid("incoming clip has no action"))?;
        let targets = current_targets(&current.animation, root, id, base_name, base_action)?;
        let (_, old_tracks) = track_map(before, &base_action.targets)?;
        let (current_order, mut tracks) = track_map(&now, &targets)?;
        let (new_order, new_tracks) = track_map(source, &new_action.targets)?;
        let fingerprints: BTreeMap<_, _> = base_action
            .targets
            .iter()
            .zip(&before.tracks)
            .zip(&curve_hashes[id])
            .map(|((target, track), hash)| ((target.clone(), track.property), hash))
            .collect();
        for key in old_tracks.keys() {
            if let Some(current_track) = tracks.get(key) {
                let unchanged = track_digest(current_track) == *fingerprints[key];
                if let Some(new_track) = new_tracks.get(key) {
                    if unchanged {
                        tracks.insert(key.clone(), new_track.clone());
                    } else {
                        plan.preserved_overrides
                            .push(format!("clip/{id}/track/{key:?}"));
                    }
                } else {
                    if !unchanged {
                        plan.conflicts
                            .push(format!("Source removed authored track '{id}/{key:?}'"));
                    }
                    tracks.remove(key);
                }
            }
        }
        for (key, track) in &new_tracks {
            if !old_tracks.contains_key(key) {
                if tracks.contains_key(key) {
                    plan.conflicts.push(format!(
                        "New source track collides with an authored track '{id}/{key:?}'"
                    ));
                } else {
                    tracks.insert(key.clone(), track.clone());
                }
            }
        }
        let mut order: Vec<_> = current_order
            .iter()
            .filter(|key| tracks.contains_key(*key))
            .cloned()
            .collect();
        for key in &new_order {
            if tracks.contains_key(key) && !order.contains(key) {
                order.push(key.clone());
            }
        }
        for player in current.animation.players.values_mut() {
            for action in player
                .actions
                .values_mut()
                .filter(|action| action.clip == *id)
            {
                if action.targets.len() != current_order.len() {
                    return Err(invalid("authoring action lost its track bindings"));
                }
                let mut remapped = Vec::new();
                for key in &order {
                    if let Some(index) = current_order.iter().position(|old| old == key) {
                        remapped.push(action.targets[index].clone());
                    } else if action.targets == targets {
                        remapped.push(key.0.clone());
                    } else {
                        plan.conflicts.push(format!("Cannot infer a new track target for retargeted action using clip '{id}'"));
                        remapped.push(key.0.clone());
                    }
                }
                action.targets = remapped;
            }
        }
        let mut old_meta = before.clone();
        old_meta.tracks.clear();
        let mut current_meta = now;
        current_meta.tracks.clear();
        let mut new_meta = source.clone();
        new_meta.tracks.clear();
        let mut clip: AnimationClipDocument = merge(
            &old_meta,
            &current_meta,
            &new_meta,
            &format!("clip/{id}"),
            plan,
        )?;
        clip.tracks = order.iter().map(|key| tracks[key].clone()).collect();
        current.animation.clips.insert(id.clone(), clip);
    }
    for (id, source) in &incoming.animation.clips {
        if base.animation.clips.contains_key(id) {
            continue;
        }
        if current
            .animation
            .clips
            .insert(id.clone(), source.clone())
            .is_some()
        {
            plan.conflicts.push(format!("New clip ID collision '{id}'"));
        }
        let (name, action) = clip_action(&incoming.animation, root, id)
            .ok_or_else(|| invalid("new source clip has no action"))?;
        let player = current.animation.players.entry(root.into()).or_default();
        if player.actions.insert(name.into(), action.clone()).is_some() {
            plan.conflicts.push(format!(
                "New source action name '{name}' conflicts with authoring"
            ));
        }
        plan.added_clips.push(id.clone());
    }
    for (id, before) in &base.animation.skeletons {
        if let (Some(now), Some(source)) = (
            current.animation.skeletons.get(id),
            incoming.animation.skeletons.get(id),
        ) && source.bones != before.bones
            && now != before
        {
            plan.conflicts.push(format!("Source reordered joints of skeleton '{id}' with authored skeleton changes; inverse-bind values cannot be matched by array index"));
        }
    }
    merge_map(
        &base.animation.skeletons,
        &mut current.animation.skeletons,
        &incoming.animation.skeletons,
        "skeleton",
        plan,
    )?;
    merge_map(
        &base.animation.skins,
        &mut current.animation.skins,
        &incoming.animation.skins,
        "skin",
        plan,
    )?;
    merge_map(
        &base.animation.morph_weights,
        &mut current.animation.morph_weights,
        &incoming.animation.morph_weights,
        "morph defaults",
        plan,
    )?;
    merge_map(
        &base.animation.rest_transforms,
        &mut current.animation.rest_transforms,
        &incoming.animation.rest_transforms,
        "animation rest transform",
        plan,
    )?;
    Ok(())
}
