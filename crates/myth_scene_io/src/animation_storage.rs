//! Disk descriptions keep dense animation samples in immutable native files.
//! Hydration produces the existing, fully owned authoring SceneDocument; pure
//! snapshots and JSON conversion never perform hidden file I/O.

use std::collections::BTreeMap;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use myth_assets::native_animation::{
    MAX_NATIVE_ANIMATION_BYTES, NativeAnimationTrack, NativeAnimationValues, decode_animation,
    decoded_animation_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
use myth_assets::native_animation::{
    NativeAnimationTrackRef, NativeAnimationValuesRef, encode_animation_refs,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    AnimationClipDocument, AnimationDocument, AnimationEventDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    AssetDocument, AssetId, BehaviorDocument, NodeDocument, NodeId, Result, SCENE_FORMAT,
    SCENE_VERSION, SceneDocument, SceneIoError, SceneSettingsDocument, SkeletonDocument,
    SkinDocument, TransformDocument, WorldMarkerBatchDocument,
};

pub const MAX_SCENE_DESCRIPTION_BYTES: u64 = 64 * 1024 * 1024;
/// Includes repeated clip instances, even when their native file is shared.
pub const MAX_SCENE_ANIMATION_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AnimationStorage {
    #[default]
    Native,
    Inline,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SceneSaveOptions {
    pub animation_storage: AnimationStorage,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeAnimationSource {
    pub uri: String,
    pub sha256: String,
    pub byte_length: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrackDescription {
    property: AnimationProperty,
    source_path: Vec<String>,
    interpolation: AnimationInterpolation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeClip {
    name: String,
    duration: f32,
    events: Vec<AnimationEventDocument>,
    tracks: Vec<TrackDescription>,
    samples: NativeAnimationSource,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum StoredClip {
    Native(NativeClip),
    Inline(AnimationClipDocument),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct StoredAnimation {
    skeletons: BTreeMap<String, SkeletonDocument>,
    skins: BTreeMap<NodeId, SkinDocument>,
    morph_weights: BTreeMap<NodeId, Vec<f32>>,
    rest_transforms: BTreeMap<NodeId, TransformDocument>,
    clips: BTreeMap<String, StoredClip>,
    players: BTreeMap<NodeId, AnimationPlayerDocument>,
    sequences: BTreeMap<String, crate::AnimationSequenceDocument>,
    active_sequence: Option<String>,
}

/// A description-only view of an on-disk scene. Reading/parsing this type does
/// not access its native sample files. Use hydrate to obtain editable arrays.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneFileDocument {
    format: String,
    version: u32,
    assets: BTreeMap<AssetId, AssetDocument>,
    nodes: Vec<NodeDocument>,
    roots: Vec<NodeId>,
    active_camera: Option<NodeId>,
    settings: SceneSettingsDocument,
    #[serde(
        default,
        skip_serializing_if = "crate::WorldOriginDocument::is_default"
    )]
    world_origin: crate::WorldOriginDocument,
    #[serde(default)]
    animation: StoredAnimation,
    #[serde(default)]
    behaviors: Vec<BehaviorDocument>,
    #[serde(default)]
    world_markers: Vec<WorldMarkerBatchDocument>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    editor_metadata: BTreeMap<String, serde_json::Value>,
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}

impl SceneFileDocument {
    pub fn from_json(json: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct Version {
            version: u32,
        }
        if json.len() as u64 > MAX_SCENE_DESCRIPTION_BYTES {
            return Err(invalid("scene JSON exceeds the 64 MiB limit"));
        }
        serde_json::from_str::<crate::document::UniqueObjectKeys>(json)?;
        let version = serde_json::from_str::<Version>(json)?.version;
        let stored: Self = if matches!(version, 1..=3) {
            let document = SceneDocument::from_json(json)?;
            Self::with_clips(
                &document,
                document
                    .animation
                    .clips
                    .iter()
                    .map(|(id, clip)| (id.clone(), StoredClip::Inline(clip.clone())))
                    .collect(),
            )
        } else if matches!(version, 4..=10) {
            let mut value: serde_json::Value = serde_json::from_str(json)?;
            crate::document::validate_asset_source_versions(&value, u64::from(version))?;
            if version <= 5 {
                crate::document::upgrade_legacy_behaviors(&mut value)?;
            }
            // Preserve native animation URIs and v6's explicit behavior IDs,
            // ownership and execution settings while upgrading the description.
            value["version"] = serde_json::json!(SCENE_VERSION);
            serde_json::from_value(value)?
        } else {
            serde_json::from_str(json)?
        };
        stored.validate_description()?;
        Ok(stored)
    }

    pub fn to_json(&self) -> Result<String> {
        self.validate_description()?;
        let json = format!("{}\n", serde_json::to_string_pretty(self)?);
        if json.len() as u64 > MAX_SCENE_DESCRIPTION_BYTES {
            return Err(invalid("scene JSON exceeds the 64 MiB limit"));
        }
        Ok(json)
    }

    /// Clip ID -> immutable sample-file reference. No arrays are decoded.
    #[must_use]
    pub fn animation_sources(&self) -> BTreeMap<String, NativeAnimationSource> {
        self.animation
            .clips
            .iter()
            .filter_map(|(id, clip)| match clip {
                StoredClip::Native(clip) => Some((id.clone(), clip.samples.clone())),
                StoredClip::Inline(_) => None,
            })
            .collect()
    }

    #[must_use]
    pub fn assets(&self) -> &BTreeMap<AssetId, AssetDocument> {
        &self.assets
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_from_file(path: impl AsRef<Path>) -> Result<Self> {
        use std::io::Read;
        let mut json = String::new();
        std::fs::File::open(path)?
            .take(MAX_SCENE_DESCRIPTION_BYTES + 1)
            .read_to_string(&mut json)?;
        Self::from_json(&json)
    }

    /// Read local sample files from exactly this already parsed description.
    /// Hashes are checked against the bytes decoded, avoiding a second JSON read.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn hydrate(&self, base: &Path) -> Result<SceneDocument> {
        use std::io::Read;
        self.validate_description()?;
        let mut cache = BTreeMap::<String, Arc<Vec<u8>>>::new();
        let mut clips = BTreeMap::new();
        let mut budget = 0_u64;
        for (id, clip) in &self.animation.clips {
            let result = match clip {
                StoredClip::Inline(clip) => {
                    add_budget(&mut budget, inline_decoded_bytes(clip)?)?;
                    clip.clone()
                }
                StoredClip::Native(clip) => {
                    let source = crate::resolve_asset_uri(base, &clip.samples.uri)?;
                    if source.starts_with("http://") || source.starts_with("https://") {
                        return Err(SceneIoError::Unsupported("synchronous animation hydration requires local files; use hydrate_async for HTTP".into()));
                    }
                    let bytes = if let Some(bytes) = cache.get(&source) {
                        Arc::clone(bytes)
                    } else {
                        let mut bytes = Vec::new();
                        std::fs::File::open(&source)?
                            .take(clip.samples.byte_length + 1)
                            .read_to_end(&mut bytes)?;
                        let bytes = Arc::new(bytes);
                        cache.insert(source, Arc::clone(&bytes));
                        bytes
                    };
                    decode_clip(clip, &bytes, &mut budget)?
                }
            };
            clips.insert(id.clone(), result);
        }
        self.finish(clips)
    }

    pub async fn hydrate_async(&self, base: &Path) -> Result<SceneDocument> {
        use myth_assets::{AssetReaderVariant, AssetSource};
        self.validate_description()?;
        let mut cache = BTreeMap::<String, Arc<Vec<u8>>>::new();
        let mut clips = BTreeMap::new();
        let mut budget = 0_u64;
        for (id, clip) in &self.animation.clips {
            let result = match clip {
                StoredClip::Inline(clip) => {
                    add_budget(&mut budget, inline_decoded_bytes(clip)?)?;
                    clip.clone()
                }
                StoredClip::Native(clip) => {
                    let source = crate::resolve_asset_uri(base, &clip.samples.uri)?;
                    let bytes = if let Some(bytes) = cache.get(&source) {
                        Arc::clone(bytes)
                    } else {
                        let filename = source
                            .filename()
                            .ok_or_else(|| invalid("animation URI has no filename"))?;
                        let reader = AssetReaderVariant::new(&source)
                            .map_err(|error| SceneIoError::Asset(error.to_string()))?;
                        let bytes = reader
                            .read_bytes_limited(&filename, clip.samples.byte_length)
                            .await
                            .map_err(|error| SceneIoError::Asset(error.to_string()))?;
                        let bytes = Arc::new(bytes);
                        cache.insert(source, Arc::clone(&bytes));
                        bytes
                    };
                    decode_clip(clip, &bytes, &mut budget)?
                }
            };
            clips.insert(id.clone(), result);
        }
        self.finish(clips)
    }

    fn validate_description(&self) -> Result<()> {
        if self.format != SCENE_FORMAT || self.version != SCENE_VERSION {
            return Err(SceneIoError::Unsupported(format!(
                "format {} version {}",
                self.format, self.version
            )));
        }
        let mut total = 0_u64;
        for (id, clip) in &self.animation.clips {
            crate::document::validate_id(id)?;
            match clip {
                StoredClip::Inline(clip) => {
                    clip.validate()?;
                    add_budget(&mut total, inline_decoded_bytes(clip)?)?;
                }
                StoredClip::Native(clip) => {
                    if !clip.duration.is_finite()
                        || clip.duration < 0.0
                        || clip.tracks.len() > 100_000
                        || clip.events.iter().any(|event| {
                            event.name.is_empty()
                                || !event.time.is_finite()
                                || event.time < 0.0
                                || event.time > clip.duration
                        })
                    {
                        return Err(invalid("invalid native clip description"));
                    }
                    let samples = &clip.samples;
                    if samples.uri.is_empty()
                        || samples.byte_length < 24
                        || samples.byte_length > MAX_NATIVE_ANIMATION_BYTES
                        || samples.sha256.len() != 64
                        || !samples
                            .sha256
                            .bytes()
                            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    {
                        return Err(invalid("invalid native animation URI, length or digest"));
                    }
                    total = total
                        .checked_add(samples.byte_length)
                        .ok_or_else(|| invalid("animation budget overflow"))?;
                    if total > MAX_SCENE_ANIMATION_BYTES {
                        return Err(invalid("scene exceeds its 1 GiB animation budget"));
                    }
                }
            }
        }
        if !self.animation.sequences.is_empty() || self.animation.active_sequence.is_some() {
            // Validate scheduling and references before following native sample
            // URIs. Only track metadata is needed, never dense array copies.
            let clips = self
                .animation
                .clips
                .iter()
                .map(|(id, clip)| {
                    let (name, duration, tracks) = match clip {
                        StoredClip::Inline(clip) => (
                            clip.name.clone(),
                            clip.duration,
                            clip.tracks
                                .iter()
                                .map(|track| (track.property, track.interpolation))
                                .collect::<Vec<_>>(),
                        ),
                        StoredClip::Native(clip) => (
                            clip.name.clone(),
                            clip.duration,
                            clip.tracks
                                .iter()
                                .map(|track| (track.property, track.interpolation))
                                .collect::<Vec<_>>(),
                        ),
                    };
                    (
                        id.clone(),
                        AnimationClipDocument {
                            name,
                            duration,
                            events: Vec::new(),
                            tracks: tracks
                                .into_iter()
                                .map(|(property, interpolation)| AnimationTrackDocument {
                                    property,
                                    interpolation,
                                    source_path: Vec::new(),
                                    times: Vec::new(),
                                    values: AnimationValues::Vector3(Vec::new()),
                                })
                                .collect(),
                        },
                    )
                })
                .collect();
            AnimationDocument {
                clips,
                players: self.animation.players.clone(),
                sequences: self.animation.sequences.clone(),
                active_sequence: self.animation.active_sequence.clone(),
                ..Default::default()
            }
            .validate_sequences()?;
        }
        Ok(())
    }

    fn with_clips(document: &SceneDocument, clips: BTreeMap<String, StoredClip>) -> Self {
        Self {
            format: document.format.clone(),
            version: document.version,
            assets: document.assets.clone(),
            nodes: document.nodes.clone(),
            roots: document.roots.clone(),
            active_camera: document.active_camera.clone(),
            settings: document.settings.clone(),
            world_origin: document.world_origin.clone(),
            animation: StoredAnimation {
                skeletons: document.animation.skeletons.clone(),
                skins: document.animation.skins.clone(),
                morph_weights: document.animation.morph_weights.clone(),
                rest_transforms: document.animation.rest_transforms.clone(),
                clips,
                players: document.animation.players.clone(),
                sequences: document.animation.sequences.clone(),
                active_sequence: document.animation.active_sequence.clone(),
            },
            behaviors: document.behaviors.clone(),
            world_markers: document.world_markers.clone(),
            editor_metadata: document.editor_metadata.clone(),
        }
    }

    fn finish(&self, clips: BTreeMap<String, AnimationClipDocument>) -> Result<SceneDocument> {
        let document = SceneDocument {
            format: self.format.clone(),
            version: self.version,
            assets: self.assets.clone(),
            nodes: self.nodes.clone(),
            roots: self.roots.clone(),
            active_camera: self.active_camera.clone(),
            settings: self.settings.clone(),
            world_origin: self.world_origin.clone(),
            animation: AnimationDocument {
                skeletons: self.animation.skeletons.clone(),
                skins: self.animation.skins.clone(),
                morph_weights: self.animation.morph_weights.clone(),
                rest_transforms: self.animation.rest_transforms.clone(),
                clips,
                players: self.animation.players.clone(),
                sequences: self.animation.sequences.clone(),
                active_sequence: self.animation.active_sequence.clone(),
            },
            behaviors: self.behaviors.clone(),
            world_markers: self.world_markers.clone(),
            editor_metadata: self.editor_metadata.clone(),
        };
        document.validate()?;
        Ok(document)
    }
}

fn add_budget(budget: &mut u64, bytes: u64) -> Result<()> {
    *budget = budget
        .checked_add(bytes)
        .ok_or_else(|| invalid("animation allocation budget overflow"))?;
    if *budget > MAX_SCENE_ANIMATION_BYTES {
        return Err(invalid("scene exceeds its 1 GiB decoded animation budget"));
    }
    Ok(())
}

fn inline_decoded_bytes(clip: &AnimationClipDocument) -> Result<u64> {
    let mut bytes = 0_u64;
    for track in &clip.tracks {
        let samples = match &track.values {
            AnimationValues::Vector3(values) => (values.len() as u64).checked_mul(12),
            AnimationValues::Quaternion(values) => (values.len() as u64).checked_mul(16),
            AnimationValues::MorphWeights(values) => values.iter().try_fold(0_u64, |sum, row| {
                (row.len() as u64)
                    .checked_mul(4)
                    .and_then(|value| value.checked_add(std::mem::size_of::<Vec<f32>>() as u64))
                    .and_then(|value| value.checked_add(sum))
            }),
        }
        .ok_or_else(|| invalid("animation sample size overflow"))?;
        let track_bytes = (track.times.len() as u64)
            .checked_mul(4)
            .and_then(|value| value.checked_add(samples))
            .and_then(|value| value.checked_add(std::mem::size_of::<NativeAnimationTrack>() as u64))
            .ok_or_else(|| invalid("animation track size overflow"))?;
        bytes = bytes
            .checked_add(track_bytes)
            .ok_or_else(|| invalid("animation allocation budget overflow"))?;
    }
    Ok(bytes)
}

fn decode_clip(clip: &NativeClip, bytes: &[u8], budget: &mut u64) -> Result<AnimationClipDocument> {
    if bytes.len() as u64 != clip.samples.byte_length
        || format!("{:x}", Sha256::digest(bytes)) != clip.samples.sha256
    {
        return Err(invalid("native animation length or content hash mismatch"));
    }
    let decoded_bytes =
        decoded_animation_bytes(bytes).map_err(|error| invalid(error.to_string()))?;
    add_budget(budget, decoded_bytes)?;
    let samples = decode_animation(bytes).map_err(|error| invalid(error.to_string()))?;
    if samples.len() != clip.tracks.len() {
        return Err(invalid(
            "native animation track count does not match description",
        ));
    }
    let tracks = clip
        .tracks
        .iter()
        .zip(samples)
        .map(|(description, samples)| {
            let NativeAnimationTrack { times, values } = samples;
            AnimationTrackDocument {
                property: description.property,
                source_path: description.source_path.clone(),
                interpolation: description.interpolation,
                times,
                values: match values {
                    NativeAnimationValues::Vector3(values) => AnimationValues::Vector3(values),
                    NativeAnimationValues::Quaternion(values) => {
                        AnimationValues::Quaternion(values)
                    }
                    NativeAnimationValues::MorphWeights(values) => {
                        AnimationValues::MorphWeights(values)
                    }
                },
            }
        })
        .collect();
    let result = AnimationClipDocument {
        name: clip.name.clone(),
        duration: clip.duration,
        events: clip.events.clone(),
        tracks,
    };
    result.validate()?;
    Ok(result)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn stage_animation_document(
    document: &SceneDocument,
    directory: &Path,
    files: &mut BTreeMap<PathBuf, Vec<u8>>,
    storage: AnimationStorage,
) -> Result<SceneFileDocument> {
    document.validate()?;
    let mut clips = BTreeMap::new();
    let mut budget = 0_u64;
    for (id, clip) in &document.animation.clips {
        let stored = if storage == AnimationStorage::Inline || clip.tracks.is_empty() {
            add_budget(&mut budget, inline_decoded_bytes(clip)?)?;
            StoredClip::Inline(clip.clone())
        } else {
            let tracks: Vec<_> = clip
                .tracks
                .iter()
                .map(|track| NativeAnimationTrackRef {
                    times: &track.times,
                    values: match &track.values {
                        AnimationValues::Vector3(values) => {
                            NativeAnimationValuesRef::Vector3(values)
                        }
                        AnimationValues::Quaternion(values) => {
                            NativeAnimationValuesRef::Quaternion(values)
                        }
                        AnimationValues::MorphWeights(values) => {
                            NativeAnimationValuesRef::MorphWeights(values)
                        }
                    },
                })
                .collect();
            let bytes =
                encode_animation_refs(&tracks).map_err(|error| invalid(error.to_string()))?;
            budget = budget
                .checked_add(
                    decoded_animation_bytes(&bytes).map_err(|error| invalid(error.to_string()))?,
                )
                .ok_or_else(|| invalid("animation allocation budget overflow"))?;
            if budget > MAX_SCENE_ANIMATION_BYTES {
                return Err(invalid("scene exceeds its 1 GiB decoded animation budget"));
            }
            let sha256 = format!("{:x}", Sha256::digest(&bytes));
            let path = directory.join(format!("{sha256}.myth-animation"));
            let dirname = directory
                .file_name()
                .ok_or_else(|| invalid("animation resource directory has no filename"))?;
            let uri = Path::new(dirname)
                .join(path.file_name().expect("hash filename"))
                .to_string_lossy()
                .replace('\\', "/");
            let samples = NativeAnimationSource {
                uri,
                sha256,
                byte_length: bytes.len() as u64,
            };
            files.entry(path).or_insert(bytes);
            StoredClip::Native(NativeClip {
                name: clip.name.clone(),
                duration: clip.duration,
                events: clip.events.clone(),
                tracks: clip
                    .tracks
                    .iter()
                    .map(|track| TrackDescription {
                        property: track.property,
                        source_path: track.source_path.clone(),
                        interpolation: track.interpolation,
                    })
                    .collect(),
                samples,
            })
        };
        clips.insert(id.clone(), stored);
    }
    let stored = SceneFileDocument::with_clips(document, clips);
    stored.validate_description()?;
    Ok(stored)
}
