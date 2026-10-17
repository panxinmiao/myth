//! Terrain-specific portable dependency closure. Discovery is read-only;
//! packaging writes a fresh directory and publishes the scene only afterwards.

use super::assets::{DependencyStatus, SceneDependency, ordinary_path, relative_source};
use myth_scene_io::{AssetDocument, Result, SceneDocument, SceneIoError};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub const TERRAIN_EDITOR_METADATA: &str = "myth.editor.terrain.v1";
const TERRAIN_PACKAGE_METADATA: &str = "myth.editor.terrain.packages.v1";
const MAX_FILES: usize = 65_536;
const MAX_TOTAL_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const MAX_METADATA_BYTES: u64 = 64 * 1024 * 1024;

fn error(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Terrain dependencies: {message}"))
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn external(uri: &str) -> bool {
    uri.starts_with("builtin:") || uri.starts_with("builtin/") || uri.starts_with("data:")
}
fn local(base: &Path, uri: &str) -> Result<PathBuf> {
    if uri.contains("://") {
        return Err(error(
            "portable terrain packages require local dependencies; remote resources must be downloaded explicitly",
        ));
    }
    let path = Path::new(uri);
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    };
    let path = ordinary_path(
        fs::canonicalize(&path).map_err(|cause| error(format!("{}: {cause}", path.display())))?,
    );
    if !path.is_file() {
        return Err(error(format!("{} is not a file", path.display())));
    }
    Ok(path)
}
fn read_metadata(path: &Path) -> Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(MAX_METADATA_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_METADATA_BYTES {
        return Err(error("metadata exceeds 64 MiB"));
    }
    Ok(bytes)
}
#[derive(Clone, Copy)]
enum Kind {
    Terrain,
    Content,
    Linear,
    Edit,
    Model,
    Opaque,
}
fn model_kind(path: &Path) -> Kind {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gltf") || e.eq_ignore_ascii_case("glb"))
    {
        Kind::Model
    } else {
        Kind::Opaque
    }
}
struct Edge {
    pointer: String,
    digest_pointer: Option<String>,
    child: PathBuf,
}
struct Node {
    path: PathBuf,
    bytes: u64,
    value: Option<Value>,
    glb_tail: Vec<u8>,
    edges: Vec<Edge>,
}
struct Graph {
    nodes: BTreeMap<PathBuf, Node>,
    visiting: BTreeSet<PathBuf>,
    expected: BTreeMap<PathBuf, String>,
    total: u64,
}
impl Graph {
    fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            visiting: BTreeSet::new(),
            expected: BTreeMap::new(),
            total: 0,
        }
    }
    fn visit(&mut self, path: PathBuf, kind: Kind) -> Result<()> {
        if self.nodes.contains_key(&path) {
            return Ok(());
        }
        if self.nodes.len() + self.visiting.len() >= MAX_FILES {
            return Err(error("dependency count exceeds limit"));
        }
        if !self.visiting.insert(path.clone()) {
            return Err(error("dependency cycle"));
        }
        let bytes = fs::metadata(&path)?.len();
        self.total = self
            .total
            .checked_add(bytes)
            .ok_or_else(|| error("dependency byte overflow"))?;
        if self.total > MAX_TOTAL_BYTES {
            return Err(error("portable terrain closure exceeds 8 GiB"));
        }
        let mut node = Node {
            path: path.clone(),
            bytes,
            value: None,
            glb_tail: Vec::new(),
            edges: Vec::new(),
        };
        if !matches!(kind, Kind::Opaque) {
            let bytes = read_metadata(&path)?;
            let payload = if matches!(kind, Kind::Model)
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("glb"))
            {
                if bytes.len() < 20
                    || &bytes[..4] != b"glTF"
                    || u32::from_le_bytes(bytes[4..8].try_into().unwrap()) != 2
                    || u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize != bytes.len()
                    || &bytes[16..20] != b"JSON"
                {
                    return Err(error("invalid GLB resource"));
                }
                let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
                let end = 20usize
                    .checked_add(length)
                    .filter(|end| *end <= bytes.len())
                    .ok_or_else(|| error("truncated GLB JSON"))?;
                node.glb_tail = bytes[end..].to_vec();
                bytes[20..end].to_vec()
            } else {
                bytes
            };
            node.value = Some(serde_json::from_slice(&payload)?);
            let mut specs = Vec::<(String, Option<String>, Kind)>::new();
            match kind {
                Kind::Terrain => {
                    let root = myth_terrain::Root::from_json(&payload).map_err(error)?;
                    for (index, _) in root.regions.iter().enumerate() {
                        specs.push((
                            format!("/regions/{index}/container/uri"),
                            None,
                            Kind::Opaque,
                        ));
                    }
                    if root.overview.is_some() {
                        specs.push(("/overview/uri".into(), None, Kind::Opaque));
                    }
                    for (index, reference) in root.content_refs.iter().enumerate() {
                        let kind = match reference.kind.as_str() {
                            myth_terrain::content::CONTENT_REF_KIND => Kind::Content,
                            myth_terrain::linear_content::LINEAR_CONTENT_REF_KIND => Kind::Linear,
                            _ => {
                                return Err(error(format!(
                                    "unsupported dependency profile {}",
                                    reference.kind
                                )));
                            }
                        };
                        specs.push((
                            format!("/content_refs/{index}/uri"),
                            Some(format!("/content_refs/{index}/sha256")),
                            kind,
                        ));
                    }
                }
                Kind::Content => {
                    let manifest = myth_terrain::content::ContentManifest::from_json(&payload)
                        .map_err(error)?;
                    for (index, _) in manifest.pages.iter().enumerate() {
                        specs.push((
                            format!("/pages/{index}/uri"),
                            Some(format!("/pages/{index}/sha256")),
                            Kind::Opaque,
                        ));
                    }
                    for (index, _) in manifest.prototypes.iter().enumerate() {
                        specs.push((
                            format!("/prototypes/{index}/resource_uri"),
                            None,
                            Kind::Model,
                        ));
                    }
                }
                Kind::Linear => {
                    let manifest =
                        myth_terrain::linear_content::LinearManifest::from_json(&payload)
                            .map_err(error)?;
                    for (index, _) in manifest.pages.iter().enumerate() {
                        specs.push((
                            format!("/pages/{index}/uri"),
                            Some(format!("/pages/{index}/sha256")),
                            Kind::Opaque,
                        ));
                    }
                }
                Kind::Edit => {
                    let value = node.value.as_ref().unwrap();
                    if value.get("format").and_then(Value::as_str) != Some("myth-terrain-edit")
                        || value.get("version").and_then(Value::as_u64) != Some(1)
                    {
                        return Err(error("unsupported terrain edit recovery snapshot"));
                    }
                    if let Some(sources) = value.get("content_sources").and_then(Value::as_array) {
                        for (source_index, source) in sources.iter().enumerate() {
                            if let Some(prototypes) =
                                source.get("prototypes").and_then(Value::as_array)
                            {
                                for (index, _) in prototypes.iter().enumerate() {
                                    specs.push((format!("/content_sources/{source_index}/prototypes/{index}/resource_uri"),None,Kind::Model));
                                }
                            }
                        }
                    }
                }
                Kind::Model => {
                    for section in ["buffers", "images"] {
                        if let Some(values) = node
                            .value
                            .as_ref()
                            .unwrap()
                            .get(section)
                            .and_then(Value::as_array)
                        {
                            for (index, value) in values.iter().enumerate() {
                                if value.get("uri").is_some() {
                                    specs.push((
                                        format!("/{section}/{index}/uri"),
                                        None,
                                        Kind::Opaque,
                                    ));
                                }
                            }
                        }
                    }
                }
                Kind::Opaque => {}
            }
            for (pointer, digest_pointer, mut kind) in specs {
                let uri = node
                    .value
                    .as_ref()
                    .unwrap()
                    .pointer(&pointer)
                    .and_then(Value::as_str)
                    .ok_or_else(|| error("missing dependency URI"))?;
                if external(uri) {
                    continue;
                }
                let child = local(path.parent().unwrap(), uri)?;
                if let Some(pointer) = &digest_pointer {
                    let expected = node
                        .value
                        .as_ref()
                        .unwrap()
                        .pointer(pointer)
                        .and_then(Value::as_str)
                        .ok_or_else(|| error("missing dependency digest"))?;
                    if digest(&read_metadata(&child)?) != expected {
                        return Err(error(format!(
                            "dependency digest mismatch: {}",
                            child.display()
                        )));
                    }
                    if self
                        .expected
                        .insert(child.clone(), expected.into())
                        .is_some_and(|old| old != expected)
                    {
                        return Err(error("conflicting dependency digests"));
                    }
                }
                if matches!(kind, Kind::Model) {
                    kind = model_kind(&child);
                }
                self.visit(child.clone(), kind)?;
                node.edges.push(Edge {
                    pointer,
                    digest_pointer,
                    child,
                });
            }
        }
        self.visiting.remove(&path);
        self.nodes.insert(path, node);
        Ok(())
    }
}

fn source_metadata(document: &SceneDocument) -> Vec<(String, String)> {
    document
        .editor_metadata
        .get(TERRAIN_EDITOR_METADATA)
        .and_then(Value::as_object)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|(node, value)| {
                    value
                        .get("source_uri")
                        .and_then(Value::as_str)
                        .map(|uri| (node.clone(), uri.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default()
}
fn referenced_asset_ids(document: &SceneDocument) -> BTreeSet<String> {
    fn walk(value: &Value, assets: &BTreeMap<String, AssetDocument>, ids: &mut BTreeSet<String>) {
        match value {
            Value::String(value) if assets.contains_key(value) => {
                ids.insert(value.clone());
            }
            Value::Array(values) => {
                for value in values {
                    walk(value, assets, ids);
                }
            }
            Value::Object(values) => {
                for value in values.values() {
                    walk(value, assets, ids);
                }
            }
            _ => {}
        }
    }
    let mut ids = BTreeSet::new();
    for node in &document.nodes {
        if let Some(terrain) = &node.terrain {
            if let Ok(value) = serde_json::to_value(terrain) {
                walk(&value, &document.assets, &mut ids);
            }
        }
    }
    loop {
        let count = ids.len();
        for id in ids.clone() {
            if let Some(asset) = document.assets.get(&id) {
                if let Ok(value) = serde_json::to_value(asset) {
                    walk(&value, &document.assets, &mut ids);
                }
            }
        }
        if ids.len() == count {
            break;
        }
    }
    ids
}
fn roots(document: &SceneDocument, base: &Path) -> Result<Vec<(PathBuf, Kind, String)>> {
    let mut roots = Vec::new();
    let ids = referenced_asset_ids(document);
    for (id, asset) in &document.assets {
        if !matches!(asset, AssetDocument::Terrain(_)) && !ids.contains(id) {
            continue;
        }
        let mut asset = asset.clone();
        let mut failure = None;
        let terrain = matches!(asset, AssetDocument::Terrain(_));
        asset.visit_uris_mut(&mut |uri| {
            if external(uri) {
                return;
            }
            match local(base, uri) {
                Ok(path) => {
                    let kind = if terrain {
                        Kind::Terrain
                    } else {
                        model_kind(&path)
                    };
                    roots.push((path, kind, id.clone()));
                }
                Err(cause) => failure = Some(cause),
            }
        });
        if let Some(cause) = failure {
            return Err(cause);
        }
    }
    for (node, uri) in source_metadata(document) {
        roots.push((
            local(base, &uri)?,
            Kind::Edit,
            format!("terrain-source:{node}"),
        ));
    }
    Ok(roots)
}

/// Every leaf participates in source watching and recovery cleanup protection.
/// Invalid closure metadata is surfaced as an inaccessible dependency.
pub fn dependencies(document: &SceneDocument, base: &Path) -> Vec<SceneDependency> {
    let result = (|| -> Result<Vec<SceneDependency>> {
        let roots = roots(document, base)?;
        let mut graph = Graph::new();
        let mut owners = BTreeSet::new();
        for (path, kind, owner) in roots {
            owners.insert(owner);
            graph.visit(path, kind)?;
        }
        Ok(graph
            .nodes
            .into_keys()
            .map(|path| SceneDependency {
                uri: relative_source(&path, base)
                    .to_string_lossy()
                    .replace('\\', "/"),
                assets: owners.iter().cloned().collect(),
                path: Some(path),
                status: DependencyStatus::Available,
                detail: Some("Terrain source and runtime dependency closure".into()),
            })
            .collect())
    })();
    match result {
        Ok(values) => values,
        Err(cause) => vec![SceneDependency {
            uri: "terrain dependency closure".into(),
            assets: vec![],
            path: None,
            status: DependencyStatus::Inaccessible,
            detail: Some(cause.to_string()),
        }],
    }
}

/// Cleanup must fail closed when a source closure cannot be resolved. Do not
/// drop inaccessible terrain dependencies as the diagnostics UI may do.
pub fn protection_paths(document: &SceneDocument, base: &Path) -> Result<Vec<PathBuf>> {
    let mut graph = Graph::new();
    for (path, kind, _) in roots(document, base)? {
        graph.visit(path, kind)?;
    }
    let mut paths = graph.nodes.into_keys().collect::<Vec<_>>();
    if let Some(references) = document.editor_metadata.get(TERRAIN_PACKAGE_METADATA) {
        let references: Vec<PackageReference> = serde_json::from_value(references.clone())?;
        for reference in references {
            paths.push(local(base, &reference.uri)?);
        }
    }
    Ok(paths)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PackageReference {
    uri: String,
    sha256: String,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PackageManifest {
    format: String,
    version: u32,
    files: Vec<PackageFile>,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PackageFile {
    file: String,
    sha256: String,
}

/// The scene authenticates the package manifest, which authenticates every
/// owned leaf. Only this exact allowlist is eligible for recovery cleanup.
pub fn authenticated_package_files(
    document: &SceneDocument,
    snapshot: &Path,
) -> Result<BTreeSet<PathBuf>> {
    let Some(value) = document.editor_metadata.get(TERRAIN_PACKAGE_METADATA) else {
        return Ok(BTreeSet::new());
    };
    let references: Vec<PackageReference> = serde_json::from_value(value.clone())?;
    if references.len() > MAX_FILES {
        return Err(error("package count exceeds limit"));
    }
    let snapshot = fs::canonicalize(snapshot)?;
    let mut owned = BTreeSet::new();
    let mut total = 0u64;
    for reference in references {
        let relative = Path::new(&reference.uri);
        if relative.is_absolute()
            || relative.components().count() != 3
            || relative
                .components()
                .any(|part| !matches!(part, std::path::Component::Normal(_)))
            || relative.file_name().and_then(|name| name.to_str()) != Some("package.json")
        {
            return Err(error(
                "recovery package manifest must stay in its owned directory",
            ));
        }
        let parent = relative.parent().unwrap();
        if uuid::Uuid::parse_str(parent.file_name().unwrap().to_str().unwrap_or("")).is_err()
            || !parent
                .parent()
                .unwrap()
                .to_string_lossy()
                .ends_with(".terrain")
        {
            return Err(error("invalid recovery package directory"));
        }
        let manifest_path = snapshot.join(relative);
        let actual = fs::canonicalize(&manifest_path)?;
        if !actual.starts_with(&snapshot) {
            return Err(error("recovery package escapes snapshot"));
        }
        let bytes = read_metadata(&actual)?;
        if digest(&bytes) != reference.sha256 {
            return Err(error("recovery package manifest checksum mismatch"));
        }
        let manifest: PackageManifest = serde_json::from_slice(&bytes)?;
        if manifest.format != "myth-terrain-package" || manifest.version != 1 {
            return Err(error("unsupported recovery package format"));
        }
        if !owned.insert(relative.to_path_buf()) {
            return Err(error("duplicate recovery package manifest"));
        }
        for file in manifest.files {
            let filename = Path::new(&file.file);
            if filename.components().count() != 1
                || !matches!(
                    filename.components().next(),
                    Some(std::path::Component::Normal(_))
                )
                || file.file == "package.json"
            {
                return Err(error("package leaf must be a plain filename"));
            }
            let relative = parent.join(filename);
            let path = fs::canonicalize(snapshot.join(&relative))?;
            if !path.starts_with(&snapshot) || !path.is_file() || !owned.insert(relative) {
                return Err(error("invalid or duplicate recovery package leaf"));
            }
            if owned.len() > MAX_FILES {
                return Err(error("package file count exceeds limit"));
            }
            let mut input = fs::File::open(&path)?;
            let mut hash = Sha256::new();
            let mut buffer = [0u8; 64 * 1024];
            loop {
                let count = input.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                total = total
                    .checked_add(count as u64)
                    .ok_or_else(|| error("package byte overflow"))?;
                if total > MAX_TOTAL_BYTES {
                    return Err(error("package exceeds byte limit"));
                }
                hash.update(&buffer[..count]);
            }
            if format!("{:x}", hash.finalize()) != file.sha256 {
                return Err(error("recovery package leaf checksum mismatch"));
            }
        }
    }
    Ok(owned)
}

/// Rebase authoring recovery references alongside ordinary Scene asset URIs.
pub fn rebase_metadata(
    document: &mut SceneDocument,
    old_base: &Path,
    new_base: &Path,
) -> Result<()> {
    let old_base = ordinary_path(std::path::absolute(old_base)?);
    let new_base = ordinary_path(std::path::absolute(new_base)?);
    let source_path = |uri: &str| {
        #[cfg(windows)]
        let uri = uri.replace('/', "\\");
        let path = ordinary_path(PathBuf::from(uri));
        if path.is_absolute() {
            path
        } else {
            old_base.join(path)
        }
    };
    let changes = source_metadata(document)
        .into_iter()
        .map(|(node, uri)| {
            let path = source_path(&uri);
            (
                node,
                relative_source(&path, &new_base)
                    .to_string_lossy()
                    .replace('\\', "/"),
            )
        })
        .collect::<Vec<_>>();
    if let Some(entries) = document
        .editor_metadata
        .get_mut(TERRAIN_EDITOR_METADATA)
        .and_then(Value::as_object_mut)
    {
        for (node, uri) in changes {
            entries
                .get_mut(&node)
                .and_then(Value::as_object_mut)
                .unwrap()
                .insert("source_uri".into(), Value::String(uri));
        }
    }
    if let Some(references) = document.editor_metadata.get_mut(TERRAIN_PACKAGE_METADATA) {
        let values = references
            .as_array_mut()
            .ok_or_else(|| error("invalid package references"))?;
        for value in values {
            let reference: PackageReference = serde_json::from_value(value.clone())?;
            let path = source_path(&reference.uri);
            value["uri"] = Value::String(
                relative_source(&path, &new_base)
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
        }
    }
    Ok(())
}

/// Writes an immutable local bundle without replacing the scene or any source.
/// Only the returned document points at completed resources. A failure leaves
/// the active document and the previous formal scene untouched.
pub fn package(document: &SceneDocument, base: &Path, scene_path: &Path) -> Result<SceneDocument> {
    let roots = roots(document, base)?;
    if roots.is_empty() {
        let mut candidate = document.clone();
        candidate.editor_metadata.remove(TERRAIN_PACKAGE_METADATA);
        return Ok(candidate);
    }
    let mut graph = Graph::new();
    for (path, kind, _) in &roots {
        graph.visit(path.clone(), *kind)?;
    }
    let scene_path = ordinary_path(std::path::absolute(scene_path)?);
    let parent = scene_path
        .parent()
        .ok_or_else(|| error("scene destination has no parent"))?;
    fs::create_dir_all(parent)?;
    let directory = parent
        .join(format!(
            "{}.terrain",
            scene_path.file_name().unwrap().to_string_lossy()
        ))
        .join(uuid::Uuid::new_v4().to_string());
    fs::create_dir_all(&directory)?;
    let mapped = graph
        .nodes
        .keys()
        .map(|path| {
            let locator = digest(path.to_string_lossy().as_bytes());
            let file = format!(
                "{}-{}",
                &locator[..16],
                path.file_name().unwrap().to_string_lossy()
            );
            (path.clone(), directory.join(file))
        })
        .collect::<BTreeMap<_, _>>();
    let mut hashes = BTreeMap::<PathBuf, String>::new();
    fn write_node(
        path: &Path,
        graph: &Graph,
        mapped: &BTreeMap<PathBuf, PathBuf>,
        hashes: &mut BTreeMap<PathBuf, String>,
    ) -> Result<()> {
        if hashes.contains_key(path) {
            return Ok(());
        }
        let node = &graph.nodes[path];
        for edge in &node.edges {
            write_node(&edge.child, graph, mapped, hashes)?;
        }
        let destination = &mapped[path];
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(destination)?;
        let hash = if let Some(mut value) = node.value.clone() {
            for edge in &node.edges {
                *value
                    .pointer_mut(&edge.pointer)
                    .ok_or_else(|| error("lost dependency pointer"))? = Value::String(
                    mapped[&edge.child]
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
                if let Some(pointer) = &edge.digest_pointer {
                    *value
                        .pointer_mut(pointer)
                        .ok_or_else(|| error("lost dependency digest"))? =
                        Value::String(hashes[&edge.child].clone());
                }
            }
            let mut bytes = serde_json::to_vec(&value)?;
            if node
                .path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("glb"))
            {
                while !bytes.len().is_multiple_of(4) {
                    bytes.push(b' ');
                }
                let json_length = u32::try_from(bytes.len()).map_err(error)?;
                let total = u32::try_from(20 + bytes.len() + node.glb_tail.len()).map_err(error)?;
                let mut glb = b"glTF".to_vec();
                glb.extend(2u32.to_le_bytes());
                glb.extend(total.to_le_bytes());
                glb.extend(json_length.to_le_bytes());
                glb.extend(b"JSON");
                glb.extend(bytes);
                glb.extend_from_slice(&node.glb_tail);
                bytes = glb;
            }
            output.write_all(&bytes)?;
            digest(&bytes)
        } else {
            let mut input = fs::File::open(&node.path)?;
            let mut copied = 0u64;
            let mut digest = Sha256::new();
            let mut buffer = [0u8; 64 * 1024];
            loop {
                let count = input.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                copied = copied
                    .checked_add(count as u64)
                    .ok_or_else(|| error("copy size overflow"))?;
                if copied > node.bytes {
                    return Err(error("source changed while packaging"));
                }
                digest.update(&buffer[..count]);
                output.write_all(&buffer[..count])?;
            }
            if copied != node.bytes {
                return Err(error("source changed while packaging"));
            }
            format!("{:x}", digest.finalize())
        };
        if node.value.is_none()
            && graph
                .expected
                .get(path)
                .is_some_and(|expected| expected != &hash)
        {
            return Err(error("authenticated source changed while packaging"));
        }
        output.sync_all()?;
        hashes.insert(path.to_path_buf(), hash);
        Ok(())
    }
    for (path, _, _) in &roots {
        write_node(path, &graph, &mapped, &mut hashes)?;
    }
    let mut candidate = document.clone();
    for asset in candidate.assets.values_mut() {
        asset.map_uris(|uri| {
            if external(uri) {
                return Ok(uri.into());
            }
            if let Ok(source) = local(base, uri) {
                if let Some(destination) = mapped.get(&source) {
                    return Ok(destination.to_string_lossy().replace('\\', "/"));
                }
            }
            Ok(uri.into())
        })?;
    }
    for (node, uri) in source_metadata(document) {
        let source = local(base, &uri)?;
        candidate
            .editor_metadata
            .get_mut(TERRAIN_EDITOR_METADATA)
            .and_then(Value::as_object_mut)
            .unwrap()
            .get_mut(&node)
            .and_then(Value::as_object_mut)
            .unwrap()
            .insert(
                "source_uri".into(),
                Value::String(mapped[&source].to_string_lossy().replace('\\', "/")),
            );
    }
    let manifest = serde_json::json!({"format":"myth-terrain-package","version":1,"files":mapped.iter().map(|(source,destination)|serde_json::json!({"file":destination.file_name().unwrap().to_string_lossy(),"sha256":hashes[source]})).collect::<Vec<_>>()});
    let bytes = serde_json::to_vec_pretty(&manifest)?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join("package.json"))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    candidate.editor_metadata.insert(
        TERRAIN_PACKAGE_METADATA.into(),
        serde_json::json!([{
            "uri": directory.join("package.json").to_string_lossy().replace('\\', "/"),
            "sha256": digest(&bytes),
        }]),
    );
    Ok(candidate)
}

#[cfg(test)]
#[path = "terrain_assets_tests.rs"]
mod tests;
