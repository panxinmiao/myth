use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, anyhow, bail};
use cargo_metadata::{Metadata, MetadataCommand, Package, Target, TargetKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    Debug,
    Release,
}

impl Profile {
    fn cargo_args(self) -> &'static [&'static str] {
        match self {
            Self::Debug => &[],
            Self::Release => &["--release"],
        }
    }

    fn dir_name(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Release => "release",
        }
    }
}

#[derive(Debug)]
enum CommandKind {
    Gallery { only: Option<String> },
    App { selected: String },
    Apps { only: Option<String> },
}

#[derive(Debug)]
struct Options {
    command: CommandKind,
    profile: Profile,
    features: Option<String>,
    optimize_wasm: bool,
}

#[derive(Debug, Default, Deserialize)]
struct WorkspaceMetadataDoc {
    gallery: Option<WorkspaceGalleryConfigRaw>,
}

#[derive(Debug, Default, Deserialize)]
#[expect(
    clippy::struct_field_names,
    reason = "Field names preserve the existing workspace.metadata.gallery keys."
)]
struct WorkspaceGalleryConfigRaw {
    frontend_dir: Option<String>,
    demo_apps_dir: Option<String>,
    examples_dir: Option<String>,
    dist_dir: Option<String>,
    shared_assets_dir: Option<String>,
    wasm_dist_dir: Option<String>,
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_field_names,
    reason = "Resolved directory names mirror the gallery metadata keys."
)]
struct WorkspaceGalleryConfig {
    frontend_dir: String,
    demo_apps_dir: String,
    examples_dir: String,
    dist_dir: String,
    shared_assets_dir: String,
    wasm_dist_dir: String,
}

impl WorkspaceGalleryConfig {
    fn from_metadata(metadata: &Metadata) -> Result<Self> {
        let doc: WorkspaceMetadataDoc = serde_json::from_value(metadata.workspace_metadata.clone())
            .context("failed to parse [workspace.metadata]")?;
        let raw = doc.gallery.unwrap_or_default();
        Ok(Self {
            frontend_dir: raw
                .frontend_dir
                .unwrap_or_else(|| "demo_apps/gallery".to_string()),
            demo_apps_dir: raw.demo_apps_dir.unwrap_or_else(|| "demo_apps".to_string()),
            examples_dir: raw.examples_dir.unwrap_or_else(|| "examples".to_string()),
            dist_dir: raw.dist_dir.unwrap_or_else(|| "dist".to_string()),
            shared_assets_dir: raw
                .shared_assets_dir
                .unwrap_or_else(|| "examples/assets".to_string()),
            wasm_dist_dir: raw.wasm_dist_dir.unwrap_or_else(|| "wasm".to_string()),
        })
    }
}

#[derive(Debug, Deserialize)]
struct ExampleMetadataDoc {
    gallery: ExampleGalleryMetadata,
}

#[derive(Debug, Clone, Deserialize)]
struct ExampleGalleryMetadata {
    name: String,
    category: String,
    description: String,
    instructions: Option<String>,
    order: Option<i32>,
    web: Option<bool>,
    note: Option<String>,
    features: Option<Vec<String>>,
    bundle: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PackageMetadataDoc {
    gallery: Option<PackageGalleryMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PackageGalleryMetadata {
    Collection {
        apps: Vec<DemoAppMetadata>,
        shared_web_dir: Option<String>,
    },
    Single(DemoAppGalleryMetadata),
}

#[derive(Debug, Deserialize)]
struct DemoAppMetadata {
    id: String,
    bin: String,
    web_dir: String,
    preview: Option<String>,
    #[serde(flatten)]
    gallery: DemoAppGalleryMetadata,
}

#[derive(Debug, Clone, Deserialize)]
struct DemoAppGalleryMetadata {
    name: String,
    category: String,
    description: String,
    instructions: Option<String>,
    order: Option<i32>,
    web: Option<bool>,
    note: Option<String>,
    features: Option<Vec<String>>,
    shared_assets: Option<bool>,
    #[serde(default)]
    showcase: Vec<ShowcaseItem>,
    #[serde(default)]
    entries: Vec<ParameterizedEntry>,
}

/// One public Gallery link into a shared app. The app owns the path and build target.
#[derive(Debug, Clone, Deserialize)]
struct ParameterizedEntry {
    id: String,
    name: String,
    params: BTreeMap<String, String>,
    description: Option<String>,
    instructions: Option<String>,
    order: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
struct ShowcaseItem {
    id: String,
    name: String,
    model: String,
    description: Option<String>,
    order: Option<i32>,
}

#[derive(Debug, Clone, Copy)]
enum GalleryItemKind {
    Iframe,
    Standalone,
}

impl GalleryItemKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Iframe => "iframe",
            Self::Standalone => "standalone",
        }
    }
}

#[derive(Debug, Clone)]
struct ExampleSpec {
    id: String,
    bundle: String,
    name: String,
    category: String,
    description: String,
    instructions: Option<String>,
    order: i32,
    source_path: String,
    source_url: Option<String>,
    web_supported: bool,
    note: Option<String>,
    features: Vec<String>,
}

#[derive(Debug, Clone)]
struct AppSpec {
    id: String,
    package_name: String,
    target_name: String,
    single_binary: bool,
    name: String,
    category: String,
    description: String,
    instructions: Option<String>,
    order: i32,
    source_path: String,
    source_url: Option<String>,
    url: String,
    web_supported: bool,
    note: Option<String>,
    web_dir: PathBuf,
    shared_web_dir: Option<PathBuf>,
    preview: Option<PathBuf>,
    features: Vec<String>,
    shared_assets: bool,
    showcase: Vec<ShowcaseItem>,
    entries: Vec<ParameterizedEntry>,
}

#[derive(Debug, Clone)]
struct ManifestEntry {
    id: String,
    native_command: Option<String>,
    name: String,
    category: String,
    description: String,
    instructions: Option<String>,
    order: i32,
    kind: GalleryItemKind,
    source_path: String,
    source_url: Option<String>,
    url: Option<String>,
    web_supported: bool,
    note: Option<String>,
}

#[derive(Debug, Serialize)]
struct ManifestCategory {
    category: String,
    items: Vec<ManifestItem>,
}

#[derive(Debug, Serialize)]
struct ManifestItem {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    bundle: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    native_command: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preview: Option<String>,
    name: String,
    #[serde(rename = "type")]
    kind: String,
    description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<String>,
    source_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    web_supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<String>,
}

fn main() -> Result<()> {
    let options = parse_args()?;
    let workspace_root = workspace_root()?;
    let metadata = metadata(&workspace_root)?;
    let config = WorkspaceGalleryConfig::from_metadata(&metadata)?;

    match &options.command {
        CommandKind::Gallery { only } => build_gallery(
            &workspace_root,
            &metadata,
            &config,
            options.profile,
            options.features.as_deref(),
            only.as_deref(),
            options.optimize_wasm,
        ),
        CommandKind::App { selected } => build_apps(
            &workspace_root,
            &metadata,
            &config,
            options.profile,
            options.features.as_deref(),
            Some(selected.as_str()),
            options.optimize_wasm,
        ),
        CommandKind::Apps { only } => build_apps(
            &workspace_root,
            &metadata,
            &config,
            options.profile,
            options.features.as_deref(),
            only.as_deref(),
            options.optimize_wasm,
        ),
    }
}

fn parse_args() -> Result<Options> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or_else(|| anyhow!(
        "usage: cargo xtask <build-gallery|build-apps|build-app <id>> [--debug|--release] [--only <example_or_app>]"
    ))?;

    match command.as_str() {
        "build-gallery" => {
            let (profile, only, features, optimize_wasm) =
                parse_build_flags(&args.collect::<Vec<_>>())?;
            Ok(Options {
                command: CommandKind::Gallery { only },
                profile,
                features,
                optimize_wasm,
            })
        }
        "build-app" => {
            let selected = args.next().context("build-app requires an app id")?;
            let (profile, _, features, optimize_wasm) =
                parse_build_flags(&args.collect::<Vec<_>>())?;
            Ok(Options {
                command: CommandKind::App { selected },
                profile,
                features,
                optimize_wasm,
            })
        }
        "build-apps" => {
            let (profile, only, features, optimize_wasm) =
                parse_build_flags(&args.collect::<Vec<_>>())?;
            Ok(Options {
                command: CommandKind::Apps { only },
                profile,
                features,
                optimize_wasm,
            })
        }
        other => bail!("unknown xtask command: {other}"),
    }
}

fn parse_build_flags(args: &[String]) -> Result<(Profile, Option<String>, Option<String>, bool)> {
    let mut profile = Profile::Release;
    let mut only = None;
    let mut features = None;
    let mut optimize_wasm = false;
    let mut index = 0;

    while index < args.len() {
        match args[index].as_str() {
            "--debug" => profile = Profile::Debug,
            "--release" => profile = Profile::Release,
            "--optimize-wasm" => optimize_wasm = true,
            "--only" => {
                let value = args
                    .get(index + 1)
                    .context("--only requires an id")?
                    .clone();
                only = Some(value);
                index += 1;
            }
            "--features" => {
                let value = args
                    .get(index + 1)
                    .context("--features requires a value")?
                    .clone();
                features = Some(value);
                index += 1;
            }
            other => bail!("unknown xtask argument: {other}"),
        }

        index += 1;
    }

    Ok((profile, only, features, optimize_wasm))
}

fn workspace_root() -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .context("failed to resolve workspace root")
}

fn build_gallery(
    workspace_root: &Path,
    metadata: &Metadata,
    config: &WorkspaceGalleryConfig,
    profile: Profile,
    features: Option<&str>,
    only: Option<&str>,
    optimize_wasm: bool,
) -> Result<()> {
    let repo_url = repository_url(metadata)?;
    let mut examples = collect_examples(workspace_root, metadata, config, &repo_url)?;
    let mut apps = collect_demo_apps(workspace_root, metadata, config, &repo_url)?;

    if let Some(selected) = only {
        select_gallery_items(&mut examples, &mut apps, selected)?;
    }

    let manifest_entries = build_manifest_entries(&examples, &apps)?;
    let dist_root = prepare_clean_dir(&workspace_root.join(&config.dist_dir))?;
    if needs_shared_assets(&examples, &apps) {
        if profile == Profile::Release && only.is_none() {
            copy_release_assets(
                &workspace_root.join(&config.shared_assets_dir),
                &dist_root.join("assets"),
            )?;
        } else {
            sync_shared_assets(workspace_root, config, &dist_root)?;
        }
    }

    let gallery_root = dist_root.clone();
    stage_gallery_frontend(workspace_root, config, &gallery_root)?;

    let wasm_root = prepare_clean_dir(&gallery_root.join(&config.wasm_dist_dir))?;
    let target_dir = metadata.target_directory.as_std_path();
    let mut groups = BTreeMap::<&str, Vec<&ExampleSpec>>::new();
    for spec in examples.iter().filter(|spec| spec.web_supported) {
        groups.entry(&spec.bundle).or_default().push(spec);
    }
    let mut bundles = BTreeMap::new();
    for (group, mut members) in groups {
        // UI ordering and translations should not invalidate a player.
        members.sort_by_key(|spec| &spec.id);
        let directory = build_player(
            workspace_root,
            target_dir,
            profile,
            features,
            group,
            &members,
            &wasm_root,
            optimize_wasm,
        )?;
        for member in members {
            bundles.insert(member.id.as_str(), directory.clone());
        }
    }
    write_manifest(
        &gallery_root.join("examples.json"),
        &manifest_entries,
        &bundles,
    )?;

    for app in apps.iter().filter(|spec| spec.web_supported) {
        build_app_spec(
            workspace_root,
            target_dir,
            profile,
            features,
            app,
            &dist_root,
            optimize_wasm,
        )?;
    }

    Ok(())
}

fn build_apps(
    workspace_root: &Path,
    metadata: &Metadata,
    config: &WorkspaceGalleryConfig,
    profile: Profile,
    features: Option<&str>,
    selected: Option<&str>,
    optimize_wasm: bool,
) -> Result<()> {
    let repo_url = repository_url(metadata)?;
    let mut apps = collect_demo_apps(workspace_root, metadata, config, &repo_url)?;
    if let Some(id) = selected {
        select_apps(&mut apps, id)?;
    }

    let dist_root = prepare_dist(&workspace_root.join(&config.dist_dir))?;
    if needs_shared_assets(&[], &apps) {
        sync_shared_assets(workspace_root, config, &dist_root)?;
    }

    for app in apps.iter().filter(|spec| spec.web_supported) {
        build_app_spec(
            workspace_root,
            metadata.target_directory.as_std_path(),
            profile,
            features,
            app,
            &dist_root,
            optimize_wasm,
        )?;
    }

    Ok(())
}

fn needs_shared_assets(examples: &[ExampleSpec], apps: &[AppSpec]) -> bool {
    !examples.is_empty() || apps.iter().any(|app| app.shared_assets)
}

fn select_gallery_items(
    examples: &mut Vec<ExampleSpec>,
    apps: &mut Vec<AppSpec>,
    selected: &str,
) -> Result<()> {
    // Preserve the original --only example lookup even when an app shares its name.
    examples.retain(|spec| spec.id == selected);
    if examples.is_empty() {
        select_apps(apps, selected)
            .with_context(|| format!("no gallery example or app matches '{selected}'"))?;
    } else {
        apps.clear();
    }
    Ok(())
}

fn select_apps(apps: &mut Vec<AppSpec>, selected: &str) -> Result<()> {
    // A collection can retain its former package name as one scene's public ID.
    // Resolve that ID first, so `build-app showcase` builds only the portrait.
    let exact_id = apps.iter().any(|app| app.id == selected);
    apps.retain(|app| {
        if exact_id {
            app.id == selected
        } else {
            app.package_name == selected
        }
    });
    if apps.is_empty() {
        bail!("app '{selected}' was not found in demo_apps metadata");
    }
    Ok(())
}

fn metadata(workspace_root: &Path) -> Result<Metadata> {
    // All Gallery targets are workspace members. Discovery needs no dependency
    // graph or downloads for unrelated platforms.
    MetadataCommand::new()
        .current_dir(workspace_root)
        .no_deps()
        .exec()
        .context("failed to query cargo metadata")
}

fn repository_url(metadata: &Metadata) -> Result<String> {
    let root_package = metadata
        .root_package()
        .context("workspace root package not found")?;
    root_package
        .repository
        .clone()
        .or_else(|| root_package.homepage.clone())
        .context("workspace package is missing repository metadata")
}

fn collect_examples(
    workspace_root: &Path,
    metadata: &Metadata,
    config: &WorkspaceGalleryConfig,
    repo_url: &str,
) -> Result<Vec<ExampleSpec>> {
    let root_package = metadata
        .root_package()
        .context("workspace root package not found")?;
    let examples_root = workspace_root.join(&config.examples_dir);

    let mut specs = Vec::new();
    for target in root_example_targets(root_package)? {
        let source_path = target.src_path.as_std_path();
        if !source_path.starts_with(&examples_root) {
            continue;
        }

        // skip examples that are not having [gallery] metadata block
        let Some(gallery) = parse_example_metadata(source_path)? else {
            continue;
        };

        let source_rel = normalize_path(source_path.strip_prefix(workspace_root)?);

        let mut features = gallery.features.unwrap_or_default();
        features.extend(target.required_features.iter().cloned());
        features.sort();
        features.dedup();
        let bundle = gallery.bundle.unwrap_or_else(|| {
            if features.iter().any(|feature| feature.starts_with("3dgs")) {
                "gaussian"
            } else {
                match gallery.category.as_str() {
                    "Lighting & GI" => "lighting",
                    "Materials" => "materials",
                    "Post Effects" => "effects",
                    "Animation" => "models",
                    _ => "basic",
                }
            }
            .to_owned()
        });
        if bundle.is_empty()
            || !bundle
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            bail!("invalid Gallery bundle '{bundle}' in {source_rel}");
        }
        specs.push(ExampleSpec {
            id: target.name.clone(),
            bundle: bundle.to_ascii_lowercase(),
            name: gallery.name,
            category: gallery.category,
            description: gallery.description,
            instructions: gallery.instructions,
            order: gallery.order.unwrap_or(0),
            source_path: source_rel.clone(),
            source_url: Some(source_url(repo_url, &source_rel)),
            web_supported: gallery.web.unwrap_or(true),
            note: gallery.note,
            features,
        });
    }

    specs.sort_by(|left, right| {
        left.order
            .cmp(&right.order)
            .then_with(|| left.category.cmp(&right.category))
            .then_with(|| left.name.cmp(&right.name))
    });

    Ok(specs)
}

fn collect_demo_apps(
    workspace_root: &Path,
    metadata: &Metadata,
    config: &WorkspaceGalleryConfig,
    repo_url: &str,
) -> Result<Vec<AppSpec>> {
    let demo_apps_root = workspace_root.join(&config.demo_apps_dir);
    let mut specs = Vec::new();

    for package in &metadata.packages {
        let manifest_path = package.manifest_path.as_std_path();
        if !manifest_path.starts_with(&demo_apps_root) {
            continue;
        }

        // Cargo emits null when a package has no [package.metadata] table.
        if package.metadata.is_null() {
            continue;
        }

        let metadata_doc: PackageMetadataDoc = serde_json::from_value(package.metadata.clone())
            .with_context(|| format!("failed to parse package metadata for {}", package.name))?;
        let Some(gallery) = metadata_doc.gallery else {
            continue;
        };

        let manifest_dir = manifest_path
            .parent()
            .context("package manifest has no parent directory")?
            .to_path_buf();

        let (apps, shared_web_dir) = match gallery {
            PackageGalleryMetadata::Collection {
                apps,
                shared_web_dir,
            } => {
                if apps.is_empty() {
                    bail!(
                        "package {} has an empty gallery apps collection",
                        package.name
                    );
                }
                (apps, shared_web_dir)
            }
            PackageGalleryMetadata::Single(gallery) => {
                let target = package
                    .targets
                    .iter()
                    .find(|target| target.kind.contains(&TargetKind::Bin))
                    .with_context(|| format!("gallery package {} has no binary", package.name))?;
                (
                    vec![DemoAppMetadata {
                        id: package.name.to_string(),
                        bin: target.name.clone(),
                        web_dir: "web".to_string(),
                        preview: None,
                        gallery,
                    }],
                    None,
                )
            }
        };
        for app in apps {
            specs.push(resolve_app_spec(
                workspace_root,
                repo_url,
                package.name.as_str(),
                &manifest_dir,
                &package.targets,
                app,
                shared_web_dir.as_deref(),
            )?);
        }
    }

    let mut ids = BTreeSet::new();
    for spec in &specs {
        if !ids.insert(&spec.id) {
            bail!("duplicate gallery app id '{}'", spec.id);
        }
    }
    specs.sort_by(|left, right| {
        left.order
            .cmp(&right.order)
            .then_with(|| left.category.cmp(&right.category))
            .then_with(|| left.name.cmp(&right.name))
    });

    Ok(specs)
}

fn resolve_app_spec(
    workspace_root: &Path,
    repo_url: &str,
    package_name: &str,
    manifest_dir: &Path,
    targets: &[Target],
    app: DemoAppMetadata,
    shared_web_dir: Option<&str>,
) -> Result<AppSpec> {
    if app.id.is_empty()
        || !app
            .id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        bail!("invalid gallery app id '{}' in {package_name}", app.id);
    }
    if !app.gallery.entries.is_empty() && !app.gallery.showcase.is_empty() {
        bail!("gallery app '{}' cannot mix entries and showcase", app.id);
    }
    for entry in &app.gallery.entries {
        if entry.params.is_empty() || entry.params.keys().any(|key| key.trim().is_empty()) {
            bail!(
                "gallery entry '{}' in {} requires named query parameters",
                entry.id,
                app.id
            );
        }
    }
    let target = targets
        .iter()
        .find(|target| target.name == app.bin && target.kind.contains(&TargetKind::Bin))
        .with_context(|| {
            format!(
                "gallery app '{}' references missing binary '{}' in {package_name}",
                app.id, app.bin
            )
        })?;
    let source_rel = normalize_path(target.src_path.as_std_path().strip_prefix(workspace_root)?);
    let mut features = app.gallery.features.unwrap_or_default();
    features.extend(target.required_features.iter().cloned());
    features.sort();
    features.dedup();
    Ok(AppSpec {
        url: format!("./{}/index.html", app.id),
        id: app.id,
        package_name: package_name.to_string(),
        target_name: target.name.clone(),
        single_binary: targets
            .iter()
            .filter(|t| t.kind.contains(&TargetKind::Bin))
            .count()
            == 1,
        name: app.gallery.name,
        category: app.gallery.category,
        description: app.gallery.description,
        instructions: app.gallery.instructions,
        order: app.gallery.order.unwrap_or(0),
        source_path: source_rel.clone(),
        source_url: Some(source_url(repo_url, &source_rel)),
        web_supported: app.gallery.web.unwrap_or(true),
        note: app.gallery.note,
        web_dir: package_resource_path(manifest_dir, &app.web_dir)?,
        shared_web_dir: shared_web_dir
            .map(|path| package_resource_path(manifest_dir, path))
            .transpose()?,
        preview: app
            .preview
            .as_deref()
            .map(|path| package_resource_path(manifest_dir, path))
            .transpose()?,
        features,
        shared_assets: app.gallery.shared_assets.unwrap_or(true),
        showcase: app.gallery.showcase,
        entries: app.gallery.entries,
    })
}

fn package_resource_path(manifest_dir: &Path, relative: &str) -> Result<PathBuf> {
    let path = Path::new(relative);
    if relative.is_empty()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        bail!("gallery resource path must stay inside its package: '{relative}'");
    }
    Ok(manifest_dir.join(path))
}

fn parse_example_metadata(source_path: &Path) -> Result<Option<ExampleGalleryMetadata>> {
    let contents = fs::read_to_string(source_path)
        .with_context(|| format!("failed to read {}", source_path.display()))?;

    let mut block_lines = Vec::new();
    let mut in_block = false;
    for line in contents.lines().take(48) {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("//!") else {
            if in_block || !trimmed.is_empty() {
                break;
            }
            continue;
        };

        let content = rest.trim_start();
        if !in_block {
            if content == "[gallery]" {
                in_block = true;
                block_lines.push(content.to_string());
            }
            continue;
        }

        if content.is_empty() {
            break;
        }
        block_lines.push(content.to_string());
    }

    if block_lines.is_empty() {
        return Ok(None);
    }

    let doc: ExampleMetadataDoc = toml::from_str(&block_lines.join("\n")).with_context(|| {
        format!(
            "failed to parse [gallery] metadata in {}",
            source_path.display()
        )
    })?;

    Ok(Some(doc.gallery))
}

#[derive(Clone, Copy)]
enum NativeTarget<'a> {
    Example(&'a ExampleSpec),
    App(&'a AppSpec),
}

// Readers paste these commands into different shells. Omit a command if any
// metadata value would require quoting, escaping or interpreting a flag.
fn native_command(target: NativeTarget<'_>, argument: Option<&str>) -> Option<String> {
    let name = |s: &str| {
        s.starts_with(|c: char| c.is_ascii_alphanumeric())
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    };
    let mut command = String::from("cargo run --locked --release");
    let features = match target {
        NativeTarget::Example(example) if name(&example.id) => {
            write!(command, " --example {}", example.id).ok()?;
            &example.features
        }
        NativeTarget::App(app) if name(&app.package_name) && name(&app.target_name) => {
            write!(command, " -p {}", app.package_name).ok()?;
            if !app.single_binary {
                write!(command, " --bin {}", app.target_name).ok()?;
            }
            &app.features
        }
        _ => return None,
    };
    if !features.is_empty() {
        if !features.iter().all(|f| name(f)) {
            return None;
        }
        write!(command, " --features {}", features.join(",")).ok()?;
    }
    if let Some(value) = argument {
        if !name(value)
            && !value
                .strip_prefix("https://")
                .is_some_and(|path| path.split('/').all(name))
        {
            return None;
        }
        write!(command, " -- {value}").ok()?;
    }
    Some(command)
}

fn build_manifest_entries(
    examples: &[ExampleSpec],
    apps: &[AppSpec],
) -> Result<Vec<ManifestEntry>> {
    let mut entries = Vec::new();

    for example in examples {
        entries.push(ManifestEntry {
            id: example.id.clone(),
            native_command: native_command(NativeTarget::Example(example), None),
            name: example.name.clone(),
            category: example.category.clone(),
            description: example.description.clone(),
            instructions: example.instructions.clone(),
            order: example.order,
            kind: GalleryItemKind::Iframe,
            source_path: example.source_path.clone(),
            source_url: example.source_url.clone(),
            url: None,
            web_supported: example.web_supported,
            note: example.note.clone(),
        });
    }

    for app in apps {
        let defaults = ManifestEntry {
            id: app.id.clone(),
            native_command: native_command(NativeTarget::App(app), None),
            name: app.name.clone(),
            category: app.category.clone(),
            description: app.description.clone(),
            instructions: app.instructions.clone(),
            order: app.order,
            kind: GalleryItemKind::Standalone,
            source_path: app.source_path.clone(),
            source_url: app.source_url.clone(),
            url: Some(app.url.clone()),
            web_supported: app.web_supported,
            note: app.note.clone(),
        };
        if !app.entries.is_empty() {
            for item in &app.entries {
                let query = item
                    .params
                    .iter()
                    .map(|(key, value)| {
                        format!(
                            "{}={}",
                            urlencoding::encode(key),
                            urlencoding::encode(value)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("&");
                entries.push(ManifestEntry {
                    id: item.id.clone(),
                    // Only the studies binary accepts its scene query as argv[1].
                    native_command: match (
                        app.package_name.as_str(),
                        item.params.len(),
                        item.params.get("scene"),
                    ) {
                        ("studies", 1, Some(scene)) => {
                            native_command(NativeTarget::App(app), Some(scene))
                        }
                        _ => None,
                    },
                    name: item.name.clone(),
                    url: Some(format!("{}?{query}", app.url)),
                    description: item
                        .description
                        .as_ref()
                        .unwrap_or(&app.description)
                        .clone(),
                    instructions: item
                        .instructions
                        .as_ref()
                        .or(app.instructions.as_ref())
                        .cloned(),
                    order: item.order.unwrap_or(app.order),
                    ..defaults.clone()
                });
            }
        } else if !app.showcase.is_empty() {
            for item in &app.showcase {
                let encoded_url = urlencoding::encode(&item.model);

                entries.push(ManifestEntry {
                    id: format!("{}-{}", app.id, item.id),
                    native_command: if app.package_name == "gltf_shower"
                        && item.model.starts_with("https://")
                    {
                        native_command(NativeTarget::App(app), Some(&item.model))
                    } else {
                        None
                    },
                    name: item.name.clone(),
                    description: item
                        .description
                        .as_ref()
                        .unwrap_or(&app.description)
                        .clone(),
                    order: item.order.unwrap_or(app.order),
                    url: Some(format!(
                        "./{}/viewer.html?model={}",
                        app.package_name, encoded_url
                    )),
                    ..defaults.clone()
                });
            }
        } else {
            entries.push(defaults);
        }
    }

    let mut ids = BTreeSet::new();
    for entry in &entries {
        if !entry.id.starts_with(|c: char| c.is_ascii_alphanumeric())
            || !entry
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            bail!("invalid gallery entry id '{}'", entry.id);
        }
        if !ids.insert(&entry.id) {
            bail!("duplicate gallery entry id '{}'", entry.id);
        }
    }

    entries.sort_by(|left, right| {
        left.order
            .cmp(&right.order)
            .then_with(|| left.category.cmp(&right.category))
            .then_with(|| left.name.cmp(&right.name))
    });

    Ok(entries)
}

fn write_manifest(
    path: &Path,
    entries: &[ManifestEntry],
    bundles: &BTreeMap<&str, String>,
) -> Result<()> {
    let root = path
        .parent()
        .context("Gallery manifest needs a parent directory")?;
    let mut grouped: BTreeMap<String, Vec<&ManifestEntry>> = BTreeMap::new();
    for entry in entries {
        grouped
            .entry(entry.category.clone())
            .or_default()
            .push(entry);
    }

    let categories: Vec<ManifestCategory> = grouped
        .into_iter()
        .map(|(category, mut items)| {
            items.sort_by(|left, right| {
                left.order
                    .cmp(&right.order)
                    .then_with(|| left.name.cmp(&right.name))
            });
            ManifestCategory {
                category,
                items: items
                    .into_iter()
                    .map(|entry| ManifestItem {
                        id: entry.id.clone(),
                        bundle: bundles.get(entry.id.as_str()).cloned(),
                        native_command: entry.native_command.clone(),
                        preview: {
                            let file = format!("previews/{}.webp", entry.id);
                            root.join(&file).is_file().then_some(file)
                        },
                        name: entry.name.clone(),
                        kind: entry.kind.as_str().to_string(),
                        description: entry.description.clone(),
                        instructions: entry.instructions.clone(),
                        source_path: entry.source_path.clone(),
                        source_url: entry.source_url.clone(),
                        url: entry.url.clone(),
                        web_supported: entry.web_supported,
                        note: entry.note.clone(),
                    })
                    .collect(),
            }
        })
        .collect();

    let json = serde_json::to_string_pretty(&categories).context("failed to serialize manifest")?;
    fs::write(path, json).with_context(|| format!("failed to write {}", path.display()))
}

fn root_example_targets(root_package: &Package) -> Result<Vec<&Target>> {
    let targets: Vec<&Target> = root_package
        .targets
        .iter()
        .filter(|target| target.kind.iter().any(|kind| kind == &TargetKind::Example))
        .collect();

    if targets.is_empty() {
        bail!("no root example targets were discovered");
    }

    Ok(targets)
}

fn prepare_dist(dist_root: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dist_root)
        .with_context(|| format!("failed to create {}", dist_root.display()))?;
    Ok(dist_root.to_path_buf())
}

fn prepare_clean_dir(dir: &Path) -> Result<PathBuf> {
    if dir.exists() {
        fs::remove_dir_all(dir).with_context(|| format!("failed to clear {}", dir.display()))?;
    }
    fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
    Ok(dir.to_path_buf())
}

fn sync_shared_assets(
    workspace_root: &Path,
    config: &WorkspaceGalleryConfig,
    dist_root: &Path,
) -> Result<()> {
    let source = workspace_root.join(&config.shared_assets_dir);
    let destination = dist_root.join("assets");
    replace_dir(&source, &destination)
}

/// Local checkouts may have large native-only downloads (e.g. Bistro).
/// Match the public asset list verified by scripts/check-gallery.mjs.
fn copy_release_assets(source: &Path, destination: &Path) -> Result<()> {
    let tracked = Command::new("git")
        .current_dir(source)
        .args(["ls-files", "-z", "--", "."])
        .output()
        .context("Git is required to identify releasable Gallery assets")?;
    if !tracked.status.success() {
        bail!(
            "A full Gallery release requires a Git checkout. Cannot list tracked assets: {}",
            String::from_utf8_lossy(&tracked.stderr)
        );
    }
    let paths =
        std::str::from_utf8(&tracked.stdout).context("Gallery assets must have UTF-8 names")?;
    if paths.is_empty() {
        bail!("No tracked Gallery assets found. Build the release from a Git checkout.");
    }
    for name in paths.split_terminator('\0') {
        let path = package_resource_path(source, name)?;
        copy_file(&path, &destination.join(name))?;
    }
    Ok(())
}

fn stage_gallery_frontend(
    workspace_root: &Path,
    config: &WorkspaceGalleryConfig,
    gallery_root: &Path,
) -> Result<()> {
    let frontend_dir = workspace_root.join(&config.frontend_dir);
    replace_dir(&frontend_dir, gallery_root)
}

/// Compile the example files as ordinary Rust modules so paths, auxiliary
/// modules and include_str! keep working. Only this final rustc invocation
/// suppresses the individual wasm-bindgen start attributes.
fn build_player(
    workspace_root: &Path,
    target_dir: &Path,
    profile: Profile,
    features: Option<&str>,
    group: &str,
    members: &[&ExampleSpec],
    wasm_root: &Path,
    optimize: bool,
) -> Result<String> {
    let registry_dir = prepare_dist(&target_dir.join("gallery-registries"))?;
    let registry_path = registry_dir.join(format!("{group}.rs"));
    let mut registry = String::new();
    let mut arms = String::new();
    let mut enabled = BTreeSet::new();
    enabled.extend(features);
    for (index, spec) in members.iter().enumerate() {
        let path = workspace_root.join(&spec.source_path);
        let path = path.to_str().context("non-UTF-8 example path")?;
        writeln!(registry, "#[path = {path:?}] mod scene_{index};")?;
        writeln!(arms, "{:?} => Some(scene_{index}::wasm_main),", spec.id)?;
        enabled.extend(spec.features.iter().map(String::as_str));
    }
    writeln!(
        registry,
        "fn lookup(id: &str) -> Option<fn()> {{ match id {{ {arms} _ => None }} }}"
    )?;
    if fs::read_to_string(&registry_path).ok().as_ref() != Some(&registry) {
        fs::write(&registry_path, registry)?;
    }

    let mut cargo = Command::new("cargo");
    cargo
        .current_dir(workspace_root)
        .env("MYTH_ASSET_PATH", "assets/")
        .env("MYTH_GALLERY_REGISTRY", &registry_path)
        .args([
            "rustc",
            "--package",
            "myth-engine",
            "--target",
            "wasm32-unknown-unknown",
            "--example",
            "gallery_player",
        ])
        .args(profile.cargo_args());
    if !enabled.is_empty() {
        cargo.args([
            "--features",
            &enabled.into_iter().collect::<Vec<_>>().join(","),
        ]);
    }
    cargo.args(["--", "--cfg", "myth_gallery_player"]);
    run_command(
        &mut cargo,
        &format!(
            "building Gallery player {group} ({} examples)",
            members.len()
        ),
    )?;

    let wasm_path = target_dir
        .join("wasm32-unknown-unknown")
        .join(profile.dir_name())
        .join("examples/gallery_player.wasm");

    // wasm-bindgen snippet names are local ordinals. Keep a complete output
    // tree per player and fingerprint its JS, snippets and WASM together.
    let output_dir = prepare_clean_dir(&wasm_root.join(format!(".building-{group}")))?;
    wasm_bindgen(&wasm_path, &output_dir, profile, "player")?;
    copy_file(
        &workspace_root.join("crates/myth_render/assets/ltc/LICENSE.txt"),
        &output_dir.join("LTC-LICENSE.txt"),
    )?;
    optimize_wasm(profile, &output_dir, "player", optimize)?;
    validate_generated_snippet_references(&output_dir, &output_dir.join("player.js"))?;
    if !output_dir.join("player_bg.wasm").is_file() {
        bail!("missing WebAssembly module for Gallery player {group}");
    }
    let directory = format!("{group}-{}", fingerprint(&output_dir)?);
    fs::rename(&output_dir, wasm_root.join(&directory))?;
    Ok(directory)
}

fn fingerprint(directory: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    for entry in WalkDir::new(directory).sort_by_file_name() {
        let entry = entry?;
        if entry.file_type().is_file() {
            let path = normalize_path(entry.path().strip_prefix(directory)?);
            let bytes = fs::read(entry.path())?;
            digest.update((path.len() as u64).to_le_bytes());
            digest.update(path.as_bytes());
            digest.update((bytes.len() as u64).to_le_bytes());
            digest.update(bytes);
        }
    }
    Ok(format!("{:x}", digest.finalize())[..12].to_owned())
}

fn validate_generated_snippet_references(output_dir: &Path, module_path: &Path) -> Result<()> {
    let source = fs::read_to_string(module_path)
        .with_context(|| format!("failed to read {}", module_path.display()))?;
    let mut remaining = source.as_str();

    while let Some(offset) = remaining.find("./snippets/") {
        let quote = remaining.as_bytes().get(offset.wrapping_sub(1)).copied();
        let after_start = &remaining[offset..];
        let Some(quote) = quote.filter(|quote| matches!(quote, b'\'' | b'\"')) else {
            remaining = &after_start["./snippets/".len()..];
            continue;
        };
        let Some(end) = after_start
            .as_bytes()
            .iter()
            .position(|byte| *byte == quote)
        else {
            bail!(
                "unterminated snippet reference in generated module {}",
                module_path.display()
            );
        };

        let reference = &after_start[..end];
        let relative = Path::new(reference.trim_start_matches("./"));
        if relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
        {
            bail!(
                "generated module {} contains invalid snippet reference '{reference}'",
                module_path.display()
            );
        }

        let snippet_path = output_dir.join(relative);
        if !snippet_path.is_file() {
            bail!(
                "generated module {} references missing snippet {}",
                module_path.display(),
                snippet_path.display()
            );
        }

        remaining = &after_start[end + 1..];
    }

    Ok(())
}

fn build_app_spec(
    workspace_root: &Path,
    target_dir: &Path,
    profile: Profile,
    features: Option<&str>,
    spec: &AppSpec,
    dist_root: &Path,
    optimize_wasm_flag: bool,
) -> Result<()> {
    let mut cargo = app_build_command(workspace_root, profile, features, spec);
    run_command(&mut cargo, &format!("building app {}", spec.id))?;

    let wasm_path = app_wasm_path(target_dir, profile, spec);
    let app_root = dist_root.join(&spec.id);
    if let Some(shared_web_dir) = &spec.shared_web_dir {
        replace_dir(shared_web_dir, &app_root)?;
    }
    replace_dir(&spec.web_dir, &app_root)?;
    if let Some(preview) = &spec.preview {
        copy_file(preview, &app_root.join("preview.jpg"))?;
    }

    let output_dir = prepare_clean_dir(&app_root.join("pkg"))?;
    wasm_bindgen(&wasm_path, &output_dir, profile, &spec.target_name)?;
    copy_file(
        &workspace_root.join("crates/myth_render/assets/ltc/LICENSE.txt"),
        &output_dir.join("LTC-LICENSE.txt"),
    )?;
    validate_generated_snippet_references(
        &output_dir,
        &output_dir.join(format!("{}.js", spec.target_name)),
    )?;
    optimize_wasm(profile, &output_dir, &spec.target_name, optimize_wasm_flag)
}

fn app_build_command(
    workspace_root: &Path,
    profile: Profile,
    features: Option<&str>,
    spec: &AppSpec,
) -> Command {
    let mut cargo = Command::new("cargo");
    cargo
        .current_dir(workspace_root)
        .env("MYTH_ASSET_PATH", "../assets/")
        .args([
            "build",
            "--package",
            spec.package_name.as_str(),
            "--bin",
            spec.target_name.as_str(),
            "--target",
            "wasm32-unknown-unknown",
        ])
        .args(profile.cargo_args());

    let mut all_features = Vec::new();
    if let Some(feats) = features {
        all_features.push(feats.to_string());
    }
    if !spec.features.is_empty() {
        all_features.push(spec.features.join(","));
    }

    if !all_features.is_empty() {
        cargo.args(["--features", &all_features.join(",")]);
    }

    cargo
}

fn app_wasm_path(target_dir: &Path, profile: Profile, spec: &AppSpec) -> PathBuf {
    target_dir
        .join("wasm32-unknown-unknown")
        .join(profile.dir_name())
        .join(format!("{}.wasm", spec.target_name))
}

fn wasm_bindgen(wasm_path: &Path, output_dir: &Path, profile: Profile, name: &str) -> Result<()> {
    fs::create_dir_all(output_dir)
        .with_context(|| format!("failed to create {}", output_dir.display()))?;

    let mut command = Command::new("wasm-bindgen");
    command.arg(wasm_path).args([
        "--out-name",
        name,
        "--out-dir",
        output_dir.to_str().context("non-utf8 output dir")?,
        "--target",
        "web",
        "--no-typescript",
    ]);
    if profile == Profile::Release {
        command.args(["--remove-name-section", "--remove-producers-section"]);
    }

    run_command(
        &mut command,
        &format!("running wasm-bindgen for {}", wasm_path.display()),
    )
}

fn optimize_wasm(
    profile: Profile,
    output_dir: &Path,
    module_name: &str,
    optimize: bool,
) -> Result<()> {
    if profile != Profile::Release || !optimize {
        return Ok(());
    }

    let input = output_dir.join(format!("{module_name}_bg.wasm"));
    if !input.exists() {
        return Ok(());
    }

    let status = Command::new("wasm-opt")
        .args(["-Os", "-o"])
        .arg(&input)
        .arg(&input)
        .status();

    match status {
        Ok(result) if result.success() => Ok(()),
        Ok(_) => bail!("wasm-opt failed for {}", input.display()),
        Err(_) => Ok(()),
    }
}

fn replace_dir(source: &Path, destination: &Path) -> Result<()> {
    if !destination.exists() {
        fs::create_dir_all(destination)
            .with_context(|| format!("failed to create {}", destination.display()))?;
    }

    for entry in WalkDir::new(source) {
        let entry = entry?;
        let path = entry.path();
        let relative = path.strip_prefix(source)?;
        let target = destination.join(relative);

        if entry.file_type().is_dir() {
            fs::create_dir_all(&target)
                .with_context(|| format!("failed to create {}", target.display()))?;
            continue;
        }

        copy_file(path, &target)?;
    }

    Ok(())
}

fn copy_file(source: &Path, destination: &Path) -> Result<()> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    fs::copy(source, destination).with_context(|| {
        format!(
            "failed to copy {} -> {}",
            source.display(),
            destination.display()
        )
    })?;
    Ok(())
}

fn source_url(repository: &str, source_path: &str) -> String {
    let repo = repository.trim_end_matches(".git");
    let source_path = source_path.replace('\\', "/");
    if repo.contains("github.com") {
        format!("{repo}/blob/main/{source_path}")
    } else {
        format!("{repo}/{source_path}")
    }
}

fn normalize_path(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn run_command(command: &mut Command, context_message: &str) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("failed while {context_message}"))?;
    if !status.success() {
        bail!("command failed while {context_message}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn demo_app_discovery_skips_packages_without_gallery_metadata() {
        let root = workspace_root().unwrap();
        let mut metadata = metadata(&root).unwrap();
        let config = WorkspaceGalleryConfig::from_metadata(&metadata).unwrap();
        let repo_url = repository_url(&metadata).unwrap();
        let editor_index = metadata
            .packages
            .iter()
            .position(|package| package.name == "myth_editor")
            .unwrap();

        for package_metadata in [
            json!(null),
            json!({}),
            json!({ "other_tool": {} }),
            json!({ "gallery": null }),
        ] {
            metadata.packages[editor_index].metadata = package_metadata;
            let apps = collect_demo_apps(&root, &metadata, &config, &repo_url).unwrap();
            assert!(apps.iter().any(|app| app.id == "showcase"));
            assert!(apps.iter().any(|app| app.id == "gltf_viewer"));
            assert!(apps.iter().all(|app| {
                !matches!(
                    app.package_name.as_str(),
                    "myth_editor" | "myth_preview" | "myth_editor_gpu_lights"
                )
            }));
        }

        // Invalid gallery metadata must still report the offending package.
        metadata.packages[editor_index].metadata = json!({ "gallery": { "name": "Incomplete" } });
        let error = collect_demo_apps(&root, &metadata, &config, &repo_url).unwrap_err();
        assert!(error.to_string().contains("myth_editor"));
    }

    fn collection_fixture() -> (PathBuf, Vec<AppSpec>) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let manifest_dir = root.join("demo_apps/showcase");
        let document: PackageMetadataDoc = serde_json::from_value(json!({
            "gallery": {
                "shared_web_dir": "web",
                "apps": [
                    {
                        "id": "showcase", "bin": "showcase",
                        "web_dir": "scenes/portrait/web",
                        "name": "Portrait", "category": "Showcase Apps",
                        "description": "Existing portrait"
                    },
                    {
                        "id": "myth_orrery", "bin": "myth_orrery",
                        "web_dir": "scenes/myth_orrery/web",
                        "preview": "scenes/myth_orrery/preview.jpg",
                        "name": "Myth Orrery", "category": "Showcase Apps",
                        "description": "Kinetic sculpture"
                    },
                    {
                        "id": "memory_grove", "bin": "memory_grove",
                        "web_dir": "scenes/memory_grove/web",
                        "name": "Memory Grove", "category": "Showcase Apps",
                        "description": "Gaussian canopy", "features": ["3dgs"]
                    }
                ]
            }
        }))
        .unwrap();
        let Some(PackageGalleryMetadata::Collection {
            apps,
            shared_web_dir,
        }) = document.gallery
        else {
            panic!("collection metadata was not recognized");
        };
        let targets: Vec<Target> = apps
            .iter()
            .map(|app| {
                let scene = if app.id == "showcase" {
                    "portrait"
                } else {
                    &app.id
                };
                serde_json::from_value(json!({
                    "name": app.bin,
                    "kind": ["bin"],
                    "src_path": manifest_dir.join("scenes").join(scene).join("main.rs"),
                    "required-features": if app.id == "memory_grove" {
                        vec!["3dgs", "leaf-data"]
                    } else {
                        vec![]
                    }
                }))
                .unwrap()
            })
            .collect();
        let specs = apps
            .into_iter()
            .map(|app| {
                resolve_app_spec(
                    &root,
                    "https://github.com/test/myth.git",
                    "showcase",
                    &manifest_dir,
                    &targets,
                    app,
                    shared_web_dir.as_deref(),
                )
                .unwrap()
            })
            .collect();
        (root, specs)
    }

    #[test]
    fn collection_preserves_scene_urls_sources_and_feature_isolation() {
        let (root, specs) = collection_fixture();
        let portrait = &specs[0];
        assert_eq!(portrait.id, "showcase");
        assert_eq!(portrait.url, "./showcase/index.html");
        assert_eq!(
            portrait.source_path,
            "demo_apps/showcase/scenes/portrait/main.rs"
        );
        let orrery = &specs[1];
        assert_eq!(orrery.package_name, "showcase");
        assert_eq!(orrery.target_name, "myth_orrery");
        assert_eq!(orrery.url, "./myth_orrery/index.html");
        assert_eq!(
            orrery.source_url.as_deref(),
            Some(
                "https://github.com/test/myth/blob/main/demo_apps/showcase/scenes/myth_orrery/main.rs"
            )
        );
        assert_eq!(
            orrery.web_dir,
            root.join("demo_apps/showcase/scenes/myth_orrery/web")
        );
        assert_eq!(
            orrery.shared_web_dir,
            Some(root.join("demo_apps/showcase/web"))
        );
        assert_eq!(
            orrery.preview,
            Some(root.join("demo_apps/showcase/scenes/myth_orrery/preview.jpg"))
        );
        assert!(portrait.features.is_empty());
        assert!(orrery.features.is_empty());
        assert_eq!(specs[2].features, ["3dgs", "leaf-data"]);
        let entries = build_manifest_entries(&[], &specs).unwrap();
        assert_eq!(entries.len(), 3);
        assert!(entries.iter().any(|entry| {
            entry.id == "memory_grove" && entry.url.as_deref() == Some("./memory_grove/index.html")
        }));
    }

    #[test]
    fn exact_app_id_wins_over_collection_package_name() {
        let (_, specs) = collection_fixture();
        let mut selected = specs.clone();
        select_apps(&mut selected, "showcase").unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].target_name, "showcase");
        let mut selected = specs.clone();
        select_apps(&mut selected, "memory_grove").unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].target_name, "memory_grove");
        let mut selected = specs;
        for spec in &mut selected {
            spec.package_name = "collection".to_string();
        }
        select_apps(&mut selected, "collection").unwrap();
        assert_eq!(selected.len(), 3);
        assert!(select_apps(&mut selected, "missing").is_err());
    }

    #[test]
    fn build_selects_one_bin_and_uses_its_artifact_name() {
        let (root, specs) = collection_fixture();
        let orrery = &specs[1];
        let command = app_build_command(&root, Profile::Release, None, orrery);
        let args: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            [
                "build",
                "--package",
                "showcase",
                "--bin",
                "myth_orrery",
                "--target",
                "wasm32-unknown-unknown",
                "--release"
            ]
        );
        assert_eq!(
            app_wasm_path(&root.join("build-cache"), Profile::Release, orrery),
            root.join("build-cache/wasm32-unknown-unknown/release/myth_orrery.wasm")
        );
        let command = app_build_command(&root, Profile::Debug, Some("extra"), &specs[2]);
        let args: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.windows(2)
                .any(|pair| pair == ["--bin", "memory_grove"])
        );
        assert!(
            args.windows(2)
                .any(|pair| pair == ["--features", "extra,3dgs,leaf-data"])
        );
        assert!(!args.iter().any(|arg| arg == "--release"));
    }

    fn single_app_fixture(gallery: serde_json::Value) -> Result<AppSpec> {
        let root = workspace_root()?;
        let dir = root.join("demo_apps/viewer");
        let PackageGalleryMetadata::Single(gallery) = serde_json::from_value(gallery)? else {
            bail!("expected a single app");
        };
        let target = serde_json::from_value(json!({
            "name": "viewer", "kind": ["bin"], "src_path": dir.join("src/main.rs"),
        }))?;
        resolve_app_spec(
            &root,
            "https://github.com/test/myth",
            "viewer",
            &dir,
            &[target],
            DemoAppMetadata {
                id: "viewer".into(),
                bin: "viewer".into(),
                web_dir: "web".into(),
                preview: None,
                gallery,
            },
            None,
        )
    }

    #[test]
    fn legacy_viewer_links_keep_model_queries_and_prefixed_ids() {
        let viewer = single_app_fixture(json!({
            "name": "Viewer", "category": "Apps", "description": "Model viewer",
            "showcase": [{ "id": "helmet", "name": "Helmet", "model": "assets/red helmet.glb" }]
        }))
        .unwrap();
        assert!(viewer.shared_assets);
        let entries = build_manifest_entries(&[], &[viewer]).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].id, "viewer-helmet");
        assert_eq!(
            entries[0].url.as_deref(),
            Some("./viewer/viewer.html?model=assets%2Fred%20helmet.glb")
        );
    }

    #[test]
    fn scene_commands_use_the_native_argument_and_exclude_shell_syntax() {
        let mut viewer = single_app_fixture(json!({
            "name": "Studies", "category": "Scenes", "description": "Interactive",
            "entries": [
                { "id": "preview", "name": "Preview", "params": { "scene": "lantern" } },
                { "id": "other", "name": "Other", "params": { "scene": "day&night" } }
            ]
        }))
        .unwrap();
        viewer.package_name = "studies".into();
        let entries = build_manifest_entries(&[], &[viewer]).unwrap();
        let preview = entries.iter().find(|entry| entry.id == "preview").unwrap();
        assert_eq!(
            preview.native_command.as_deref(),
            Some("cargo run --locked --release -p studies -- lantern")
        );
        let other = entries.iter().find(|entry| entry.id == "other").unwrap();
        assert!(other.native_command.is_none());
        assert!(
            other
                .url
                .as_deref()
                .unwrap()
                .ends_with("?scene=day%26night")
        );
    }

    #[test]
    fn gallery_subset_includes_all_routes_for_one_asset_free_binary() {
        let viewer = single_app_fixture(json!({
            "name": "Viewer", "category": "Apps", "description": "Shared scene viewer",
            "shared_assets": false, "instructions": "Drag", "order": 2,
            "entries": [
                { "id": "lake", "name": "Lake", "params": { "scene": "lake" } },
                { "id": "night", "name": "Night", "order": 1, "instructions": "Zoom",
                  "description": "Night view", "params": { "scene": "sky&sea", "a b": "1+#" } }
            ]
        }))
        .unwrap();
        let (_, mut apps) = collection_fixture();
        apps.push(viewer);
        let mut examples = Vec::new();
        assert!(needs_shared_assets(&examples, &apps));
        select_gallery_items(&mut examples, &mut apps, "viewer").unwrap();
        assert_eq!(apps.len(), 1);
        assert!(!needs_shared_assets(&examples, &apps));
        let entries = build_manifest_entries(&examples, &apps).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].id, "night");
        assert_eq!(entries[0].description, "Night view");
        assert_eq!(entries[0].instructions.as_deref(), Some("Zoom"));
        assert_eq!(
            entries[0].url.as_deref(),
            Some("./viewer/index.html?a%20b=1%2B%23&scene=sky%26sea")
        );
        assert_eq!(
            entries[1].url.as_deref(),
            Some("./viewer/index.html?scene=lake")
        );
        assert_eq!(entries[1].instructions.as_deref(), Some("Drag"));
        assert_eq!(entries[1].description, "Shared scene viewer");
        assert_eq!(entries[0].source_path, entries[1].source_path);
    }

    #[test]
    fn selecting_an_example_keeps_its_iframe_even_if_an_app_matches() {
        let root = workspace_root().unwrap();
        let metadata = metadata(&root).unwrap();
        let config = WorkspaceGalleryConfig::from_metadata(&metadata).unwrap();
        let repo_url = repository_url(&metadata).unwrap();
        let mut examples = collect_examples(&root, &metadata, &config, &repo_url).unwrap();
        let mut apps = collect_demo_apps(&root, &metadata, &config, &repo_url).unwrap();
        // Public routes from the workspace must fit together in the full manifest.
        build_manifest_entries(&examples, &apps).unwrap();
        let selected = examples[0].id.clone();
        apps[0].id.clone_from(&selected);
        select_gallery_items(&mut examples, &mut apps, &selected).unwrap();
        assert!(apps.is_empty());
        assert!(needs_shared_assets(&examples, &apps));
        let entries = build_manifest_entries(&examples, &apps).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].id, selected);
        assert!(matches!(entries[0].kind, GalleryItemKind::Iframe));
    }

    #[test]
    fn shared_app_entry_ids_cannot_shadow_other_apps() {
        let viewer = single_app_fixture(json!({
            "name": "Viewer", "category": "Apps", "description": "Shared scene viewer",
            "entries": [{ "id": "myth_orrery", "name": "Other", "params": { "scene": "other" } }]
        }))
        .unwrap();
        let (_, mut apps) = collection_fixture();
        apps.push(viewer);
        let err = build_manifest_entries(&[], &apps).unwrap_err();
        assert!(
            err.to_string()
                .contains("duplicate gallery entry id 'myth_orrery'")
        );
    }

    #[test]
    fn app_resources_cannot_escape_package_directory() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(package_resource_path(root, "scenes/portrait/web").is_ok());
        for invalid in ["", "../web", "scenes/../../web", "/outside"] {
            assert!(package_resource_path(root, invalid).is_err(), "{invalid}");
        }
    }
}
