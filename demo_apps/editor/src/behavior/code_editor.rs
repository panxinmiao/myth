//! Source authoring controls. Scene instances and Rust source files have separate
//! lifetimes: this window never edits a scene or silently writes source changes.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use myth_project::ProjectSession;
use myth_scene_io::BehaviorOwnerPolicy;

use crate::behavior::sources::NewBehaviorSpec;

#[derive(Clone, Debug)]
pub enum BehaviorCodeCommand {
    New,
    Create,
    ViewType(String),
    ProjectCode,
    Reload,
    OpenExternally,
    Build,
    Configure,
}

#[derive(Clone, Debug)]
pub struct SourceView {
    pub path: PathBuf,
    pub title: String,
    pub text: Arc<str>,
    pub note: Option<String>,
    pub unavailable: Option<String>,
}

#[derive(Clone, Debug)]
pub struct BehaviorCodeUiState {
    pub creator_open: bool,
    pub viewer_open: bool,
    pub spec: NewBehaviorSpec,
    pub source: Option<SourceView>,
    pub error: Option<String>,
}

impl Default for BehaviorCodeUiState {
    fn default() -> Self {
        Self {
            creator_open: false,
            viewer_open: false,
            spec: NewBehaviorSpec {
                module: "my_behavior".into(),
                type_id: "project.my_behavior".into(),
                display_name: "My behavior".into(),
                owner: BehaviorOwnerPolicy::Node,
            },
            source: None,
            error: None,
        }
    }
}

fn display_name(module: &str) -> String {
    let mut result = module.replace('_', " ");
    if let Some(first) = result.get_mut(..1) {
        first.make_ascii_uppercase();
    }
    result
}

pub fn draw(
    ctx: &egui::Context,
    state: &mut BehaviorCodeUiState,
    has_project: bool,
    configured: bool,
    busy: bool,
) -> Vec<BehaviorCodeCommand> {
    let mut commands = Vec::new();
    let mut creator_open = state.creator_open;
    if creator_open {
        egui::Window::new("New Rust behavior")
            .open(&mut creator_open)
            .default_width(520.0)
            .show(ctx, |ui| {
                ui.label("Create a new Rust type, then build it and add instances to the scene.");
                if !has_project {
                    ui.colored_label(egui::Color32::YELLOW, "Create or open a project first (Project tab → Scenes).");
                } else if !configured {
                    ui.small("A Rust host template will be created using the SDK path in Run settings.");
                }
                ui.label("Module / file name");
                let previous = state.spec.module.clone();
                if ui.text_edit_singleline(&mut state.spec.module).changed() {
                    if state.spec.type_id == format!("project.{previous}") {
                        state.spec.type_id = format!("project.{}", state.spec.module);
                    }
                    if state.spec.display_name == display_name(&previous) {
                        state.spec.display_name = display_name(&state.spec.module);
                    }
                }
                ui.small("Example: orbit_camera → src/behaviors/orbit_camera.rs");
                ui.label("Stable type ID");
                ui.text_edit_singleline(&mut state.spec.type_id);
                ui.label("Display name");
                ui.text_edit_singleline(&mut state.spec.display_name);
                ui.horizontal(|ui| {
                    ui.label("Owner");
                    ui.selectable_value(&mut state.spec.owner, BehaviorOwnerPolicy::Node, "Node");
                    ui.selectable_value(&mut state.spec.owner, BehaviorOwnerPolicy::Scene, "Scene");
                });
                ui.small("Node templates rotate their owner; scene templates provide an independent clock to extend.");
                if let Err(error) = state.spec.validate() {
                    ui.colored_label(egui::Color32::YELLOW, error);
                }
                if let Some(error) = &state.error {
                    ui.colored_label(egui::Color32::LIGHT_RED, error);
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.add_enabled(has_project && !busy && state.spec.validate().is_ok(), egui::Button::new("Create source")).clicked() {
                        commands.push(BehaviorCodeCommand::Create);
                    }
                    if ui.button("Run settings").clicked() {
                        commands.push(BehaviorCodeCommand::Configure);
                    }
                });
                ui.small("Existing source files are preserved. Creating a type does not add a scene instance.");
            });
    }
    state.creator_open = creator_open;
    let mut viewer_open = state.viewer_open;
    if viewer_open {
        egui::Window::new("Behavior source")
            .open(&mut viewer_open)
            .default_size(egui::vec2(840.0, 600.0))
            .resizable(true)
            .show(ctx, |ui| {
                if let Some(error) = &state.error {
                    ui.colored_label(egui::Color32::LIGHT_RED, error);
                }
                if let Some(source) = &state.source {
                    ui.heading(&source.title);
                    ui.add(egui::Label::new(source.path.display().to_string()).wrap());
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Reload from disk").clicked() { commands.push(BehaviorCodeCommand::Reload); }
                        if ui.button("Open externally").clicked() { commands.push(BehaviorCodeCommand::OpenExternally); }
                        if ui.button("Copy code").clicked() { ui.ctx().copy_text(source.text.to_string()); }
                        if ui.button("Copy path").clicked() { ui.ctx().copy_text(source.path.display().to_string()); }
                        if ui.add_enabled(has_project && configured && !busy, egui::Button::new("Build / refresh behaviors")).clicked() { commands.push(BehaviorCodeCommand::Build); }
                    });
                    if let Some(note) = &source.note {
                        ui.add(egui::Label::new(note).wrap());
                    }
                    if let Some(error) = &source.unavailable {
                        ui.colored_label(egui::Color32::YELLOW, error);
                    }
                    ui.small("Read-only source view. Edit and save externally, then Build / refresh behaviors or restart Play project.");
                    ui.separator();
                    egui::ScrollArea::both().id_salt("behavior-source-code").max_height(ui.available_height().max(180.0)).show(ui, |ui| {
                        let mut code: &str = &source.text;
                        ui.add(egui::TextEdit::multiline(&mut code).code_editor().desired_width(f32::INFINITY).desired_rows(26));
                    });
                }
            });
    }
    state.viewer_open = viewer_open;
    commands
}

/// Re-check both the extension and canonical project boundary immediately before
/// each read / external open; source files may have moved since catalog discovery.
pub fn checked_source(project: &ProjectSession, path: &Path) -> Result<PathBuf, String> {
    let root = project
        .root()
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let source = path.canonicalize().map_err(|error| error.to_string())?;
    if !source.starts_with(root)
        || !source.is_file()
        || !(source.extension().is_some_and(|ext| ext == "rs")
            || source.file_name().is_some_and(|name| name == "Cargo.toml"))
    {
        return Err("Behavior source must be a Rust file inside this project".into());
    }
    Ok(source)
}

pub fn read_source(
    project: &ProjectSession,
    path: &Path,
    title: String,
) -> Result<SourceView, String> {
    use std::io::Read;
    let path = checked_source(project, path)?;
    let mut bytes = Vec::new();
    std::fs::File::open(&path)
        .map_err(|error| error.to_string())?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() > 1024 * 1024 {
        return Err("Source exceeds the 1 MiB viewer limit; open it in your text editor".into());
    }
    let text = String::from_utf8(bytes).map_err(|_| "Source is not UTF-8 text".to_string())?;
    Ok(SourceView {
        path,
        title,
        text: text.into(),
        note: None,
        unavailable: None,
    })
}

/// Keep a valid source location available for external opening even when its
/// contents cannot be displayed by the bounded UTF-8 viewer.
pub fn view_source(
    project: &ProjectSession,
    path: &Path,
    title: String,
) -> Result<SourceView, String> {
    let path = checked_source(project, path)?;
    Ok(
        read_source(project, &path, title.clone()).unwrap_or_else(|error| SourceView {
            path,
            title,
            text: "".into(),
            note: None,
            unavailable: Some(format!(
                "{error}. Use Open externally to inspect this file."
            )),
        }),
    )
}

/// Use platform file associations with a single literal path argument. Never
/// interpolate project paths into a shell command or treat them as URLs.
pub fn open_externally(project: &ProjectSession, path: &Path) -> Result<(), String> {
    let path = checked_source(project, path)?;
    #[cfg(target_os = "windows")]
    let mut command = {
        use std::os::windows::process::CommandExt;
        let mut command = std::process::Command::new("explorer.exe");
        // Explorer handles ordinary Windows paths more reliably than verbatim paths.
        let text = path.to_string_lossy();
        let text = text.strip_prefix("\\\\?\\UNC\\").map_or_else(
            || text.strip_prefix("\\\\?\\").unwrap_or(&text).to_string(),
            |rest| format!("\\\\{rest}"),
        );
        command.arg(text).creation_flags(0x0800_0000);
        command
    };
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = std::process::Command::new("open");
        command.arg(path);
        command
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut command = {
        let mut command = std::process::Command::new("xdg-open");
        command.arg(path);
        command
    };
    let mut child = command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|error| format!("Could not ask the system to open the source: {error}"))?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_project::ProjectDocument;

    struct Fixture {
        root: PathBuf,
        project: ProjectSession,
    }

    impl Fixture {
        fn new() -> Self {
            let root =
                std::env::temp_dir().join(format!("myth-source-viewer-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(root.join("project/code/src")).unwrap();
            let project = ProjectSession::create(
                root.join("project/source.myth-project.json"),
                ProjectDocument::new("Source viewer"),
            )
            .unwrap();
            Self { root, project }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn viewer_reads_latest_source_without_rewriting_it() {
        let fixture = Fixture::new();
        let path = fixture.project.root().join("code/src/中文行为.rs");
        let original = "// 自定义场景行为\r\nfn update() {}\r\n";
        std::fs::write(&path, original).unwrap();
        let first = read_source(&fixture.project, &path, "Custom behavior".into()).unwrap();
        assert_eq!(&*first.text, original);
        assert_eq!(first.path, path.canonicalize().unwrap());
        std::fs::write(&path, "// externally edited\n").unwrap();
        let second = read_source(&fixture.project, &first.path, first.title).unwrap();
        assert_eq!(&*second.text, "// externally edited\n");
        assert_eq!(&*first.text, original);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), &*second.text);
    }

    #[test]
    fn viewer_rejects_outside_files_and_invalid_text_but_allows_project_manifest() {
        let fixture = Fixture::new();
        let outside = fixture.root.join("outside.rs");
        std::fs::write(&outside, "fn outside() {}").unwrap();
        assert!(checked_source(&fixture.project, &outside).is_err());
        let arbitrary = fixture.project.root().join("code/data.bin");
        std::fs::write(&arbitrary, "not source").unwrap();
        assert!(checked_source(&fixture.project, &arbitrary).is_err());
        let source = fixture.project.root().join("code/src/test.rs");
        std::fs::write(&source, [0xff, 0xfe]).unwrap();
        assert!(
            read_source(&fixture.project, &source, String::new())
                .unwrap_err()
                .contains("UTF-8")
        );
        std::fs::write(&source, vec![b' '; 1024 * 1024 + 1]).unwrap();
        assert!(
            read_source(&fixture.project, &source, String::new())
                .unwrap_err()
                .contains("1 MiB")
        );
        let unavailable = view_source(&fixture.project, &source, "Large source".into()).unwrap();
        assert!(unavailable.unavailable.unwrap().contains("Open externally"));
        assert!(unavailable.text.is_empty());
        assert_eq!(
            checked_source(&fixture.project, &unavailable.path).unwrap(),
            source.canonicalize().unwrap()
        );
        std::fs::remove_file(&source).unwrap();
        assert!(checked_source(&fixture.project, &source).is_err());
        let manifest = fixture.project.root().join("code/Cargo.toml");
        std::fs::write(&manifest, "[package]\nname = \"host\"\n").unwrap();
        assert!(read_source(&fixture.project, &manifest, "Project".into()).is_ok());
    }
}
