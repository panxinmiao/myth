//! Project selection and creation drafts. Drawing and validation never create files.

use std::path::{Path, PathBuf};

use myth_project::ProjectSession;

use super::config::RecentProject;
use crate::demo_support::scenes::ShowcaseProject;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectTemplate {
    Empty,
    #[default]
    Basic3D,
    Showcase(ShowcaseProject),
}

impl ProjectTemplate {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Empty => "Empty",
            Self::Basic3D => "Basic 3D",
            Self::Showcase(template) => template.label(),
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Empty => {
                "A saved empty scene, ready for your own objects. Rust can be added when needed."
            }
            Self::Basic3D => {
                "A starter scene with a camera, lighting and basic objects. Rust can be added when needed."
            }
            Self::Showcase(_) => {
                "An editable showcase with scene variants and its Rust preview host. Source assets stay shared with the bundled examples."
            }
        }
    }
}

/// A complete, immutable creation intent retained through unsaved-change prompts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateProjectRequest {
    pub name: String,
    pub parent: PathBuf,
    pub create_subdirectory: bool,
    pub directory_name: String,
    pub template: ProjectTemplate,
}

impl CreateProjectRequest {
    /// Inspect the requested destination without creating or changing anything.
    pub fn destination(&self) -> Result<PathBuf, String> {
        let name = self.name.trim();
        if name.is_empty() {
            return Err("Enter a project display name.".into());
        }
        myth_project::ProjectDocument::new(name)
            .validate()
            .map_err(|error| error.to_string())?;
        if self.parent.as_os_str().is_empty() || !self.parent.is_absolute() {
            return Err("Choose an existing parent folder using an absolute path.".into());
        }
        require_directory(&self.parent)?;
        let path = if self.create_subdirectory {
            validate_directory_name(&self.directory_name)?;
            self.parent.join(&self.directory_name)
        } else {
            self.parent.clone()
        };
        match std::fs::symlink_metadata(&path) {
            Ok(_) => {
                require_directory(&path)?;
                let mut entries = std::fs::read_dir(&path).map_err(|error| error.to_string())?;
                if entries
                    .next()
                    .transpose()
                    .map_err(|error| error.to_string())?
                    .is_some()
                {
                    return Err("This destination contains files. Choose a new or empty folder, or open the existing project.".into());
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.to_string()),
        }
        Ok(path)
    }

    #[must_use]
    pub fn preview_path(&self) -> PathBuf {
        if self.create_subdirectory {
            self.parent.join(&self.directory_name)
        } else {
            self.parent.clone()
        }
    }
}

fn require_directory(path: &Path) -> Result<(), String> {
    let metadata =
        std::fs::symlink_metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let linked = metadata.file_type().is_symlink();
    #[cfg(windows)]
    let linked = {
        use std::os::windows::fs::MetadataExt;
        linked || metadata.file_attributes() & 0x400 != 0
    };
    if !metadata.is_dir() || linked {
        return Err("Choose an ordinary folder, not a file or linked folder.".into());
    }
    Ok(())
}

fn validate_directory_name(name: &str) -> Result<(), String> {
    let stem = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.as_bytes()[3].is_ascii_digit()
            && stem.as_bytes()[3] != b'0');
    if name.is_empty()
        || name.trim() != name
        || name.ends_with('.')
        || matches!(name, "." | "..")
        || reserved
        || name
            .chars()
            .any(|character| character.is_control() || "<>:\"/\\|?*".contains(character))
    {
        return Err("Use a single valid folder name, without path separators or reserved filename characters.".into());
    }
    Ok(())
}

fn suggested_directory(name: &str) -> String {
    let value: String = name
        .trim()
        .chars()
        .map(|character| {
            if character.is_control() || "<>:\"/\\|?*".contains(character) {
                '-'
            } else {
                character
            }
        })
        .collect();
    let value = value.trim_matches(['.', ' ']);
    if validate_directory_name(value).is_ok() {
        value.to_owned()
    } else {
        "My Project".into()
    }
}

#[derive(Clone, Debug)]
pub struct CreateProjectDraft {
    pub name: String,
    pub parent: String,
    pub create_subdirectory: bool,
    pub directory_name: String,
    pub template: ProjectTemplate,
    directory_edited: bool,
}

impl CreateProjectDraft {
    #[must_use]
    pub fn new(parent: &Path, template: ProjectTemplate) -> Self {
        let name = match template {
            ProjectTemplate::Showcase(template) => template.label(),
            _ => "My Project",
        };
        Self {
            name: name.into(),
            parent: parent.display().to_string(),
            create_subdirectory: true,
            directory_name: suggested_directory(name),
            template,
            directory_edited: false,
        }
    }

    #[must_use]
    pub fn request(&self) -> CreateProjectRequest {
        CreateProjectRequest {
            name: self.name.trim().into(),
            parent: PathBuf::from(self.parent.trim()),
            create_subdirectory: self.create_subdirectory,
            directory_name: self.directory_name.clone(),
            template: self.template,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ManagerCommand {
    Show,
    New(ProjectTemplate),
    Open,
    OpenRecent(PathBuf),
    RemoveRecent(PathBuf),
    ChooseParent,
    Create(CreateProjectRequest),
    CancelCreation,
    ContinueEditing,
}

#[derive(Clone, Debug)]
pub struct ProjectManagerState {
    pub open: bool,
    pub recent: Vec<RecentProject>,
    pub draft: Option<CreateProjectDraft>,
    pub notice: Option<String>,
}

impl Default for ProjectManagerState {
    fn default() -> Self {
        Self {
            open: false,
            recent: Vec::new(),
            draft: None,
            notice: None,
        }
    }
}

impl ProjectManagerState {
    pub fn begin_creation(&mut self, parent: &Path, template: ProjectTemplate) {
        self.open = true;
        self.draft = Some(CreateProjectDraft::new(parent, template));
        self.notice = None;
    }

    pub fn cancel_creation(&mut self) {
        self.draft = None;
        self.notice = None;
    }

    pub fn installed(&mut self) {
        self.open = false;
        self.cancel_creation();
    }
}

/// A welcome / project window that leaves the editor and its pending state intact.
pub fn draw_manager(
    ctx: &egui::Context,
    state: &mut ProjectManagerState,
    current_project: Option<&ProjectSession>,
    enabled: bool,
) -> Option<ManagerCommand> {
    if !state.open {
        return None;
    }
    let mut open = state.open;
    let mut command = None;
    let maximum = ctx.content_rect().size() * 0.92;
    let initial = egui::vec2(720.0, 520.0).min(maximum);
    egui::Window::new("Projects")
        .id(egui::Id::new("project_manager"))
        .open(&mut open)
        .default_size(initial)
        .default_pos(ctx.content_rect().center() - initial * 0.5)
        .min_size(egui::vec2(280.0, 280.0).min(maximum))
        .max_size(maximum)
        .constrain_to(ctx.content_rect().shrink(4.0))
        .collapsible(false)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().id_salt("project_manager_content")
                .auto_shrink([false, false]).show(ui, |ui| {
            ui.add_enabled_ui(enabled, |ui| {
                if let Some(draft) = &mut state.draft {
                    command = draw_creation(ui, draft);
                } else {
                    ui.heading("Myth Editor");
                    ui.label("Create a project or return to a recent workspace.");
                    ui.add_space(12.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("New project...").clicked() { command = Some(ManagerCommand::New(ProjectTemplate::Basic3D)); }
                        if ui.button("Open project folder...").clicked() { command = Some(ManagerCommand::Open); }
                        let label = if current_project.is_some() { "Return to current project" } else { "Continue with standalone scene" };
                        if ui.button(label).clicked() { command = Some(ManagerCommand::ContinueEditing); }
                    });
                    if let Some(project) = current_project {
                        ui.add_space(8.0);
                        let name = format!("Current project: {}", project.document().name);
                        ui.add(egui::Label::new(egui::RichText::new(&name).strong()).truncate()).on_hover_text(&name);
                        let path = project.root().display().to_string();
                        ui.add(egui::Label::new(egui::RichText::new(&path).weak()).truncate()).on_hover_text(&path);
                    }
                    ui.add_space(14.0);
                    ui.separator();
                    ui.heading("Recent projects");
                    if state.recent.is_empty() { ui.weak("Projects you create or open will appear here."); }
                    ui.vertical(|ui| {
                        for recent in &state.recent {
                            ui.push_id(&recent.path, |ui| {
                                ui.horizontal(|ui| {
                                    let available = recent.path.exists();
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("Remove from list").on_hover_text("Only forget this recent entry. Project files remain on disk.").clicked() {
                                        command = Some(ManagerCommand::RemoveRecent(recent.path.clone()));
                                    }
                                    let width = ui.available_width().max(1.0);
                                    let response = ui.add_enabled_ui(available, |ui| {
                                        ui.add_sized([width, 25.0], egui::Button::new(&recent.name).truncate())
                                    }).inner.on_hover_text(&recent.name);
                                    if response.clicked() { command = Some(ManagerCommand::OpenRecent(recent.path.clone())); }
                                    });
                                });
                                let path = recent.path.display().to_string();
                                ui.add(egui::Label::new(egui::RichText::new(&path).weak()).truncate()).on_hover_text(&path);
                                if !recent.path.exists() { ui.weak("Missing or unavailable"); }
                                ui.add_space(9.0);
                            });
                        }
                    });
                }
                if let Some(notice) = &state.notice { ui.separator(); ui.colored_label(egui::Color32::from_rgb(230, 164, 91), notice); }
            });
            if !enabled { ui.spinner(); ui.weak("Finish the current operation or dialog to continue."); }
            });
        });
    if !open && enabled {
        state.cancel_creation();
        state.open = false;
    }
    command
}

fn draw_creation(ui: &mut egui::Ui, draft: &mut CreateProjectDraft) -> Option<ManagerCommand> {
    let mut command = None;
    ui.heading("New project");
    ui.label(
        "Choose a name and location. The editor creates the project folder and initial scene.",
    );
    ui.add_space(12.0);
    let stacked = ui.available_width() < 560.0;
    let width = if stacked {
        ui.available_width()
    } else {
        (ui.available_width() - 125.0).max(80.0)
    };
    if stacked {
        command = draw_creation_fields(ui, draft, width, true);
    } else {
        egui::Grid::new("project_creation_fields")
            .num_columns(2)
            .spacing([14.0, 10.0])
            .show(ui, |ui| {
                command = draw_creation_fields(ui, draft, width, false);
            });
    }
    ui.add_space(10.0);
    ui.label(draft.template.description());
    ui.weak("The project display name can differ from its folder name.");
    let request = draft.request();
    ui.add_space(10.0);
    ui.strong("Final project path");
    let final_path = request.preview_path().display().to_string();
    ui.add(egui::Label::new(egui::RichText::new(&final_path).monospace()).truncate())
        .on_hover_text(&final_path);
    let destination = request.destination();
    if let Err(error) = &destination {
        ui.colored_label(egui::Color32::from_rgb(230, 164, 91), error);
    }
    ui.add_space(14.0);
    ui.horizontal(|ui| {
        if ui
            .add_enabled(destination.is_ok(), egui::Button::new("Create project"))
            .clicked()
        {
            command = Some(ManagerCommand::Create(request));
        }
        if ui.button("Cancel").clicked() {
            command = Some(ManagerCommand::CancelCreation);
        }
    });
    command
}

fn draw_creation_fields(
    ui: &mut egui::Ui,
    draft: &mut CreateProjectDraft,
    width: f32,
    stacked: bool,
) -> Option<ManagerCommand> {
    let mut command = None;
    ui.label("Project name");
    if ui
        .add(egui::TextEdit::singleline(&mut draft.name).desired_width(width))
        .changed()
        && !draft.directory_edited
    {
        draft.directory_name = suggested_directory(&draft.name);
    }
    if !stacked {
        ui.end_row();
    }
    ui.label("Parent folder");
    ui.allocate_ui_with_layout(
        egui::vec2(width, 25.0),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            if ui.button("Browse...").clicked() {
                command = Some(ManagerCommand::ChooseParent);
            }
            ui.add(
                egui::TextEdit::singleline(&mut draft.parent)
                    .desired_width(ui.available_width().max(1.0)),
            );
        },
    );
    if !stacked {
        ui.end_row();
    }
    ui.label("Location");
    ui.checkbox(&mut draft.create_subdirectory, "Create a subfolder");
    if !stacked {
        ui.end_row();
    }
    if draft.create_subdirectory {
        ui.label("Folder name");
        if ui
            .add(egui::TextEdit::singleline(&mut draft.directory_name).desired_width(width))
            .changed()
        {
            draft.directory_edited = true;
        }
        if !stacked {
            ui.end_row();
        }
    }
    ui.label("Template");
    egui::ComboBox::from_id_salt("new_project_template")
        .selected_text(draft.template.label())
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut draft.template, ProjectTemplate::Empty, "Empty");
            ui.selectable_value(&mut draft.template, ProjectTemplate::Basic3D, "Basic 3D");
            ui.separator();
            for template in ShowcaseProject::ALL {
                ui.selectable_value(
                    &mut draft.template,
                    ProjectTemplate::Showcase(template),
                    format!("Showcase / {}", template.label()),
                );
            }
        });
    if !stacked {
        ui.end_row();
    }
    command
}
