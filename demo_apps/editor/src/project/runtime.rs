//! Cargo builds and native preview processes owned by this editor session.
//! Opening a project does not run Cargo or executable project code.
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc::{Receiver, SyncSender, sync_channel},
};
use std::time::{Duration, Instant};

use myth_preview::{HostCommand, HostEvent, PreviewRequest};
use myth_project::{ProjectRustSettings, ProjectSession};
use myth_scene_io::{BehaviorCatalog, SceneDocument};

type Result<T> = std::result::Result<T, String>;
const LOG_LIMIT: usize = 200;
const CATALOG_LIMIT: u64 = 1024 * 1024;
const OUTPUT_LINE_LIMIT: u64 = 131_073;
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
const BUILD_DROP_TIMEOUT: Duration = Duration::from_millis(500);
const PREVIEW_SDK_DIRECTORY: &str = "demo_apps/editor/crates/preview";

#[derive(Clone, Copy, Debug)]
pub enum RuntimeCommand {
    Configure,
    NewBehavior,
    ViewProjectCode,
    Initialize,
    ApplyConfiguration,
    Build,
    Play,
    Stop,
    Pause,
    Resume,
    Step,
}

#[derive(Clone, Debug)]
// These are independent UI projections of configuration, process state, and
// window visibility; the process owner retains the actual lifecycle state.
#[allow(clippy::struct_excessive_bools)]
pub struct RuntimeUiState {
    pub configured: bool,
    pub building: bool,
    pub running: bool,
    pub paused: bool,
    pub settings_open: bool,
    pub manifest: String,
    pub package: String,
    pub bin: String,
    pub sdk_root: String,
    pub status: String,
    pub logs: Arc<VecDeque<String>>,
}

impl Default for RuntimeUiState {
    fn default() -> Self {
        Self {
            configured: false,
            building: false,
            running: false,
            paused: false,
            settings_open: false,
            manifest: "code/Cargo.toml".into(),
            package: "myth_project_host".into(),
            bin: "myth_project_host".into(),
            sdk_root: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .display()
                .to_string(),
            status: "Project host not configured".into(),
            logs: Arc::new(VecDeque::new()),
        }
    }
}

impl RuntimeUiState {
    pub fn configuration(&self) -> Result<ProjectRustSettings> {
        let settings = ProjectRustSettings {
            manifest: self.manifest.trim().into(),
            package: self.package.trim().into(),
            bin: self.bin.trim().into(),
        };
        settings.validate().map_err(|error| error.to_string())?;
        Ok(settings)
    }

    pub fn set_configuration(&mut self, settings: Option<&ProjectRustSettings>) {
        self.configured = settings.is_some();
        if let Some(settings) = settings {
            self.manifest = settings.manifest.to_string_lossy().into_owned();
            self.package.clone_from(&settings.package);
            self.bin.clone_from(&settings.bin);
            self.status = "Project host configured; Build to discover behaviors".into();
        } else {
            let defaults = Self::default();
            self.manifest = defaults.manifest;
            self.package = defaults.package;
            self.bin = defaults.bin;
            self.status = defaults.status;
        }
        self.logs = Arc::new(VecDeque::new());
    }

    pub fn log(&mut self, mut line: String) {
        let logs = Arc::make_mut(&mut self.logs);
        if logs.len() == LOG_LIMIT {
            logs.pop_front();
        }
        if let Some((end, _)) = line.char_indices().nth(8000) {
            line.truncate(end);
        }
        logs.push_back(line);
    }
}

enum BuildEvent {
    Log(String),
    Complete(Result<BuildOutput>),
}
pub struct BuildOutput {
    pub executable: PathBuf,
    pub working_directory: PathBuf,
    pub catalog: BehaviorCatalog,
    pub snapshot: Option<Snapshot>,
}

struct BuildJob {
    receiver: Receiver<BuildEvent>,
    cancelled: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for BuildJob {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        // Close the receiver before joining: a completed worker may be waiting
        // to deliver its result behind a full queue when the editor exits.
        let (_, empty) = sync_channel(1);
        drop(std::mem::replace(&mut self.receiver, empty));
        if let Some(worker) = self.worker.take() {
            // Snapshot I/O and inherited child pipes may outlive cancellation.
            // They retain their own resources; never block the UI indefinitely.
            let _ = finish_worker(worker, None, Instant::now() + BUILD_DROP_TIMEOUT);
        }
    }
}

/// An inherited output pipe can remain open after the direct child exits. A
/// reader that does not finish is detached and cannot hold up Stop or app exit.
fn finish_worker<T>(
    worker: std::thread::JoinHandle<T>,
    cancelled: Option<&AtomicBool>,
    deadline: Instant,
) -> Result<T> {
    while !worker.is_finished() {
        if cancelled.is_some_and(|value| value.load(Ordering::Acquire)) {
            return Err("Cancelled".into());
        }
        if Instant::now() >= deadline {
            return Err("Timed out waiting for project output pipes to close".into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    worker.join().map_err(|_| "Project worker failed".into())
}

pub struct Snapshot {
    directory: PathBuf,
    pub request: PathBuf,
}

impl Snapshot {
    pub fn create(
        root: &Path,
        document: &SceneDocument,
        mut request: PreviewRequest,
    ) -> Result<Self> {
        let directory = root
            .join(".myth-editor")
            .join("preview")
            .join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let directory = ordinary_absolute(&directory)?;
        let snapshot = Self {
            request: directory.join("request.json"),
            directory,
        };
        request.scene = snapshot.directory.join("scene.mythscene");
        request.validate().map_err(|error| error.to_string())?;
        document
            .save_to_file(&request.scene)
            .map_err(|error| error.to_string())?;
        std::fs::write(
            &snapshot.request,
            serde_json::to_vec_pretty(&request).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        Ok(snapshot)
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        // Delete only the unique, directly owned snapshot directory. If it has
        // been replaced with a link, leave it for explicit user cleanup.
        if self
            .directory
            .file_name()
            .and_then(|name| name.to_str())
            .is_none_or(|name| uuid::Uuid::parse_str(name).is_err())
        {
            return;
        }
        let Some(parent) = self.directory.parent() else {
            return;
        };
        if parent.file_name().is_none_or(|name| name != "preview") {
            return;
        }
        if std::fs::symlink_metadata(&self.directory)
            .is_ok_and(|meta| !meta.file_type().is_symlink())
            && ordinary_absolute(&self.directory).ok().as_ref() == Some(&self.directory)
        {
            let _ = std::fs::remove_dir_all(&self.directory);
        }
    }
}

struct RunningHost {
    child: Child,
    input: SyncSender<HostCommand>,
    output: Receiver<String>,
    _snapshot: Snapshot,
    stopping: Option<Instant>,
    exited: Option<(String, Instant)>,
}

#[derive(Default)]
pub struct ProjectRuntime {
    build: Option<BuildJob>,
    host: Option<RunningHost>,
    executable: Option<PathBuf>,
}

impl ProjectRuntime {
    #[must_use]
    pub fn executable(&self) -> Option<&Path> {
        self.executable.as_deref()
    }
    #[must_use]
    pub fn active(&self) -> bool {
        self.build.is_some() || self.host.is_some()
    }

    pub fn build(
        &mut self,
        project: &ProjectSession,
        snapshot: Option<(SceneDocument, PreviewRequest)>,
        ui: &mut RuntimeUiState,
    ) -> Result<()> {
        if self.build.is_some() {
            return Err("A project build is already running".into());
        }
        let settings = project
            .document()
            .rust
            .clone()
            .ok_or("Configure the project's Rust host first")?;
        settings.validate().map_err(|error| error.to_string())?;
        let root = project.root().to_path_buf();
        let manifest = ordinary_absolute(&root.join(&settings.manifest))?;
        if !manifest.starts_with(ordinary_absolute(&root)?) {
            return Err("Rust manifest resolves outside the project".into());
        }
        let (sender, receiver) = sync_channel(256);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancellation = cancelled.clone();
        let worker = std::thread::spawn(move || {
            let result = check_cancelled(&cancellation).and_then(|()| {
                snapshot
                    .map(|(document, request)| Snapshot::create(&root, &document, request))
                    .transpose()
                    .and_then(|snapshot| {
                        build_project(
                            &root,
                            &manifest,
                            &settings,
                            snapshot,
                            &cancellation,
                            &sender,
                        )
                    })
            });
            let _ = sender.send(BuildEvent::Complete(result));
        });
        self.build = Some(BuildJob {
            receiver,
            cancelled,
            worker: Some(worker),
        });
        ui.building = true;
        ui.status = "Building project Rust host...".into();
        ui.log(ui.status.clone());
        Ok(())
    }

    /// Returns a freshly built catalog. A play build also starts its snapshot.
    pub fn poll(&mut self, ui: &mut RuntimeUiState) -> Option<BehaviorCatalog> {
        let mut completed = None;
        if let Some(build) = &self.build {
            for event in build.receiver.try_iter().take(256) {
                match event {
                    BuildEvent::Log(line) => ui.log(line),
                    BuildEvent::Complete(result) => completed = Some(result),
                }
            }
        }
        let mut catalog = None;
        if let Some(mut result) = completed {
            if self
                .build
                .as_ref()
                .is_some_and(|build| build.cancelled.load(Ordering::Acquire))
            {
                result = Err("Cancelled".into());
            }
            self.build = None;
            ui.building = false;
            match result {
                Ok(output) => {
                    self.executable = Some(output.executable.clone());
                    catalog = Some(output.catalog);
                    ui.status = "Build succeeded; behavior catalog refreshed".into();
                    if let Some(snapshot) = output.snapshot {
                        match self.launch(&output.executable, &output.working_directory, snapshot) {
                            Ok(()) => {
                                ui.running = true;
                                ui.paused = false;
                                ui.status = "Starting project window...".into();
                            }
                            Err(error) => ui.status = error,
                        }
                    }
                }
                Err(error) => ui.status = format!("Project build failed: {error}"),
            }
            ui.log(ui.status.clone());
        }
        let mut exited = None;
        if let Some(host) = &mut self.host {
            let mut output_closed = false;
            for _ in 0..256 {
                let line = match host.output.try_recv() {
                    Ok(line) => line,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        output_closed = true;
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                };
                if let Ok(event) = serde_json::from_str::<HostEvent>(&line) {
                    match event {
                        HostEvent::Ready {
                            protocol_version, ..
                        } if protocol_version == myth_preview::PROTOCOL_VERSION => {
                            ui.status = "Project running in separate window".into();
                        }
                        HostEvent::Ready { .. } => {
                            ui.status = "Project host protocol mismatch".into();
                            let now = Instant::now();
                            host.stopping =
                                Some(now.checked_sub(Duration::from_secs(4)).unwrap_or(now));
                        }
                        HostEvent::State { paused } => ui.paused = paused,
                        HostEvent::Diagnostic { message } => ui.log(message),
                        HostEvent::Stopped => (),
                    }
                } else {
                    ui.log(line);
                }
            }
            if host.exited.is_none()
                && host
                    .stopping
                    .is_some_and(|time| time.elapsed() > Duration::from_secs(3))
            {
                let _ = host.child.kill();
            }
            if host.exited.is_none() {
                let message = match host.child.try_wait() {
                    Ok(Some(status)) => Some(if status.success() {
                        "Project preview stopped; authoring state preserved".into()
                    } else {
                        format!("Project preview exited with {status}; see build/runtime log")
                    }),
                    Err(error) => Some(format!("Project process error: {error}")),
                    Ok(None) => None,
                };
                host.exited = message.map(|message| (message, Instant::now()));
            }
            // Process exit can precede the stdout/stderr readers' last send.
            // Drain across UI frames, bounded even if a descendant holds a pipe.
            if let Some((message, observed)) = &host.exited
                && (output_closed || observed.elapsed() >= PIPE_DRAIN_TIMEOUT)
            {
                exited = Some(message.clone());
            }
        }
        if let Some(message) = exited {
            self.host = None;
            ui.running = false;
            ui.paused = false;
            ui.status.clone_from(&message);
            ui.log(message);
        }
        catalog
    }

    fn launch(
        &mut self,
        executable: &Path,
        working_directory: &Path,
        snapshot: Snapshot,
    ) -> Result<()> {
        if self.host.is_some() {
            return Err("Stop the current project preview before launching another".into());
        }
        let mut command = Command::new(executable);
        command
            .args(["--request"])
            .arg(&snapshot.request)
            .arg("--controlled")
            .current_dir(working_directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        hide_console(&mut command);
        let mut child = command.spawn().map_err(|error| error.to_string())?;
        let input = pipe_controls(child.stdin.take().ok_or("preview stdin unavailable")?);
        let (sender, output) = sync_channel(256);
        pipe_lines(child.stdout.take().expect("piped stdout"), sender.clone());
        pipe_lines(child.stderr.take().expect("piped stderr"), sender);
        self.host = Some(RunningHost {
            child,
            input,
            output,
            _snapshot: snapshot,
            stopping: None,
            exited: None,
        });
        Ok(())
    }

    pub fn control(&mut self, command: HostCommand) -> Result<()> {
        let host = self.host.as_mut().ok_or("Project preview is not running")?;
        if command == HostCommand::Stop {
            host.stopping.get_or_insert_with(Instant::now);
        } else if host.stopping.is_some() {
            return Err("Project preview is stopping".into());
        }
        host.input
            .try_send(command)
            .map_err(|error| format!("Project control queue unavailable: {error}"))
    }

    pub fn stop(&mut self, ui: &mut RuntimeUiState) {
        if let Some(build) = &self.build {
            build.cancelled.store(true, Ordering::Release);
        }
        if self.host.is_some()
            && let Err(error) = self.control(HostCommand::Stop)
        {
            ui.log(format!(
                "Preview did not accept Stop ({error}); waiting for process shutdown."
            ));
        }
        ui.status = "Stopping project build / preview...".into();
    }
}

impl Drop for ProjectRuntime {
    fn drop(&mut self) {
        if let Some(build) = &self.build {
            build.cancelled.store(true, Ordering::Release);
        }
        if let Some(mut host) = self.host.take() {
            // A stalled behavior may stop draining stdin. Queue Stop without
            // blocking before entering the bounded process-shutdown wait.
            let _ = host.input.try_send(HostCommand::Stop);
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if host.child.try_wait().ok().flatten().is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            // This is our own preview child. Never touch other editor/app processes.
            if host.child.try_wait().ok().flatten().is_none() {
                let _ = host.child.kill();
            }
            // Reap the owned process and release its snapshot off the UI thread;
            // even an OS wait failure or slow filesystem cannot extend Drop.
            std::thread::spawn(move || reap_host(host));
        }
    }
}

fn reap_host(mut host: RunningHost) {
    let _ = host.child.wait();
}

/// Diagnose old generated manifests without rewriting project-owned code.
/// Let Cargo report unrelated manifest errors or custom dependency layouts.
fn check_preview_sdk_dependency(manifest: &Path) -> Result<()> {
    let Ok(source) = std::fs::read_to_string(manifest) else {
        return Ok(());
    };
    let Ok(document) = toml::from_str::<toml::Value>(&source) else {
        return Ok(());
    };
    let Some(dependencies) = document.get("dependencies").and_then(toml::Value::as_table)
    else {
        return Ok(());
    };
    for (name, dependency) in dependencies {
        if name != "myth_preview"
            && dependency.get("package").and_then(toml::Value::as_str) != Some("myth_preview")
        {
            continue;
        }
        let Some(path) = dependency.get("path").and_then(toml::Value::as_str) else {
            continue;
        };
        let path = manifest.parent().unwrap_or(Path::new(".")).join(path);
        if path.join("Cargo.toml").is_file() || !path.ends_with("crates/myth_preview") {
            continue;
        }
        let sdk_root = path.parent().and_then(Path::parent).unwrap_or(Path::new("."));
        let replacement = sdk_root.join(PREVIEW_SDK_DIRECTORY);
        return Err(format!(
            "The myth_preview SDK moved to {PREVIEW_SDK_DIRECTORY}. Update the {name} dependency path in {} to {} and Build again. The crate name and preview protocol are unchanged; keep your existing Rust source files. The editor has not changed your project code.",
            manifest.display(),
            replacement.display(),
        ));
    }
    Ok(())
}

fn build_project(
    root: &Path,
    manifest: &Path,
    settings: &ProjectRustSettings,
    snapshot: Option<Snapshot>,
    cancelled: &AtomicBool,
    sender: &SyncSender<BuildEvent>,
) -> Result<BuildOutput> {
    check_cancelled(cancelled)?;
    check_preview_sdk_dependency(manifest)?;
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root.join(".myth-editor/build"), PathBuf::from);
    let mut command = Command::new("cargo");
    command
        .arg("build")
        .arg("--manifest-path")
        .arg(manifest)
        .arg("--package")
        .arg(&settings.package)
        .arg("--bin")
        .arg(&settings.bin)
        .args(["--message-format=json-render-diagnostics", "-j", "1"])
        .env("CARGO_INCREMENTAL", "0")
        .env("CARGO_TARGET_DIR", target)
        .current_dir(root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_console(&mut command);
    let mut child = command
        .spawn()
        .map_err(|error| format!("Could not start Cargo: {error}"))?;
    let executable = Arc::new(Mutex::new(None));
    let readers = [
        pipe_build(
            child.stdout.take().expect("piped stdout"),
            settings.bin.clone(),
            executable.clone(),
            sender.clone(),
        ),
        pipe_build(
            child.stderr.take().expect("piped stderr"),
            settings.bin.clone(),
            executable.clone(),
            sender.clone(),
        ),
    ];
    let status = loop {
        if cancelled.load(Ordering::Acquire) {
            terminate_build(&mut child);
            return Err("Cancelled".into());
        }
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? {
            break status;
        }
        std::thread::sleep(Duration::from_millis(30));
    };
    let drain_deadline = Instant::now() + PIPE_DRAIN_TIMEOUT;
    for reader in readers {
        finish_worker(reader, Some(cancelled), drain_deadline)?;
    }
    if !status.success() {
        return Err(format!("Cargo exited with {status}"));
    }
    if cancelled.load(Ordering::Acquire) {
        return Err("Cancelled".into());
    }
    let executable = executable
        .lock()
        .map_err(|_| "Cargo artifact reader failed")?
        .take()
        .ok_or("Cargo produced no matching executable artifact")?;
    let catalog = describe(&executable, root, cancelled)?;
    Ok(BuildOutput {
        executable,
        working_directory: root.to_path_buf(),
        catalog,
        snapshot,
    })
}

fn pipe_build(
    reader: impl Read + Send + 'static,
    bin: String,
    executable: Arc<Mutex<Option<PathBuf>>>,
    sender: SyncSender<BuildEvent>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(reader);
        while let Ok(Some(line)) = read_output_chunk(&mut reader) {
            if let Ok(mut executable) = executable.lock() {
                build_line(&line, &bin, &mut executable, &sender);
            }
        }
    })
}

fn build_line(
    line: &str,
    bin: &str,
    executable: &mut Option<PathBuf>,
    sender: &SyncSender<BuildEvent>,
) {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(line) {
        if value["reason"] == "compiler-artifact" && value["target"]["name"] == bin {
            if let Some(path) = value["executable"].as_str() {
                *executable = Some(path.into());
            }
        } else if value["reason"] == "compiler-message"
            && let Some(rendered) = value["message"]["rendered"].as_str()
        {
            let _ = sender.try_send(BuildEvent::Log(rendered.into()));
        }
    } else {
        let _ = sender.try_send(BuildEvent::Log(line.into()));
    }
}

fn describe(
    executable: &Path,
    working_directory: &Path,
    cancelled: &AtomicBool,
) -> Result<BehaviorCatalog> {
    check_cancelled(cancelled)?;
    let mut command = Command::new(executable);
    command
        .arg("--describe")
        .current_dir(working_directory)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_console(&mut command);
    let mut child = command.spawn().map_err(|error| error.to_string())?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let output = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout
            .by_ref()
            .take(CATALOG_LIMIT + 1)
            .read_to_end(&mut bytes);
        (result, bytes)
    });
    let errors = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr.by_ref().take(65536).read_to_end(&mut bytes);
        bytes
    });
    let start = Instant::now();
    let status = loop {
        if cancelled.load(Ordering::Acquire) || start.elapsed() > Duration::from_secs(15) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Project catalog export cancelled or timed out".into());
        }
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? {
            break status;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let drain_deadline = (start + Duration::from_secs(15)).min(Instant::now() + PIPE_DRAIN_TIMEOUT);
    let (result, bytes) = finish_worker(output, Some(cancelled), drain_deadline)?;
    result.map_err(|error| error.to_string())?;
    let errors = finish_worker(errors, Some(cancelled), drain_deadline)?;
    if !status.success() {
        return Err(format!(
            "Project --describe failed: {}",
            String::from_utf8_lossy(&errors)
        ));
    }
    if bytes.len() as u64 > CATALOG_LIMIT {
        return Err("Project catalog exceeds 1 MiB".into());
    }
    let catalog: BehaviorCatalog = serde_json::from_slice(&bytes)
        .map_err(|error| format!("Invalid project catalog: {error}"))?;
    catalog.validate().map_err(|error| error.to_string())?;
    Ok(catalog)
}

fn pipe_lines(
    reader: impl Read + Send + 'static,
    sender: SyncSender<String>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(reader);
        while let Ok(Some(line)) = read_output_chunk(&mut reader) {
            if serde_json::from_str::<HostEvent>(&line).is_ok() {
                if sender.send(line).is_err() {
                    break;
                }
            } else {
                let _ = sender.try_send(line);
            }
        }
    })
}

fn read_output_chunk(reader: &mut impl BufRead) -> std::io::Result<Option<String>> {
    let mut bytes = Vec::new();
    let count = reader
        .take(OUTPUT_LINE_LIMIT)
        .read_until(b'\n', &mut bytes)?;
    Ok((count != 0).then(|| String::from_utf8_lossy(&bytes).trim_end().to_owned()))
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        Err("Cancelled".into())
    } else {
        Ok(())
    }
}

/// Serialize commands on a dedicated writer: neither normal controls nor Drop
/// may synchronously write to an unresponsive project's full stdin pipe.
fn pipe_controls(mut writer: impl Write + Send + 'static) -> SyncSender<HostCommand> {
    let (sender, receiver) = sync_channel(32);
    std::thread::spawn(move || {
        for command in receiver {
            if serde_json::to_writer(&mut writer, &command).is_err()
                || writeln!(writer).and_then(|()| writer.flush()).is_err()
            {
                break;
            }
        }
    });
    sender
}

fn terminate_build(child: &mut Child) {
    #[cfg(windows)]
    {
        let mut kill = Command::new("taskkill");
        kill.args(["/PID", &child.id().to_string(), "/T", "/F"]);
        hide_console(&mut kill);
        let _ = kill.stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn hide_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    #[cfg(not(windows))]
    let _ = command;
}

fn ordinary_absolute(path: &Path) -> Result<PathBuf> {
    let path = path.canonicalize().map_err(|error| error.to_string())?;
    #[cfg(windows)]
    if let Some(text) = path.to_str() {
        if let Some(rest) = text.strip_prefix("\\\\?\\UNC\\") {
            return Ok(PathBuf::from(format!("\\\\{rest}")));
        }
        if let Some(rest) = text.strip_prefix("\\\\?\\") {
            return Ok(PathBuf::from(rest));
        }
    }
    Ok(path)
}

/// Create a small, independent Cargo workspace. Existing project code is never
/// overwritten; use configuration to attach an existing preview executable.
pub fn initialize(project: &ProjectSession, sdk_root: &Path) -> Result<ProjectRustSettings> {
    initialize_template(project, sdk_root, false)
}

/// A demo project explicitly depends on showcase codecs and its renderer adapter.
/// Ordinary projects start with the standard behaviors and a small Rust example.
pub fn initialize_showcase(
    project: &ProjectSession,
    sdk_root: &Path,
) -> Result<ProjectRustSettings> {
    initialize_template(project, sdk_root, true)
}

fn initialize_template(
    project: &ProjectSession,
    sdk_root: &Path,
    showcase: bool,
) -> Result<ProjectRustSettings> {
    let sdk_root = ordinary_absolute(sdk_root)?;
    let sdk = sdk_root.join(PREVIEW_SDK_DIRECTORY);
    if !sdk.join("Cargo.toml").is_file() {
        return Err(format!("SDK root must contain {PREVIEW_SDK_DIRECTORY}/Cargo.toml"));
    }
    let showcase_root = sdk_root.join("demo_apps/showcase");
    if showcase && !showcase_root.join("Cargo.toml").is_file() {
        return Err("Showcase SDK root must contain demo_apps/showcase/Cargo.toml".into());
    }
    let directory = project.root().join("code");
    if directory.exists() {
        return Err("Project code directory already exists. Configure its Cargo.toml, or choose an empty project.".into());
    }
    let settings = ProjectRustSettings {
        manifest: "code/Cargo.toml".into(),
        package: "myth_project_host".into(),
        bin: "myth_project_host".into(),
    };
    let dependency = serde_json::to_string(&sdk.to_string_lossy().replace('\\', "/"))
        .map_err(|error| error.to_string())?;
    let showcase_dependency = if showcase {
        let path = serde_json::to_string(&showcase_root.to_string_lossy().replace('\\', "/"))
            .map_err(|error| error.to_string())?;
        format!("showcase = {{ path = {path}, features = [\"editor-support\"] }}\n")
    } else {
        String::new()
    };
    let manifest = format!(
        "[package]\nname = \"myth_project_host\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[workspace]\n\n[dependencies]\nmyth_preview = {{ path = {dependency} }}\n{showcase_dependency}serde_json = \"1.0\"\n\n[profile.dev]\ndebug = 0\n"
    );
    std::fs::create_dir(&directory).map_err(|error| error.to_string())?;
    std::fs::create_dir(directory.join("src")).map_err(|error| error.to_string())?;
    std::fs::write(directory.join("Cargo.toml"), manifest).map_err(|error| error.to_string())?;
    let main = "mod behaviors;\n\nfn main() -> myth_preview::Result<()> {\n    behaviors::run(behaviors::registries()?)\n}\n";
    std::fs::write(directory.join("src/main.rs"), main).map_err(|error| error.to_string())?;
    std::fs::write(
        directory.join("src/behaviors.rs"),
        if showcase {
            include_str!("../demo_support/templates/showcase_behaviors.rs")
        } else {
            include_str!("templates/project_behaviors.rs")
        },
    )
    .map_err(|error| error.to_string())?;
    // Seed known SDK dependency resolutions, while Cargo adds this project entry.
    if sdk_root.join("Cargo.lock").is_file() {
        std::fs::copy(sdk_root.join("Cargo.lock"), directory.join("Cargo.lock"))
            .map_err(|error| error.to_string())?;
    }
    Ok(settings)
}

pub fn draw_settings(
    ctx: &egui::Context,
    ui_state: &mut RuntimeUiState,
    has_project: bool,
) -> Vec<RuntimeCommand> {
    let mut commands = Vec::new();
    let mut open = ui_state.settings_open;
    egui::Window::new("Project Rust host").open(&mut open).default_width(560.0).show(ctx, |ui| {
        ui.label("Rust code runs in a separate project window. The editor stays open.");
        ui.horizontal_wrapped(|ui| {
            if ui.button("New Rust behavior...").clicked() { commands.push(RuntimeCommand::NewBehavior); }
            if ui.add_enabled(has_project && ui_state.configured, egui::Button::new("Project code")).clicked() { commands.push(RuntimeCommand::ViewProjectCode); }
        });
        ui.add_enabled_ui(has_project && !ui_state.building && !ui_state.running, |ui| {
            ui.label("Myth SDK root (for creating project code)");
            ui.text_edit_singleline(&mut ui_state.sdk_root);
            if ui.button("Create Rust project template").clicked() { commands.push(RuntimeCommand::Initialize); }
            ui.separator();
            ui.label("Cargo manifest, relative to project directory"); ui.text_edit_singleline(&mut ui_state.manifest);
            ui.horizontal(|ui| { ui.label("Package"); ui.text_edit_singleline(&mut ui_state.package); });
            ui.horizontal(|ui| { ui.label("Binary"); ui.text_edit_singleline(&mut ui_state.bin); });
            if ui.button("Apply build configuration").clicked() { commands.push(RuntimeCommand::ApplyConfiguration); }
            ui.small("The executable must implement --describe and --request using myth_preview::run.");
        });
        if !has_project { ui.weak("Create or open a project first."); }
        ui.separator();
        ui.horizontal(|ui| {
            if ui.add_enabled(ui_state.configured && !ui_state.building && !ui_state.running, egui::Button::new("Build / refresh behaviors")).clicked() { commands.push(RuntimeCommand::Build); }
            if (ui_state.running || ui_state.building) && ui.button("Stop project").clicked() {
                commands.push(RuntimeCommand::Stop);
            }
        });
        ui.label(&ui_state.status);
        egui::ScrollArea::vertical().max_height(260.0).stick_to_bottom(true).show(ui, |ui| {
            for line in ui_state.logs.iter() { ui.add(egui::Label::new(egui::RichText::new(line).monospace()).wrap()); }
        });
    });
    ui_state.settings_open = open;
    commands
}

// Compile the exact source shipped to new projects in addition to inspecting
// its generated manifest. It must remain usable without demo registrations.
#[cfg(test)]
#[path = "templates/project_behaviors.rs"]
mod default_project_template;

#[cfg(test)]
mod tests {
    use super::*;
    use myth_project::{ProjectDocument, ProjectRendererSettings};
    use myth_scene_io::{AssetDocument, TextureDocument};

    #[test]
    fn exited_host_keeps_late_diagnostics_without_waiting_on_inherited_pipes() {
        for leave_pipe_open in [false, true] {
            let root =
                std::env::temp_dir().join(format!("myth-host-tail-{}", uuid::Uuid::new_v4()));
            let snapshot = Snapshot::create(
                &root,
                &SceneDocument::new(),
                PreviewRequest {
                    protocol_version: myth_preview::PROTOCOL_VERSION,
                    scene: root.join("pending.mythscene"),
                    asset_base: root.clone(),
                    title: "Output drain test".into(),
                    renderer: ProjectRendererSettings::default(),
                    fallback_camera: None,
                },
            )
            .unwrap();
            // Reuse the test executable's list-only mode as a portable child
            // that exits without invoking any tests, renderer, or project code.
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .arg("--list")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            hide_console(&mut command);
            let mut child = command.spawn().unwrap();
            assert!(child.wait().unwrap().success());
            let (sender, output) = sync_channel(8);
            let (input, _controls) = sync_channel(1);
            let mut runtime = ProjectRuntime {
                host: Some(RunningHost {
                    child,
                    input,
                    output,
                    _snapshot: snapshot,
                    stopping: None,
                    exited: None,
                }),
                build: None,
                executable: None,
            };
            let mut ui = RuntimeUiState {
                running: true,
                ..RuntimeUiState::default()
            };
            runtime.poll(&mut ui);
            assert!(
                runtime.active(),
                "process exit must not discard a still-open diagnostic pipe"
            );
            let diagnostic = HostEvent::Diagnostic {
                message: "late fatal renderer diagnostic".into(),
            };
            sender
                .send(serde_json::to_string(&diagnostic).unwrap())
                .unwrap();
            if leave_pipe_open {
                // Simulate an inherited pipe staying open beyond the already
                // established timeout without blocking the UI thread to wait.
                runtime.host.as_mut().unwrap().exited.as_mut().unwrap().1 = Instant::now()
                    .checked_sub(PIPE_DRAIN_TIMEOUT + Duration::from_secs(1))
                    .unwrap();
            } else {
                drop(sender);
            }
            let start = Instant::now();
            runtime.poll(&mut ui);
            assert!(start.elapsed() < Duration::from_secs(1));
            assert!(!runtime.active());
            assert!(!ui.running);
            assert!(
                ui.logs
                    .iter()
                    .any(|line| line == "late fatal renderer diagnostic")
            );
            assert_eq!(root.parent(), Some(std::env::temp_dir().as_path()));
            assert!(
                root.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("myth-host-tail-")
            );
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn inherited_output_reader_does_not_defeat_timeout_or_cancellation() {
        for cancelled in [false, true] {
            let (release, wait) = sync_channel(1);
            let (finished, done) = sync_channel(1);
            // Models a reader whose direct child exited, but an inherited pipe
            // still has a writer. Its result cannot be joined until released.
            let worker = std::thread::spawn(move || {
                let _ = wait.recv_timeout(Duration::from_secs(3));
                let _ = finished.send(());
            });
            let cancellation = AtomicBool::new(cancelled);
            let start = Instant::now();
            let error = finish_worker(
                worker,
                Some(&cancellation),
                start + Duration::from_millis(30),
            )
            .unwrap_err();
            assert!(start.elapsed() < Duration::from_secs(1));
            assert!(if cancelled {
                error.contains("Cancelled")
            } else {
                error.contains("Timed out")
            });
            release.send(()).unwrap();
            done.recv_timeout(Duration::from_secs(1)).unwrap();
        }
    }

    #[test]
    fn dropping_build_closes_full_result_queue_before_waiting() {
        let (sender, receiver) = sync_channel(1);
        assert!(sender.send(BuildEvent::Log("full queue".into())).is_ok());
        let (started, ready) = sync_channel(1);
        let (finished, done) = sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker = std::thread::spawn(move || {
            started.send(()).unwrap();
            let disconnected = sender
                .send(BuildEvent::Complete(Err("done".into())))
                .is_err();
            finished.send(disconnected).unwrap();
        });
        ready.recv_timeout(Duration::from_secs(1)).unwrap();
        let job = BuildJob {
            receiver,
            cancelled: cancelled.clone(),
            worker: Some(worker),
        };
        drop(job);
        assert!(cancelled.load(Ordering::Acquire));
        assert!(done.recv_timeout(Duration::from_secs(1)).unwrap());
    }

    #[test]
    fn dropping_build_does_not_wait_forever_for_uncancellable_io() {
        let (_sender, receiver) = sync_channel(1);
        let (release, wait) = sync_channel(1);
        let (finished, done) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            let _ = wait.recv_timeout(Duration::from_secs(3));
            let _ = finished.send(());
        });
        let job = BuildJob {
            receiver,
            cancelled: Arc::new(AtomicBool::new(false)),
            worker: Some(worker),
        };
        let start = Instant::now();
        drop(job);
        assert!(start.elapsed() < Duration::from_secs(2));
        release.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(1)).unwrap();
    }

    #[test]
    fn newline_free_output_is_read_in_bounded_chunks() {
        let bytes = vec![b'x'; OUTPUT_LINE_LIMIT as usize * 3 + 7];
        let mut reader = std::io::Cursor::new(&bytes);
        let mut total = 0;
        while let Some(chunk) = read_output_chunk(&mut reader).unwrap() {
            assert!(chunk.len() <= OUTPUT_LINE_LIMIT as usize);
            total += chunk.len();
        }
        assert_eq!(total, bytes.len());
    }

    #[test]
    fn stalled_stdin_writer_cannot_block_control_or_channel_drop() {
        struct StalledWriter {
            started: Option<SyncSender<()>>,
            release: Receiver<()>,
            done: SyncSender<()>,
        }
        impl Write for StalledWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if let Some(started) = self.started.take() {
                    let _ = started.send(());
                    self.release
                        .recv_timeout(Duration::from_secs(3))
                        .map_err(|_| std::io::Error::from(std::io::ErrorKind::TimedOut))?;
                }
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl Drop for StalledWriter {
            fn drop(&mut self) {
                let _ = self.done.send(());
            }
        }
        let (started, ready) = sync_channel(1);
        let (release, wait) = sync_channel(1);
        let (finished, done) = sync_channel(1);
        let sender = pipe_controls(StalledWriter {
            started: Some(started),
            release: wait,
            done: finished,
        });
        sender.try_send(HostCommand::Pause).unwrap();
        ready.recv_timeout(Duration::from_secs(1)).unwrap();
        let start = Instant::now();
        for _ in 0..32 {
            sender.try_send(HostCommand::Step).unwrap();
        }
        assert!(matches!(
            sender.try_send(HostCommand::Stop),
            Err(std::sync::mpsc::TrySendError::Full(_))
        ));
        drop(sender);
        assert!(start.elapsed() < Duration::from_secs(1));
        release.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(1)).unwrap();
    }

    fn temporary_directory() -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("myth-project-runtime-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        ordinary_absolute(&root).unwrap()
    }

    #[test]
    fn preview_snapshot_preserves_unsaved_document_and_original_asset_base() {
        let root = temporary_directory();
        std::fs::create_dir(root.join("assets")).unwrap();
        let source = root.join("assets/environment.hdr");
        std::fs::write(&source, b"source resource must remain untouched").unwrap();
        let mut session = crate::scene::session::EditorSession::new(root.clone()).unwrap();
        session.document.assets.insert(
            "environment".into(),
            AssetDocument::Texture(TextureDocument::Hdr {
                uri: "assets/environment.hdr".into(),
            }),
        );
        let original = session.document.clone();
        let request = PreviewRequest {
            protocol_version: myth_preview::PROTOCOL_VERSION,
            scene: root.join("pending.mythscene"),
            asset_base: root.clone(),
            title: "Test".into(),
            renderer: ProjectRendererSettings::default(),
            fallback_camera: None,
        };
        let snapshot = Snapshot::create(&root, &session.document, request).unwrap();
        let request = PreviewRequest::read(&snapshot.request).unwrap();
        assert_eq!(request.asset_base, root);
        assert_eq!(
            SceneDocument::read_from_file(&request.scene).unwrap(),
            original
        );
        assert_eq!(session.document, original);
        assert!(session.is_dirty());
        assert_eq!(
            std::fs::read(&source).unwrap(),
            b"source resource must remain untouched"
        );
        let directory = snapshot.directory.clone();
        drop(snapshot);
        assert!(!directory.exists());
        assert!(source.exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_template_never_overwrites_existing_code() {
        let root = temporary_directory();
        let project = ProjectSession::create(
            root.join("test.myth-project.json"),
            ProjectDocument::new("Test"),
        )
        .unwrap();
        let sdk = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let settings = initialize(&project, &sdk).unwrap();
        assert_eq!(settings.manifest, Path::new("code/Cargo.toml"));
        let source = root.join("code/src/behaviors.rs");
        std::fs::write(&source, "user changes").unwrap();
        assert!(initialize(&project, &sdk).is_err());
        assert_eq!(std::fs::read_to_string(&source).unwrap(), "user changes");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn moved_preview_sdk_reports_manifest_fix_without_rewriting_user_code() {
        let root = temporary_directory();
        let manifest = root.join("Cargo.toml");
        let behavior = root.join("behaviors.rs");
        std::fs::write(&behavior, "// Project-owned behavior implementation\n").unwrap();
        for dependency in [
            "myth_preview = { path = 'sdk/crates/myth_preview' }",
            "preview = { package = 'myth_preview', path = 'sdk/crates/myth_preview' }",
        ] {
            let source = format!("[dependencies]\n{dependency}\n");
            std::fs::write(&manifest, &source).unwrap();
            let message = check_preview_sdk_dependency(&manifest).unwrap_err();
            assert!(message.contains(PREVIEW_SDK_DIRECTORY));
            assert!(message.contains(&manifest.display().to_string()));
            assert!(message.contains("keep your existing Rust source files"));
            assert_eq!(std::fs::read_to_string(&manifest).unwrap(), source);
            assert_eq!(
                std::fs::read_to_string(&behavior).unwrap(),
                "// Project-owned behavior implementation\n",
            );
        }
        // An intentional dependency on an older SDK checkout still works.
        let old_sdk = root.join("sdk/crates/myth_preview");
        std::fs::create_dir_all(&old_sdk).unwrap();
        std::fs::write(old_sdk.join("Cargo.toml"), "[package]\nname='myth_preview'\n").unwrap();
        check_preview_sdk_dependency(&manifest).unwrap();
        std::fs::write(
            &manifest,
            format!("[dependencies]\nmyth_preview = {{ path = 'sdk/{PREVIEW_SDK_DIRECTORY}' }}\n"),
        )
        .unwrap();
        // Missing SDKs at other paths remain Cargo's diagnostic responsibility.
        check_preview_sdk_dependency(&manifest).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ordinary_project_template_needs_no_showcase_sdk_or_gpu_extension() {
        let root = temporary_directory();
        let sdk = root.join("sdk");
        std::fs::create_dir_all(sdk.join(PREVIEW_SDK_DIRECTORY)).unwrap();
        std::fs::write(
            sdk.join(PREVIEW_SDK_DIRECTORY).join("Cargo.toml"),
            "[package]\nname = \"myth_preview\"\n",
        )
        .unwrap();
        let project = ProjectSession::create(
            root.join("ordinary.myth-project.json"),
            ProjectDocument::new("Ordinary"),
        )
        .unwrap();
        assert!(!sdk.join("demo_apps/showcase").exists());
        initialize(&project, &sdk).unwrap();
        let manifest: toml::Value =
            toml::from_str(&std::fs::read_to_string(root.join("code/Cargo.toml")).unwrap())
                .unwrap();
        let dependencies = manifest["dependencies"].as_table().unwrap();
        assert_eq!(dependencies.len(), 2);
        assert!(dependencies.contains_key("myth_preview"));
        assert_eq!(
            Path::new(dependencies["myth_preview"]["path"].as_str().unwrap()),
            ordinary_absolute(&sdk).unwrap().join(PREVIEW_SDK_DIRECTORY),
        );
        assert!(dependencies.contains_key("serde_json"));
        let source = std::fs::read_to_string(root.join("code/src/behaviors.rs")).unwrap();
        assert!(!source.contains("showcase::"));
        assert!(!source.contains("myth_editor_gpu_lights"));
        assert!(source.contains("myth_preview::run(registries)"));

        let registry = default_project_template::registries().unwrap();
        assert!(
            registry
                .behaviors
                .is_registered(myth_scene_io::ORBIT_CAMERA_TYPE, 1)
        );
        assert!(registry.behaviors.is_registered("project.spinner", 1));
        let mut standard = myth_scene_io::BehaviorRegistry::default();
        myth_scene_io::register_standard_behaviors(&mut standard).unwrap();
        assert_eq!(registry.behaviors.len(), standard.len() + 1);
        assert!(
            registry
                .behaviors
                .catalog()
                .types
                .iter()
                .all(|entry| !entry.type_id.starts_with("showcase.")
                    && entry.type_id != "myth.gpu-light-field")
        );
        // Keep the shipped entry point type checked without opening a window.
        let _: fn(myth_scene_io::SceneRegistries) -> myth_preview::Result<()> =
            default_project_template::run;
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn showcase_template_registers_demo_codecs_and_keeps_gpu_extension_when_adding_types() {
        let root = temporary_directory();
        let mut project = ProjectSession::create(
            root.join("showcase.myth-project.json"),
            ProjectDocument::new("Showcase"),
        )
        .unwrap();
        let sdk = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let settings = initialize_showcase(&project, &sdk).unwrap();
        let mut document = project.document().clone();
        document.rust = Some(settings);
        project =
            ProjectSession::create(root.join("configured.myth-project.json"), document).unwrap();
        let manifest: toml::Value =
            toml::from_str(&std::fs::read_to_string(root.join("code/Cargo.toml")).unwrap())
                .unwrap();
        assert_eq!(
            manifest["dependencies"]["showcase"]["features"][0].as_str(),
            Some("editor-support")
        );
        let path = root.join("code/src/behaviors.rs");
        let source = std::fs::read_to_string(&path).unwrap();
        assert!(source.contains("showcase::editor_support::register(&mut registries)?"));
        assert!(source.contains("run_with_extension(registries, ShowcaseRenderer::default())"));
        assert!(source.contains("self.0.inject(frame)"));
        let created = crate::behavior::sources::create(
            &project,
            &crate::behavior::sources::NewBehaviorSpec {
                module: "demo_director".into(),
                type_id: "project.demo_director".into(),
                display_name: "Demo director".into(),
                owner: myth_scene_io::BehaviorOwnerPolicy::Scene,
            },
            &BehaviorCatalog::default(),
        )
        .unwrap();
        assert!(created.integration.is_none());
        let main = std::fs::read_to_string(root.join("code/src/main.rs")).unwrap();
        assert!(main.contains("generated_behaviors::register(&mut registries.behaviors)?"));
        assert!(main.contains("behaviors::run(registries)"));
        assert!(!main.contains("myth_preview::run(registries)"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
        assert!(initialize_showcase(&project, &sdk).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cargo_artifact_and_compiler_diagnostic_are_kept_separate() {
        let (sender, receiver) = sync_channel(8);
        let mut executable = None;
        build_line(
            r#"{"reason":"compiler-artifact","target":{"name":"different"},"executable":"wrong.exe"}"#,
            "host",
            &mut executable,
            &sender,
        );
        assert!(executable.is_none());
        build_line(
            r#"{"reason":"compiler-message","message":{"rendered":"src/behaviors.rs:20: invalid field"}}"#,
            "host",
            &mut executable,
            &sender,
        );
        build_line(
            r#"{"reason":"compiler-artifact","target":{"name":"host"},"executable":"host.exe"}"#,
            "host",
            &mut executable,
            &sender,
        );
        assert_eq!(executable, Some(PathBuf::from("host.exe")));
        assert!(
            matches!(receiver.try_recv(), Ok(BuildEvent::Log(line)) if line.contains("src/behaviors.rs:20"))
        );
    }
}
