//! Bounded video export. Only a fully encoded, verified package is published.

use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

use myth_scene_io::SceneDocument;
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{
    document::Shot,
    render::{RENDER_POLICY, ShotRenderer},
};

#[derive(Clone, Default)]
pub struct ExportControl {
    cancelled: Arc<AtomicBool>,
    completed: Arc<AtomicU32>,
    child: Arc<Mutex<Option<Child>>>,
}

impl ExportControl {
    /// Loading an isolated runtime can be slow for external assets. Dropping
    /// this future also drops its partially built runtime; no author state is owned.
    pub async fn renderer(
        &self,
        document: &SceneDocument,
        base: &Path,
        shot: &Shot,
    ) -> Result<Box<ShotRenderer>, String> {
        self.check()?;
        let initialize = Box::pin(async {
            Box::pin(ShotRenderer::new(document, base, shot))
                .await
                .map(Box::new)
        });
        tokio::select! {
            result = initialize => {
                self.check()?;
                result
            }
            () = async {
                while !self.is_cancelled() { tokio::time::sleep(Duration::from_millis(30)).await; }
            } => Err("Shot rendering cancelled.".into()),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        // This also interrupts a blocked write to the encoder's stdin.
        if let Ok(mut slot) = self.child.lock()
            && let Some(child) = slot.as_mut()
        {
            let _ = child.kill();
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn completed(&self) -> u32 {
        self.completed.load(Ordering::Acquire)
    }

    fn check(&self) -> Result<(), String> {
        if self.is_cancelled() {
            Err("Shot export cancelled.".into())
        } else {
            Ok(())
        }
    }

    fn wait(&self, deadline: Duration) -> Result<(), String> {
        let start = Instant::now();
        loop {
            self.check()?;
            let status = self
                .child
                .lock()
                .map_err(|_| "Encoder lock failed.")?
                .as_mut()
                .ok_or("Encoder process is missing.")?
                .try_wait()
                .map_err(|error| error.to_string())?;
            if let Some(status) = status {
                return if status.success() {
                    Ok(())
                } else {
                    Err(format!("Video process failed ({status})."))
                };
            }
            if start.elapsed() > deadline {
                return Err("Video process timed out.".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn finish_child(&self) {
        if let Ok(mut slot) = self.child.lock()
            && let Some(mut child) = slot.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// The generated directory is owned by this operation, never a user directory.
struct Staging {
    path: PathBuf,
    control: ExportControl,
}
impl Drop for Staging {
    fn drop(&mut self) {
        self.control.finish_child();
        if self
            .path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with(".myth-previs-"))
        {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ExportManifest {
    pub version: u32,
    pub shot: Shot,
    pub frames: u32,
    pub render_policy: String,
    pub source_document_sha256: String,
    pub frame_rgba_sha256: Vec<String>,
    pub warnings: Vec<String>,
}

struct HashWriter(Sha256);
impl Write for HashWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn hidden_command(program: &str) -> Command {
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

fn log_tail(path: &Path) -> String {
    let mut text = String::new();
    if let Ok(file) = File::open(path) {
        let _ = file.take(8192).read_to_string(&mut text);
    }
    text
}

/// `destination` is a new directory containing preview.mp4 and manifest.json.
/// Existing paths are refused. The caller must own an immutable scene snapshot.
pub async fn export_shot(
    document: &SceneDocument,
    asset_base: &Path,
    shot: &Shot,
    destination: &Path,
    control: &ExportControl,
) -> Result<ExportManifest, String> {
    shot.validate()?;
    super::document::validate_references(document, shot)?;
    control.check()?;
    if !shot.width.is_multiple_of(2) || !shot.height.is_multiple_of(2) {
        return Err("MP4 export requires even output width and height.".into());
    }
    if destination.exists() {
        return Err("Export destination already exists; choose a new folder.".into());
    }
    let parent = destination
        .parent()
        .ok_or("Export destination has no parent.")?;
    let parent = fs::canonicalize(parent).map_err(|error| error.to_string())?;
    let name = destination
        .file_name()
        .ok_or("Export destination needs a folder name.")?;
    let destination = parent.join(name);
    let stage = Staging {
        path: parent.join(format!(".myth-previs-{}", uuid::Uuid::new_v4())),
        control: control.clone(),
    };
    fs::create_dir(&stage.path).map_err(|error| error.to_string())?;
    let log = stage.path.join("encoder.log");
    let stderr = File::create(&log).map_err(|error| error.to_string())?;
    let mut child = hidden_command("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-f", "rawvideo", "-pixel_format", "rgba", "-video_size"])
        .arg(format!("{}x{}", shot.width, shot.height))
        .arg("-framerate").arg(shot.fps.to_string())
        .args(["-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv",
            "-movflags", "+faststart"])
        .arg(stage.path.join("preview.mp4"))
        .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(stderr)
        .spawn().map_err(|error| format!("Cannot start FFmpeg (libx264 required). Install ffmpeg and ffprobe on PATH: {error}"))?;
    let mut input = child.stdin.take().ok_or("Encoder stdin is missing.")?;
    *control.child.lock().map_err(|_| "Encoder lock failed.")? = Some(child);
    control.check()?;
    let mut renderer = control.renderer(document, asset_base, shot).await?;
    let mut hashes = Vec::with_capacity(shot.frame_count() as usize);
    for frame in shot.start_frame..shot.end_frame {
        control.check()?;
        let rgba = renderer.frame(frame, || control.is_cancelled())?;
        hashes.push(format!("{:x}", Sha256::digest(&rgba)));
        input
            .write_all(&rgba)
            .map_err(|error| format!("Encoder input failed: {error}. {}", log_tail(&log)))?;
        control
            .completed
            .store(frame - shot.start_frame + 1, Ordering::Release);
    }
    drop(input);
    // Release GPU resources before waiting for final encoding/probing.
    drop(renderer);
    control
        .wait(Duration::from_mins(2))
        .map_err(|error| format!("{error} {}", log_tail(&log)))?;
    control.finish_child();
    verify_video(&stage.path, shot, control)?;
    let mut source_digest = HashWriter(Sha256::new());
    serde_json::to_writer(&mut source_digest, document).map_err(|error| error.to_string())?;
    let manifest = ExportManifest {
        version: 1,
        shot: shot.clone(),
        frames: shot.frame_count(),
        render_policy: RENDER_POLICY.into(),
        source_document_sha256: format!("{:x}", source_digest.0.finalize()),
        frame_rgba_sha256: hashes,
        warnings: if document.behaviors.is_empty() {
            Vec::new()
        } else {
            vec!["SceneLogic/Behavior and animation events were not executed; only selected declarative animation was sampled.".into()]
        },
    };
    let mut file =
        File::create(stage.path.join("manifest.json")).map_err(|error| error.to_string())?;
    serde_json::to_writer_pretty(&mut file, &manifest).map_err(|error| error.to_string())?;
    file.sync_all().map_err(|error| error.to_string())?;
    drop(file);
    control.check()?;
    // The non-empty sibling directory is published as one package, never an
    // incomplete video with a success manifest. Refuse any raced destination.
    if destination.exists() {
        return Err("Export destination appeared during encoding.".into());
    }
    fs::rename(&stage.path, &destination).map_err(|error| error.to_string())?;
    Ok(manifest)
}

fn verify_video(stage: &Path, shot: &Shot, control: &ExportControl) -> Result<(), String> {
    control.check()?;
    let output = File::create(stage.join("probe.json")).map_err(|error| error.to_string())?;
    let child = hidden_command("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,nb_read_frames,avg_frame_rate",
            "-of",
            "json",
        ])
        .arg(stage.join("preview.mp4"))
        .stdin(Stdio::null())
        .stdout(output)
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("Cannot verify movie; ffprobe must be on PATH: {error}"))?;
    *control.child.lock().map_err(|_| "Encoder lock failed.")? = Some(child);
    control.wait(Duration::from_mins(2))?;
    control.finish_child();
    let bytes = fs::read(stage.join("probe.json")).map_err(|error| error.to_string())?;
    let probe: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let stream = &probe["streams"][0];
    if stream["width"].as_u64() != Some(u64::from(shot.width))
        || stream["height"].as_u64() != Some(u64::from(shot.height))
        || stream["nb_read_frames"].as_str() != Some(shot.frame_count().to_string().as_str())
        || stream["avg_frame_rate"].as_str() != Some(format!("{}/1", shot.fps).as_str())
    {
        return Err(
            "Encoded movie frame count, dimensions or frame rate differs from the shot.".into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelling_before_export_creates_no_output() {
        let control = ExportControl::default();
        control.cancel();
        assert!(control.check().is_err());
        assert_eq!(control.completed(), 0);
    }
}
