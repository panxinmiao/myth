use std::path::PathBuf;

use myth::scene_io::{CameraDocument, TransformDocument};
use myth_project::ProjectRendererSettings;
use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: u32 = 1;

/// The snapshot's animation sidecars are relative to `scene`; external assets
/// are resolved from `asset_base`, preserving unsaved authoring documents.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreviewRequest {
    pub protocol_version: u32,
    pub scene: PathBuf,
    pub asset_base: PathBuf,
    pub title: String,
    pub renderer: ProjectRendererSettings,
    pub fallback_camera: Option<(CameraDocument, TransformDocument)>,
}

impl PreviewRequest {
    pub fn validate(&self) -> crate::Result<()> {
        if self.protocol_version != PROTOCOL_VERSION {
            return Err("preview host protocol version mismatch; rebuild project host".into());
        }
        if !self.scene.is_absolute() || !self.asset_base.is_absolute() {
            return Err("preview scene and asset base must be absolute paths".into());
        }
        if self.title.is_empty()
            || self.title.len() > 512
            || self.title.chars().any(char::is_control)
        {
            return Err("invalid preview title".into());
        }
        self.renderer.validate()?;
        if let Some((camera, transform)) = &self.fallback_camera {
            camera.validate()?;
            transform.to_runtime()?;
        }
        Ok(())
    }

    pub fn read(path: &std::path::Path) -> crate::Result<Self> {
        use std::io::Read;
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take(1_048_577)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 1_048_576 {
            return Err("preview request exceeds 1 MiB".into());
        }
        let value: Self = serde_json::from_slice(&bytes)?;
        value.validate()?;
        Ok(value)
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum HostCommand {
    Stop,
    Pause,
    Resume,
    Step,
}

impl<'de> Deserialize<'de> for HostCommand {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Message {
            command: String,
        }
        let message = Message::deserialize(deserializer)?;
        match message.command.as_str() {
            "stop" => Ok(Self::Stop),
            "pause" => Ok(Self::Pause),
            "resume" => Ok(Self::Resume),
            "step" => Ok(Self::Step),
            value => Err(serde::de::Error::unknown_variant(
                value,
                &["stop", "pause", "resume", "step"],
            )),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
pub enum HostEvent {
    Ready { protocol_version: u32, pid: u32 },
    State { paused: bool },
    Diagnostic { message: String },
    Stopped,
}

pub(crate) fn emit(event: &HostEvent) {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    if let Ok(json) = serde_json::to_string(event) {
        let _ = writeln!(stdout, "{json}");
        let _ = stdout.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_rejects_incompatible_versions_and_relative_assets() {
        let mut request = PreviewRequest {
            protocol_version: PROTOCOL_VERSION,
            scene: std::env::temp_dir().join("scene.mythscene"),
            asset_base: std::env::temp_dir(),
            title: "Preview".into(),
            renderer: ProjectRendererSettings::default(),
            fallback_camera: None,
        };
        request.validate().unwrap();
        request.protocol_version += 1;
        assert!(request.validate().is_err());
        request.protocol_version = PROTOCOL_VERSION;
        request.asset_base = PathBuf::from("assets");
        assert!(request.validate().is_err());
    }

    #[test]
    fn transport_commands_have_a_closed_schema() {
        assert_eq!(
            serde_json::from_str::<HostCommand>(r#"{"command":"step"}"#).unwrap(),
            HostCommand::Step
        );
        assert!(
            serde_json::from_str::<HostCommand>(r#"{"command":"step","code":"anything"}"#).is_err()
        );
    }
}
