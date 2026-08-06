//! Format detection and loader dispatch shared by Gaussian showcase examples.

#[cfg(target_arch = "wasm32")]
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use super::gaussian_source_directory::{
    MGS_LOOSE_FILE_SUFFIX, discover_gaussian_directory_manifest,
};

use myth::prelude::AssetServer;
use myth::{GaussianAssetHandle, SpzLoadOptions, SpzUntaggedSourceFrame};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianFormat {
    Ply,
    Npz,
    Spz,
    Sog,
}

impl GaussianFormat {
    #[cfg(any(target_arch = "wasm32", test))]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::from_filename(source_filename(name))
    }

    #[cfg(any(target_arch = "wasm32", test))]
    fn from_filename(filename: &str) -> Option<Self> {
        if filename == "lod-meta.json" || filename.eq_ignore_ascii_case("meta.json") {
            return Some(Self::Sog);
        }
        match filename
            .rsplit_once('.')
            .map(|(_, extension)| extension)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("ply") => Some(Self::Ply),
            Some("npz") => Some(Self::Npz),
            Some("spz") => Some(Self::Spz),
            Some("sog") => Some(Self::Sog),
            _ => None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(path: &Path) -> Option<Self> {
        let filename = path.file_name()?;
        if filename == std::ffi::OsStr::new("lod-meta.json")
            || filename
                .to_str()
                .is_some_and(|filename| filename.eq_ignore_ascii_case("meta.json"))
        {
            return Some(Self::Sog);
        }
        match path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("ply") => Some(Self::Ply),
            Some("npz") => Some(Self::Npz),
            Some("spz") => Some(Self::Spz),
            Some("sog") => Some(Self::Sog),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Ply => "PLY",
            Self::Npz => "NPZ",
            Self::Spz => "SPZ v4",
            Self::Sog => "SOG v2",
        }
    }

    pub fn load_from_source(
        self,
        assets: &AssetServer,
        source: impl myth::assets::io::AssetSource,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    ) -> GaussianAssetHandle {
        match self {
            Self::Ply => assets.load_gaussian_ply(source),
            Self::Npz => assets.load_gaussian_npz(source),
            Self::Spz => assets.load_gaussian_spz_with_options(
                source,
                SpzLoadOptions {
                    untagged_source_frame: spz_untagged_source_frame,
                },
            ),
            Self::Sog => assets.load_gaussian_sog(source),
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn load_from_bytes(
        self,
        assets: &AssetServer,
        filename: &str,
        data: Vec<u8>,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    ) -> myth::Result<GaussianAssetHandle> {
        if matches!(
            source_filename(filename).to_ascii_lowercase().as_str(),
            "meta.json" | "lod-meta.json"
        ) {
            return Err(myth::Error::General(
                "meta.json and lod-meta.json require sibling files; load them from a URL"
                    .to_string(),
            ));
        }
        let asset = match self {
            Self::Ply => myth::load_gaussian_ply(Cursor::new(data))?,
            Self::Npz => myth::load_gaussian_npz(Cursor::new(data))?,
            Self::Spz => myth::load_gaussian_spz_with_options(
                Cursor::new(data),
                SpzLoadOptions {
                    untagged_source_frame: spz_untagged_source_frame,
                },
            )?,
            Self::Sog => myth::load_gaussian_sog(Cursor::new(data))?,
        };
        Ok(assets.gaussian_assets.add(asset))
    }
}

#[cfg(any(target_arch = "wasm32", test))]
pub fn source_filename(source: &str) -> &str {
    source
        .split(['?', '#'])
        .next()
        .unwrap_or(source)
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn normalize_native_source(requested: impl AsRef<Path>) -> Result<PathBuf, String> {
    let path = requested.as_ref();
    if path.is_dir() {
        return discover_gaussian_directory_manifest(path, true).map(|manifest| manifest.path);
    }
    let filename = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default();
    let packed_mgs = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| extension.eq_ignore_ascii_case("mgs"));
    if packed_mgs || filename.ends_with(MGS_LOOSE_FILE_SUFFIX) {
        return Ok(path.to_path_buf());
    }
    GaussianFormat::from_path(path)
        .map(|_| path.to_path_buf())
        .ok_or_else(|| format!("unsupported Gaussian source '{}'", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_resident_and_streamed_formats_by_exact_filename() {
        assert_eq!(
            GaussianFormat::from_name("scene.PLY"),
            Some(GaussianFormat::Ply)
        );
        assert_eq!(
            GaussianFormat::from_name("https://host/scene.spz?token=1"),
            Some(GaussianFormat::Spz)
        );
        assert_eq!(
            GaussianFormat::from_name("scene/meta.json"),
            Some(GaussianFormat::Sog)
        );
        assert_eq!(
            GaussianFormat::from_name("scene/lod-meta.json#asset"),
            Some(GaussianFormat::Sog)
        );
        assert_eq!(GaussianFormat::from_name("scene/LOD-META.JSON"), None);
        assert_eq!(GaussianFormat::from_name("scene.json"), None);
        assert_eq!(GaussianFormat::from_name("ply"), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_normalization_accepts_packed_and_loose_mgs() {
        let directory =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mgs-1.0-fc/loose");
        assert_eq!(
            normalize_native_source(&directory).unwrap(),
            directory.join("scene.myth-gaussian-stream.json")
        );
        assert_eq!(
            normalize_native_source(directory.join("scene.MGS")).unwrap(),
            directory.join("scene.MGS")
        );
    }
}
