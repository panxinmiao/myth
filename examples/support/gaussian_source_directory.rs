//! Native directory discovery shared by Gaussian examples.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

pub use myth::gaussian::stream::GAUSSIAN_STREAM_FILE_SUFFIX as MGS_LOOSE_FILE_SUFFIX;
pub const SSOG_MANIFEST_FILENAME: &str = "lod-meta.json";
pub const SOG_MANIFEST_FILENAME: &str = "meta.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianDirectoryManifestKind {
    MythGaussianStream,
    StreamedSog,
    ResidentSog,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaussianDirectoryManifest {
    pub path: PathBuf,
    pub kind: GaussianDirectoryManifestKind,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn discover_gaussian_directory_manifest(
    directory: &Path,
    allow_resident_sog: bool,
) -> Result<GaussianDirectoryManifest, String> {
    let entries = std::fs::read_dir(directory).map_err(|error| {
        format!(
            "could not inspect Gaussian directory '{}': {error}",
            directory.display()
        )
    })?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "could not inspect an entry in Gaussian directory '{}': {error}",
                directory.display()
            )
        })?;
        let path = entry.path();
        if path.is_file() {
            files.push(path);
        }
    }
    select_gaussian_directory_manifest(directory, &files, allow_resident_sog)
}

#[cfg(not(target_arch = "wasm32"))]
fn select_gaussian_directory_manifest(
    directory: &Path,
    files: &[PathBuf],
    allow_resident_sog: bool,
) -> Result<GaussianDirectoryManifest, String> {
    let mut mgs_manifests = files
        .iter()
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(MGS_LOOSE_FILE_SUFFIX))
        })
        .cloned()
        .collect::<Vec<_>>();
    mgs_manifests.sort();

    let streamed_sog = files.iter().find(|path| {
        path.file_name()
            .is_some_and(|name| name == SSOG_MANIFEST_FILENAME)
    });
    let resident_sog = files.iter().find(|path| {
        path.file_name()
            .is_some_and(|name| name == SOG_MANIFEST_FILENAME)
    });

    if mgs_manifests.len() > 1 {
        let names = mgs_manifests
            .iter()
            .filter_map(|path| path.file_name())
            .map(|name| name.to_string_lossy())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "Gaussian directory '{}' contains multiple loose MGS manifests ({names}); select the intended manifest file directly",
            directory.display()
        ));
    }
    if let Some(mgs) = mgs_manifests.first()
        && (streamed_sog.is_some() || resident_sog.is_some())
    {
        let competing = streamed_sog.or(resident_sog).expect("checked above");
        return Err(format!(
            "Gaussian directory '{}' contains both '{}' and '{}'; select the intended stream manifest directly",
            directory.display(),
            mgs.file_name().unwrap_or_default().to_string_lossy(),
            competing.file_name().unwrap_or_default().to_string_lossy()
        ));
    }
    if let Some(path) = mgs_manifests.pop() {
        return Ok(GaussianDirectoryManifest {
            path,
            kind: GaussianDirectoryManifestKind::MythGaussianStream,
        });
    }
    if let Some(path) = streamed_sog {
        // A valid SSOG manifest may reference a root-level `meta.json` as one
        // of its SOG resources, so that pair is one closure rather than two
        // ambiguous top-level assets.
        return Ok(GaussianDirectoryManifest {
            path: path.clone(),
            kind: GaussianDirectoryManifestKind::StreamedSog,
        });
    }

    if allow_resident_sog {
        if let Some(path) = resident_sog {
            return Ok(GaussianDirectoryManifest {
                path: path.clone(),
                kind: GaussianDirectoryManifestKind::ResidentSog,
            });
        }
    }

    let expected = if allow_resident_sog {
        "a loose MGS manifest, lod-meta.json, or meta.json"
    } else {
        "a loose MGS manifest or lod-meta.json"
    };
    Err(format!(
        "Gaussian directory '{}' contains neither {expected}",
        directory.display()
    ))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    fn files(directory: &Path, names: &[&str]) -> Vec<PathBuf> {
        names.iter().map(|name| directory.join(name)).collect()
    }

    #[test]
    fn chooses_each_supported_directory_shape() {
        let directory = Path::new("scene");
        let mgs = select_gaussian_directory_manifest(
            directory,
            &files(directory, &["coffee.myth-gaussian-stream.json"]),
            false,
        )
        .unwrap();
        assert_eq!(mgs.kind, GaussianDirectoryManifestKind::MythGaussianStream);

        let ssog = select_gaussian_directory_manifest(
            directory,
            &files(directory, &[SSOG_MANIFEST_FILENAME, SOG_MANIFEST_FILENAME]),
            true,
        )
        .unwrap();
        assert_eq!(ssog.kind, GaussianDirectoryManifestKind::StreamedSog);

        let sog = select_gaussian_directory_manifest(
            directory,
            &files(directory, &[SOG_MANIFEST_FILENAME]),
            true,
        )
        .unwrap();
        assert_eq!(sog.kind, GaussianDirectoryManifestKind::ResidentSog);
    }

    #[test]
    fn rejects_ambiguous_top_level_stream_manifests() {
        let directory = Path::new("scene");
        let error = select_gaussian_directory_manifest(
            directory,
            &files(
                directory,
                &["scene.myth-gaussian-stream.json", SSOG_MANIFEST_FILENAME],
            ),
            false,
        )
        .unwrap_err();
        assert!(error.contains("both"));

        let error = select_gaussian_directory_manifest(
            directory,
            &files(
                directory,
                &[
                    "one.myth-gaussian-stream.json",
                    "two.myth-gaussian-stream.json",
                ],
            ),
            false,
        )
        .unwrap_err();
        assert!(error.contains("multiple loose MGS manifests"));

        let error = select_gaussian_directory_manifest(
            directory,
            &files(
                directory,
                &["scene.myth-gaussian-stream.json", SOG_MANIFEST_FILENAME],
            ),
            true,
        )
        .unwrap_err();
        assert!(error.contains("both"));
    }

    #[test]
    fn loose_mgs_suffix_matches_the_runtime_exactly() {
        let directory = Path::new("scene");
        let error = select_gaussian_directory_manifest(
            directory,
            &files(directory, &["SCENE.MYTH-GAUSSIAN-STREAM.JSON"]),
            false,
        )
        .unwrap_err();
        assert!(error.contains("contains neither"));

        let error =
            select_gaussian_directory_manifest(directory, &files(directory, &["META.JSON"]), true)
                .unwrap_err();
        assert!(error.contains("contains neither"));
    }
}
