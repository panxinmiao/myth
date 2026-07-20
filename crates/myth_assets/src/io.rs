use std::borrow::Cow;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(any(not(target_arch = "wasm32"), feature = "http", feature = "3dgs-sog"))]
use std::sync::Arc;
#[cfg(all(
    feature = "3dgs",
    any(not(target_arch = "wasm32"), feature = "http", feature = "3dgs-sog")
))]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "http")]
use myth_core::AssetError;
use myth_core::{Error, Result};
#[cfg(all(not(target_arch = "wasm32"), feature = "3dgs"))]
use tokio::io::AsyncReadExt;

/// Cooperative cancellation flag for bounded asset reads.
///
/// File reads and streamed HTTP response bodies observe this flag between
/// chunks. The `ehttp` transport cannot abort a request while it is still
/// waiting for the initial response, so callers must also reject late results
/// with their own request generation.
#[cfg(feature = "3dgs")]
#[derive(Clone, Debug, Default)]
pub(crate) struct AssetReadCancellation {
    #[cfg(any(not(target_arch = "wasm32"), feature = "http", feature = "3dgs-sog"))]
    cancelled: Arc<AtomicBool>,
}

#[cfg(feature = "3dgs")]
impl AssetReadCancellation {
    #[inline]
    #[cfg(feature = "3dgs-sog")]
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[inline]
    #[cfg(any(not(target_arch = "wasm32"), feature = "http"))]
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

#[cfg(all(feature = "3dgs", not(target_arch = "wasm32")))]
fn size_limit_error(uri: &str, actual: u64, max_bytes: u64) -> Error {
    Error::Asset(myth_core::AssetError::InvalidData(format!(
        "asset '{uri}' has {actual} bytes, exceeding the {max_bytes} byte limit"
    )))
}

#[cfg(all(
    feature = "3dgs-voxel",
    any(not(target_arch = "wasm32"), feature = "http")
))]
fn exact_size_error(uri: &str, actual: u64, expected_bytes: u64) -> Error {
    Error::Asset(myth_core::AssetError::InvalidData(format!(
        "asset '{uri}' has {actual} bytes; expected exactly {expected_bytes}"
    )))
}

/// Owned destination for an exact, bounded streaming asset read.
///
/// Implementations receive transport chunks only after the reader has proved
/// that accepting the chunk cannot exceed the expected encoded byte length.
/// The sink itself is returned after an exact-length EOF so callers can move
/// preallocated final-format storage through the I/O path without an encoded
/// `Vec<u8>` staging allocation.
#[cfg(feature = "3dgs-voxel")]
pub(crate) trait AssetReadSink: Send + 'static {
    #[cfg_attr(all(target_arch = "wasm32", not(feature = "http")), allow(dead_code))]
    fn write_chunk(&mut self, chunk: &[u8]) -> Result<()>;
}

/// Asset reader trait.
/// Supports asynchronous reading of local files and network resources.
pub trait AssetReader: Send + Sync {
    /// Asynchronously read resource bytes.
    #[cfg(not(target_arch = "wasm32"))]
    fn read_bytes(&self, uri: &str) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send;

    /// On WASM, Futures do not need to be `Send`.
    #[cfg(target_arch = "wasm32")]
    fn read_bytes(&self, uri: &str) -> impl std::future::Future<Output = Result<Vec<u8>>>;
}

/// Local file reader (only available on non-WASM platforms).
#[cfg(not(target_arch = "wasm32"))]
pub struct FileAssetReader {
    root_path: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileAssetReader {
    pub fn new(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        let root_path = if path.is_file() {
            path.parent().unwrap_or(Path::new(".")).to_path_buf()
        } else {
            path.to_path_buf()
        };
        Self { root_path }
    }

    #[inline]
    #[must_use]
    pub fn root_path(&self) -> &Path {
        &self.root_path
    }

    #[cfg(feature = "3dgs")]
    async fn read_bytes_limited(
        &self,
        uri: &str,
        max_bytes: u64,
        cancellation: &AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        let path = self.root_path.join(uri);
        let mut file = tokio::fs::File::open(&path).await?;
        let declared_size = file.metadata().await?.len();
        if declared_size > max_bytes {
            return Err(size_limit_error(uri, declared_size, max_bytes));
        }

        let initial_capacity = usize::try_from(declared_size.min(1024 * 1024)).map_err(|_| {
            Error::Asset(myth_core::AssetError::InvalidData(format!(
                "asset '{uri}' size does not fit in usize"
            )))
        })?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(initial_capacity).map_err(|error| {
            Error::Asset(myth_core::AssetError::InvalidData(format!(
                "unable to allocate bounded read for asset '{uri}': {error}"
            )))
        })?;
        let mut chunk = vec![0_u8; 64 * 1024];
        loop {
            if cancellation.is_cancelled() {
                return Err(Error::Asset(myth_core::AssetError::Network(format!(
                    "asset read cancelled: '{uri}'"
                ))));
            }
            let read = file.read(&mut chunk).await?;
            if read == 0 {
                break;
            }
            let next_len = bytes.len().checked_add(read).ok_or_else(|| {
                Error::Asset(myth_core::AssetError::InvalidData(format!(
                    "asset '{uri}' byte length overflowed usize"
                )))
            })?;
            if next_len as u64 > max_bytes {
                return Err(size_limit_error(uri, next_len as u64, max_bytes));
            }
            bytes.try_reserve(read).map_err(|error| {
                Error::Asset(myth_core::AssetError::InvalidData(format!(
                    "unable to grow bounded read for asset '{uri}': {error}"
                )))
            })?;
            bytes.extend_from_slice(&chunk[..read]);
        }
        Ok(bytes)
    }

    #[cfg(feature = "3dgs-voxel")]
    async fn read_bytes_exact_into<S: AssetReadSink>(
        &self,
        uri: &str,
        expected_bytes: u64,
        cancellation: &AssetReadCancellation,
        mut sink: S,
    ) -> Result<S> {
        let path = self.root_path.join(uri);
        let mut file = tokio::fs::File::open(&path).await?;
        let declared_size = file.metadata().await?.len();
        if declared_size != expected_bytes {
            return Err(exact_size_error(uri, declared_size, expected_bytes));
        }

        let mut bytes_read = 0u64;
        let mut chunk = vec![0_u8; 64 * 1024];
        loop {
            if cancellation.is_cancelled() {
                return Err(Error::Asset(myth_core::AssetError::Network(format!(
                    "asset read cancelled: '{uri}'"
                ))));
            }
            let read = file.read(&mut chunk).await?;
            if read == 0 {
                break;
            }
            let next_len = bytes_read
                .checked_add(read as u64)
                .ok_or_else(|| exact_size_error(uri, u64::MAX, expected_bytes))?;
            if next_len > expected_bytes {
                return Err(exact_size_error(uri, next_len, expected_bytes));
            }
            sink.write_chunk(&chunk[..read])?;
            bytes_read = next_len;
        }

        if bytes_read != expected_bytes {
            return Err(exact_size_error(uri, bytes_read, expected_bytes));
        }
        Ok(sink)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AssetReader for FileAssetReader {
    async fn read_bytes(&self, uri: &str) -> Result<Vec<u8>> {
        let path = self.root_path.join(uri);
        let data = tokio::fs::read(&path).await?;
        Ok(data)
    }
}

/// HTTP network asset reader.
///
/// Uses [`ehttp`] for lightweight cross-platform HTTP fetching (ureq on
/// native, browser Fetch API on WASM). URL resolution is handled via the
/// [`url`] crate.
#[cfg(feature = "http")]
pub struct HttpAssetReader {
    root_url: url::Url,
}

#[cfg(feature = "http")]
impl HttpAssetReader {
    /// Creates a new reader rooted at the given URL.
    ///
    /// If `url_str` points to a file (no trailing `/`), the parent directory
    /// is used as the root so that relative URIs resolve correctly.
    pub fn new(url_str: &str) -> Result<Self> {
        let url = url::Url::parse(url_str)
            .map_err(|e| Error::Asset(AssetError::Format(format!("URL parse error: {e}"))))?;
        let root_url = if url.path().ends_with('/') {
            url
        } else {
            let mut u = url.clone();
            if let Ok(mut segments) = u.path_segments_mut() {
                segments.pop();
                segments.push("");
            }
            u
        };

        Ok(Self { root_url })
    }

    /// Returns the resolved root URL.
    #[inline]
    #[must_use]
    pub fn root_url(&self) -> &url::Url {
        &self.root_url
    }

    fn resolve_url(&self, uri: &str) -> Result<url::Url> {
        let inherit_query = !uri.starts_with('/') && url::Url::parse(uri).is_err();
        let mut url = self
            .root_url
            .join(uri)
            .map_err(|e| Error::Asset(AssetError::Format(format!("URL join error: {e}"))))?;
        if inherit_query && url.query().is_none() {
            url.set_query(self.root_url.query());
        }
        Ok(url)
    }

    async fn fetch_response(&self, uri: &str) -> Result<ehttp::Response> {
        let url = self.resolve_url(uri)?;
        let request = ehttp::Request::get(url.as_str());
        let response = ehttp::fetch_async(request)
            .await
            .map_err(|e| Error::Asset(AssetError::Network(e)))?;
        if !response.ok {
            return Err(Error::Asset(AssetError::HttpResponse {
                status: response.status,
            }));
        }
        Ok(response)
    }

    #[cfg(feature = "3dgs")]
    async fn read_bytes_limited(
        &self,
        uri: &str,
        max_bytes: u64,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        use std::ops::ControlFlow;

        struct Accumulator {
            bytes: Vec<u8>,
            settled: bool,
        }

        let url = self.resolve_url(uri)?;
        let request = ehttp::Request::get(url.as_str());
        let state = Arc::new(parking_lot::Mutex::new(Accumulator {
            bytes: Vec::new(),
            settled: false,
        }));
        let callback_state = Arc::clone(&state);
        let (tx, rx) = flume::bounded(1);
        let label = uri.to_owned();

        ehttp::streaming::fetch(request, move |part| {
            let mut state = callback_state.lock();
            if state.settled {
                return ControlFlow::Break(());
            }
            if tx.is_disconnected() {
                state.settled = true;
                state.bytes.clear();
                return ControlFlow::Break(());
            }
            let finish = |state: &mut Accumulator, result: std::result::Result<Vec<u8>, String>| {
                state.settled = true;
                let _ = tx.try_send(result);
            };
            if cancellation.is_cancelled() {
                finish(&mut state, Err(format!("asset read cancelled: '{label}'")));
                return ControlFlow::Break(());
            }

            match part {
                Err(error) => {
                    finish(&mut state, Err(error));
                    ControlFlow::Break(())
                }
                Ok(ehttp::streaming::Part::Response(response)) => {
                    if !response.ok {
                        finish(
                            &mut state,
                            Err(format!("HTTP response error: status {}", response.status)),
                        );
                        return ControlFlow::Break(());
                    }
                    // Browser Fetch exposes a decoded body stream, while its
                    // Content-Length may still describe the compressed entity.
                    // The chunk accumulator remains the authoritative bounded
                    // check on WASM.
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(content_length) = response
                        .headers
                        .get("content-length")
                        .and_then(|value| value.parse::<u64>().ok())
                        && content_length > max_bytes
                    {
                        finish(
                            &mut state,
                            Err(format!(
                                "asset '{label}' has {content_length} bytes, exceeding the {max_bytes} byte limit"
                            )),
                        );
                        return ControlFlow::Break(());
                    }
                    ControlFlow::Continue(())
                }
                Ok(ehttp::streaming::Part::Chunk(chunk)) if chunk.is_empty() => {
                    let bytes = std::mem::take(&mut state.bytes);
                    finish(&mut state, Ok(bytes));
                    ControlFlow::Break(())
                }
                Ok(ehttp::streaming::Part::Chunk(chunk)) => {
                    let Some(next_len) = state.bytes.len().checked_add(chunk.len()) else {
                        finish(
                            &mut state,
                            Err(format!("asset '{label}' byte length overflowed usize")),
                        );
                        return ControlFlow::Break(());
                    };
                    if next_len as u64 > max_bytes {
                        finish(
                            &mut state,
                            Err(format!(
                                "asset '{label}' has {next_len} bytes, exceeding the {max_bytes} byte limit"
                            )),
                        );
                        return ControlFlow::Break(());
                    }
                    if let Err(error) = state.bytes.try_reserve(chunk.len()) {
                        finish(
                            &mut state,
                            Err(format!(
                                "unable to grow bounded HTTP read for asset '{label}': {error}"
                            )),
                        );
                        return ControlFlow::Break(());
                    }
                    state.bytes.extend_from_slice(&chunk);
                    ControlFlow::Continue(())
                }
            }
        });

        rx.recv_async()
            .await
            .map_err(|error| Error::Asset(AssetError::Network(error.to_string())))?
            .map_err(|error| Error::Asset(AssetError::Network(error)))
    }

    #[cfg(feature = "3dgs-voxel")]
    async fn read_bytes_exact_into<S: AssetReadSink>(
        &self,
        uri: &str,
        expected_bytes: u64,
        cancellation: AssetReadCancellation,
        sink: S,
    ) -> Result<S> {
        use std::ops::ControlFlow;

        struct ExactSinkState<S> {
            sink: Option<S>,
            bytes_read: u64,
            settled: bool,
        }

        let url = self.resolve_url(uri)?;
        let request = ehttp::Request::get(url.as_str());
        let state = Arc::new(parking_lot::Mutex::new(ExactSinkState {
            sink: Some(sink),
            bytes_read: 0,
            settled: false,
        }));
        let callback_state = Arc::clone(&state);
        let (tx, rx) = flume::bounded(1);
        let label = uri.to_owned();

        ehttp::streaming::fetch(request, move |part| {
            let mut state = callback_state.lock();
            if state.settled {
                return ControlFlow::Break(());
            }
            if tx.is_disconnected() {
                state.settled = true;
                state.sink.take();
                return ControlFlow::Break(());
            }
            let finish_error = |state: &mut ExactSinkState<S>, error: Error| {
                state.settled = true;
                state.sink.take();
                let _ = tx.try_send(Err(error));
            };
            if cancellation.is_cancelled() {
                finish_error(
                    &mut state,
                    Error::Asset(AssetError::Network(format!(
                        "asset read cancelled: '{label}'"
                    ))),
                );
                return ControlFlow::Break(());
            }

            match part {
                Err(error) => {
                    finish_error(&mut state, Error::Asset(AssetError::Network(error)));
                    ControlFlow::Break(())
                }
                Ok(ehttp::streaming::Part::Response(response)) => {
                    if !response.ok {
                        finish_error(
                            &mut state,
                            Error::Asset(AssetError::HttpResponse {
                                status: response.status,
                            }),
                        );
                        return ControlFlow::Break(());
                    }
                    // See the limited-reader path above: exact decoded length
                    // is enforced by accumulated chunks and EOF on Web.
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(content_length) = response
                        .headers
                        .get("content-length")
                        .and_then(|value| value.parse::<u64>().ok())
                        && content_length > expected_bytes
                    {
                        finish_error(
                            &mut state,
                            exact_size_error(&label, content_length, expected_bytes),
                        );
                        return ControlFlow::Break(());
                    }
                    ControlFlow::Continue(())
                }
                Ok(ehttp::streaming::Part::Chunk(chunk)) if chunk.is_empty() => {
                    if state.bytes_read != expected_bytes {
                        let actual = state.bytes_read;
                        finish_error(&mut state, exact_size_error(&label, actual, expected_bytes));
                        return ControlFlow::Break(());
                    }

                    state.settled = true;
                    let sink = state
                        .sink
                        .take()
                        .expect("unsettled exact asset read must retain its sink");
                    let _ = tx.try_send(Ok(sink));
                    ControlFlow::Break(())
                }
                Ok(ehttp::streaming::Part::Chunk(chunk)) => {
                    let Some(next_len) = state.bytes_read.checked_add(chunk.len() as u64) else {
                        finish_error(
                            &mut state,
                            exact_size_error(&label, u64::MAX, expected_bytes),
                        );
                        return ControlFlow::Break(());
                    };
                    if next_len > expected_bytes {
                        finish_error(
                            &mut state,
                            exact_size_error(&label, next_len, expected_bytes),
                        );
                        return ControlFlow::Break(());
                    }
                    if let Err(error) = state
                        .sink
                        .as_mut()
                        .expect("unsettled exact asset read must retain its sink")
                        .write_chunk(&chunk)
                    {
                        finish_error(&mut state, error);
                        return ControlFlow::Break(());
                    }
                    state.bytes_read = next_len;
                    ControlFlow::Continue(())
                }
            }
        });

        rx.recv_async()
            .await
            .map_err(|error| Error::Asset(AssetError::Network(error.to_string())))?
    }
}

#[cfg(feature = "http")]
impl AssetReader for HttpAssetReader {
    async fn read_bytes(&self, uri: &str) -> Result<Vec<u8>> {
        Ok(self.fetch_response(uri).await?.bytes)
    }
}

/// Asset reader variant enum.
#[derive(Clone)]
pub enum AssetReaderVariant {
    #[cfg(not(target_arch = "wasm32"))]
    File(Arc<FileAssetReader>),
    #[cfg(feature = "http")]
    Http(Arc<HttpAssetReader>),
    /// Keeps the no-HTTP WebAssembly feature combination well-formed. The
    /// constructor and reads both report `FeatureNotEnabled` in this mode.
    #[doc(hidden)]
    #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
    Unsupported,
}

impl AssetReaderVariant {
    /// Automatically creates the appropriate reader from a path or URL.
    pub fn new(source: &impl AssetSource) -> Result<Self> {
        #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
        let _ = source;
        #[cfg(any(not(target_arch = "wasm32"), feature = "http"))]
        let uri = source.uri();

        #[cfg(not(target_arch = "wasm32"))]
        {
            if source.is_http() {
                #[cfg(feature = "http")]
                {
                    Ok(Self::Http(Arc::new(HttpAssetReader::new(&uri)?)))
                }
                #[cfg(not(feature = "http"))]
                {
                    Err(Error::Platform(
                        myth_core::PlatformError::FeatureNotEnabled("http".to_string()),
                    ))
                }
            } else {
                // If not HTTP, default to filesystem reader
                Ok(Self::File(Arc::new(FileAssetReader::new(uri.as_ref()))))
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            #[cfg(not(feature = "http"))]
            {
                Err(Error::Platform(
                    myth_core::PlatformError::FeatureNotEnabled("http".to_string()),
                ))
            }

            #[cfg(feature = "http")]
            {
                let full_uri = if !source.is_http() {
                    let window = web_sys::window().ok_or_else(|| {
                        Error::Platform(myth_core::PlatformError::Wasm(
                            "No window found".to_string(),
                        ))
                    })?;

                    let location = window.location();
                    let href = location.href().map_err(|e| {
                        Error::Platform(myth_core::PlatformError::Wasm(format!(
                            "Failed to get href: {e:?}"
                        )))
                    })?;

                    let base = url::Url::parse(&href).map_err(|e| {
                        Error::Platform(myth_core::PlatformError::Wasm(format!(
                            "Invalid base URL: {e}"
                        )))
                    })?;

                    base.join(&uri)
                        .map_err(|e| {
                            Error::Platform(myth_core::PlatformError::Wasm(format!(
                                "Failed to join URL: {e}"
                            )))
                        })?
                        .to_string()
                } else {
                    uri.to_string()
                };

                Ok(Self::Http(Arc::new(HttpAssetReader::new(&full_uri)?)))
            }
        }
    }

    /// Asynchronously reads byte data.
    pub async fn read_bytes(&self, uri: &str) -> Result<Vec<u8>> {
        #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
        let _ = uri;
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(r) => r.read_bytes(uri).await,
            #[cfg(feature = "http")]
            Self::Http(r) => r.read_bytes(uri).await,
            #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
            Self::Unsupported => Err(Error::Platform(
                myth_core::PlatformError::FeatureNotEnabled("http".to_string()),
            )),
        }
    }

    /// Creates a reader whose base directory is the directory containing a
    /// child metadata resource. This is required for nested manifests such as
    /// Streamed SOG's `0_0/meta.json` chunks.
    #[cfg(feature = "3dgs-sog")]
    #[allow(clippy::unnecessary_wraps)] // HTTP URL scoping is fallible in feature-complete builds.
    pub(crate) fn scoped_to_resource(&self, uri: &str) -> Result<Self> {
        #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
        let _ = uri;
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(reader) => {
                let resource = reader.root_path.join(uri);
                let root_path = resource.parent().unwrap_or(Path::new(".")).to_path_buf();
                Ok(Self::File(Arc::new(FileAssetReader { root_path })))
            }
            #[cfg(feature = "http")]
            Self::Http(reader) => {
                let resource = reader.resolve_url(uri)?;
                Ok(Self::Http(Arc::new(HttpAssetReader::new(
                    resource.as_str(),
                )?)))
            }
            #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
            Self::Unsupported => Err(Error::Platform(
                myth_core::PlatformError::FeatureNotEnabled("http".to_string()),
            )),
        }
    }

    /// Reads an asset while enforcing a caller-supplied encoded byte limit.
    ///
    /// Native file reads and HTTP response bodies are both capped while they
    /// stream, before an unbounded response allocation can occur.
    #[cfg(feature = "3dgs")]
    pub(crate) async fn read_bytes_limited(&self, uri: &str, max_bytes: u64) -> Result<Vec<u8>> {
        self.read_bytes_limited_cancellable(uri, max_bytes, AssetReadCancellation::default())
            .await
    }

    /// Reads a complete resource with an encoded-byte cap and cooperative
    /// cancellation. Callers must additionally reject late results by request
    /// generation because cancellation cannot interrupt every transport phase.
    #[cfg(feature = "3dgs")]
    pub(crate) async fn read_bytes_limited_cancellable(
        &self,
        uri: &str,
        max_bytes: u64,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
        let _ = (uri, max_bytes, cancellation);
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(reader) => {
                reader
                    .read_bytes_limited(uri, max_bytes, &cancellation)
                    .await
            }
            #[cfg(feature = "http")]
            Self::Http(reader) => {
                reader
                    .read_bytes_limited(uri, max_bytes, cancellation)
                    .await
            }
            #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
            Self::Unsupported => Err(Error::Platform(
                myth_core::PlatformError::FeatureNotEnabled("http".to_string()),
            )),
        }
    }

    /// Reads exactly `expected_bytes` into an owned final-format sink.
    ///
    /// Both file and HTTP transports reject an overlong chunk before exposing
    /// it to the sink and reject a short body at EOF. This path avoids keeping
    /// a complete encoded asset allocation beside the sink's final storage.
    #[cfg(feature = "3dgs-voxel")]
    pub(crate) async fn read_bytes_exact_into<S: AssetReadSink>(
        &self,
        uri: &str,
        expected_bytes: u64,
        sink: S,
    ) -> Result<S> {
        let cancellation = AssetReadCancellation::default();
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(reader) => {
                reader
                    .read_bytes_exact_into(uri, expected_bytes, &cancellation, sink)
                    .await
            }
            #[cfg(feature = "http")]
            Self::Http(reader) => {
                reader
                    .read_bytes_exact_into(uri, expected_bytes, cancellation, sink)
                    .await
            }
            #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
            Self::Unsupported => {
                let _ = (uri, expected_bytes, sink, cancellation);
                Err(Error::Platform(
                    myth_core::PlatformError::FeatureNotEnabled("http".to_string()),
                ))
            }
        }
    }
}

pub trait AssetSource: std::fmt::Debug + Send + Sync {
    fn uri(&self) -> Cow<'_, str>;

    fn filename(&self) -> Option<Cow<'_, str>>;

    fn is_http(&self) -> bool;
}

/// Owned snapshot of an [`AssetSource`] for background asset tasks.
#[cfg(feature = "3dgs")]
#[derive(Clone, Debug)]
#[cfg(feature = "3dgs")]
pub(crate) struct OwnedAssetSource {
    uri: String,
    filename: Option<String>,
    is_http: bool,
}

#[cfg(feature = "3dgs")]
impl OwnedAssetSource {
    pub(crate) fn new(source: &impl AssetSource) -> Self {
        Self {
            uri: source.uri().into_owned(),
            filename: source.filename().map(Cow::into_owned),
            is_http: source.is_http(),
        }
    }
}

#[cfg(feature = "3dgs")]
impl AssetSource for OwnedAssetSource {
    fn uri(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.uri)
    }

    fn filename(&self) -> Option<Cow<'_, str>> {
        self.filename.as_deref().map(Cow::Borrowed)
    }

    fn is_http(&self) -> bool {
        self.is_http
    }
}

impl AssetSource for str {
    fn uri(&self) -> Cow<'_, str> {
        Cow::Borrowed(self)
    }

    fn filename(&self) -> Option<Cow<'_, str>> {
        // Simple URL/path splitting logic
        // For URL "http://example.com/foo/bar.png" -> "bar.png"
        // For path "assets/bar.png" -> "bar.png"
        let name = self.rsplit(['/', '\\']).next().unwrap_or(self);
        // Handle possible URL query parameters "bar.png?v=1" -> "bar.png"
        let name = name.split('?').next().unwrap_or(name);
        if name.is_empty() {
            None
        } else {
            Some(Cow::Borrowed(name))
        }
    }

    fn is_http(&self) -> bool {
        self.starts_with("http://") || self.starts_with("https://")
    }
}

impl AssetSource for String {
    fn uri(&self) -> Cow<'_, str> {
        Cow::Borrowed(self)
    }

    fn filename(&self) -> Option<Cow<'_, str>> {
        self.as_str().filename()
    }

    fn is_http(&self) -> bool {
        self.as_str().is_http()
    }
}

impl AssetSource for &str {
    fn uri(&self) -> Cow<'_, str> {
        Cow::Borrowed(*self)
    }
    fn filename(&self) -> Option<Cow<'_, str>> {
        (**self).filename()
    }
    fn is_http(&self) -> bool {
        (**self).is_http()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AssetSource for Path {
    fn uri(&self) -> Cow<'_, str> {
        // Convert system path to generic URI format (forward slashes)
        Cow::Owned(self.to_string_lossy().replace('\\', "/"))
    }

    fn filename(&self) -> Option<Cow<'_, str>> {
        self.file_name().map(|s| s.to_string_lossy())
    }

    fn is_http(&self) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AssetSource for &Path {
    fn uri(&self) -> Cow<'_, str> {
        // Convert system path to generic URI format (forward slashes)
        Cow::Owned(self.to_string_lossy().replace('\\', "/"))
    }

    fn filename(&self) -> Option<Cow<'_, str>> {
        self.file_name().map(|s| s.to_string_lossy())
    }

    fn is_http(&self) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AssetSource for PathBuf {
    fn uri(&self) -> Cow<'_, str> {
        Cow::Owned(self.to_string_lossy().replace('\\', "/"))
    }

    fn filename(&self) -> Option<Cow<'_, str>> {
        self.file_name().map(|s| s.to_string_lossy())
    }

    fn is_http(&self) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AssetSource for &PathBuf {
    fn uri(&self) -> Cow<'_, str> {
        Cow::Owned(self.to_string_lossy().replace('\\', "/"))
    }

    fn filename(&self) -> Option<Cow<'_, str>> {
        self.file_name().map(|s| s.to_string_lossy())
    }

    fn is_http(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "3dgs")]
    use std::borrow::Cow;

    #[cfg(feature = "3dgs")]
    use super::{AssetSource, OwnedAssetSource};

    #[cfg(feature = "http")]
    use super::HttpAssetReader;

    #[cfg(feature = "http")]
    #[test]
    fn signed_http_source_query_is_inherited_only_by_relative_assets() {
        let reader =
            HttpAssetReader::new("https://example.com/scenes/meta.json?token=abc&v=1").unwrap();

        assert_eq!(
            reader.resolve_url("means_l.webp").unwrap().as_str(),
            "https://example.com/scenes/means_l.webp?token=abc&v=1"
        );
        assert_eq!(
            reader.resolve_url("means_l.webp?part=2").unwrap().as_str(),
            "https://example.com/scenes/means_l.webp?part=2"
        );
        assert_eq!(
            reader
                .resolve_url("https://cdn.example.net/means_l.webp")
                .unwrap()
                .as_str(),
            "https://cdn.example.net/means_l.webp"
        );
        assert_eq!(
            reader.resolve_url("/shared/means_l.webp").unwrap().as_str(),
            "https://example.com/shared/means_l.webp"
        );
    }

    #[cfg(feature = "3dgs")]
    #[derive(Debug)]
    #[cfg(feature = "3dgs")]
    struct CustomSource;

    #[cfg(feature = "3dgs")]
    impl AssetSource for CustomSource {
        fn uri(&self) -> Cow<'_, str> {
            Cow::Borrowed("opaque-source-identity")
        }

        fn filename(&self) -> Option<Cow<'_, str>> {
            Some(Cow::Borrowed("meta.json"))
        }

        fn is_http(&self) -> bool {
            true
        }
    }

    #[cfg(feature = "3dgs")]
    #[test]
    #[cfg(feature = "3dgs")]
    fn owned_source_preserves_custom_background_task_semantics() {
        let source = OwnedAssetSource::new(&CustomSource);
        assert_eq!(source.uri(), "opaque-source-identity");
        assert_eq!(source.filename().as_deref(), Some("meta.json"));
        assert!(source.is_http());
    }
}
