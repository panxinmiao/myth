use std::borrow::Cow;
#[cfg(all(target_arch = "wasm32", feature = "http"))]
use std::cell::{Cell, RefCell};
#[cfg(all(not(target_arch = "wasm32"), feature = "http"))]
use std::io::Read as _;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(all(target_arch = "wasm32", feature = "http"))]
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "http")]
use std::time::Duration;

#[cfg(feature = "http")]
use myth_core::AssetError;
use myth_core::{Error, Result};
#[cfg(not(target_arch = "wasm32"))]
use tokio::io::AsyncReadExt;
#[cfg(all(not(target_arch = "wasm32"), feature = "http"))]
use ureq::ResponseExt as _;
#[cfg(all(target_arch = "wasm32", feature = "http"))]
use wasm_bindgen::{JsCast as _, closure::Closure};
#[cfg(all(target_arch = "wasm32", feature = "http"))]
use wasm_bindgen_futures::JsFuture;

fn redact_url_suffix(source: &str) -> String {
    let Some(suffix_start) = source.find(['?', '#']) else {
        return source.to_string();
    };
    if suffix_start + 1 == source.len() {
        return source.to_string();
    }
    let marker = if source.as_bytes()[suffix_start] == b'?' {
        "?<redacted>"
    } else {
        "#<redacted>"
    };
    format!("{}{marker}", &source[..suffix_start])
}

fn redact_http_url_token(source: &str) -> Option<String> {
    let source = source.trim_start();
    let scheme_end = if source
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
    {
        7
    } else if source
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
    {
        8
    } else {
        return None;
    };

    let scheme_prefix_end = scheme_end - 2;
    let fail_closed = || format!("{}<redacted>", &source[..scheme_prefix_end]);

    // Remove URL userinfo without relying on the URL being otherwise valid.
    // If the remaining authority is not structurally trustworthy, retain only
    // the scheme. Trying to recover a host from malformed special URLs can
    // mistake credentials before an escaped separator for a hostname.
    let authority_end = source[scheme_end..]
        .find(['/', '\\', '?', '#'])
        .map_or(source.len(), |offset| scheme_end + offset);
    let userinfo_end = source[scheme_end..authority_end]
        .rfind('@')
        .map(|offset| scheme_end + offset + 1);
    let without_userinfo = userinfo_end.map_or_else(
        || source.to_string(),
        |host_start| format!("{}{}", &source[..scheme_end], &source[host_start..]),
    );
    let sanitized_authority_end = without_userinfo[scheme_end..]
        .find(['/', '\\', '?', '#'])
        .map_or(without_userinfo.len(), |offset| scheme_end + offset);
    let authority = &without_userinfo[scheme_end..sanitized_authority_end];
    if !is_safe_http_log_authority(authority) {
        return Some(fail_closed());
    }
    Some(redact_url_suffix(&without_userinfo))
}

fn is_safe_http_log_authority(authority: &str) -> bool {
    if authority.is_empty()
        || authority.contains(['@', '%', '/', '\\', '?', '#'])
        || authority.chars().any(char::is_whitespace)
    {
        return false;
    }

    if let Some(ipv6_end) = authority.find(']') {
        if !authority.starts_with('[') || ipv6_end == 1 {
            return false;
        }
        if authority[1..ipv6_end]
            .parse::<std::net::Ipv6Addr>()
            .is_err()
        {
            return false;
        }
        let suffix = &authority[ipv6_end + 1..];
        return suffix.is_empty()
            || suffix.strip_prefix(':').is_some_and(|port| {
                !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit())
            });
    }
    if authority.contains(['[', ']']) {
        return false;
    }

    match authority.rsplit_once(':') {
        Some((host, port)) => {
            !host.is_empty()
                && !host.contains(':')
                && !port.is_empty()
                && port.bytes().all(|byte| byte.is_ascii_digit())
        }
        None => true,
    }
}

fn redact_http_special_token(source: &str) -> Option<String> {
    let source = source.trim_start();
    let scheme_end = if source
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http:"))
    {
        5
    } else if source
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https:"))
    {
        6
    } else {
        return None;
    };
    let separator_count = source[scheme_end..]
        .chars()
        .take_while(|character| matches!(character, '/' | '\\'))
        .count();
    if separator_count > 0 {
        let suffix_start = scheme_end + separator_count;
        let normalized = format!(
            "{}//{}",
            &source[..scheme_end],
            source[suffix_start..].replace('\\', "/")
        );
        return Some(
            redact_http_url_token(&normalized)
                .expect("normalized HTTP special URL has a canonical authority prefix"),
        );
    }
    Some(format!("{}<redacted>", &source[..scheme_end]))
}

fn network_url_separator_count(source: &str) -> Option<usize> {
    let separator_count = source
        .chars()
        .take_while(|character| matches!(character, '/' | '\\'))
        .count();
    (separator_count >= 2).then_some(separator_count)
}

fn http_redacted_marker_len(source: &str) -> Option<usize> {
    ["http:<redacted>", "https:<redacted>"]
        .into_iter()
        .find(|marker| {
            source
                .get(..marker.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(marker))
        })
        .map(str::len)
}

fn diagnostic_token_end_after_marker(source: &str, marker_len: usize) -> usize {
    source[marker_len..]
        .char_indices()
        .find_map(|(index, character)| {
            (character.is_whitespace() || matches!(character, '"' | '\'' | '<' | '>'))
                .then_some(marker_len + index)
        })
        .unwrap_or(source.len())
}

fn redact_network_url_token(source: &str) -> Option<String> {
    let separator_count = network_url_separator_count(source)?;

    // WHATWG special URLs accept mixed and repeated slash/backslash network
    // prefixes. Collapse them before scrubbing so forms such as `/\\host` and
    // `////host` cannot hide userinfo from the diagnostic scanner.
    let normalized = format!("https://{}", source[separator_count..].replace('\\', "/"));
    let redacted = redact_http_url_token(&normalized)
        .expect("normalized network URL has a canonical HTTP authority prefix");
    Some(if redacted.starts_with("https://") {
        let network_url = redacted
            .strip_prefix("https:")
            .expect("canonical synthetic network URL retained its scheme");
        network_url.to_string()
    } else {
        "//<redacted>".to_string()
    })
}

/// Produces a source label that is safe to write to application logs.
///
/// HTTP(S) userinfo, query parameters, and fragments are removed. Native local
/// paths are preserved verbatim; on Web, relative asset URLs receive the same
/// query/fragment treatment as absolute URLs.
#[must_use]
pub fn asset_source_for_log(source: &str) -> String {
    if let Some(redacted) = redact_http_special_token(source) {
        return redacted;
    }
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(redacted) = redact_network_url_token(source) {
            return redacted;
        }
        return redact_url_suffix(source);
    }
    #[cfg(not(target_arch = "wasm32"))]
    source.to_string()
}

/// Produces a safe log label for a child asset reference.
///
/// Relative references inherit the security context of `parent`. When that
/// context is HTTP(S), a child query or fragment is sensitive even on native
/// targets and is therefore redacted independently from the parent's suffix.
#[must_use]
pub fn asset_reference_for_log(reference: &str, parent: &str) -> String {
    if let Some(redacted) = redact_http_special_token(reference) {
        return redacted;
    }
    let parent_is_web = redact_http_special_token(parent).is_some() || cfg!(target_arch = "wasm32");
    if parent_is_web {
        if let Some(redacted) = redact_network_url_token(reference) {
            return redacted;
        }
        return redact_url_suffix(reference);
    }
    asset_source_for_log(reference)
}

/// Removes asset URL secrets from a diagnostic before it is logged or stored.
///
/// `source` supplies context for relative signed URLs, while every absolute
/// HTTP(S) URL embedded in `diagnostic` is redacted independently.
#[must_use]
pub fn asset_diagnostic_for_log(diagnostic: &str, source: &str) -> String {
    let mut output = diagnostic.to_string();
    let source_is_web = redact_http_special_token(source).is_some() || cfg!(target_arch = "wasm32");
    if !source.is_empty() {
        let safe_source = asset_source_for_log(source);
        if safe_source != source {
            output = output.replace(source, &safe_source);
        }

        if source_is_web && let Some(query_start) = source.find('?') {
            let query_end = source[query_start..]
                .find('#')
                .map_or(source.len(), |offset| query_start + offset);
            let query = &source[query_start..query_end];
            if query.len() > 1 {
                output = output.replace(query, "?<redacted>");
            }
        }
        if source_is_web && let Some(fragment_start) = source.find('#') {
            let fragment = &source[fragment_start..];
            if fragment.len() > 1 {
                output = output.replace(fragment, "#<redacted>");
            }
        }
    }

    let mut redacted = String::with_capacity(output.len());
    let mut cursor = 0;
    while cursor < output.len() {
        let remainder = &output[cursor..];
        let normalized = remainder.to_ascii_lowercase();
        let http = normalized.find("http:");
        let https = normalized.find("https:");
        let Some(relative_start) = (match (http, https) {
            (Some(http), Some(https)) => Some(http.min(https)),
            (Some(http), None) => Some(http),
            (None, Some(https)) => Some(https),
            (None, None) => None,
        }) else {
            redacted.push_str(remainder);
            break;
        };
        let url_start = cursor + relative_start;
        redacted.push_str(&output[cursor..url_start]);

        let url_remainder = &output[url_start..];
        if let Some(marker_len) = http_redacted_marker_len(url_remainder) {
            redacted.push_str(&url_remainder[..marker_len]);
            cursor = url_start + diagnostic_token_end_after_marker(url_remainder, marker_len);
            continue;
        }
        let url_end = url_remainder
            .char_indices()
            .find_map(|(index, character)| {
                (index > 0
                    && (character.is_whitespace() || matches!(character, '"' | '\'' | '<' | '>')))
                .then_some(url_start + index)
            })
            .unwrap_or(output.len());
        let url = &output[url_start..url_end];
        redacted.push_str(
            &redact_http_special_token(url).expect("the scanner only yields HTTP(S) URL tokens"),
        );
        cursor = url_end;
    }
    if !source_is_web {
        return redacted;
    }

    let mut network_redacted = String::with_capacity(redacted.len());
    let mut cursor = 0;
    while cursor < redacted.len() {
        let remainder = &redacted[cursor..];
        let relative_start = remainder.char_indices().find_map(|(index, _)| {
            let candidate = &remainder[index..];
            network_url_separator_count(candidate)?;
            let boundary = index == 0
                || remainder[..index]
                    .chars()
                    .next_back()
                    .is_some_and(|character| {
                        character.is_whitespace()
                            || matches!(character, '"' | '\'' | '<' | '>' | '(' | ')' | '[' | ']')
                    });
            boundary.then_some(index)
        });
        let Some(relative_start) = relative_start else {
            network_redacted.push_str(remainder);
            break;
        };
        let url_start = cursor + relative_start;
        network_redacted.push_str(&redacted[cursor..url_start]);
        let url_remainder = &redacted[url_start..];
        if url_remainder.starts_with("//<redacted>") {
            network_redacted.push_str("//<redacted>");
            cursor =
                url_start + diagnostic_token_end_after_marker(url_remainder, "//<redacted>".len());
            continue;
        }
        let url_end = url_remainder
            .char_indices()
            .find_map(|(index, character)| {
                (index > 1
                    && (character.is_whitespace() || matches!(character, '"' | '\'' | '<' | '>')))
                .then_some(url_start + index)
            })
            .unwrap_or(redacted.len());
        let url = &redacted[url_start..url_end];
        network_redacted.push_str(
            &redact_network_url_token(url)
                .expect("the scanner only yields network-path URL tokens"),
        );
        cursor = url_end;
    }
    network_redacted
}

/// Validates a browser asset source after resolving it against the page URL.
///
/// Only HTTP(S) sources without embedded username/password credentials are
/// accepted. Error messages deliberately exclude both input URLs.
#[cfg(feature = "http")]
pub fn validate_http_asset_source(source: &str, base_url: &str) -> Result<()> {
    let base = url::Url::parse(base_url).map_err(|_| {
        Error::Asset(AssetError::Format(
            "browser base URL is invalid".to_string(),
        ))
    })?;
    validate_parsed_http_asset_url(&base)?;
    let resolved = base
        .join(source)
        .map_err(|_| Error::Asset(AssetError::Format("asset URL is invalid".to_string())))?;
    validate_parsed_http_asset_url(&resolved)?;
    validate_secure_http_transition(&base, &resolved)
}

#[cfg(not(feature = "http"))]
pub fn validate_http_asset_source(source: &str, base_url: &str) -> Result<()> {
    let _ = (source, base_url);
    Err(Error::Platform(
        myth_core::PlatformError::FeatureNotEnabled("http".to_string()),
    ))
}

#[cfg(feature = "http")]
fn validate_parsed_http_asset_url(url: &url::Url) -> Result<()> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(Error::Asset(AssetError::Format(
            "asset URL scheme must be HTTP or HTTPS".to_string(),
        )));
    }
    if url.host().is_none() {
        return Err(Error::Asset(AssetError::Format(
            "asset URL must contain a host".to_string(),
        )));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(Error::Asset(AssetError::Format(
            "asset URL must not contain embedded credentials".to_string(),
        )));
    }
    Ok(())
}

#[cfg(feature = "http")]
fn validate_secure_http_transition(base: &url::Url, resolved: &url::Url) -> Result<()> {
    if base.scheme() == "https" && resolved.scheme() == "http" {
        return Err(Error::Asset(AssetError::Format(
            "an HTTPS asset context cannot load an insecure HTTP URL".to_string(),
        )));
    }
    Ok(())
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
#[derive(Debug, Default)]
struct WebAbortBroadcast {
    next_id: Cell<u64>,
    controllers: RefCell<Vec<(u64, web_sys::AbortController)>>,
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
impl WebAbortBroadcast {
    fn register(self: &Rc<Self>) -> Result<WebAbortRegistration> {
        let controller = web_sys::AbortController::new().map_err(|_| {
            Error::Platform(myth_core::PlatformError::Wasm(
                "browser AbortController is unavailable".to_string(),
            ))
        })?;
        let mut id = self.next_id.get();
        let controllers = self.controllers.borrow();
        loop {
            id = id.wrapping_add(1);
            if !controllers.iter().any(|(active_id, _)| *active_id == id) {
                break;
            }
        }
        drop(controllers);
        self.next_id.set(id);
        self.controllers.borrow_mut().push((id, controller.clone()));
        Ok(WebAbortRegistration {
            broadcast: Rc::clone(self),
            id,
            controller,
        })
    }

    fn abort(&self) {
        let controllers = self
            .controllers
            .borrow()
            .iter()
            .map(|(_, controller)| controller.clone())
            .collect::<Vec<_>>();
        for controller in controllers {
            controller.abort();
        }
    }

    fn unregister(&self, id: u64) {
        self.controllers
            .borrow_mut()
            .retain(|(active_id, _)| *active_id != id);
    }
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
struct WebAbortRegistration {
    broadcast: Rc<WebAbortBroadcast>,
    id: u64,
    controller: web_sys::AbortController,
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
impl Drop for WebAbortRegistration {
    fn drop(&mut self) {
        self.broadcast.unregister(self.id);
    }
}

/// Cooperative cancellation token for asynchronous asset reads.
///
/// Built-in file and HTTP readers observe the token before I/O and between
/// streamed chunks. On Web, each Fetch request owns an independent browser
/// `AbortController`; cancelling a shared token broadcasts to all requests
/// currently using that token without coupling their individual timeouts.
#[derive(Clone, Debug)]
pub struct AssetReadCancellation {
    cancelled: Arc<AtomicBool>,
    #[cfg(all(target_arch = "wasm32", feature = "http"))]
    web_abort: Rc<WebAbortBroadcast>,
}

impl AssetReadCancellation {
    /// Creates a cancellation token in the active state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            #[cfg(all(target_arch = "wasm32", feature = "http"))]
            web_abort: Rc::new(WebAbortBroadcast::default()),
        }
    }

    /// Cancels this token and every in-flight read sharing it.
    ///
    /// Cancellation is idempotent and cannot be reset.
    #[inline]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        #[cfg(all(target_arch = "wasm32", feature = "http"))]
        self.web_abort.abort();
    }

    /// Returns whether cancellation has been requested.
    #[inline]
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    #[cfg(all(target_arch = "wasm32", feature = "http"))]
    fn web_abort(&self) -> Rc<WebAbortBroadcast> {
        Rc::clone(&self.web_abort)
    }
}

impl Default for AssetReadCancellation {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn asset_read_cancelled_error() -> Error {
    Error::Asset(myth_core::AssetError::Cancelled)
}

#[cfg(any(not(target_arch = "wasm32"), feature = "http"))]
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

#[cfg(feature = "http")]
const HTTP_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
#[cfg(feature = "http")]
const HTTP_READ_BUFFER_BYTES: usize = 64 * 1024;

#[cfg(feature = "http")]
fn http_transport_error(label: &str, requested: &url::Url, message: &str) -> Error {
    let message = asset_diagnostic_for_log(message, requested.as_str());
    Error::Asset(AssetError::Network(format!(
        "HTTP request failed for '{label}': {message}"
    )))
}

#[cfg(feature = "http")]
fn validate_final_http_url(requested: &url::Url, final_url: &str) -> Result<()> {
    let final_url = url::Url::parse(final_url).map_err(|_| {
        Error::Asset(AssetError::Format(
            "HTTP response URL is invalid".to_string(),
        ))
    })?;
    validate_parsed_http_asset_url(&final_url)?;
    validate_secure_http_transition(requested, &final_url)
}

#[cfg(feature = "http")]
trait HttpBodyTarget: Send + 'static {
    type Output: Send + 'static;

    fn accept_declared_length(&mut self, declared_bytes: Option<u64>) -> Result<()>;
    fn write_chunk(&mut self, chunk: &[u8]) -> Result<()>;
    fn finish(self) -> Result<Self::Output>;
}

#[cfg(feature = "http")]
struct VecHttpBodyTarget {
    bytes: Vec<u8>,
    max_bytes: Option<u64>,
    label: String,
}

#[cfg(feature = "http")]
impl VecHttpBodyTarget {
    fn new(label: String, max_bytes: Option<u64>) -> Self {
        Self {
            bytes: Vec::new(),
            max_bytes,
            label,
        }
    }
}

#[cfg(feature = "http")]
impl HttpBodyTarget for VecHttpBodyTarget {
    type Output = Vec<u8>;

    fn accept_declared_length(&mut self, declared_bytes: Option<u64>) -> Result<()> {
        if let (Some(actual), Some(max_bytes)) = (declared_bytes, self.max_bytes)
            && actual > max_bytes
        {
            return Err(size_limit_error(&self.label, actual, max_bytes));
        }
        let reserve = declared_bytes.unwrap_or(0).min(1024 * 1024) as usize;
        self.bytes.try_reserve_exact(reserve).map_err(|error| {
            Error::Asset(AssetError::InvalidData(format!(
                "unable to allocate HTTP read for asset '{}': {error}",
                self.label
            )))
        })
    }

    fn write_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        let next_len = self.bytes.len().checked_add(chunk.len()).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(format!(
                "asset '{}' byte length overflowed usize",
                self.label
            )))
        })?;
        if let Some(max_bytes) = self.max_bytes
            && next_len as u64 > max_bytes
        {
            return Err(size_limit_error(&self.label, next_len as u64, max_bytes));
        }
        self.bytes.try_reserve(chunk.len()).map_err(|error| {
            Error::Asset(AssetError::InvalidData(format!(
                "unable to grow HTTP read for asset '{}': {error}",
                self.label
            )))
        })?;
        self.bytes.extend_from_slice(chunk);
        Ok(())
    }

    fn finish(self) -> Result<Self::Output> {
        Ok(self.bytes)
    }
}

#[cfg(all(feature = "http", feature = "3dgs-voxel"))]
struct ExactHttpBodyTarget<S> {
    sink: S,
    bytes_read: u64,
    expected_bytes: u64,
    label: String,
}

#[cfg(all(feature = "http", feature = "3dgs-voxel"))]
impl<S: AssetReadSink> ExactHttpBodyTarget<S> {
    fn new(label: String, expected_bytes: u64, sink: S) -> Self {
        Self {
            sink,
            bytes_read: 0,
            expected_bytes,
            label,
        }
    }
}

#[cfg(all(feature = "http", feature = "3dgs-voxel"))]
impl<S: AssetReadSink> HttpBodyTarget for ExactHttpBodyTarget<S> {
    type Output = S;

    fn accept_declared_length(&mut self, declared_bytes: Option<u64>) -> Result<()> {
        if let Some(actual) = declared_bytes
            && actual > self.expected_bytes
        {
            return Err(exact_size_error(&self.label, actual, self.expected_bytes));
        }
        Ok(())
    }

    fn write_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        let next_len = self
            .bytes_read
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| exact_size_error(&self.label, u64::MAX, self.expected_bytes))?;
        if next_len > self.expected_bytes {
            return Err(exact_size_error(&self.label, next_len, self.expected_bytes));
        }
        self.sink.write_chunk(chunk)?;
        self.bytes_read = next_len;
        Ok(())
    }

    fn finish(self) -> Result<Self::Output> {
        if self.bytes_read != self.expected_bytes {
            return Err(exact_size_error(
                &self.label,
                self.bytes_read,
                self.expected_bytes,
            ));
        }
        Ok(self.sink)
    }
}

#[cfg(all(feature = "http", not(target_arch = "wasm32")))]
async fn read_http_body_native<T, C>(
    requested: url::Url,
    label: String,
    is_cancelled: C,
    target: T,
) -> Result<T::Output>
where
    T: HttpBodyTarget,
    C: Fn() -> bool + Send + 'static,
{
    tokio::task::spawn_blocking(move || {
        if is_cancelled() {
            return Err(asset_read_cancelled_error());
        }

        let request = ureq::get(requested.as_str())
            .config()
            .timeout_global(Some(HTTP_REQUEST_TIMEOUT))
            .https_only(requested.scheme() == "https")
            .http_status_as_error(false)
            .build();
        let response = request.call();
        if is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let mut response = response
            .map_err(|error| http_transport_error(&label, &requested, &error.to_string()))?;
        validate_final_http_url(&requested, &response.get_uri().to_string())?;
        if !response.status().is_success() {
            return Err(Error::Asset(AssetError::HttpResponse {
                status: response.status().as_u16(),
            }));
        }
        if is_cancelled() {
            return Err(asset_read_cancelled_error());
        }

        let declared_bytes = response
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok());
        let mut target = target;
        target.accept_declared_length(declared_bytes)?;
        let mut reader = response.body_mut().as_reader();
        let mut buffer = vec![0_u8; HTTP_READ_BUFFER_BYTES];
        loop {
            if is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            let read = reader.read(&mut buffer);
            if is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            let read =
                read.map_err(|error| http_transport_error(&label, &requested, &error.to_string()))?;
            if read == 0 {
                break;
            }
            target.write_chunk(&buffer[..read])?;
        }
        if is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        target.finish()
    })
    .await
    .map_err(|error| Error::Asset(AssetError::TaskJoin(error.to_string())))?
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
struct WebRequestGuard {
    window: web_sys::Window,
    timeout_handle: i32,
    _timeout_callback: Closure<dyn FnMut()>,
    controller: web_sys::AbortController,
    _registration: Option<WebAbortRegistration>,
    completed: bool,
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
impl WebRequestGuard {
    fn new(
        window: web_sys::Window,
        controller: web_sys::AbortController,
        registration: Option<WebAbortRegistration>,
    ) -> Result<Self> {
        let timeout_controller = controller.clone();
        let timeout_callback = Closure::wrap(Box::new(move || {
            timeout_controller.abort();
        }) as Box<dyn FnMut()>);
        let timeout_millis = i32::try_from(HTTP_REQUEST_TIMEOUT.as_millis()).map_err(|_| {
            Error::Platform(myth_core::PlatformError::Wasm(
                "HTTP timeout does not fit the browser timer API".to_string(),
            ))
        })?;
        let timeout_handle = window
            .set_timeout_with_callback_and_timeout_and_arguments_0(
                timeout_callback.as_ref().unchecked_ref(),
                timeout_millis,
            )
            .map_err(|_| {
                Error::Platform(myth_core::PlatformError::Wasm(
                    "unable to arm HTTP request timeout".to_string(),
                ))
            })?;
        Ok(Self {
            window,
            timeout_handle,
            _timeout_callback: timeout_callback,
            controller,
            _registration: registration,
            completed: false,
        })
    }

    fn complete(&mut self) {
        self.completed = true;
    }
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
impl Drop for WebRequestGuard {
    fn drop(&mut self) {
        self.window.clear_timeout_with_handle(self.timeout_handle);
        if !self.completed {
            self.controller.abort();
        }
    }
}

#[cfg(all(target_arch = "wasm32", feature = "http"))]
async fn read_http_body_web<T, C>(
    requested: url::Url,
    label: String,
    abort: Option<Rc<WebAbortBroadcast>>,
    is_cancelled: C,
    target: T,
) -> Result<T::Output>
where
    T: HttpBodyTarget,
    C: Fn() -> bool,
{
    if is_cancelled() {
        return Err(asset_read_cancelled_error());
    }
    let registration = abort.map(|broadcast| broadcast.register()).transpose()?;
    let controller = if let Some(registration) = registration.as_ref() {
        registration.controller.clone()
    } else {
        web_sys::AbortController::new().map_err(|_| {
            Error::Platform(myth_core::PlatformError::Wasm(
                "browser AbortController is unavailable".to_string(),
            ))
        })?
    };
    if is_cancelled() {
        controller.abort();
        return Err(asset_read_cancelled_error());
    }

    let window = web_sys::window().ok_or_else(|| {
        Error::Platform(myth_core::PlatformError::Wasm(
            "browser window is unavailable".to_string(),
        ))
    })?;
    let mut guard = WebRequestGuard::new(window.clone(), controller.clone(), registration)?;
    let init = web_sys::RequestInit::new();
    init.set_method("GET");
    init.set_mode(web_sys::RequestMode::Cors);
    init.set_credentials(web_sys::RequestCredentials::SameOrigin);
    // Fetch does not expose a redirect target before following it. Fail closed
    // for HTTPS requests so a downgrade cannot leave the secure transport;
    // direct/final URLs are still validated below.
    if requested.scheme() == "https" {
        init.set_redirect(web_sys::RequestRedirect::Error);
    }
    init.set_signal(Some(&controller.signal()));
    let request =
        web_sys::Request::new_with_str_and_init(requested.as_str(), &init).map_err(|_| {
            Error::Asset(AssetError::Format(
                "unable to construct browser HTTP request".to_string(),
            ))
        })?;
    let response = JsFuture::from(window.fetch_with_request(&request)).await;
    if is_cancelled() {
        controller.abort();
        return Err(asset_read_cancelled_error());
    }
    let response = response
        .map_err(|error| {
            let message = error
                .as_string()
                .unwrap_or_else(|| "browser Fetch failed".to_string());
            http_transport_error(&label, &requested, &message)
        })?
        .dyn_into::<web_sys::Response>()
        .map_err(|_| {
            Error::Asset(AssetError::Network(
                "browser Fetch returned a non-response value".to_string(),
            ))
        })?;
    validate_final_http_url(&requested, &response.url())?;
    if !response.ok() {
        return Err(Error::Asset(AssetError::HttpResponse {
            status: response.status(),
        }));
    }
    if is_cancelled() {
        controller.abort();
        return Err(asset_read_cancelled_error());
    }

    // Browser Fetch exposes a decoded body stream, while Content-Length can
    // still describe the compressed entity. Decoded chunks remain the
    // authoritative length check on Web.
    let mut target = target;
    target.accept_declared_length(None)?;
    let body = response.body().ok_or_else(|| {
        Error::Asset(AssetError::Network(
            "browser HTTP response has no readable body".to_string(),
        ))
    })?;
    let reader = body
        .get_reader()
        .unchecked_into::<web_sys::ReadableStreamDefaultReader>();
    let mut buffer = vec![0_u8; HTTP_READ_BUFFER_BYTES];
    loop {
        if is_cancelled() {
            controller.abort();
            return Err(asset_read_cancelled_error());
        }
        let result = JsFuture::from(reader.read()).await;
        if is_cancelled() {
            controller.abort();
            return Err(asset_read_cancelled_error());
        }
        let result = result.map_err(|error| {
            let message = error
                .as_string()
                .unwrap_or_else(|| "browser response stream failed".to_string());
            http_transport_error(&label, &requested, &message)
        })?;
        let done = js_sys::Reflect::get(&result, &wasm_bindgen::JsValue::from_str("done"))
            .map_err(|_| {
                Error::Asset(AssetError::Network(
                    "browser response stream returned an invalid result".to_string(),
                ))
            })?
            .as_bool()
            .unwrap_or(false);
        if done {
            break;
        }
        let value = js_sys::Reflect::get(&result, &wasm_bindgen::JsValue::from_str("value"))
            .map_err(|_| {
                Error::Asset(AssetError::Network(
                    "browser response stream returned an invalid chunk".to_string(),
                ))
            })?;
        let chunk = js_sys::Uint8Array::new(&value);
        let mut offset = 0_u32;
        while offset < chunk.length() {
            if is_cancelled() {
                controller.abort();
                return Err(asset_read_cancelled_error());
            }
            let read = (chunk.length() - offset).min(HTTP_READ_BUFFER_BYTES as u32);
            chunk
                .subarray(offset, offset + read)
                .copy_to(&mut buffer[..read as usize]);
            target.write_chunk(&buffer[..read as usize])?;
            offset += read;
        }
    }
    if is_cancelled() {
        controller.abort();
        return Err(asset_read_cancelled_error());
    }
    let output = target.finish()?;
    guard.complete();
    Ok(output)
}

/// Asset reader trait.
/// Supports asynchronous reading of local files and network resources.
pub trait AssetReader: Send + Sync {
    /// Asynchronously read resource bytes.
    #[cfg(not(target_arch = "wasm32"))]
    fn read_bytes(&self, uri: &str) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send;

    /// Asynchronously reads resource bytes with cooperative cancellation.
    ///
    /// The default implementation checks before and after the legacy
    /// [`read_bytes`](Self::read_bytes) call. Built-in readers override this to
    /// observe cancellation while streaming the resource.
    #[cfg(not(target_arch = "wasm32"))]
    fn read_bytes_cancellable<'a>(
        &'a self,
        uri: &'a str,
        cancellation: AssetReadCancellation,
    ) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send + 'a {
        async move {
            if cancellation.is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            let result = self.read_bytes(uri).await;
            if cancellation.is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            result
        }
    }

    /// On WASM, Futures do not need to be `Send`.
    #[cfg(target_arch = "wasm32")]
    fn read_bytes(&self, uri: &str) -> impl std::future::Future<Output = Result<Vec<u8>>>;

    /// WASM counterpart of [`AssetReader::read_bytes_cancellable`].
    #[cfg(target_arch = "wasm32")]
    fn read_bytes_cancellable<'a>(
        &'a self,
        uri: &'a str,
        cancellation: AssetReadCancellation,
    ) -> impl std::future::Future<Output = Result<Vec<u8>>> + 'a {
        async move {
            if cancellation.is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            let result = self.read_bytes(uri).await;
            if cancellation.is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            result
        }
    }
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

    async fn read_bytes_cancellable_inner(
        &self,
        uri: &str,
        max_bytes: Option<u64>,
        cancellation: &AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let path = self.root_path.join(uri);
        let file = tokio::fs::File::open(&path).await;
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let mut file = file?;
        let metadata = file.metadata().await;
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let declared_size = metadata?.len();
        if let Some(max_bytes) = max_bytes
            && declared_size > max_bytes
        {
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
                return Err(asset_read_cancelled_error());
            }
            let read = file.read(&mut chunk).await;
            if cancellation.is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            let read = read?;
            if read == 0 {
                break;
            }
            let next_len = bytes.len().checked_add(read).ok_or_else(|| {
                Error::Asset(myth_core::AssetError::InvalidData(format!(
                    "asset '{uri}' byte length overflowed usize"
                )))
            })?;
            if let Some(max_bytes) = max_bytes
                && next_len as u64 > max_bytes
            {
                return Err(size_limit_error(uri, next_len as u64, max_bytes));
            }
            bytes.try_reserve(read).map_err(|error| {
                Error::Asset(myth_core::AssetError::InvalidData(format!(
                    "unable to grow bounded read for asset '{uri}': {error}"
                )))
            })?;
            bytes.extend_from_slice(&chunk[..read]);
        }
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        Ok(bytes)
    }

    #[cfg(feature = "3dgs")]
    async fn read_bytes_limited(
        &self,
        uri: &str,
        max_bytes: u64,
        cancellation: &AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        self.read_bytes_cancellable_inner(uri, Some(max_bytes), cancellation)
            .await
    }

    #[cfg(feature = "3dgs-voxel")]
    async fn read_bytes_exact_into<S: AssetReadSink>(
        &self,
        uri: &str,
        expected_bytes: u64,
        cancellation: &AssetReadCancellation,
        mut sink: S,
    ) -> Result<S> {
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let path = self.root_path.join(uri);
        let file = tokio::fs::File::open(&path).await;
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let mut file = file?;
        let metadata = file.metadata().await;
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let declared_size = metadata?.len();
        if declared_size != expected_bytes {
            return Err(exact_size_error(uri, declared_size, expected_bytes));
        }

        let mut bytes_read = 0u64;
        let mut chunk = vec![0_u8; 64 * 1024];
        loop {
            if cancellation.is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            let read = file.read(&mut chunk).await;
            if cancellation.is_cancelled() {
                return Err(asset_read_cancelled_error());
            }
            let read = read?;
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

        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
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

    async fn read_bytes_cancellable(
        &self,
        uri: &str,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        self.read_bytes_cancellable_inner(uri, None, &cancellation)
            .await
    }
}

/// HTTP network asset reader.
///
/// Uses `ureq` on native and the browser Fetch API on WASM. Every request has
/// an end-to-end deadline, validates its final redirect URL, and streams
/// through a fixed-size local buffer.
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
        #[cfg(target_arch = "wasm32")]
        {
            let window = web_sys::window().ok_or_else(|| {
                Error::Platform(myth_core::PlatformError::Wasm(
                    "browser window is unavailable".to_string(),
                ))
            })?;
            let page_url = window.location().href().map_err(|_| {
                Error::Platform(myth_core::PlatformError::Wasm(
                    "browser page URL is unavailable".to_string(),
                ))
            })?;
            validate_http_asset_source(url_str, &page_url)?;
        }

        let url = url::Url::parse(url_str)
            .map_err(|_| Error::Asset(AssetError::Format("asset URL is invalid".to_string())))?;
        validate_parsed_http_asset_url(&url)?;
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
        let reference = uri.trim_start();
        let relative_reference =
            !reference.starts_with(['/', '\\']) && url::Url::parse(reference).is_err();
        let mut url = self
            .root_url
            .join(uri)
            .map_err(|e| Error::Asset(AssetError::Format(format!("URL join error: {e}"))))?;
        let same_origin = url.origin() == self.root_url.origin();
        if relative_reference && same_origin && url.query().is_none() {
            url.set_query(self.root_url.query());
        }
        validate_parsed_http_asset_url(&url)?;
        validate_secure_http_transition(&self.root_url, &url)?;
        Ok(url)
    }

    async fn read_bytes_full(&self, uri: &str) -> Result<Vec<u8>> {
        let url = self.resolve_url(uri)?;
        let label = asset_reference_for_log(uri, self.root_url.as_str());
        let target = VecHttpBodyTarget::new(label.clone(), None);
        #[cfg(not(target_arch = "wasm32"))]
        {
            read_http_body_native(url, label, || false, target).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            read_http_body_web(url, label, None, || false, target).await
        }
    }

    async fn read_bytes_cancellable_inner(
        &self,
        uri: &str,
        max_bytes: Option<u64>,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let url = self.resolve_url(uri)?;
        let label = asset_reference_for_log(uri, self.root_url.as_str());
        let target = VecHttpBodyTarget::new(label.clone(), max_bytes);
        #[cfg(not(target_arch = "wasm32"))]
        {
            read_http_body_native(url, label, move || cancellation.is_cancelled(), target).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            let abort = cancellation.web_abort();
            read_http_body_web(
                url,
                label,
                Some(abort),
                move || cancellation.is_cancelled(),
                target,
            )
            .await
        }
    }

    #[cfg(feature = "3dgs")]
    async fn read_bytes_limited(
        &self,
        uri: &str,
        max_bytes: u64,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        self.read_bytes_cancellable_inner(uri, Some(max_bytes), cancellation)
            .await
    }

    #[cfg(feature = "3dgs-voxel")]
    async fn read_bytes_exact_into<S: AssetReadSink>(
        &self,
        uri: &str,
        expected_bytes: u64,
        cancellation: AssetReadCancellation,
        sink: S,
    ) -> Result<S> {
        if cancellation.is_cancelled() {
            return Err(asset_read_cancelled_error());
        }
        let url = self.resolve_url(uri)?;
        let label = asset_reference_for_log(uri, self.root_url.as_str());
        let target = ExactHttpBodyTarget::new(label.clone(), expected_bytes, sink);
        #[cfg(not(target_arch = "wasm32"))]
        {
            read_http_body_native(url, label, move || cancellation.is_cancelled(), target).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            let abort = cancellation.web_abort();
            read_http_body_web(
                url,
                label,
                Some(abort),
                move || cancellation.is_cancelled(),
                target,
            )
            .await
        }
    }
}

#[cfg(feature = "http")]
impl AssetReader for HttpAssetReader {
    async fn read_bytes(&self, uri: &str) -> Result<Vec<u8>> {
        self.read_bytes_full(uri).await
    }

    async fn read_bytes_cancellable(
        &self,
        uri: &str,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        self.read_bytes_cancellable_inner(uri, None, cancellation)
            .await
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
                let window = web_sys::window().ok_or_else(|| {
                    Error::Platform(myth_core::PlatformError::Wasm(
                        "browser window is unavailable".to_string(),
                    ))
                })?;
                let page_url = window.location().href().map_err(|_| {
                    Error::Platform(myth_core::PlatformError::Wasm(
                        "browser page URL is unavailable".to_string(),
                    ))
                })?;
                validate_http_asset_source(&uri, &page_url)?;
                let base = url::Url::parse(&page_url).map_err(|_| {
                    Error::Platform(myth_core::PlatformError::Wasm(
                        "browser page URL is invalid".to_string(),
                    ))
                })?;
                let full_uri = base.join(&uri).map_err(|_| {
                    Error::Asset(AssetError::Format("asset URL is invalid".to_string()))
                })?;

                Ok(Self::Http(Arc::new(HttpAssetReader::new(
                    full_uri.as_str(),
                )?)))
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

    /// Asynchronously reads byte data with cooperative cancellation.
    ///
    /// Clones of `cancellation` identify one logical read job. Calling
    /// [`AssetReadCancellation::cancel`] stops all built-in reads currently
    /// sharing that token; it does not affect reads using another token.
    pub async fn read_bytes_cancellable(
        &self,
        uri: &str,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>> {
        #[cfg(all(target_arch = "wasm32", not(feature = "http")))]
        let _ = (uri, cancellation);
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(reader) => reader.read_bytes_cancellable(uri, cancellation).await,
            #[cfg(feature = "http")]
            Self::Http(reader) => reader.read_bytes_cancellable(uri, cancellation).await,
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
        // Strip query/fragment first: signed query values can themselves
        // contain slashes and must not be mistaken for path separators.
        let path = if self.is_http() || cfg!(target_arch = "wasm32") {
            self.split(['?', '#']).next().unwrap_or(self)
        } else {
            self
        };
        let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
        if name.is_empty() {
            None
        } else {
            Some(Cow::Borrowed(name))
        }
    }

    fn is_http(&self) -> bool {
        let source = self.trim_start();
        source
            .get(..5)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http:"))
            || source
                .get(..6)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https:"))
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
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(any(feature = "http", feature = "3dgs"))]
    use super::AssetSource;
    #[cfg(feature = "3dgs")]
    use super::OwnedAssetSource;
    #[cfg(not(target_arch = "wasm32"))]
    use super::{AssetReadCancellation, AssetReader, Error, Result};

    #[cfg(feature = "http")]
    use super::{
        HttpAssetReader, asset_diagnostic_for_log, asset_reference_for_log, asset_source_for_log,
        validate_http_asset_source,
    };

    #[cfg(not(target_arch = "wasm32"))]
    struct DefaultCancellationProbe {
        calls: AtomicUsize,
        cancellation: AssetReadCancellation,
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl AssetReader for DefaultCancellationProbe {
        async fn read_bytes(&self, _uri: &str) -> Result<Vec<u8>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.cancellation.cancel();
            Ok(vec![1])
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn default_cancellable_reader_checks_before_and_after_legacy_read() {
        let pre_cancelled = AssetReadCancellation::new();
        pre_cancelled.cancel();
        let reader = DefaultCancellationProbe {
            calls: AtomicUsize::new(0),
            cancellation: pre_cancelled.clone(),
        };
        let result = reader
            .read_bytes_cancellable("asset.bin", pre_cancelled)
            .await;
        assert!(matches!(
            result,
            Err(Error::Asset(myth_core::AssetError::Cancelled))
        ));
        assert_eq!(reader.calls.load(Ordering::Relaxed), 0);

        let cancelled_during_read = AssetReadCancellation::new();
        let reader = DefaultCancellationProbe {
            calls: AtomicUsize::new(0),
            cancellation: cancelled_during_read.clone(),
        };
        let result = reader
            .read_bytes_cancellable("asset.bin", cancelled_during_read)
            .await;
        assert!(matches!(
            result,
            Err(Error::Asset(myth_core::AssetError::Cancelled))
        ));
        assert_eq!(reader.calls.load(Ordering::Relaxed), 1);
    }

    #[cfg(feature = "http")]
    #[test]
    fn relative_web_asset_reference_redacts_its_own_secret_suffix() {
        let parent = "https://assets.example/scenes/meta.json?parent_token=secret";
        let child = "streams/means.webp?child_token=private#fragment";
        let label = asset_reference_for_log(child, parent);
        assert_eq!(label, "streams/means.webp?<redacted>");
        assert!(!label.contains("child_token"));
        assert!(!label.contains("private"));
        assert!(!label.contains("fragment"));
    }

    #[cfg(feature = "http")]
    #[test]
    fn signed_http_source_query_is_inherited_only_by_relative_assets() {
        let source = "https://example.com/scenes/lod-meta.json?signature=abc/def";
        assert_eq!(source.filename().as_deref(), Some("lod-meta.json"));
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!("scene#1.sog".filename().as_deref(), Some("scene#1.sog"));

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
            reader
                .resolve_url("//cdn.example.net/means_l.webp")
                .unwrap()
                .as_str(),
            "https://cdn.example.net/means_l.webp"
        );
        assert_eq!(
            reader
                .resolve_url(r"\\cdn.example.net\means_l.webp")
                .unwrap()
                .as_str(),
            "https://cdn.example.net/means_l.webp"
        );
        assert_eq!(
            reader.resolve_url("/shared/means_l.webp").unwrap().as_str(),
            "https://example.com/shared/means_l.webp"
        );
        assert!(
            reader
                .resolve_url("http://example.com/insecure/means_l.webp")
                .is_err()
        );
    }

    #[cfg(feature = "http")]
    #[test]
    fn web_asset_urls_reject_credentials_and_never_expose_secrets_in_diagnostics() {
        let base = "https://viewer.example/app/index.html";
        for source in [
            "https://user:password@assets.example/scene.sog",
            "//user:password@assets.example/scene.sog",
            "ftp://assets.example/scene.sog",
            "http://assets.example/scene.sog",
        ] {
            assert!(validate_http_asset_source(source, base).is_err());
        }
        for source in [
            "https://assets.example/scene.sog?signature=secret#private",
            "../scene.sog?signature=secret",
        ] {
            assert!(validate_http_asset_source(source, base).is_ok());
        }

        let source = "https://user:password@assets.example/scene.sog?signature=secret#private";
        assert_eq!(
            asset_source_for_log(source),
            "https://assets.example/scene.sog?<redacted>"
        );
        assert_eq!(
            asset_source_for_log(
                r" HTTPS:\\user:password@assets.example\scene.sog?signature=secret"
            ),
            "HTTPS://assets.example/scene.sog?<redacted>"
        );
        assert_eq!(
            asset_source_for_log(
                r"https://audituser:auditpass\\@assets.example/scene.sog?signature=secret"
            ),
            "https:<redacted>"
        );
        assert_eq!(
            asset_source_for_log(
                "https://audituser:auditpass%40assets.example/scene.sog?signature=secret"
            ),
            "https:<redacted>"
        );
        let diagnostic = format!(
            "failed '{source}'; child https://user:password@[::1]/chunk.webp?signature=secret; malformed https:\\\\user:password@cdn.example\\chunk?signature=secret; malformed-authority https://audituser:auditpass\\@cdn.example/chunk?signature=secret; network '//user:password@cdn.example/chunk?signature=secret'; mixed '/\\user:password@cdn.example\\chunk?signature=secret'; repeated '////user:password@cdn.example/chunk?signature=secret'; broken '/\\audituser:auditpass\\@cdn.example/chunk?signature=secret'"
        );
        let redacted = asset_diagnostic_for_log(&diagnostic, source);
        assert!(!redacted.contains("user"));
        assert!(!redacted.contains("password"));
        assert!(!redacted.contains("secret"));
        assert!(!redacted.contains("private"));
        assert_eq!(redacted.matches("?<redacted>").count(), 6);
        assert_eq!(asset_diagnostic_for_log(&redacted, ""), redacted);
        assert_eq!(asset_diagnostic_for_log(&redacted, source), redacted);
        let spoofed_markers = asset_diagnostic_for_log(
            "bad https:<redacted>?signature=secret and //<redacted>?signature=secret",
            source,
        );
        assert!(!spoofed_markers.contains("signature"));
        assert!(!spoofed_markers.contains("secret"));
    }

    #[cfg(feature = "3dgs")]
    #[derive(Debug)]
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
    fn owned_source_preserves_custom_background_task_semantics() {
        let source = OwnedAssetSource::new(&CustomSource);
        assert_eq!(source.uri(), "opaque-source-identity");
        assert_eq!(source.filename().as_deref(), Some("meta.json"));
        assert!(source.is_http());
    }
}
