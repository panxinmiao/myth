use std::time::Duration;

use myth_core::{AssetError, Error};

/// Immediate transport retries shared by streamed Gaussian backends.
///
/// One initial attempt plus these two retries forms a bounded burst. A still
/// demanded non-bootstrap resource may be retried again only after the longer
/// recovery interval chosen by its scheduler.
pub(crate) const STREAM_TRANSPORT_RETRY_LIMIT: u8 = 2;
pub(crate) const STREAM_TRANSPORT_RETRY_BACKOFF_FACTORS: [u32; STREAM_TRANSPORT_RETRY_LIMIT
    as usize] = [1, 4];
pub(crate) const STREAM_TRANSPORT_RECOVERY_FACTOR: u32 = 20;

#[cfg(not(test))]
pub(crate) const STREAM_TRANSPORT_RETRY_BASE_DELAY: Duration = Duration::from_millis(250);
#[cfg(test)]
pub(crate) const STREAM_TRANSPORT_RETRY_BASE_DELAY: Duration = Duration::from_millis(25);

/// Returns whether a failed operation can plausibly succeed without changing
/// its immutable input bytes or decode contract.
///
/// A Range response can carry a temporary HTTP status instead of asset bytes.
/// Cancellation, invalid ranges or headers on successful responses, integrity
/// failures, and format or codec errors are terminal. MGS and Streamed SOG
/// share this classification.
#[inline]
pub(crate) fn is_transient_stream_transport_error(error: &Error) -> bool {
    matches!(
        error,
        Error::Asset(
            AssetError::Io(_)
                | AssetError::Network(_)
                | AssetError::HttpResponse { .. }
                | AssetError::HttpRangeResponse {
                    status: 408 | 429 | 500 | 502..=504,
                    ..
                }
                | AssetError::TaskJoin(_)
        )
    )
}

#[inline]
pub(crate) fn stream_transport_retry_delay(base: Duration, retries_used: u8) -> Option<Duration> {
    STREAM_TRANSPORT_RETRY_BACKOFF_FACTORS
        .get(usize::from(retries_used))
        .map(|factor| base.saturating_mul(*factor))
}

#[inline]
pub(crate) fn stream_transport_recovery_delay(base: Duration) -> Duration {
    base.saturating_mul(STREAM_TRANSPORT_RECOVERY_FACTOR)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn wait_for_stream_transport_retry(delay: Duration) {
    tokio::time::sleep(delay).await;
}

#[cfg(target_arch = "wasm32")]
pub(crate) async fn wait_for_stream_transport_retry(delay: Duration) {
    let milliseconds = delay.as_millis().clamp(1, i32::MAX as u128) as i32;
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        web_sys::window()
            .expect("stream retry requires a browser Window")
            .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, milliseconds)
            .expect("stream retry timer could not be scheduled");
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    #[test]
    fn transport_retry_classification_excludes_deterministic_failures() {
        assert!(is_transient_stream_transport_error(&Error::Asset(
            AssetError::Io(io::Error::other("temporary"))
        )));
        assert!(is_transient_stream_transport_error(&Error::Asset(
            AssetError::Network("temporary".to_owned())
        )));
        assert!(is_transient_stream_transport_error(&Error::Asset(
            AssetError::HttpResponse { status: 503 }
        )));
        assert!(is_transient_stream_transport_error(&Error::Asset(
            AssetError::TaskJoin("worker".to_owned())
        )));

        for error in [
            AssetError::Cancelled,
            AssetError::Format("bad manifest".to_owned()),
            AssetError::InvalidData("bad bytes".to_owned()),
            AssetError::HttpRangeResponse {
                status: 200,
                reason: "Range ignored".to_owned(),
            },
            AssetError::HttpRangeResponse {
                status: 206,
                reason: "Content-Range mismatch".to_owned(),
            },
            AssetError::HttpRangeResponse {
                status: 416,
                reason: "Range is not satisfiable".to_owned(),
            },
        ] {
            assert!(!is_transient_stream_transport_error(&Error::Asset(error)));
        }
    }

    #[test]
    fn shared_retry_curve_is_bounded_and_exponential() {
        let base = Duration::from_millis(15);
        assert_eq!(
            stream_transport_retry_delay(base, 0),
            Some(Duration::from_millis(15))
        );
        assert_eq!(
            stream_transport_retry_delay(base, 1),
            Some(Duration::from_millis(60))
        );
        assert_eq!(stream_transport_retry_delay(base, 2), None);
        assert_eq!(
            stream_transport_recovery_delay(base),
            Duration::from_millis(300)
        );
    }
}
