//! Local model credentials, separate from scene, project and preference files.
//!
//! Windows uses the current user's Credential Manager with machine-local
//! persistence. Other platforms retain session/environment authentication.

use sha2::{Digest, Sha256};

use super::AgentConfig;

// Windows CRED_MAX_CREDENTIAL_BLOB_SIZE. Do not silently truncate a credential.
const MAX_SAVED_KEY_BYTES: usize = 2560;
const TARGET_PREFIX: &str = "MythEditor/Agent/v1/";

/// Canonical identity shared by saved credentials and local connection settings.
/// Host case, default ports, trailing slashes and API-root/chat-endpoint forms
/// normalize together. Distinct schemes, ports and API paths remain isolated.
pub fn normalize_endpoint(base_url: &str) -> Result<String, String> {
    let config = AgentConfig {
        base_url: base_url.into(),
        ..AgentConfig::default()
    };
    let mut endpoint = config.endpoint()?;
    let path = endpoint.path().trim_end_matches('/').to_owned();
    endpoint.set_path(&path);
    Ok(endpoint.to_string())
}

#[must_use]
pub const fn is_supported() -> bool {
    cfg!(windows)
}

/// Read only this endpoint's entry. Never enumerate unrelated credentials.
/// This local OS call may block; callers should use their blocking worker.
pub fn load(base_url: &str) -> Result<Option<String>, String> {
    load_with(&platform::Backend, base_url)
}

/// Save or replace this endpoint's key in the current user's OS credential set.
/// No fallback writes a key into preferences or a project file.
pub fn save(base_url: &str, key: &str) -> Result<(), String> {
    save_with(&platform::Backend, base_url, key)
}

/// Forget this endpoint's key. A missing entry already satisfies the request.
pub fn delete(base_url: &str) -> Result<(), String> {
    delete_with(&platform::Backend, base_url)
}

fn target_name(base_url: &str) -> Result<String, String> {
    let endpoint = normalize_endpoint(base_url)?;
    // Hashing keeps internal proxy paths out of the OS credential entry name
    // and bounds the Windows target length, without merging distinct services.
    Ok(format!(
        "{TARGET_PREFIX}{:x}",
        Sha256::digest(endpoint.as_bytes())
    ))
}

fn valid_key(key: &[u8]) -> bool {
    !key.is_empty() && key.len() <= MAX_SAVED_KEY_BYTES && key.iter().all(u8::is_ascii_graphic)
}

fn load_with(backend: &impl CredentialBackend, base_url: &str) -> Result<Option<String>, String> {
    let target = target_name(base_url)?;
    let Some(bytes) = backend.read(&target).map_err(|e| e.message("read"))? else {
        return Ok(None);
    };
    if !valid_key(&bytes) {
        return Err("The saved API key is invalid. Forget it and save a replacement.".into());
    }
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| "The saved API key is invalid. Forget it and save a replacement.".into())
}

fn save_with(backend: &impl CredentialBackend, base_url: &str, key: &str) -> Result<(), String> {
    let target = target_name(base_url)?;
    if !valid_key(key.as_bytes()) {
        return Err(format!(
            "A saved API key must contain 1..={MAX_SAVED_KEY_BYTES} ASCII characters without whitespace."
        ));
    }
    backend
        .write(&target, key.as_bytes())
        .map_err(|e| e.message("save"))
}

fn delete_with(backend: &impl CredentialBackend, base_url: &str) -> Result<(), String> {
    backend
        .remove(&target_name(base_url)?)
        .map_err(|e| e.message("delete"))
}

enum BackendError {
    #[cfg(not(windows))]
    Unsupported,
    #[cfg(any(windows, test))]
    Platform(u32),
    #[cfg(windows)]
    InvalidRecord,
}

impl BackendError {
    fn message(&self, operation: &str) -> String {
        match self {
            #[cfg(not(windows))]
            Self::Unsupported => format!(
                "Cannot {operation} a saved API key on this platform. Use a session key or an environment variable."
            ),
            #[cfg(any(windows, test))]
            Self::Platform(code) => format!(
                "The operating system could not {operation} the saved API key (error {code})."
            ),
            #[cfg(windows)]
            Self::InvalidRecord => {
                "The saved API key record is invalid. Forget it and save a replacement.".into()
            }
        }
    }
}

trait CredentialBackend {
    fn read(&self, target: &str) -> Result<Option<Vec<u8>>, BackendError>;
    fn write(&self, target: &str, value: &[u8]) -> Result<(), BackendError>;
    fn remove(&self, target: &str) -> Result<(), BackendError>;
}

#[cfg(windows)]
mod platform {
    use std::ptr::{self, NonNull};

    use windows_sys::Win32::Foundation::{ERROR_NOT_FOUND, GetLastError};
    use windows_sys::Win32::Security::Credentials::{
        CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree,
        CredReadW, CredWriteW,
    };

    use super::{BackendError, CredentialBackend, MAX_SAVED_KEY_BYTES};

    pub(super) struct Backend;

    /// The allocation and its interior blob are owned by CredReadW.
    struct OwnedCredential(NonNull<CREDENTIALW>);

    impl Drop for OwnedCredential {
        fn drop(&mut self) {
            // SAFETY: The pointer comes from a successful CredReadW and is
            // released exactly once here. All interior pointers remain valid
            // until CredFree. Avoid retaining an extra OS-buffer copy of the key.
            unsafe {
                let credential = self.0.as_ref();
                if !credential.CredentialBlob.is_null()
                    && credential.CredentialBlobSize as usize <= MAX_SAVED_KEY_BYTES
                {
                    for index in 0..credential.CredentialBlobSize as usize {
                        credential.CredentialBlob.add(index).write_volatile(0);
                    }
                }
                CredFree(self.0.as_ptr().cast());
            }
        }
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(Some(0)).collect()
    }

    impl CredentialBackend for Backend {
        fn read(&self, target: &str) -> Result<Option<Vec<u8>>, BackendError> {
            let target = wide(target);
            let mut pointer = ptr::null_mut();
            // SAFETY: target is NUL-terminated and live for the call. pointer
            // is a writable out-parameter, subsequently owned by the guard.
            if unsafe { CredReadW(target.as_ptr(), CRED_TYPE_GENERIC, 0, &raw mut pointer) } == 0 {
                // SAFETY: Read the calling thread's error immediately after failure.
                let error = unsafe { GetLastError() };
                return if error == ERROR_NOT_FOUND {
                    Ok(None)
                } else {
                    Err(BackendError::Platform(error))
                };
            }
            let credential =
                OwnedCredential(NonNull::new(pointer).ok_or(BackendError::InvalidRecord)?);
            // SAFETY: A successful CredReadW returned this allocation, kept
            // alive by the guard while its interior blob is read and copied.
            let data = unsafe { credential.0.as_ref() };
            let length = data.CredentialBlobSize as usize;
            if data.Type != CRED_TYPE_GENERIC
                || length == 0
                || length > MAX_SAVED_KEY_BYTES
                || data.CredentialBlob.is_null()
            {
                return Err(BackendError::InvalidRecord);
            }
            // SAFETY: Windows provides length bytes in the live allocation.
            Ok(Some(unsafe {
                std::slice::from_raw_parts(data.CredentialBlob, length).to_vec()
            }))
        }

        fn write(&self, target: &str, value: &[u8]) -> Result<(), BackendError> {
            let mut target = wide(target);
            let mut username = wide("Myth Editor API key");
            let credential = CREDENTIALW {
                Type: CRED_TYPE_GENERIC,
                TargetName: target.as_mut_ptr(),
                CredentialBlobSize: value.len() as u32,
                CredentialBlob: value.as_ptr().cast_mut(),
                Persist: CRED_PERSIST_LOCAL_MACHINE,
                UserName: username.as_mut_ptr(),
                ..CREDENTIALW::default()
            };
            // SAFETY: All referenced buffers remain live for this synchronous
            // call. CredWriteW takes an input structure and does not modify its
            // blob, despite the SDK's mutable interior pointer type. The public
            // wrapper bounds value to CRED_MAX_CREDENTIAL_BLOB_SIZE.
            if unsafe { CredWriteW(&raw const credential, 0) } == 0 {
                // SAFETY: Read the calling thread's error immediately after failure.
                Err(BackendError::Platform(unsafe { GetLastError() }))
            } else {
                Ok(())
            }
        }

        fn remove(&self, target: &str) -> Result<(), BackendError> {
            let target = wide(target);
            // SAFETY: target is a valid NUL-terminated string for this call.
            if unsafe { CredDeleteW(target.as_ptr(), CRED_TYPE_GENERIC, 0) } == 0 {
                // SAFETY: Read the calling thread's error immediately after failure.
                let error = unsafe { GetLastError() };
                if error != ERROR_NOT_FOUND {
                    return Err(BackendError::Platform(error));
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use super::{BackendError, CredentialBackend};

    pub(super) struct Backend;

    impl CredentialBackend for Backend {
        fn read(&self, _target: &str) -> Result<Option<Vec<u8>>, BackendError> {
            Err(BackendError::Unsupported)
        }

        fn write(&self, _target: &str, _value: &[u8]) -> Result<(), BackendError> {
            Err(BackendError::Unsupported)
        }

        fn remove(&self, _target: &str) -> Result<(), BackendError> {
            Err(BackendError::Unsupported)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, collections::BTreeMap};

    use super::*;

    #[derive(Default)]
    struct MemoryBackend(RefCell<BTreeMap<String, Vec<u8>>>);

    impl CredentialBackend for MemoryBackend {
        fn read(&self, target: &str) -> Result<Option<Vec<u8>>, BackendError> {
            Ok(self.0.borrow().get(target).cloned())
        }

        fn write(&self, target: &str, value: &[u8]) -> Result<(), BackendError> {
            self.0.borrow_mut().insert(target.into(), value.into());
            Ok(())
        }

        fn remove(&self, target: &str) -> Result<(), BackendError> {
            self.0.borrow_mut().remove(target);
            Ok(())
        }
    }

    #[test]
    fn equivalent_endpoint_forms_share_a_credential_target() {
        let expected = "https://example.test/v1/chat/completions";
        for endpoint in [
            "https://example.test/v1",
            " https://EXAMPLE.test:443/v1/ ",
            "https://example.test/v1/chat/completions",
            "https://example.test/v1/chat/completions/",
        ] {
            assert_eq!(normalize_endpoint(endpoint).unwrap(), expected);
            assert_eq!(
                target_name(endpoint).unwrap(),
                target_name(expected).unwrap()
            );
        }
        for endpoint in [
            "http://example.test/v1",
            "https://example.test:8443/v1",
            "https://other.test/v1",
            "https://example.test/v2",
            "https://example.test/V1",
        ] {
            assert_ne!(
                target_name(endpoint).unwrap(),
                target_name(expected).unwrap()
            );
        }
        let target = target_name(expected).unwrap();
        assert_eq!(target.len(), TARGET_PREFIX.len() + 64);
        assert!(!target.contains("example.test"));
    }

    #[test]
    fn save_load_replace_and_delete_stay_isolated_per_endpoint() {
        let backend = MemoryBackend::default();
        let first = "https://first.test/v1";
        let second = "https://second.test/v1";
        assert_eq!(load_with(&backend, first).unwrap(), None);
        save_with(&backend, first, "first-test-key").unwrap();
        save_with(&backend, second, "second-test-key").unwrap();
        save_with(&backend, first, "replacement-test-key").unwrap();
        assert_eq!(
            load_with(&backend, "https://FIRST.test:443/v1/chat/completions/").unwrap(),
            Some("replacement-test-key".into())
        );
        delete_with(&backend, first).unwrap();
        delete_with(&backend, first).unwrap();
        assert_eq!(load_with(&backend, first).unwrap(), None);
        assert_eq!(
            load_with(&backend, second).unwrap(),
            Some("second-test-key".into())
        );
    }

    #[test]
    fn invalid_endpoints_and_keys_never_reach_the_store() {
        let backend = MemoryBackend::default();
        let secret = "test-only-secret";
        for endpoint in [
            "not a URL".into(),
            format!("https://user:{secret}@example.test/v1"),
            format!("https://example.test/v1?key={secret}"),
            format!("https://example.test/v1#{secret}"),
            "https://example.test/v1\n".into(),
        ] {
            let error = save_with(&backend, &endpoint, secret).unwrap_err();
            assert!(!error.contains(secret));
            assert!(load_with(&backend, &endpoint).is_err());
            assert!(delete_with(&backend, &endpoint).is_err());
        }
        for key in ["", "line\nbreak", "has space", "\0", "密钥"] {
            assert!(save_with(&backend, "https://example.test/v1", key).is_err());
        }
        assert!(
            save_with(
                &backend,
                "https://example.test/v1",
                &"a".repeat(MAX_SAVED_KEY_BYTES + 1)
            )
            .is_err()
        );
        assert!(backend.0.borrow().is_empty());
        save_with(
            &backend,
            "https://example.test/v1",
            &"a".repeat(MAX_SAVED_KEY_BYTES),
        )
        .unwrap();
    }

    #[test]
    fn corrupt_saved_records_and_os_errors_do_not_expose_credentials() {
        let backend = MemoryBackend::default();
        let endpoint = "https://example.test/v1";
        for record in [
            Vec::new(),
            vec![0xff],
            b"test-only-secret\n".to_vec(),
            vec![b'a'; MAX_SAVED_KEY_BYTES + 1],
        ] {
            backend
                .0
                .borrow_mut()
                .insert(target_name(endpoint).unwrap(), record);
            let error = load_with(&backend, endpoint).unwrap_err();
            assert!(!error.contains("test-only-secret"));
            assert!(!error.contains(endpoint));
        }
        let error = BackendError::Platform(5).message("save");
        assert!(error.contains("error 5"));
        assert!(!error.contains(endpoint));
    }

    #[cfg(not(windows))]
    #[test]
    fn unsupported_platform_does_not_fall_back_to_plaintext() {
        assert!(!is_supported());
        let endpoint = "https://example.test/v1";
        for error in [
            load(endpoint).unwrap_err(),
            save(endpoint, "test-only-key").unwrap_err(),
            delete(endpoint).unwrap_err(),
        ] {
            assert!(error.contains("session key or an environment variable"));
        }
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "Writes and deletes random test-only Windows Credential Manager entries"]
    fn windows_credential_manager_round_trip_uses_only_random_test_entries() {
        struct Cleanup(String);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = delete(&self.0);
            }
        }
        let endpoint = format!(
            "https://myth-credential-test.invalid/{}/v1",
            uuid::Uuid::new_v4()
        );
        // Never overwrite an entry, even in the practically impossible event
        // of a random identity collision. No enumeration or real-key reads.
        assert!(load(&endpoint).unwrap().is_none());
        let _cleanup = Cleanup(endpoint.clone());
        let first = format!("myth-test-{}", uuid::Uuid::new_v4());
        let second = format!("myth-test-{}", uuid::Uuid::new_v4());
        save(&endpoint, &first).unwrap();
        assert_eq!(
            load(&format!("{endpoint}/chat/completions/")).unwrap(),
            Some(first)
        );
        save(&endpoint, &second).unwrap();
        assert_eq!(load(&endpoint).unwrap(), Some(second));
        assert!(load(&format!("{endpoint}/other")).unwrap().is_none());
        delete(&endpoint).unwrap();
        delete(&endpoint).unwrap();
        assert!(load(&endpoint).unwrap().is_none());
    }
}
