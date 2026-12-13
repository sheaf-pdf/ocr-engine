//! Opt-in dynamic model fetching from Hugging Face Hub (`hf://`) and HTTPS
//! URIs with SHA-256 verification, byte ceilings, cooperative cancellation,
//! and explicit license gating.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Duration;

use in_progress::{Progress, Unit};
use sha2::{Digest, Sha256};

use crate::error::Error;
use crate::manifest::{ModelFile, ModelManifest, ModelSource, ResolvedModel};
use crate::store::{ModelStore, hex_lower, temp_path_beside, verify_file_sha256};

/// Default per-file download cap (512 MiB).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// Default maximum manifest JSON download size (2 MiB).
pub const DEFAULT_MAX_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;

/// Controls whether non-permissive model licenses (such as Open RAIL-M or
/// revenue/non-compete licenses) may be downloaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum LicensePolicy {
    /// Only download manifests whose [`crate::LicenseInfo::permissive`] is
    /// `true`. Restricted licenses fail with [`Error::LicenseNotAccepted`].
    #[default]
    PermissiveOnly,
    /// Allow downloading manifests with restricted licenses (caller confirms
    /// the user has reviewed and accepted the model's terms).
    AcceptRestricted,
}

/// Options governing remote model downloads.
///
/// `Debug` redacts [`Self::hf_token`] so credentials never appear in logs.
#[derive(Clone)]
#[non_exhaustive]
pub struct FetchOptions {
    /// Policy for non-permissive model licenses (defaults to
    /// [`LicensePolicy::PermissiveOnly`]).
    pub license_policy: LicensePolicy,
    /// Require every fetched file to declare a pinned `sha256` digest in its
    /// manifest (defaults to `true`). Set to `false` only when explicitly
    /// pulling unpinned user-provided Hugging Face repos or URLs.
    pub require_sha256: bool,
    /// Include optional files declared in the manifest (defaults to `false`).
    pub include_optional: bool,
    /// Maximum size of any single downloaded file in bytes (defaults to
    /// [`DEFAULT_MAX_FILE_BYTES`]).
    pub max_file_bytes: u64,
    /// Network timeout for HTTP requests.
    pub timeout: Duration,
    /// Optional Hugging Face bearer token for gated/private repositories.
    pub hf_token: Option<String>,
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            license_policy: LicensePolicy::PermissiveOnly,
            require_sha256: true,
            include_optional: false,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            timeout: Duration::from_secs(120),
            hf_token: None,
        }
    }
}

impl fmt::Debug for FetchOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FetchOptions")
            .field("license_policy", &self.license_policy)
            .field("require_sha256", &self.require_sha256)
            .field("include_optional", &self.include_optional)
            .field("max_file_bytes", &self.max_file_bytes)
            .field("timeout", &self.timeout)
            .field("hf_token", &self.hf_token.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

/// Check `manifest` against `policy` without performing any I/O.
pub fn check_license(manifest: &ModelManifest, policy: LicensePolicy) -> Result<(), Error> {
    if manifest.license.permissive || policy == LicensePolicy::AcceptRestricted {
        Ok(())
    } else {
        Err(Error::LicenseNotAccepted {
            model: manifest.id.clone(),
            license: manifest.license.id.clone(),
        })
    }
}

/// Ensure all required (and optionally optional) files in `manifest` exist in
/// `store`, downloading missing or mismatched files over HTTPS with streaming
/// SHA-256 verification and atomic placement.
pub fn fetch_model(
    store: &ModelStore,
    manifest: &ModelManifest,
    options: &FetchOptions,
    progress: &dyn Progress,
) -> Result<ResolvedModel, Error> {
    manifest.validate()?;
    check_license(manifest, options.license_policy)?;
    progress.check().map_err(|_| Error::Cancelled)?;

    let target_dir = store.model_dir(manifest);
    let agent = build_agent(options);
    let mut resolved = BTreeMap::new();

    let wanted: Vec<&ModelFile> = manifest
        .files
        .iter()
        .filter(|f| !f.optional || options.include_optional)
        .collect();

    let total_files = wanted.len().max(1) as f64;
    for file in &wanted {
        progress.check().map_err(|_| Error::Cancelled)?;

        // Reuse already-cached files when present and digest matches.
        let dest = target_dir.join(&file.name);
        if dest.is_file() {
            match &file.sha256 {
                Some(expected) => {
                    if verify_file_sha256(&dest, &file.name, expected).is_ok() {
                        resolved.insert(file.name.clone(), dest);
                        continue;
                    }
                }
                None if !options.require_sha256 => {
                    resolved.insert(file.name.clone(), dest);
                    continue;
                }
                None => {
                    return Err(Error::InvalidManifest {
                        detail: format!(
                            "file `{}` has no pinned sha256 and `require_sha256` is enabled",
                            file.name
                        ),
                    });
                }
            }
        }

        if options.require_sha256 && file.sha256.is_none() {
            return Err(Error::InvalidManifest {
                detail: format!(
                    "file `{}` has no pinned sha256 and `require_sha256` is enabled",
                    file.name
                ),
            });
        }

        let Some(url) = manifest.file_url(file)? else {
            // Local source: verify existence in the declared local directory.
            if let ModelSource::Local { dir } = &manifest.source {
                let local_path = dir.join(&file.name);
                if local_path.is_file() {
                    if let Some(expected) = &file.sha256 {
                        verify_file_sha256(&local_path, &file.name, expected)?;
                    }
                    resolved.insert(file.name.clone(), local_path);
                    continue;
                }
            }
            return Err(Error::MissingData {
                what: format!("local model `{}` file `{}`", manifest.id, file.name),
                searched: store.candidate_model_dirs(manifest),
            });
        };

        let child = progress.child(&file.name, 1.0 / total_files);
        let path = download_file(
            &agent,
            &url,
            &target_dir,
            file,
            options,
            &*child,
            matches!(manifest.source, ModelSource::HuggingFace { .. }),
        )?;
        resolved.insert(file.name.clone(), path);
    }

    Ok(ResolvedModel {
        manifest: manifest.clone(),
        root: target_dir,
        files: resolved,
    })
}

/// Download and parse a remote [`ModelManifest`] JSON document from an `hf://`
/// or `https://` URI.
///
/// For `hf://owner/repo[@rev]` URIs, `manifest_path` names the JSON manifest
/// inside the repository (for example `"ocr-manifest.json"`). For `https://`
/// URIs pointing directly to a JSON file, pass `None`.
pub fn fetch_manifest(
    source_uri: &str,
    manifest_path: Option<&str>,
    options: &FetchOptions,
    progress: &dyn Progress,
) -> Result<ModelManifest, Error> {
    progress.check().map_err(|_| Error::Cancelled)?;
    let url = if source_uri.starts_with("https://") && manifest_path.is_none() {
        source_uri.to_string()
    } else {
        let source = ModelSource::parse_uri(source_uri)?;
        let rel = manifest_path.unwrap_or("ocr-manifest.json");
        source
            .resolve_url(rel)?
            .ok_or_else(|| Error::InvalidManifest {
                detail: "cannot HTTP-fetch a local manifest URI; read it from disk instead".into(),
            })?
    };

    let agent = build_agent(options);
    let mut req = agent.get(&url);
    if source_uri.starts_with("hf://")
        && let Some(token) = &options.hf_token
    {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }

    let response = req.call().map_err(|e| Error::Fetch {
        uri: url.clone(),
        detail: e.to_string(),
    })?;

    let mut reader = response.into_body().into_reader();
    let mut buf = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        progress.check().map_err(|_| Error::Cancelled)?;
        let n = reader.read(&mut chunk).map_err(|e| Error::Fetch {
            uri: url.clone(),
            detail: e.to_string(),
        })?;
        if n == 0 {
            break;
        }
        if (buf.len() as u64) + (n as u64) > DEFAULT_MAX_MANIFEST_BYTES {
            return Err(Error::TooLarge {
                file: url,
                limit: DEFAULT_MAX_MANIFEST_BYTES,
            });
        }
        buf.extend_from_slice(&chunk[..n]);
    }

    let text = String::from_utf8(buf).map_err(|e| Error::InvalidManifest {
        detail: format!("remote manifest is not valid UTF-8: {e}"),
    })?;
    ModelManifest::from_json(&text)
}

fn build_agent(options: &FetchOptions) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(options.timeout))
        .user_agent(concat!("ocr-engine/", env!("CARGO_PKG_VERSION")))
        .build();
    config.into()
}

fn download_file(
    agent: &ureq::Agent,
    url: &str,
    target_dir: &std::path::Path,
    file: &ModelFile,
    options: &FetchOptions,
    progress: &dyn Progress,
    is_hf: bool,
) -> Result<PathBuf, Error> {
    fs::create_dir_all(target_dir).map_err(|e| Error::io(target_dir, e))?;
    let dest = target_dir.join(&file.name);
    let tmp = temp_path_beside(&dest);

    let mut req = agent.get(url);
    if is_hf && let Some(token) = &options.hf_token {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }

    let response = req.call().map_err(|e| Error::Fetch {
        uri: url.to_string(),
        detail: e.to_string(),
    })?;

    let content_len = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .or(file.size_bytes);
    if let Some(len) = content_len
        && len > options.max_file_bytes
    {
        return Err(Error::TooLarge {
            file: file.name.clone(),
            limit: options.max_file_bytes,
        });
    }
    progress.set_total(content_len, Unit::Bytes);

    let mut reader = response.into_body().into_reader();
    let stream_res = stream_to_temp(
        &mut reader,
        &tmp,
        &file.name,
        url,
        options.max_file_bytes,
        progress,
    );

    let actual_hex = match stream_res {
        Ok(hex) => hex,
        Err(err) => {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
    };

    if let Some(expected) = &file.sha256
        && !actual_hex.eq_ignore_ascii_case(expected)
    {
        let _ = fs::remove_file(&tmp);
        return Err(Error::DigestMismatch {
            file: file.name.clone(),
            expected: expected.to_ascii_lowercase(),
            actual: actual_hex,
        });
    }

    fs::rename(&tmp, &dest).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        Error::io(&dest, e)
    })?;
    Ok(dest)
}

fn stream_to_temp(
    reader: &mut dyn Read,
    tmp: &std::path::Path,
    file_label: &str,
    url: &str,
    max_bytes: u64,
    progress: &dyn Progress,
) -> Result<String, Error> {
    let mut out = File::create(tmp).map_err(|e| Error::io(tmp, e))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut written: u64 = 0;

    loop {
        progress.check().map_err(|_| Error::Cancelled)?;
        let n = reader.read(&mut buf).map_err(|e| Error::Fetch {
            uri: url.to_string(),
            detail: e.to_string(),
        })?;
        if n == 0 {
            break;
        }
        written = written.saturating_add(n as u64);
        if written > max_bytes {
            return Err(Error::TooLarge {
                file: file_label.to_string(),
                limit: max_bytes,
            });
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n]).map_err(|e| Error::io(tmp, e))?;
        progress.set(written);
    }

    out.sync_all().map_err(|e| Error::io(tmp, e))?;
    Ok(hex_lower(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{LicenseInfo, presets};

    #[test]
    fn restricted_license_rejected_by_default_policy() {
        let mut manifest = presets::ppocr_v5_mobile_en();
        manifest.license = LicenseInfo::restricted(
            "OpenRAIL-M-Modified",
            "Restricted commercial / competitive use",
            None,
        );
        let err = check_license(&manifest, LicensePolicy::PermissiveOnly).unwrap_err();
        assert!(matches!(err, Error::LicenseNotAccepted { .. }));
        assert!(check_license(&manifest, LicensePolicy::AcceptRestricted).is_ok());
    }

    #[test]
    fn debug_redacts_hf_token() {
        let opts = FetchOptions {
            hf_token: Some("hf_super_secret_token_12345".into()),
            ..FetchOptions::default()
        };
        let rendered = format!("{opts:?}");
        assert!(!rendered.contains("super_secret"));
        assert!(rendered.contains("<redacted>"));
    }

    #[test]
    fn stream_to_temp_enforces_limit_and_hashes() {
        let dir = tempfile::tempdir().unwrap();
        let tmp = dir.path().join("part.tmp");
        let payload = b"hello ocr-engine";
        let mut cursor = std::io::Cursor::new(payload.as_slice());
        let hex = stream_to_temp(
            &mut cursor,
            &tmp,
            "test.bin",
            "https://example.invalid/test.bin",
            1024,
            &in_progress::NoProgress,
        )
        .unwrap();
        assert_eq!(hex.len(), 64);

        let mut too_big = std::io::Cursor::new(payload.as_slice());
        let err = stream_to_temp(
            &mut too_big,
            &dir.path().join("big.tmp"),
            "big.bin",
            "https://example.invalid/big.bin",
            4,
            &in_progress::NoProgress,
        )
        .unwrap_err();
        assert!(matches!(err, Error::TooLarge { limit: 4, .. }));
    }
}
