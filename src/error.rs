//! Typed error definitions for `ocr-engine`.

use std::path::PathBuf;

use crate::types::InputKind;

/// Errors returned while resolving manifests, fetching models, initializing
/// backends, or recognizing pages.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Requested backend was not compiled into this binary.
    #[error("OCR backend `{backend}` is not compiled into this build")]
    NotCompiled {
        /// Stable identifier or label of the requested backend.
        backend: &'static str,
    },

    /// Required model files or runtime libraries were not found on disk.
    #[error("missing OCR data: {what}")]
    MissingData {
        /// Human-readable description of the missing artifact.
        what: String,
        /// Directories or paths that were inspected.
        searched: Vec<PathBuf>,
    },

    /// A model manifest or URI failed validation.
    #[error("invalid model manifest: {detail}")]
    InvalidManifest {
        /// Explanation of the validation failure.
        detail: String,
    },

    /// A download was refused because the model's license was not accepted
    /// under the active license policy.
    #[error("model `{model}` requires explicit license acceptance ({license})")]
    LicenseNotAccepted {
        /// Manifest identifier of the model.
        model: String,
        /// License identifier from the manifest.
        license: String,
    },

    /// Downloaded or cached file failed SHA-256 verification.
    #[error("SHA-256 mismatch for `{file}`: expected {expected}, got {actual}")]
    DigestMismatch {
        /// Name of the verified file.
        file: String,
        /// Expected lowercase hex digest.
        expected: String,
        /// Actual lowercase hex digest.
        actual: String,
    },

    /// A downloaded artifact exceeded the configured maximum byte limit.
    #[error("artifact `{file}` exceeded the {limit} byte limit")]
    TooLarge {
        /// Name of the file.
        file: String,
        /// Configured byte ceiling.
        limit: u64,
    },

    /// Network download failed.
    #[error("fetching `{uri}` failed: {detail}")]
    Fetch {
        /// URI that failed to download.
        uri: String,
        /// Underlying failure message.
        detail: String,
    },

    /// Operation was cancelled cooperatively by the caller.
    #[error("OCR operation cancelled")]
    Cancelled,

    /// Filesystem I/O failed.
    #[error("I/O error at `{}`", path.display())]
    Io {
        /// Path associated with the failure.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Initializing an OCR backend or loading its model weights failed.
    #[error("initializing `{backend}` failed: {detail}")]
    Init {
        /// Backend identifier.
        backend: &'static str,
        /// Failure detail.
        detail: String,
    },

    /// Caller passed an image whose pixel format did not match the engine's
    /// declared [`InputKind`].
    #[error("input format mismatch: expected {expected:?}, got {actual:?}")]
    InputMismatch {
        /// Format required by the engine.
        expected: InputKind,
        /// Format supplied by the caller.
        actual: InputKind,
    },

    /// Recognizing a page failed.
    #[error("recognition in `{backend}` failed: {detail}")]
    Recognize {
        /// Backend identifier.
        backend: &'static str,
        /// Failure detail.
        detail: String,
    },

    /// Image pixel buffer dimensions or byte length were invalid.
    #[error("invalid image buffer: {detail}")]
    InvalidImage {
        /// Reason the buffer could not be converted.
        detail: String,
    },
}

impl Error {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}
