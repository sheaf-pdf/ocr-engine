//! Local filesystem cache, SHA-256 verification, atomic writes, and runtime
//! library discovery.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::Error;
use crate::manifest::{ModelManifest, ModelSource, ResolvedModel, validate_local_filename};

/// Platform shared-library name for ONNX Runtime.
pub const ORT_LIBRARY_NAME: &str = if cfg!(windows) {
    "onnxruntime.dll"
} else if cfg!(target_os = "macos") {
    "libonnxruntime.dylib"
} else {
    "libonnxruntime.so"
};

/// Local directory store for OCR models, manifests, and dynamically loaded
/// runtime libraries.
///
/// Layout under `root`:
/// - `models/<manifest.id>/<file.name>` — files managed per manifest
/// - `models/<file.name>` — flat legacy layout fallback (searched read-only)
/// - `tessdata/<lang>.traineddata` — Tesseract language files
/// - `lib/<ORT_LIBRARY_NAME>` — ONNX Runtime shared library
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStore {
    root: PathBuf,
    extra_dirs: Vec<PathBuf>,
}

impl ModelStore {
    /// Create a store rooted at `root`.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            extra_dirs: Vec::new(),
        }
    }

    /// Add an additional read-only search directory (e.g., an application's
    /// bundled `ocr/` folder) checked after [`Self::root`].
    #[must_use]
    pub fn with_search_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.extra_dirs.push(dir.into());
        self
    }

    /// Default cache directory from environment variables:
    /// 1. `$OCR_ENGINE_CACHE_DIR`
    /// 2. `$XDG_CACHE_HOME/ocr-engine` (or `$HOME/.cache/ocr-engine` on Unix;
    ///    `%LOCALAPPDATA%\ocr-engine` on Windows)
    #[must_use]
    pub fn default_cache_dir() -> Option<PathBuf> {
        if let Ok(dir) = std::env::var("OCR_ENGINE_CACHE_DIR")
            && !dir.is_empty()
        {
            return Some(PathBuf::from(dir));
        }
        #[cfg(windows)]
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.is_empty()
        {
            return Some(PathBuf::from(local).join("ocr-engine"));
        }
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            return Some(PathBuf::from(xdg).join("ocr-engine"));
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return Some(PathBuf::from(home).join(".cache").join("ocr-engine"));
        }
        None
    }

    /// Primary cache root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Directory where files for `manifest` are stored under this store's root.
    #[must_use]
    pub fn model_dir(&self, manifest: &ModelManifest) -> PathBuf {
        self.root.join("models").join(&manifest.id)
    }

    /// Directory where `tessdata` files live under this store's root.
    #[must_use]
    pub fn tessdata_dir(&self) -> PathBuf {
        self.root.join("tessdata")
    }

    /// Locate Microsoft's ONNX Runtime shared library:
    /// 1. Explicit `override_path` if supplied
    /// 2. `$ORT_DYLIB_PATH`
    /// 3. `<dir>/lib/<ORT_LIBRARY_NAME>` (or versioned `libonnxruntime.so.*` on
    ///    Linux) across the store root and search dirs
    /// 4. Standard OS library directories as a fallback
    #[must_use]
    pub fn onnxruntime_path(&self, override_path: Option<&Path>) -> Option<PathBuf> {
        if let Some(p) = override_path {
            return p.is_file().then(|| p.to_path_buf());
        }
        if let Ok(p) = std::env::var("ORT_DYLIB_PATH")
            && !p.is_empty()
        {
            let path = PathBuf::from(p);
            if path.is_file() {
                return Some(path);
            }
        }
        for dir in self.all_dirs() {
            if let Some(found) = find_ort_in_dir(&dir.join("lib")) {
                return Some(found);
            }
        }
        for sys_dir in system_lib_dirs() {
            if let Some(found) = find_ort_in_dir(Path::new(sys_dir)) {
                return Some(found);
            }
        }
        None
    }

    /// List sorted Tesseract language codes (`<lang>.traineddata`) found in
    /// `dir`.
    #[must_use]
    pub fn tessdata_languages(dir: &Path) -> Vec<String> {
        let mut out: Vec<String> = fs::read_dir(dir)
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .filter_map(|entry| {
                        let name = entry.file_name().into_string().ok()?;
                        name.strip_suffix(".traineddata").map(str::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.sort();
        out
    }

    /// Resolve all files declared in `manifest` from local directories without
    /// performing any network I/O.
    ///
    /// When `verify_digests` is `true`, every resolved file that pins a
    /// `sha256` digest in the manifest is hashed and verified.
    pub fn resolve_local(
        &self,
        manifest: &ModelManifest,
        verify_digests: bool,
    ) -> Result<ResolvedModel, Error> {
        manifest.validate()?;
        let search_roots = self.candidate_model_dirs(manifest);
        let mut resolved = BTreeMap::new();

        for file in &manifest.files {
            let found = search_roots
                .iter()
                .map(|dir| dir.join(&file.name))
                .find(|p| p.is_file());
            match found {
                Some(path) => {
                    if verify_digests && let Some(expected) = &file.sha256 {
                        verify_file_sha256(&path, &file.name, expected)?;
                    }
                    resolved.insert(file.name.clone(), path);
                }
                None if file.optional => {}
                None => {
                    return Err(Error::MissingData {
                        what: format!(
                            "model `{}` file `{}` ({:?})",
                            manifest.id, file.name, file.role
                        ),
                        searched: search_roots,
                    });
                }
            }
        }

        let primary = search_roots
            .into_iter()
            .find(|d| d.is_dir())
            .unwrap_or_else(|| self.model_dir(manifest));

        Ok(ResolvedModel {
            manifest: manifest.clone(),
            root: primary,
            files: resolved,
        })
    }

    /// Atomically write `bytes` into `dir/<filename>` via a temporary file in
    /// the same directory and rename.
    pub fn write_atomic(dir: &Path, filename: &str, bytes: &[u8]) -> Result<PathBuf, Error> {
        validate_local_filename(filename)?;
        fs::create_dir_all(dir).map_err(|e| Error::io(dir, e))?;
        let dest = dir.join(filename);
        let tmp = temp_path_beside(&dest);
        let write_result = (|| -> io::Result<()> {
            let mut f = File::create(&tmp)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_result {
            let _ = fs::remove_file(&tmp);
            return Err(Error::io(&tmp, e));
        }
        fs::rename(&tmp, &dest).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            Error::io(&dest, e)
        })?;
        Ok(dest)
    }

    fn all_dirs(&self) -> impl Iterator<Item = &Path> {
        std::iter::once(self.root.as_path()).chain(self.extra_dirs.iter().map(PathBuf::as_path))
    }

    pub(crate) fn candidate_model_dirs(&self, manifest: &ModelManifest) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let ModelSource::Local { dir } = &manifest.source {
            dirs.push(dir.clone());
        }
        for base in self.all_dirs() {
            dirs.push(base.join("models").join(&manifest.id));
            dirs.push(base.join("models"));
            if manifest.pipeline == crate::manifest::PipelineKind::Tesseract {
                dirs.push(base.join("tessdata"));
            }
        }
        dirs
    }
}

/// Compute lowercase hex SHA-256 of a file on disk.
pub fn file_sha256(path: &Path) -> Result<String, Error> {
    let mut file = File::open(path).map_err(|e| Error::io(path, e))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| Error::io(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// Verify that `path`'s SHA-256 equals `expected` (case-insensitive hex).
pub fn verify_file_sha256(path: &Path, label: &str, expected: &str) -> Result<(), Error> {
    let actual = file_sha256(path)?;
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(Error::DigestMismatch {
            file: label.to_string(),
            expected: expected.to_ascii_lowercase(),
            actual,
        });
    }
    Ok(())
}

pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn temp_path_beside(dest: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    dest.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()))
}

fn find_ort_in_dir(dir: &Path) -> Option<PathBuf> {
    let exact = dir.join(ORT_LIBRARY_NAME);
    if exact.is_file() {
        return Some(exact);
    }
    #[cfg(target_os = "linux")]
    {
        let mut versioned: Vec<PathBuf> = fs::read_dir(dir)
            .ok()?
            .filter_map(Result::ok)
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                if name.starts_with("libonnxruntime.so.") && e.path().is_file() {
                    Some(e.path())
                } else {
                    None
                }
            })
            .collect();
        versioned.sort();
        // Prefer the highest versioned SONAME.
        if let Some(best) = versioned.pop() {
            return Some(best);
        }
    }
    None
}

fn system_lib_dirs() -> &'static [&'static str] {
    #[cfg(target_os = "linux")]
    {
        &[
            "/usr/local/lib",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &["/opt/homebrew/lib", "/usr/local/lib"]
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        &[]
    }
}
