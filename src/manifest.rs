//! Declarative OCR model manifests, URI parsing (`hf://`, `https://`, local),
//! license metadata, and curated permissive presets.
//!
//! Models evolve faster than crate releases. Rather than hardcoding model
//! filenames or bundling weights, callers describe models with a
//! [`ModelManifest`] (loaded from JSON, constructed programmatically, or chosen
//! from [`presets`]) and resolve them through [`crate::ModelStore`] or the
//! opt-in `fetch` module.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::Error;

/// Neural or classical pipeline architecture required to execute a model.
///
/// Dynamic model fetching works across weight updates, languages, quantizations,
/// and fine-tuned checkpoints within any supported pipeline architecture.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum PipelineKind {
    /// PaddleOCR v5 detection + recognition + optional orientation ONNX models.
    PpOcrV5,
    /// PaddleOCR v6 detection + recognition + optional orientation ONNX models.
    PpOcrV6,
    /// Whole-page document orientation classifier (4-way 0°/90°/180°/270°).
    DocOrientation,
    /// Page unwarping / geometric rectification (e.g., UVDoc).
    DocRectification,
    /// Multi-stage ONNX document pipeline (detector + script router + per-script
    /// recognizers + optional layout/table model).
    OnnxMultiStage,
    /// Pure-Rust `ocrs` / RTen detection + recognition models.
    Ocrs,
    /// Tesseract `.traineddata` language bundle.
    Tesseract,
    /// Custom or third-party pipeline identifier.
    Custom(String),
}

/// Where a model's files originate.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
#[non_exhaustive]
pub enum ModelSource {
    /// Hugging Face Hub repository (`hf://<owner>/<repo>[@<revision>][/<subdir>]`).
    HuggingFace {
        /// Repository slug (`owner/repo`).
        repo: String,
        /// Git commit SHA, tag, or branch (pinned commit SHA recommended).
        revision: String,
        /// Optional subdirectory inside the repository.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subdir: Option<String>,
    },
    /// Generic HTTPS base URL (`https://.../`).
    Https {
        /// Base URL without query string; file paths are appended beneath it.
        base_url: String,
    },
    /// Local filesystem directory (`file://...` or plain path).
    Local {
        /// Directory holding the model's files.
        dir: PathBuf,
    },
}

impl ModelSource {
    /// Parse a model source URI:
    /// - `hf://<owner>/<repo>` (defaults to revision `"main"`)
    /// - `hf://<owner>/<repo>@<revision>`
    /// - `hf://<owner>/<repo>@<revision>/<subdir>`
    /// - `https://...`
    /// - `file:///path/to/dir`
    pub fn parse_uri(uri: &str) -> Result<Self, Error> {
        let trimmed = uri.trim();
        if let Some(rest) = trimmed.strip_prefix("hf://") {
            return parse_hf_uri(rest);
        }
        if trimmed.starts_with("https://") {
            if trimmed.contains('?') || trimmed.contains('#') {
                return Err(Error::InvalidManifest {
                    detail: "HTTPS base_url must not contain query or fragment components".into(),
                });
            }
            if trimmed.len() <= "https://".len() {
                return Err(Error::InvalidManifest {
                    detail: "HTTPS base_url is empty".into(),
                });
            }
            return Ok(Self::Https {
                base_url: trimmed.trim_end_matches('/').to_string(),
            });
        }
        if trimmed.starts_with("http://") {
            return Err(Error::InvalidManifest {
                detail: "plain http:// model sources are rejected; use https:// or hf://".into(),
            });
        }
        if let Some(path) = trimmed.strip_prefix("file://") {
            if path.is_empty() {
                return Err(Error::InvalidManifest {
                    detail: "file:// model source path is empty".into(),
                });
            }
            return Ok(Self::Local {
                dir: PathBuf::from(path),
            });
        }
        Err(Error::InvalidManifest {
            detail: format!("unsupported model source URI scheme in `{trimmed}`"),
        })
    }

    /// Resolve the download URL for a relative `remote_path` under this source.
    ///
    /// Returns `Ok(None)` for [`Self::Local`] sources.
    pub fn resolve_url(&self, remote_path: &str) -> Result<Option<String>, Error> {
        validate_relative_path(remote_path)?;
        match self {
            Self::HuggingFace {
                repo,
                revision,
                subdir,
            } => {
                validate_hf_repo(repo)?;
                validate_revision(revision)?;
                let full_path = match subdir {
                    Some(sub) if !sub.is_empty() => {
                        validate_relative_path(sub)?;
                        format!("{}/{}", sub.trim_matches('/'), remote_path)
                    }
                    _ => remote_path.to_string(),
                };
                Ok(Some(format!(
                    "https://huggingface.co/{repo}/resolve/{revision}/{full_path}"
                )))
            }
            Self::Https { base_url } => {
                if !base_url.starts_with("https://") {
                    return Err(Error::InvalidManifest {
                        detail: "HTTPS base_url must start with https://".into(),
                    });
                }
                Ok(Some(format!(
                    "{}/{}",
                    base_url.trim_end_matches('/'),
                    remote_path
                )))
            }
            Self::Local { .. } => Ok(None),
        }
    }
}

/// License metadata carried on every [`ModelManifest`] so callers and UIs can
/// enforce license policies before downloading weights.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LicenseInfo {
    /// SPDX identifier or license name (e.g., `"Apache-2.0"`, `"MIT"`,
    /// `"OpenRAIL-M-Modified"`).
    pub id: String,
    /// `true` only for standard permissive licenses (Apache-2.0, MIT,
    /// BSD, CC0) without commercial, revenue, or field-of-use restrictions.
    pub permissive: bool,
    /// Optional URL to the full license text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice_url: Option<String>,
    /// Optional short summary of restrictions for user prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl LicenseInfo {
    /// Construct a permissive license descriptor.
    #[must_use]
    pub fn permissive(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            permissive: true,
            notice_url: None,
            summary: None,
        }
    }

    /// Construct a restricted / non-permissive license descriptor requiring
    /// explicit opt-in before download.
    #[must_use]
    pub fn restricted(
        id: impl Into<String>,
        summary: impl Into<String>,
        notice_url: Option<String>,
    ) -> Self {
        Self {
            id: id.into(),
            permissive: false,
            notice_url,
            summary: Some(summary.into()),
        }
    }
}

/// Role of a file inside a [`ModelManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum FileRole {
    /// Text detection model (e.g., `det.onnx`).
    Detector,
    /// Text recognition model (e.g., `rec.onnx`).
    Recognizer,
    /// Character dictionary or vocabulary text file.
    Dictionary,
    /// Script or orientation router model.
    Router,
    /// Text-line orientation classifier.
    TextlineOrientation,
    /// Whole-page document orientation classifier.
    DocOrientation,
    /// Geometric page unwarping model (e.g., UVDoc).
    Rectification,
    /// Document layout or table structure model.
    Layout,
    /// Charset JSON metadata file.
    Charset,
    /// Model configuration JSON/TOML file.
    Config,
    /// Tesseract `.traineddata` language archive.
    Tessdata,
    /// Dynamically loaded inference runtime library.
    Runtime,
    /// Other backend-specific artifact.
    Other(String),
}

/// One artifact belonging to a [`ModelManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFile {
    /// Functional role of this artifact within the pipeline.
    pub role: FileRole,
    /// Local filename stored under the model's cache directory (no path
    /// traversal allowed).
    pub name: String,
    /// Relative path inside the remote repository or URL base; defaults to
    /// [`Self::name`] when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_path: Option<String>,
    /// Expected lowercase hex SHA-256 digest (64 hex chars), when pinned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Advisory uncompressed size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// When `true`, missing this file does not fail local resolution.
    #[serde(default)]
    pub optional: bool,
}

impl ModelFile {
    /// Remote relative path to download, defaulting to [`Self::name`].
    #[must_use]
    pub fn effective_remote_path(&self) -> &str {
        self.remote_path.as_deref().unwrap_or(&self.name)
    }
}

/// Complete declarative specification of an OCR model bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    /// Stable unique identifier (e.g., `"ppocr-v5-mobile-en"`).
    pub id: String,
    /// Human-readable display label.
    pub label: String,
    /// Model version or checkpoint label.
    pub version: String,
    /// Pipeline architecture that executes these files.
    pub pipeline: PipelineKind,
    /// Supported language or script codes (e.g., `["en"]` or `["multi"]`).
    #[serde(default)]
    pub languages: Vec<String>,
    /// Remote or local source of the model files.
    pub source: ModelSource,
    /// License terms governing the model weights.
    pub license: LicenseInfo,
    /// Files that make up this model bundle.
    pub files: Vec<ModelFile>,
}

impl ModelManifest {
    /// Deserialize a manifest from JSON.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        let manifest: Self = serde_json::from_str(json).map_err(|e| Error::InvalidManifest {
            detail: e.to_string(),
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Serialize this manifest as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, Error> {
        serde_json::to_string_pretty(self).map_err(|e| Error::InvalidManifest {
            detail: e.to_string(),
        })
    }

    /// Validate manifest identifiers, file paths, digests, and source fields.
    pub fn validate(&self) -> Result<(), Error> {
        validate_model_id(&self.id)?;
        if self.files.is_empty() {
            return Err(Error::InvalidManifest {
                detail: format!("manifest `{}` declares no files", self.id),
            });
        }
        if self.license.id.trim().is_empty() {
            return Err(Error::InvalidManifest {
                detail: format!("manifest `{}` has an empty license id", self.id),
            });
        }
        let mut seen = std::collections::HashSet::new();
        for file in &self.files {
            validate_local_filename(&file.name)?;
            if !seen.insert(file.name.as_str()) {
                return Err(Error::InvalidManifest {
                    detail: format!(
                        "manifest `{}` lists duplicate filename `{}`",
                        self.id, file.name
                    ),
                });
            }
            validate_relative_path(file.effective_remote_path())?;
            if let Some(hex) = &file.sha256 {
                validate_sha256_hex(hex)?;
            }
            // Also validate source URL resolution for every declared file.
            let _ = self.source.resolve_url(file.effective_remote_path())?;
        }
        Ok(())
    }

    /// Resolve the download URL for one file in this manifest.
    pub fn file_url(&self, file: &ModelFile) -> Result<Option<String>, Error> {
        self.source.resolve_url(file.effective_remote_path())
    }
}

/// A [`ModelManifest`] whose files have been resolved to paths on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// Manifest describing this model.
    pub manifest: ModelManifest,
    /// Directory containing the resolved files.
    pub root: PathBuf,
    /// Map of manifest filename (`ModelFile::name`) to resolved path on disk.
    pub files: BTreeMap<String, PathBuf>,
}

impl ResolvedModel {
    /// Look up the first resolved path matching `role`.
    #[must_use]
    pub fn file_for(&self, role: &FileRole) -> Option<&Path> {
        self.manifest
            .files
            .iter()
            .find(|f| &f.role == role)
            .and_then(|f| self.files.get(&f.name))
            .map(PathBuf::as_path)
    }

    /// Look up all resolved paths matching `role`.
    pub fn files_for<'a>(&'a self, role: &'a FileRole) -> impl Iterator<Item = &'a Path> {
        self.manifest
            .files
            .iter()
            .filter(move |f| &f.role == role)
            .filter_map(|f| self.files.get(&f.name))
            .map(PathBuf::as_path)
    }

    /// Return the resolved path for a required `role`, or [`Error::MissingData`].
    pub fn required_file(&self, role: &FileRole) -> Result<&Path, Error> {
        self.file_for(role).ok_or_else(|| Error::MissingData {
            what: format!("model `{}` file with role {role:?}", self.manifest.id),
            searched: vec![self.root.clone()],
        })
    }
}

/// Extensible in-memory catalog of [`ModelManifest`] definitions.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    manifests: BTreeMap<String, ModelManifest>,
}

impl Registry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a registry pre-populated with curated permissive-license presets.
    #[must_use]
    pub fn with_presets() -> Self {
        let mut reg = Self::new();
        for manifest in presets::all() {
            reg.manifests.insert(manifest.id.clone(), manifest);
        }
        reg
    }

    /// Validate and insert (or replace) a manifest by its `id`.
    pub fn register(&mut self, manifest: ModelManifest) -> Result<(), Error> {
        manifest.validate()?;
        self.manifests.insert(manifest.id.clone(), manifest);
        Ok(())
    }

    /// Look up a manifest by id.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&ModelManifest> {
        self.manifests.get(id)
    }

    /// Iterate over all registered manifests in sorted id order.
    pub fn iter(&self) -> impl Iterator<Item = &ModelManifest> {
        self.manifests.values()
    }

    /// Iterate over manifests matching a [`PipelineKind`].
    pub fn by_pipeline<'a>(
        &'a self,
        pipeline: &'a PipelineKind,
    ) -> impl Iterator<Item = &'a ModelManifest> {
        self.manifests
            .values()
            .filter(move |m| &m.pipeline == pipeline)
    }
}

/// Curated model manifests with permissive (`Apache-2.0` / `MIT`) licenses.
///
/// No model weights are bundled into this crate; callers either supply files
/// locally in a [`crate::ModelStore`] or download them via the opt-in `fetch`
/// feature.
pub mod presets {
    use super::*;

    /// Return all built-in curated permissive manifests.
    #[must_use]
    pub fn all() -> Vec<ModelManifest> {
        vec![
            ppocr_v5_mobile_en(),
            ppocr_v5_mobile_multi(),
            pp_lcnet_doc_ori(),
            uvdoc_rectification(),
            tesseract_fast_eng(),
        ]
    }

    /// PaddleOCR PP-OCRv5 mobile English model set (`Apache-2.0`).
    #[must_use]
    pub fn ppocr_v5_mobile_en() -> ModelManifest {
        ModelManifest {
            id: "ppocr-v5-mobile-en".into(),
            label: "PP-OCRv5 Mobile (English)".into(),
            version: "v5-mobile".into(),
            pipeline: PipelineKind::PpOcrV5,
            languages: vec!["en".into()],
            source: ModelSource::HuggingFace {
                repo: "monkt/paddleocr-onnx".into(),
                revision: "main".into(),
                subdir: None,
            },
            license: LicenseInfo::permissive("Apache-2.0"),
            files: vec![
                ModelFile {
                    role: FileRole::Detector,
                    name: "pp-ocrv5_mobile_det.onnx".into(),
                    remote_path: Some("detection/v5/det.onnx".into()),
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::Recognizer,
                    name: "en_pp-ocrv5_mobile_rec.onnx".into(),
                    remote_path: Some("languages/english/rec.onnx".into()),
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::Dictionary,
                    name: "ppocrv5_en_dict.txt".into(),
                    remote_path: Some("languages/english/dict.txt".into()),
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::TextlineOrientation,
                    name: "pp-lcnet_x1_0_textline_ori.onnx".into(),
                    remote_path: Some(
                        "preprocessing/textline-orientation/PP-LCNet_x1_0_textline_ori.onnx".into(),
                    ),
                    sha256: None,
                    size_bytes: None,
                    optional: true,
                },
                ModelFile {
                    role: FileRole::DocOrientation,
                    name: "pp-lcnet_x1_0_doc_ori.onnx".into(),
                    remote_path: Some(
                        "preprocessing/doc-orientation/PP-LCNet_x1_0_doc_ori.onnx".into(),
                    ),
                    sha256: None,
                    size_bytes: None,
                    optional: true,
                },
            ],
        }
    }

    /// PaddleOCR PP-OCRv5 mobile multilingual model set (`Apache-2.0`).
    #[must_use]
    pub fn ppocr_v5_mobile_multi() -> ModelManifest {
        ModelManifest {
            id: "ppocr-v5-mobile-multi".into(),
            label: "PP-OCRv5 Mobile (Multilingual)".into(),
            version: "v5-mobile".into(),
            pipeline: PipelineKind::PpOcrV5,
            languages: vec!["multi".into()],
            source: ModelSource::HuggingFace {
                repo: "monkt/paddleocr-onnx".into(),
                revision: "main".into(),
                subdir: None,
            },
            license: LicenseInfo::permissive("Apache-2.0"),
            files: vec![
                ModelFile {
                    role: FileRole::Detector,
                    name: "pp-ocrv5_mobile_det.onnx".into(),
                    remote_path: Some("detection/v5/det.onnx".into()),
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::Recognizer,
                    name: "pp-ocrv5_mobile_rec.onnx".into(),
                    remote_path: Some("languages/chinese/rec.onnx".into()),
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::Dictionary,
                    name: "ppocrv5_dict.txt".into(),
                    remote_path: Some("languages/chinese/dict.txt".into()),
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::TextlineOrientation,
                    name: "pp-lcnet_x1_0_textline_ori.onnx".into(),
                    remote_path: Some(
                        "preprocessing/textline-orientation/PP-LCNet_x1_0_textline_ori.onnx".into(),
                    ),
                    sha256: None,
                    size_bytes: None,
                    optional: true,
                },
                ModelFile {
                    role: FileRole::DocOrientation,
                    name: "pp-lcnet_x1_0_doc_ori.onnx".into(),
                    remote_path: Some(
                        "preprocessing/doc-orientation/PP-LCNet_x1_0_doc_ori.onnx".into(),
                    ),
                    sha256: None,
                    size_bytes: None,
                    optional: true,
                },
            ],
        }
    }

    /// PP-LCNet document orientation classifier (`Apache-2.0`).
    #[must_use]
    pub fn pp_lcnet_doc_ori() -> ModelManifest {
        ModelManifest {
            id: "pp-lcnet-doc-ori".into(),
            label: "PP-LCNet Document Orientation".into(),
            version: "x1.0".into(),
            pipeline: PipelineKind::DocOrientation,
            languages: Vec::new(),
            source: ModelSource::HuggingFace {
                repo: "monkt/paddleocr-onnx".into(),
                revision: "main".into(),
                subdir: Some("preprocessing/doc-orientation".into()),
            },
            license: LicenseInfo::permissive("Apache-2.0"),
            files: vec![ModelFile {
                role: FileRole::DocOrientation,
                name: "pp-lcnet_x1_0_doc_ori.onnx".into(),
                remote_path: Some("PP-LCNet_x1_0_doc_ori.onnx".into()),
                sha256: None,
                size_bytes: None,
                optional: false,
            }],
        }
    }

    /// UVDoc document page unwarping model (`Apache-2.0`).
    #[must_use]
    pub fn uvdoc_rectification() -> ModelManifest {
        ModelManifest {
            id: "uvdoc".into(),
            label: "UVDoc Page Rectification".into(),
            version: "1.0".into(),
            pipeline: PipelineKind::DocRectification,
            languages: Vec::new(),
            source: ModelSource::HuggingFace {
                repo: "monkt/paddleocr-onnx".into(),
                revision: "main".into(),
                subdir: Some("preprocessing/doc-unwarping".into()),
            },
            license: LicenseInfo::permissive("Apache-2.0"),
            files: vec![ModelFile {
                role: FileRole::Rectification,
                name: "uvdoc.onnx".into(),
                remote_path: Some("UVDoc.onnx".into()),
                sha256: None,
                size_bytes: None,
                optional: false,
            }],
        }
    }

    /// Tesseract `tessdata_fast` English language file (`Apache-2.0`).
    #[must_use]
    pub fn tesseract_fast_eng() -> ModelManifest {
        ModelManifest {
            id: "tesseract-fast-eng".into(),
            label: "Tesseract Fast (English)".into(),
            version: "4.1.0".into(),
            pipeline: PipelineKind::Tesseract,
            languages: vec!["eng".into()],
            source: ModelSource::Https {
                base_url: "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0"
                    .into(),
            },
            license: LicenseInfo::permissive("Apache-2.0"),
            files: vec![
                ModelFile {
                    role: FileRole::Tessdata,
                    name: "eng.traineddata".into(),
                    remote_path: None,
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::Tessdata,
                    name: "osd.traineddata".into(),
                    remote_path: None,
                    sha256: None,
                    size_bytes: None,
                    optional: true,
                },
            ],
        }
    }

    /// `ocrs` default Latin-script detection + recognition ONNX models
    /// (`CC-BY-SA-4.0`, trained on Google Research's HierText dataset).
    ///
    /// Because these weights carry a ShareAlike license (`permissive: false`),
    /// this manifest is intentionally omitted from [`all`] and requires
    /// explicit license opt-in when downloaded via the `fetch` feature.
    #[must_use]
    pub fn ocrs_default() -> ModelManifest {
        ModelManifest {
            id: "ocrs-default".into(),
            label: "ocrs Default (Latin)".into(),
            version: "onnx".into(),
            pipeline: PipelineKind::Ocrs,
            languages: vec!["en".into(), "latin".into()],
            source: ModelSource::Https {
                base_url: "https://ocrs-models.s3-accelerate.amazonaws.com".into(),
            },
            license: LicenseInfo::restricted(
                "CC-BY-SA-4.0",
                "Trained on HierText (Google Research); requires attribution and ShareAlike when redistributing or adapting weights.",
                Some("https://creativecommons.org/licenses/by-sa/4.0/".into()),
            ),
            files: vec![
                ModelFile {
                    role: FileRole::Detector,
                    name: "text-detection.onnx".into(),
                    remote_path: None,
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
                ModelFile {
                    role: FileRole::Recognizer,
                    name: "text-recognition.onnx".into(),
                    remote_path: None,
                    sha256: None,
                    size_bytes: None,
                    optional: false,
                },
            ],
        }
    }
}

fn parse_hf_uri(rest: &str) -> Result<ModelSource, Error> {
    if rest.is_empty() {
        return Err(Error::InvalidManifest {
            detail: "empty hf:// repository URI".into(),
        });
    }
    let parts: Vec<&str> = rest.split('/').collect();
    if parts.len() < 2 {
        return Err(Error::InvalidManifest {
            detail: format!("hf:// URI must be hf://<owner>/<repo>[@<rev>], got `hf://{rest}`"),
        });
    }
    let owner = parts[0];
    let (repo_name, revision) = match parts[1].split_once('@') {
        Some((r, rev)) => (r, rev),
        None => (parts[1], "main"),
    };
    let repo = format!("{owner}/{repo_name}");
    validate_hf_repo(&repo)?;
    validate_revision(revision)?;
    let subdir = if parts.len() > 2 {
        let joined = parts[2..].join("/");
        if joined.is_empty() {
            None
        } else {
            validate_relative_path(&joined)?;
            Some(joined)
        }
    } else {
        None
    };
    Ok(ModelSource::HuggingFace {
        repo,
        revision: revision.to_string(),
        subdir,
    })
}

pub(crate) fn validate_model_id(id: &str) -> Result<(), Error> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        || id.starts_with('.')
        || id.contains("..")
    {
        return Err(Error::InvalidManifest {
            detail: format!("invalid model id `{id}`"),
        });
    }
    Ok(())
}

pub(crate) fn validate_local_filename(name: &str) -> Result<(), Error> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name == "." || name == ".." {
        return Err(Error::InvalidManifest {
            detail: format!("invalid local filename `{name}`"),
        });
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(Error::InvalidManifest {
            detail: format!("invalid local filename `{name}`"),
        }),
    }
}

pub(crate) fn validate_relative_path(path: &str) -> Result<(), Error> {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return Err(Error::InvalidManifest {
            detail: format!("invalid relative path `{path}`"),
        });
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(Error::InvalidManifest {
                detail: format!("path traversal or empty segment in `{path}`"),
            });
        }
    }
    Ok(())
}

fn validate_hf_repo(repo: &str) -> Result<(), Error> {
    let Some((owner, name)) = repo.split_once('/') else {
        return Err(Error::InvalidManifest {
            detail: format!("invalid Hugging Face repo `{repo}` (expected owner/name)"),
        });
    };
    let valid_part = |s: &str| {
        !s.is_empty()
            && s != "."
            && s != ".."
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    if !valid_part(owner) || !valid_part(name) || name.contains('/') {
        return Err(Error::InvalidManifest {
            detail: format!("invalid Hugging Face repo `{repo}`"),
        });
    }
    Ok(())
}

fn validate_revision(rev: &str) -> Result<(), Error> {
    if rev.is_empty()
        || rev.contains("..")
        || rev.contains('/')
        || rev.contains('\\')
        || rev.contains('?')
        || rev.contains('#')
    {
        return Err(Error::InvalidManifest {
            detail: format!("invalid revision `{rev}`"),
        });
    }
    Ok(())
}

pub(crate) fn validate_sha256_hex(hex: &str) -> Result<(), Error> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::InvalidManifest {
            detail: format!("invalid SHA-256 hex digest `{hex}`"),
        });
    }
    Ok(())
}
