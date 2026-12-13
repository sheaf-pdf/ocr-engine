//! Pluggable OCR engine abstraction, declarative model manifests, dynamic
//! Hugging Face / HTTPS model fetching, and document layout/orientation
//! backends.
//!
//! `ocr-engine` decouples OCR callers from any single inference runtime or
//! hardcoded model release:
//!
//! - **Engine-agnostic types:** [`OcrEngine`], [`PageImage`], structured
//!   [`Page`] / [`Block`] / [`Line`] / [`Word`] / [`Table`] / [`Orientation`]
//!   outputs, and [`PxToPt`] / [`words_from_line`] geometry helpers.
//! - **Declarative manifests & local cache:** [`ModelManifest`] describes model
//!   bundles sourced from Hugging Face (`hf://owner/repo[@rev]`), HTTPS URLs,
//!   or local folders with explicit [`LicenseInfo`] and optional SHA-256 pins,
//!   resolved locally through [`ModelStore`].
//! - **Opt-in dynamic fetching (`feature = "fetch"`):** downloads missing
//!   artifacts on demand with streaming SHA-256 verification, atomic writes,
//!   byte limits, cooperative progress/cancellation (`in-progress`), and
//!   permissive-by-default license gating.
//! - **Optional image cleanup & deskew (`feature = "cleanup"`):** page quad
//!   detection, perspective unwarping, edge clearing, shadow/lighting
//!   flattening, orientation, fine deskew, Sauvola binarization, despeckling,
//!   blank-page detection, and rigid inverse coordinate projection back to
//!   source page coordinates.
//! - **Feature-gated backends (`default = []`):**
//!   - `ocrs`: Pure-Rust neural OCR on RTen (`ocrs` + `rten`, no external
//!     shared library or C/C++ toolchain; loads `.onnx` and `.rten` models).
//!   - `onnx`: Direct ONNX Runtime (`ort` `load-dynamic`, MSRV 1.92)
//!     declarative multi-stage runner (DBNet detector, optional doc/line
//!     orientation & script router, CTC recognizers) configured by JSON
//!     `OnnxPipelineSpec` — runs PP-OCRv5/v6 and custom Hugging Face
//!     multi-stage pipelines without wrapper crates.
//!   - `oar`: PaddleOCR (PP-OCRv5/v6), 4-way document orientation, and UVDoc
//!     page unwarping on dynamically loaded ONNX Runtime (`oar-ocr` + `ort`).
//!   - `tesseract`: Tesseract 5 recognition and OSD (`tesseract-rs`).
//!   - `vlm-http`: OpenAI-compatible vision HTTP endpoints (Ollama, `llama.cpp`,
//!     vLLM, or remote services).
//!
//! # Example
//!
//! ```
//! use ocr_engine::{ModelSource, Registry, presets};
//!
//! // Parse a Hugging Face model source URI without performing network I/O.
//! let source = ModelSource::parse_uri("hf://monkt/paddleocr-onnx@main").unwrap();
//! let url = source.resolve_url("detection/v5/det.onnx").unwrap().unwrap();
//! assert_eq!(
//!     url,
//!     "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/detection/v5/det.onnx"
//! );
//!
//! // Inspect curated permissive-license manifests in the default registry.
//! let registry = Registry::with_presets();
//! let en = registry.get("ppocr-v5-mobile-en").unwrap();
//! assert!(en.license.permissive);
//! assert_eq!(en.id, presets::ppocr_v5_mobile_en().id);
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod backends;
#[cfg(feature = "cleanup")]
pub mod cleanup;
pub mod engine;
pub mod error;
#[cfg(feature = "fetch")]
pub mod fetch;
pub mod geom;
pub mod manifest;
pub mod store;
pub mod types;

pub use engine::{BackendKind, EngineInfo, OcrEngine, compiled_backends};
pub use error::Error;
pub use geom::{PxToPt, RectPt, words_from_line};
pub use manifest::{
    FileRole, LicenseInfo, ModelFile, ModelManifest, ModelSource, PipelineKind, Registry,
    ResolvedModel, presets,
};
pub use store::{ModelStore, ORT_LIBRARY_NAME, file_sha256, verify_file_sha256};
pub use types::{
    BBox, Block, BlockKind, InputKind, Line, Orientation, Page, PageImage, PixelFormat, Table,
    TableCell, Word,
};

#[cfg(test)]
mod tests;
