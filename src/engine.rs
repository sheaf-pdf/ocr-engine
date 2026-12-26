//! The [`OcrEngine`] trait and compiled-backend registry.

use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::types::{InputKind, Page, PageImage};

/// Known OCR backend implementations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum BackendKind {
    /// PaddleOCR models on ONNX Runtime via `oar-ocr` (`feature = "oar"`).
    Oar,
    /// Declarative multi-stage ONNX pipeline directly on `ort` (`feature = "onnx"`).
    Onnx,
    /// Pure-Rust neural OCR via `ocrs` / RTen (`feature = "ocrs"`).
    Ocrs,
    /// Tesseract 5 via `tesseract-rs` (`feature = "tesseract"`).
    Tesseract,
    /// OpenAI-compatible vision HTTP endpoint (`feature = "vlm-http"`).
    VlmHttp,
}

impl BackendKind {
    /// All backend variants recognized by this crate.
    pub const ALL: &'static [Self] = &[
        Self::Oar,
        Self::Onnx,
        Self::Ocrs,
        Self::Tesseract,
        Self::VlmHttp,
    ];

    /// Stable kebab-case identifier suitable for configuration files.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Oar => "oar",
            Self::Onnx => "onnx",
            Self::Ocrs => "ocrs",
            Self::Tesseract => "tesseract",
            Self::VlmHttp => "vlm-http",
        }
    }

    /// Human-readable display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Oar => "PaddleOCR (ONNX Runtime)",
            Self::Onnx => "ONNX Pipeline (Direct ORT)",
            Self::Ocrs => "ocrs (Pure Rust / RTen)",
            Self::Tesseract => "Tesseract",
            Self::VlmHttp => "Vision Language Model (HTTP)",
        }
    }

    /// Whether this backend was enabled at compile time via its Cargo feature.
    #[must_use]
    pub const fn is_compiled(self) -> bool {
        match self {
            Self::Oar => cfg!(feature = "oar"),
            Self::Onnx => cfg!(feature = "onnx"),
            Self::Ocrs => cfg!(feature = "ocrs"),
            Self::Tesseract => cfg!(feature = "tesseract"),
            Self::VlmHttp => cfg!(feature = "vlm-http"),
        }
    }
}

/// Metadata reported by an initialized [`OcrEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineInfo {
    /// Backend family powering this engine.
    pub backend: BackendKind,
    /// Engine name and version (e.g., `"oar-ocr PP-OCRv5 English"`).
    pub name: String,
    /// Manifest identifier of the active model, if loaded from a manifest.
    pub model_id: Option<String>,
    /// Language codes or script identifiers supported by the loaded model.
    pub languages: Vec<String>,
}

/// A stateful OCR engine instance.
///
/// Engines are `Send` so callers can own one instance per worker thread without
/// sharing mutable inference state across threads.
pub trait OcrEngine: Send {
    /// Preferred input color space for [`Self::recognize`].
    fn input(&self) -> InputKind;

    /// Recognize text and layout from `image` rendered at `dpi`.
    ///
    /// The size and every box of the returned [`Page`] are in the frame of
    /// `image` as given. An engine that turns the image to read it turns its
    /// boxes back, and reports the turn as [`Page::orientation`].
    fn recognize(&mut self, image: PageImage, dpi: u32) -> Result<Page, Error>;

    /// Describe the active engine and loaded model.
    fn describe(&self) -> EngineInfo;
}

/// Return all backends compiled into the current build.
#[must_use]
pub fn compiled_backends() -> Vec<BackendKind> {
    BackendKind::ALL
        .iter()
        .copied()
        .filter(|b| b.is_compiled())
        .collect()
}
