//! Pure-Rust neural OCR backend via `ocrs` and `rten` (`feature = "ocrs"`).
//!
//! Requires no external shared libraries (such as ONNX Runtime) and no C/C++
//! build toolchain. Loads both `.onnx` and `.rten` model files from disk or
//! memory.

use std::fmt;
use std::path::Path;

use ::ocrs::{DecodeMethod, ImageSource, OcrEngine as RawOcrsEngine, OcrEngineParams, TextItem};
use rten::Model;

use crate::engine::{BackendKind, EngineInfo, OcrEngine};
use crate::error::Error;
use crate::manifest::{FileRole, ResolvedModel};
use crate::types::{BBox, InputKind, Line, Page, PageImage, Word};

/// CTC decoding strategy for [`OcrsEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum OcrsDecodeMethod {
    /// Fast greedy CTC decoding (default).
    #[default]
    Greedy,
    /// Beam search decoding with the given beam `width`.
    BeamSearch {
        /// Number of candidate hypotheses kept at each step (`>= 1`).
        width: u32,
    },
}

impl From<OcrsDecodeMethod> for DecodeMethod {
    fn from(method: OcrsDecodeMethod) -> Self {
        match method {
            OcrsDecodeMethod::Greedy => Self::Greedy,
            OcrsDecodeMethod::BeamSearch { width } => Self::BeamSearch {
                width: width.max(1),
            },
        }
    }
}

/// Configuration options for [`OcrsEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct OcrsOptions {
    /// CTC decoding method (defaults to [`OcrsDecodeMethod::Greedy`]).
    pub decode_method: OcrsDecodeMethod,
    /// Custom character alphabet matching a custom recognition model. When
    /// `None`, `ocrs`'s default Latin alphabet is used.
    pub alphabet: Option<String>,
    /// Optional subset of characters allowed in recognition output (for
    /// example, digits only).
    pub allowed_chars: Option<String>,
}

/// Pure-Rust OCR engine powered by `ocrs` and `rten`.
pub struct OcrsEngine {
    engine: RawOcrsEngine,
    info: EngineInfo,
}

impl fmt::Debug for OcrsEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OcrsEngine")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl OcrsEngine {
    /// Load an `ocrs` engine from a [`ResolvedModel`] containing
    /// [`FileRole::Detector`] and [`FileRole::Recognizer`] artifacts.
    pub fn from_resolved(model: &ResolvedModel, options: &OcrsOptions) -> Result<Self, Error> {
        let det_path = model.required_file(&FileRole::Detector)?;
        let rec_path = model.required_file(&FileRole::Recognizer)?;

        let det = load_model_file(det_path)?;
        let rec = load_model_file(rec_path)?;

        let info = EngineInfo {
            backend: BackendKind::Ocrs,
            name: format!("ocrs {}", model.manifest.label),
            model_id: Some(model.manifest.id.clone()),
            languages: model.manifest.languages.clone(),
        };
        Self::from_models(det, rec, options, info)
    }

    /// Load an `ocrs` engine directly from detection and recognition model
    /// files on disk (`.onnx` or `.rten`).
    pub fn from_paths(
        detection_model: &Path,
        recognition_model: &Path,
        options: &OcrsOptions,
    ) -> Result<Self, Error> {
        let det = load_model_file(detection_model)?;
        let rec = load_model_file(recognition_model)?;
        Self::from_models(det, rec, options, default_info())
    }

    /// Load an `ocrs` engine from in-memory `.onnx` or `.rten` model buffers
    /// without touching the filesystem.
    pub fn from_bytes(
        detection_model: Vec<u8>,
        recognition_model: Vec<u8>,
        options: &OcrsOptions,
    ) -> Result<Self, Error> {
        let det = Model::load(detection_model).map_err(|e| Error::Init {
            backend: BackendKind::Ocrs.id(),
            detail: format!("loading detection model bytes: {e}"),
        })?;
        let rec = Model::load(recognition_model).map_err(|e| Error::Init {
            backend: BackendKind::Ocrs.id(),
            detail: format!("loading recognition model bytes: {e}"),
        })?;
        Self::from_models(det, rec, options, default_info())
    }

    fn from_models(
        detection_model: Model,
        recognition_model: Model,
        options: &OcrsOptions,
        info: EngineInfo,
    ) -> Result<Self, Error> {
        let params = OcrEngineParams {
            detection_model: Some(detection_model),
            recognition_model: Some(recognition_model),
            decode_method: options.decode_method.into(),
            alphabet: options.alphabet.clone(),
            allowed_chars: options.allowed_chars.clone(),
            ..OcrEngineParams::default()
        };

        let engine = RawOcrsEngine::new(params).map_err(|e| Error::Init {
            backend: BackendKind::Ocrs.id(),
            detail: format!("constructing ocrs engine: {e}"),
        })?;
        Ok(Self { engine, info })
    }
}

fn default_info() -> EngineInfo {
    EngineInfo {
        backend: BackendKind::Ocrs,
        name: "ocrs".into(),
        model_id: None,
        languages: vec!["en".into(), "latin".into()],
    }
}

fn load_model_file(path: &Path) -> Result<Model, Error> {
    if !path.is_file() {
        return Err(Error::MissingData {
            what: format!("ocrs model `{}`", path.display()),
            searched: vec![path.to_path_buf()],
        });
    }
    Model::load_file(path).map_err(|e| Error::Init {
        backend: BackendKind::Ocrs.id(),
        detail: format!("loading model {}: {e}", path.display()),
    })
}

impl OcrEngine for OcrsEngine {
    fn input(&self) -> InputKind {
        InputKind::Gray
    }

    fn recognize(&mut self, image: PageImage, dpi: u32) -> Result<Page, Error> {
        let (width, height, raw) = match &image {
            PageImage::Gray(img) => (img.width(), img.height(), img.as_raw().as_slice()),
            PageImage::Rgb(img) => (img.width(), img.height(), img.as_raw().as_slice()),
        };

        let img_source =
            ImageSource::from_bytes(raw, (width, height)).map_err(|e| Error::InvalidImage {
                detail: format!("invalid image for ocrs: {e}"),
            })?;
        let input = self
            .engine
            .prepare_input(img_source)
            .map_err(|e| Error::Recognize {
                backend: BackendKind::Ocrs.id(),
                detail: e.to_string(),
            })?;
        let word_rects = self
            .engine
            .detect_words(&input)
            .map_err(|e| Error::Recognize {
                backend: BackendKind::Ocrs.id(),
                detail: e.to_string(),
            })?;
        let line_rects = self.engine.find_text_lines(&input, &word_rects);
        let line_texts = self
            .engine
            .recognize_text(&input, &line_rects)
            .map_err(|e| Error::Recognize {
                backend: BackendKind::Ocrs.id(),
                detail: e.to_string(),
            })?;

        let mut lines = Vec::new();
        for text_line in line_texts.into_iter().flatten() {
            let line_str = text_line.to_string();
            let trimmed = line_str.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lr = text_line.bounding_rect();
            let line_bbox = BBox::new(
                lr.left() as f32,
                lr.top() as f32,
                lr.right() as f32,
                lr.bottom() as f32,
            );
            let words: Vec<Word> = text_line
                .words()
                .filter_map(|w| {
                    let s = w.to_string();
                    let t = s.trim();
                    if t.is_empty() {
                        return None;
                    }
                    let wr = w.bounding_rect();
                    Some(Word {
                        text: t.to_string(),
                        bbox: BBox::new(
                            wr.left() as f32,
                            wr.top() as f32,
                            wr.right() as f32,
                            wr.bottom() as f32,
                        ),
                        confidence: 1.0,
                    })
                })
                .collect();
            if !words.is_empty() {
                lines.push(Line {
                    text: trimmed.to_string(),
                    bbox: line_bbox,
                    confidence: 1.0,
                    words,
                });
            }
        }

        Ok(Page::from_lines(width, height, dpi, &self.info.name, lines))
    }

    fn describe(&self) -> EngineInfo {
        self.info.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::presets;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    #[test]
    fn decode_method_conversion_clamps_zero_beam_width() {
        assert!(matches!(
            DecodeMethod::from(OcrsDecodeMethod::Greedy),
            DecodeMethod::Greedy
        ));
        assert!(matches!(
            DecodeMethod::from(OcrsDecodeMethod::BeamSearch { width: 0 }),
            DecodeMethod::BeamSearch { width: 1 }
        ));
        assert!(matches!(
            DecodeMethod::from(OcrsDecodeMethod::BeamSearch { width: 8 }),
            DecodeMethod::BeamSearch { width: 8 }
        ));
    }

    #[test]
    fn from_bytes_rejects_corrupt_weights() {
        let err = OcrsEngine::from_bytes(
            b"not-an-onnx-model".to_vec(),
            b"also-not-a-model".to_vec(),
            &OcrsOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            Error::Init {
                backend: "ocrs",
                ..
            }
        ));
    }

    #[test]
    fn from_resolved_rejects_missing_detector() {
        let resolved = ResolvedModel {
            manifest: presets::ocrs_default(),
            root: PathBuf::from("/nonexistent"),
            files: BTreeMap::new(),
        };
        let err = OcrsEngine::from_resolved(&resolved, &OcrsOptions::default()).unwrap_err();
        assert!(matches!(err, Error::MissingData { .. }));
    }
}
