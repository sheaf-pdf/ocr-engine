//! PaddleOCR (PP-OCRv5/v6), 4-way document orientation, and UVDoc page
//! rectification on ONNX Runtime via `oar-ocr` (`feature = "oar"`).
//!
//! ONNX Runtime is loaded dynamically via [`init_runtime`] (`load-dynamic`) so
//! binaries do not crash on CPUs lacking AVX2 before `main()`.

use std::fmt;
use std::path::Path;

use image::RgbImage;
use image::imageops::{rotate90, rotate180, rotate270};
use oar_ocr::core::config::OrtSessionConfig;
use oar_ocr::predictors::{DocumentOrientationPredictor, DocumentRectificationPredictor};
use oar_ocr::prelude::{OAROCR, OAROCRBuilder};

use crate::engine::{BackendKind, EngineInfo, OcrEngine};
use crate::error::Error;
use crate::geom::words_from_line;
use crate::manifest::{FileRole, ResolvedModel};
use crate::types::{BBox, InputKind, Line, Orientation, Page, PageImage};

/// Load Microsoft's ONNX Runtime shared library and initialize its process-wide
/// environment once per process.
///
/// The returned `ort` environment is retained for the lifetime of the process
/// so subsequent session creation reuses it (and is shared with the direct
/// `onnx` backend when both features are enabled). Failed attempts are not
/// cached so callers may retry with a corrected path.
pub fn init_runtime(library_path: &Path) -> Result<(), Error> {
    let _ = crate::backends::ort_runtime::init_environment(library_path, BackendKind::Oar.id())?;
    Ok(())
}

/// Configuration for [`OarEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OarOptions {
    /// Intra-op CPU threads per ONNX Runtime session (defaults to 2).
    pub intra_threads: usize,
    /// Enable text-line orientation classification if present in the manifest.
    pub use_textline_orientation: bool,
    /// Enable whole-document orientation classification if present in the
    /// manifest.
    pub use_doc_orientation: bool,
}

impl Default for OarOptions {
    fn default() -> Self {
        Self {
            intra_threads: 2,
            use_textline_orientation: true,
            use_doc_orientation: true,
        }
    }
}

/// PaddleOCR ONNX Runtime engine built from any compatible [`ResolvedModel`].
pub struct OarEngine {
    ocr: OAROCR,
    info: EngineInfo,
}

impl fmt::Debug for OarEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OarEngine")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl OarEngine {
    /// Load a PaddleOCR pipeline from `model` using the ONNX Runtime shared
    /// library at `runtime_lib`.
    pub fn from_resolved(
        model: &ResolvedModel,
        runtime_lib: &Path,
        options: &OarOptions,
    ) -> Result<Self, Error> {
        init_runtime(runtime_lib)?;
        let det = model.required_file(&FileRole::Detector)?;
        let rec = model.required_file(&FileRole::Recognizer)?;
        let dict = model.required_file(&FileRole::Dictionary)?;

        let mut builder =
            OAROCRBuilder::new(det.to_path_buf(), rec.to_path_buf(), dict.to_path_buf())
                .return_word_box(true)
                .image_batch_size(1)
                .ort_session(
                    OrtSessionConfig::new()
                        .with_intra_threads(options.intra_threads.max(1))
                        .with_log_severity_level(3),
                );

        if options.use_textline_orientation
            && let Some(p) = model.file_for(&FileRole::TextlineOrientation)
        {
            builder = builder.with_text_line_orientation_classification(p.to_path_buf());
        }
        if options.use_doc_orientation
            && let Some(p) = model.file_for(&FileRole::DocOrientation)
        {
            builder = builder.with_document_image_orientation_classification(p.to_path_buf());
        }

        let ocr = builder.build().map_err(|e| Error::Init {
            backend: BackendKind::Oar.id(),
            detail: format!("loading PaddleOCR models `{}`: {e}", model.manifest.id),
        })?;

        Ok(Self {
            ocr,
            info: EngineInfo {
                backend: BackendKind::Oar,
                name: format!("oar-ocr {}", model.manifest.label),
                model_id: Some(model.manifest.id.clone()),
                languages: model.manifest.languages.clone(),
            },
        })
    }
}

fn aabb(bbox: &oar_ocr::processors::BoundingBox) -> BBox {
    let [l, t, r, b] = bbox.points.iter().fold(
        [f32::MAX, f32::MAX, f32::MIN, f32::MIN],
        |[l, t, r, b], p| [l.min(p.x), t.min(p.y), r.max(p.x), b.max(p.y)],
    );
    BBox::new(l, t, r, b)
}

/// The turn that corrects a page found turned clockwise by `angle` degrees.
fn turn_for_angle(angle: f32) -> Option<Orientation> {
    let quarters = angle / 90.0;
    (quarters.is_finite() && quarters.fract() == 0.0)
        .then(|| Orientation::from_quarter_turns((-quarters).rem_euclid(4.0) as u8))
}

impl OcrEngine for OarEngine {
    fn input(&self) -> InputKind {
        InputKind::Rgb
    }

    fn recognize(&mut self, image: PageImage, dpi: u32) -> Result<Page, Error> {
        let PageImage::Rgb(rgb) = image else {
            return Err(Error::InputMismatch {
                expected: InputKind::Rgb,
                actual: image.kind(),
            });
        };
        let (width, height) = rgb.dimensions();
        let results = self.ocr.predict(vec![rgb]).map_err(|e| Error::Recognize {
            backend: BackendKind::Oar.id(),
            detail: e.to_string(),
        })?;

        let mut lines = Vec::new();
        for region in results.iter().flat_map(|r| r.text_regions.iter()) {
            let Some(text) = &region.text else { continue };
            if region.bounding_box.points.is_empty() {
                continue;
            }
            let line_box = aabb(&region.bounding_box);
            let boxes: Option<Vec<BBox>> = region.word_boxes.as_ref().map(|v| {
                v.iter()
                    .filter(|b| !b.points.is_empty())
                    .map(aabb)
                    .collect()
            });
            let conf = region.confidence.unwrap_or(0.0).clamp(0.0, 1.0);
            let words = words_from_line(text, line_box, boxes.as_deref(), conf);
            if !words.is_empty() {
                lines.push(Line {
                    text: text.trim().to_string(),
                    bbox: line_box,
                    confidence: conf,
                    words,
                });
            }
        }

        // `oar-ocr` has already turned its boxes back to the image we gave it.
        let mut page = Page::from_lines(width, height, dpi, &self.info.name, lines);
        page.orientation = results
            .first()
            .and_then(|r| r.orientation_angle)
            .and_then(turn_for_angle);
        Ok(page)
    }

    fn describe(&self) -> EngineInfo {
        self.info.clone()
    }
}

/// Whole-page orientation classifier using PP-LCNet over ONNX Runtime.
pub struct DocOrientationDetector {
    predictor: DocumentOrientationPredictor,
}

impl fmt::Debug for DocOrientationDetector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DocOrientationDetector")
            .finish_non_exhaustive()
    }
}

impl DocOrientationDetector {
    /// Load a document orientation classifier from `model_path`.
    pub fn from_path(model_path: &Path, runtime_lib: &Path) -> Result<Self, Error> {
        init_runtime(runtime_lib)?;
        let predictor = DocumentOrientationPredictor::builder()
            .topk(4)
            .build(model_path)
            .map_err(|e| Error::Init {
                backend: BackendKind::Oar.id(),
                detail: format!("loading orientation model {}: {e}", model_path.display()),
            })?;
        Ok(Self { predictor })
    }

    /// Confidence scores for `0`, `1`, `2`, `3` clockwise quarter turns to make
    /// `img` upright, averaged over all four 90° rotations to cancel directional
    /// bias.
    pub fn scores(&self, img: &RgbImage) -> Result<[f32; 4], Error> {
        let mut avg = [0.0f32; 4];
        let turned = [img.clone(), rotate90(img), rotate180(img), rotate270(img)];
        for (r, im) in turned.into_iter().enumerate() {
            let out = self
                .predictor
                .predict(vec![im])
                .map_err(|e| Error::Recognize {
                    backend: BackendKind::Oar.id(),
                    detail: e.to_string(),
                })?;
            let Some(classes) = out.orientations.first() else {
                continue;
            };
            for c in classes {
                if let Ok(deg) = c.label.parse::<u16>() {
                    let j = ((4 - (deg / 90) % 4) % 4) as usize;
                    avg[(j + r) % 4] += c.score / 4.0;
                }
            }
        }
        Ok(avg)
    }

    /// Return the detected [`Orientation`] when top class confidence meets
    /// `min_confidence` (recommended default: `0.45`).
    pub fn detect(
        &self,
        img: &RgbImage,
        min_confidence: f32,
    ) -> Result<Option<Orientation>, Error> {
        let scores = self.scores(img)?;
        let best = (0..4usize).max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
        Ok(best
            .filter(|&k| scores[k] >= min_confidence)
            .map(|k| Orientation::from_quarter_turns(k as u8)))
    }
}

/// Geometric page unwarping (rectification) using UVDoc over ONNX Runtime.
pub struct DocRectifier {
    predictor: DocumentRectificationPredictor,
}

impl fmt::Debug for DocRectifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DocRectifier").finish_non_exhaustive()
    }
}

impl DocRectifier {
    /// Load a UVDoc rectification model from `model_path`.
    pub fn from_path(model_path: &Path, runtime_lib: &Path) -> Result<Self, Error> {
        init_runtime(runtime_lib)?;
        let predictor = DocumentRectificationPredictor::builder()
            .build(model_path)
            .map_err(|e| Error::Init {
                backend: BackendKind::Oar.id(),
                detail: format!("loading rectification model {}: {e}", model_path.display()),
            })?;
        Ok(Self { predictor })
    }

    /// Flatten a curled or bent document photo.
    pub fn unwarp(&self, img: &RgbImage) -> Result<Option<RgbImage>, Error> {
        let mut out = self
            .predictor
            .predict(vec![img.clone()])
            .map_err(|e| Error::Recognize {
                backend: BackendKind::Oar.id(),
                detail: e.to_string(),
            })?;
        Ok((!out.images.is_empty()).then(|| out.images.swap_remove(0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angle_is_corrected_by_the_opposite_turn() {
        for (angle, turn) in [
            (0.0, Orientation::Deg0),
            (90.0, Orientation::Deg270),
            (180.0, Orientation::Deg180),
            (270.0, Orientation::Deg90),
        ] {
            assert_eq!(turn_for_angle(angle), Some(turn), "{angle}");
        }
        assert_eq!(turn_for_angle(45.0), None);
        assert_eq!(turn_for_angle(f32::NAN), None);
    }
}
