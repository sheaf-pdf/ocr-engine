//! Tesseract 5 backend via `tesseract-rs` (`feature = "tesseract"`).

use std::fmt;
use std::path::Path;

use image::GrayImage;
use tesseract_rs::{TessPageSegMode, TesseractAPI};

use crate::engine::{BackendKind, EngineInfo, OcrEngine};
use crate::error::Error;
use crate::store::ModelStore;
use crate::types::{BBox, InputKind, Orientation, Page, PageImage, Word};

/// Options for initializing [`TesseractEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TesseractOptions {
    /// Tesseract language expression (e.g., `"eng"` or `"eng+deu"`).
    pub lang: String,
    /// Page segmentation mode (`3` = fully automatic page segmentation).
    pub psm: u8,
}

impl Default for TesseractOptions {
    fn default() -> Self {
        Self {
            lang: "eng".into(),
            psm: 3,
        }
    }
}

/// Tesseract 5 OCR engine.
pub struct TesseractEngine {
    api: TesseractAPI,
    info: EngineInfo,
}

impl fmt::Debug for TesseractEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TesseractEngine")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl TesseractEngine {
    /// Initialize Tesseract from `tessdata_dir` containing `<lang>.traineddata`.
    pub fn from_dir(tessdata_dir: &Path, options: &TesseractOptions) -> Result<Self, Error> {
        for lang in options.lang.split('+').filter(|l| !l.is_empty()) {
            let file = tessdata_dir.join(format!("{lang}.traineddata"));
            if !file.is_file() {
                return Err(Error::MissingData {
                    what: format!("Tesseract language file `{lang}.traineddata`"),
                    searched: vec![tessdata_dir.to_path_buf()],
                });
            }
        }

        let api = TesseractAPI::new();
        api.init(tessdata_dir, &options.lang)
            .map_err(|e| Error::Init {
                backend: BackendKind::Tesseract.id(),
                detail: format!(
                    "loading `{}` from {}: {e}",
                    options.lang,
                    tessdata_dir.display()
                ),
            })?;
        api.set_page_seg_mode(TessPageSegMode::from_int(i32::from(options.psm)))
            .map_err(|e| Error::Init {
                backend: BackendKind::Tesseract.id(),
                detail: e.to_string(),
            })?;
        let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
        let _ = api.set_variable("debug_file", null);

        let languages = ModelStore::tessdata_languages(tessdata_dir);
        Ok(Self {
            api,
            info: EngineInfo {
                backend: BackendKind::Tesseract,
                name: format!("tesseract {}", TesseractAPI::version()),
                model_id: Some(format!("tesseract:{}", options.lang)),
                languages,
            },
        })
    }
}

impl OcrEngine for TesseractEngine {
    fn input(&self) -> InputKind {
        InputKind::Gray
    }

    fn recognize(&mut self, image: PageImage, dpi: u32) -> Result<Page, Error> {
        let PageImage::Gray(gray) = image else {
            return Err(Error::InputMismatch {
                expected: InputKind::Gray,
                actual: image.kind(),
            });
        };
        let (w, h) = (gray.width(), gray.height());
        let wi = i32::try_from(w).map_err(|_| Error::InvalidImage {
            detail: "image width exceeds i32::MAX".into(),
        })?;
        let hi = i32::try_from(h).map_err(|_| Error::InvalidImage {
            detail: "image height exceeds i32::MAX".into(),
        })?;
        let map_err = |e: tesseract_rs::TesseractError| Error::Recognize {
            backend: BackendKind::Tesseract.id(),
            detail: e.to_string(),
        };

        self.api
            .set_image(gray.as_raw(), wi, hi, 1, wi)
            .map_err(map_err)?;
        self.api
            .set_source_resolution(dpi as i32)
            .map_err(map_err)?;
        self.api.recognize().map_err(map_err)?;

        let mut words = Vec::new();
        if let Ok(it) = self.api.get_iterator() {
            loop {
                if let Ok((text, l, t, r, b, conf)) = it.get_word_with_bounds() {
                    let text = text.trim();
                    if !text.is_empty() {
                        words.push(Word {
                            text: text.to_string(),
                            bbox: BBox::new(l as f32, t as f32, r as f32, b as f32),
                            confidence: (conf / 100.0).clamp(0.0, 1.0),
                        });
                    }
                }
                if !it.next_word().unwrap_or(false) {
                    break;
                }
            }
        }
        let _ = self.api.clear();
        Ok(Page::from_words(w, h, dpi, &self.info.name, words))
    }

    fn describe(&self) -> EngineInfo {
        self.info.clone()
    }
}

/// Detect page orientation using Tesseract's `osd.traineddata` model, returning
/// `(orientation, confidence)`.
pub fn osd_orientation(
    tessdata_dir: &Path,
    img: &GrayImage,
    dpi: u32,
) -> Result<Option<(Orientation, f32)>, Error> {
    if !tessdata_dir.join("osd.traineddata").is_file() {
        return Err(Error::MissingData {
            what: "Tesseract OSD data (`osd.traineddata`)".into(),
            searched: vec![tessdata_dir.to_path_buf()],
        });
    }
    let api = TesseractAPI::new();
    api.init(tessdata_dir, "osd").map_err(|e| Error::Init {
        backend: BackendKind::Tesseract.id(),
        detail: e.to_string(),
    })?;
    let _ = api.set_page_seg_mode(TessPageSegMode::PSM_OSD_ONLY);
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let _ = api.set_variable("debug_file", null);

    let (w, h) = (img.width() as i32, img.height() as i32);
    api.set_image(img.as_raw(), w, h, 1, w)
        .map_err(|e| Error::Recognize {
            backend: BackendKind::Tesseract.id(),
            detail: e.to_string(),
        })?;
    api.set_source_resolution(dpi as i32)
        .map_err(|e| Error::Recognize {
            backend: BackendKind::Tesseract.id(),
            detail: e.to_string(),
        })?;

    Ok(api.detect_os().ok().map(|(deg, conf, _, _)| {
        let k = (deg.rem_euclid(360) / 90) as u8;
        (Orientation::from_quarter_turns((4 - k) % 4), conf)
    }))
}
