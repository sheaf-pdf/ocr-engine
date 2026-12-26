//! End-to-end integration tests exercising real neural OCR weights against
//! `tests/fixtures/sample_en.png`.
//!
//! These tests download real model weights over HTTPS into the local
//! `ModelStore` cache on first run and are therefore marked `#[ignore]`.
//! Run them in release mode with:
//!
//! ```text
//! cargo test --release --features fetch,ocrs,onnx,oar --test live_models -- --ignored --nocapture
//! ```

#![cfg(all(
    feature = "fetch",
    any(feature = "ocrs", feature = "onnx", feature = "oar")
))]

use std::path::PathBuf;

use image::RgbImage;
use ocr_engine::fetch::{FetchOptions, LicensePolicy, fetch_model};
use ocr_engine::{ModelStore, Page, presets};

const SAMPLE_PNG: &[u8] = include_bytes!("fixtures/sample_en.png");

fn sample_rgb() -> RgbImage {
    image::load_from_memory(SAMPLE_PNG)
        .expect("decode sample_en.png")
        .into_rgb8()
}

fn cache_store() -> ModelStore {
    let dir = ModelStore::default_cache_dir()
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ocr-engine-cache"));
    ModelStore::new(dir)
}

#[allow(clippy::print_stderr)]
fn assert_sample_recognized(page: &Page, label: &str) {
    let full = page.text();
    let lower = full.to_ascii_lowercase();
    eprintln!(
        "[{label}] recognized {} lines:\n{full}",
        page.lines().count()
    );

    assert_eq!(page.width, 900, "[{label}] page width");
    assert_eq!(page.height, 360, "[{label}] page height");
    assert_eq!(page.dpi, 300, "[{label}] page dpi");

    for expected in [
        "invoice", "number", "2026", "total", "amount", "due", "42.50", "thank", "business",
    ] {
        assert!(
            lower.contains(expected),
            "[{label}] expected `{expected}` in recognized text:\n{full}"
        );
    }

    // Verify top-to-bottom reading order of the three lines.
    let mut invoice_y = None;
    let mut total_y = None;
    let mut thank_y = None;
    for line in page.lines() {
        let l = line.text.to_ascii_lowercase();
        if l.contains("invoice") {
            invoice_y = Some(line.bbox.top);
        }
        if l.contains("total") {
            total_y = Some(line.bbox.top);
        }
        if l.contains("thank") {
            thank_y = Some(line.bbox.top);
        }
    }
    let (y1, y2, y3) = (
        invoice_y.expect("invoice line"),
        total_y.expect("total line"),
        thank_y.expect("thank line"),
    );
    assert!(
        y1 < y2 && y2 < y3,
        "[{label}] expected monotonic line y ordering, got y1={y1}, y2={y2}, y3={y3}"
    );

    // Every word must have a finite, positive-area bounding box within page bounds.
    let mut word_count = 0usize;
    for word in page.words() {
        word_count += 1;
        assert!(
            word.bbox.is_finite(),
            "[{label}] non-finite bbox for `{}`",
            word.text
        );
        assert!(
            word.bbox.width() > 0.0 && word.bbox.height() > 0.0,
            "[{label}] empty bbox {:?} for `{}`",
            word.bbox,
            word.text
        );
        assert!(
            word.bbox.left >= -1.0
                && word.bbox.top >= -1.0
                && word.bbox.right <= page.width as f32 + 1.0
                && word.bbox.bottom <= page.height as f32 + 1.0,
            "[{label}] out-of-bounds bbox {:?} for `{}`",
            word.bbox,
            word.text
        );
    }
    assert!(
        word_count >= 10,
        "[{label}] expected at least 10 words, got {word_count}"
    );
}

/// A page recognized on the sample turned 90° clockwise has the words of the
/// `upright` run, each boxed where it lies on the turned image.
#[cfg(any(feature = "onnx", feature = "oar"))]
fn assert_same_words_on_page_turned_90_cw(turned: &Page, upright: &Page, label: &str) {
    use ocr_engine::{BBox, Orientation};

    assert_eq!(
        turned.orientation,
        Some(Orientation::Deg270),
        "[{label}] orientation"
    );
    assert_eq!(
        (turned.width, turned.height),
        (upright.height, upright.width),
        "[{label}] size"
    );
    assert_eq!(turned.text(), upright.text(), "[{label}] text");
    let h = upright.height as f32;
    assert_eq!(turned.words().count(), upright.words().count());
    for (t, u) in turned.words().zip(upright.words()) {
        assert_eq!(t.text, u.text, "[{label}]");
        let b = u.bbox;
        let want = BBox::new(h - b.bottom, b.left, h - b.top, b.right).to_array();
        assert!(
            t.bbox
                .to_array()
                .iter()
                .zip(want)
                .all(|(got, want)| (got - want).abs() <= 1.0),
            "[{label}] `{}` at {:?}, expected {want:?}",
            t.text,
            t.bbox
        );
    }
}

#[cfg(feature = "ocrs")]
#[test]
#[ignore = "downloads real ocrs ONNX models (~12 MB) into the local cache"]
fn live_ocrs_fetches_and_recognizes_sample() {
    use ocr_engine::backends::ocrs::{OcrsEngine, OcrsOptions};
    use ocr_engine::{Error, InputKind, OcrEngine, PageImage};

    let store = cache_store();
    let manifest = presets::ocrs_default();

    // Default permissive-only policy must refuse CC-BY-SA-4.0 weights.
    let mut strict = FetchOptions::default();
    strict.require_sha256 = false;
    let err = fetch_model(&store, &manifest, &strict, &in_progress::NoProgress).unwrap_err();
    assert!(matches!(err, Error::LicenseNotAccepted { .. }));

    // Explicit opt-in fetches (or reuses cached) models.
    let mut opts = FetchOptions::default();
    opts.license_policy = LicensePolicy::AcceptRestricted;
    opts.require_sha256 = false;
    let resolved =
        fetch_model(&store, &manifest, &opts, &in_progress::NoProgress).expect("fetch ocrs");

    let mut engine =
        OcrsEngine::from_resolved(&resolved, &OcrsOptions::default()).expect("load OcrsEngine");
    let gray = PageImage::Rgb(sample_rgb()).into_kind(InputKind::Gray);
    let page = engine.recognize(gray, 300).expect("ocrs recognize gray");
    assert_sample_recognized(&page, "ocrs-gray");

    // Also verify RGB input is accepted cleanly.
    let page_rgb = engine
        .recognize(PageImage::Rgb(sample_rgb()), 300)
        .expect("ocrs recognize rgb");
    assert_sample_recognized(&page_rgb, "ocrs-rgb");
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "downloads real PP-OCRv5 models and requires libonnxruntime"]
fn live_onnx_ppocr_v5_fetches_and_recognizes_upright_and_rotated() {
    use image::imageops::rotate90;
    use ocr_engine::backends::onnx::{OnnxEngine, OnnxOptions};
    use ocr_engine::{OcrEngine, Orientation, PageImage};

    let store = cache_store();
    let runtime = store
        .onnxruntime_path(None)
        .expect("libonnxruntime not found; set $ORT_DYLIB_PATH or install onnxruntime");

    let manifest = presets::ppocr_v5_mobile_en();
    let mut fetch_opts = FetchOptions::default();
    fetch_opts.license_policy = LicensePolicy::PermissiveOnly;
    fetch_opts.require_sha256 = false;
    fetch_opts.include_optional = true;
    let resolved = fetch_model(&store, &manifest, &fetch_opts, &in_progress::NoProgress)
        .expect("fetch ppocr-v5-mobile-en");

    let mut engine = OnnxEngine::from_resolved(&resolved, &runtime, &OnnxOptions::default())
        .expect("load OnnxEngine");

    let upright = engine
        .recognize(PageImage::Rgb(sample_rgb()), 300)
        .expect("onnx recognize upright");
    assert_eq!(upright.orientation, Some(Orientation::Deg0));
    assert_sample_recognized(&upright, "onnx-ppocr-v5-upright");

    // Rotate 90° CW -> doc_orientation should detect 270° CW correction, read
    // the text upright, and box it where it lies on the rotated image.
    let rotated = rotate90(&sample_rgb());
    let restored = engine
        .recognize(PageImage::Rgb(rotated), 300)
        .expect("onnx recognize rotated");
    assert_same_words_on_page_turned_90_cw(&restored, &upright, "onnx-ppocr-v5-rot90");
}

#[cfg(feature = "oar")]
#[test]
#[ignore = "downloads real PP-OCRv5 models and requires libonnxruntime"]
fn live_oar_ppocr_v5_and_doc_orientation() {
    use image::imageops::rotate90;
    use ocr_engine::backends::oar::{DocOrientationDetector, OarEngine, OarOptions};
    use ocr_engine::{FileRole, OcrEngine, Orientation, PageImage};

    let store = cache_store();
    let runtime = store
        .onnxruntime_path(None)
        .expect("libonnxruntime not found; set $ORT_DYLIB_PATH or install onnxruntime");

    let manifest = presets::ppocr_v5_mobile_en();
    let mut fetch_opts = FetchOptions::default();
    fetch_opts.license_policy = LicensePolicy::PermissiveOnly;
    fetch_opts.require_sha256 = false;
    fetch_opts.include_optional = true;
    let resolved = fetch_model(&store, &manifest, &fetch_opts, &in_progress::NoProgress)
        .expect("fetch ppocr-v5-mobile-en");

    let mut engine = OarEngine::from_resolved(&resolved, &runtime, &OarOptions::default())
        .expect("load OarEngine");
    let page = engine
        .recognize(PageImage::Rgb(sample_rgb()), 300)
        .expect("oar recognize");
    assert_eq!(page.orientation, Some(Orientation::Deg0));
    assert_sample_recognized(&page, "oar-ppocr-v5");
    let turned = engine
        .recognize(PageImage::Rgb(rotate90(&sample_rgb())), 300)
        .expect("oar recognize rotated");
    assert_same_words_on_page_turned_90_cw(&turned, &page, "oar-ppocr-v5-rot90");

    let ori_path = resolved
        .required_file(&FileRole::DocOrientation)
        .expect("doc orientation model");
    let detector =
        DocOrientationDetector::from_path(ori_path, &runtime).expect("load orientation detector");
    assert_eq!(
        detector.detect(&sample_rgb(), 0.45).unwrap(),
        Some(Orientation::Deg0)
    );
    assert_eq!(
        detector.detect(&rotate90(&sample_rgb()), 0.45).unwrap(),
        Some(Orientation::Deg270)
    );
}
