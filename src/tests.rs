//! Core unit tests and crate-level invariants.

use std::fs;

use crate::{
    BBox, BackendKind, Block, BlockKind, Error, FileRole, InputKind, LicenseInfo, Line, ModelFile,
    ModelManifest, ModelSource, ModelStore, Orientation, Page, PageImage, PipelineKind,
    PixelFormat, PxToPt, Registry, Word, compiled_backends, file_sha256, presets,
    verify_file_sha256, words_from_line,
};

#[test]
fn bbox_normalizes_and_unions() {
    let a = BBox::new(50.0, 40.0, 10.0, 20.0);
    assert_eq!(a.to_array(), [10.0, 20.0, 50.0, 40.0]);
    assert_eq!(a.width(), 40.0);
    assert_eq!(a.height(), 20.0);
    assert!(a.is_finite());

    let b = BBox::from_array([0.0, 30.0, 80.0, 100.0]);
    let u = a.union(b);
    assert_eq!(u.to_array(), [0.0, 20.0, 80.0, 100.0]);
    assert_eq!(BBox::union_all(&[a, b]), Some(u));
    assert_eq!(BBox::union_all(&[]), None);
}

#[test]
fn orientation_roundtrip() {
    for turns in 0u8..8 {
        let ori = Orientation::from_quarter_turns(turns);
        assert_eq!(ori.quarter_turns_cw(), turns % 4);
        assert_eq!(ori.degrees(), u16::from(turns % 4) * 90);
    }
}

/// Boxes found on a turned image come back to where the pixels were, judged by
/// `image`'s own rotations.
#[test]
fn page_turns_back_into_the_frame_of_the_source_image() {
    use image::imageops::{rotate90, rotate180, rotate270};
    use image::{GrayImage, Luma};

    let source = GrayImage::from_fn(9, 5, |x, y| {
        Luma([u8::from((2..5).contains(&x) && y == 1) * 255])
    });
    let ink = |img: &GrayImage| {
        let boxes: Vec<BBox> = img
            .enumerate_pixels()
            .filter(|(_, _, p)| p.0[0] != 0)
            .map(|(x, y, _)| BBox::new(x as f32, y as f32, x as f32 + 1.0, y as f32 + 1.0))
            .collect();
        BBox::union_all(&boxes).unwrap()
    };
    let turned = [
        source.clone(),
        rotate90(&source),
        rotate180(&source),
        rotate270(&source),
    ];
    for (turns, img) in (0u8..).zip(&turned) {
        let turn = Orientation::from_quarter_turns(turns);
        let word = Word {
            text: "ink".into(),
            bbox: ink(img),
            confidence: 1.0,
        };
        let mut page = Page::from_words(img.width(), img.height(), 72, "test", vec![word]);
        page.turn_back(turn);
        assert_eq!((page.width, page.height), (9, 5), "{turn:?}");
        assert_eq!(page.orientation, Some(turn));
        assert_eq!(page.words().next().unwrap().bbox, ink(&source), "{turn:?}");
        assert_eq!(page.blocks[0].bbox, ink(&source), "{turn:?}");
        assert_eq!(page.blocks[0].lines[0].bbox, ink(&source), "{turn:?}");
    }
}

#[test]
fn page_image_conversions_and_bounded_debug() {
    // BGRA pixel: B=10, G=20, R=30, A=255.
    let bgra = [10u8, 20, 30, 255, 100, 150, 200, 128];
    let rgb = PageImage::from_pixels(2, 1, PixelFormat::Bgra8, &bgra, InputKind::Rgb).unwrap();
    assert_eq!(rgb.kind(), InputKind::Rgb);
    assert_eq!(rgb.width(), 2);
    assert_eq!(rgb.height(), 1);
    match &rgb {
        PageImage::Rgb(img) => {
            assert_eq!(img.as_raw(), &[30, 20, 10, 200, 150, 100]);
        }
        PageImage::Gray(_) => panic!("expected RGB"),
    }

    // Bounded Debug prints dimensions, never pixel bytes.
    let dbg = format!("{rgb:?}");
    assert!(dbg.contains("PageImage::Rgb"));
    assert!(dbg.contains("width: 2"));
    assert!(dbg.contains("height: 1"));
    assert!(!dbg.contains("200"));

    // Convert RGB -> Gray and back.
    let gray = rgb.into_kind(InputKind::Gray);
    assert_eq!(gray.kind(), InputKind::Gray);
    let back_rgb = gray.into_kind(InputKind::Rgb);
    assert_eq!(back_rgb.kind(), InputKind::Rgb);

    // Gray8 -> Rgb replicates luma channel.
    let g_img = PageImage::from_pixels(1, 1, PixelFormat::Gray8, &[42], InputKind::Rgb).unwrap();
    match g_img {
        PageImage::Rgb(img) => assert_eq!(img.as_raw(), &[42, 42, 42]),
        PageImage::Gray(_) => panic!("expected RGB"),
    }

    // Rgba8 -> Gray uses Rec.601 luma.
    let rgba = [255u8, 255, 255, 0];
    let g2 = PageImage::from_pixels(1, 1, PixelFormat::Rgba8, &rgba, InputKind::Gray).unwrap();
    match g2 {
        PageImage::Gray(img) => assert_eq!(img.as_raw(), &[255]),
        PageImage::Rgb(_) => panic!("expected Gray"),
    }

    // Wrong length returns InvalidImage.
    let err =
        PageImage::from_pixels(2, 2, PixelFormat::Rgb8, &[0u8; 5], InputKind::Rgb).unwrap_err();
    assert!(matches!(err, Error::InvalidImage { .. }));
}

#[test]
fn page_constructors_and_bounded_debug() {
    let words = vec![
        Word {
            text: "Confidential".into(),
            bbox: BBox::new(10.0, 20.0, 90.0, 40.0),
            confidence: 0.9,
        },
        Word {
            text: "Payload".into(),
            bbox: BBox::new(100.0, 20.0, 170.0, 40.0),
            confidence: 0.7,
        },
    ];
    let page = Page::from_words(800, 1000, 300, "test-engine", words);
    assert_eq!(page.blocks.len(), 1);
    assert_eq!(page.lines().count(), 1);
    assert_eq!(page.words().count(), 2);
    assert_eq!(page.text(), "Confidential Payload");

    // Debug must not dump document text.
    let dbg = format!("{page:?}");
    assert!(!dbg.contains("Confidential"));
    assert!(!dbg.contains("Payload"));
    assert!(dbg.contains("words: 2"));
    assert!(dbg.contains("test-engine"));

    // Empty page has no blocks.
    let empty = Page::from_words(100, 100, 72, "empty", Vec::new());
    assert!(empty.blocks.is_empty());
    assert_eq!(empty.text(), "");

    // Multi-line page text joins lines with '\n'.
    let lines = vec![
        Line {
            text: "First".into(),
            bbox: BBox::new(0.0, 0.0, 50.0, 10.0),
            confidence: 0.95,
            words: vec![Word {
                text: "First".into(),
                bbox: BBox::new(0.0, 0.0, 50.0, 10.0),
                confidence: 0.95,
            }],
        },
        Line {
            text: "Second".into(),
            bbox: BBox::new(0.0, 15.0, 60.0, 25.0),
            confidence: 0.85,
            words: vec![Word {
                text: "Second".into(),
                bbox: BBox::new(0.0, 15.0, 60.0, 25.0),
                confidence: 0.85,
            }],
        },
    ];
    let multi = Page::from_lines(200, 300, 150, "line-engine", lines);
    assert_eq!(multi.text(), "First\nSecond");
    assert_eq!(multi.blocks[0].kind, BlockKind::Text);
    assert_eq!(
        Block {
            kind: BlockKind::Heading,
            bbox: BBox::new(0.0, 0.0, 10.0, 10.0),
            lines: Vec::new(),
            confidence: 1.0,
        }
        .kind,
        BlockKind::Heading
    );
}

#[test]
fn flat_words_are_grouped_into_lines_in_the_order_given() {
    let text = |words: &[(&str, [f32; 4])]| {
        let words = words
            .iter()
            .map(|&(text, bbox)| Word {
                text: text.into(),
                bbox: BBox::from_array(bbox),
                confidence: 0.5,
            })
            .collect();
        let page = Page::from_words(400, 400, 72, "test", words);
        assert!(page.located);
        page.text()
    };

    // Level words share a line, though they sit a little higher or lower.
    let rows = [
        ("First", [0.0, 10.0, 40.0, 30.0]),
        ("line", [50.0, 13.0, 80.0, 33.0]),
        ("Second", [0.0, 40.0, 50.0, 60.0]),
        ("row", [60.0, 42.0, 90.0, 60.0]),
    ];
    assert_eq!(text(&rows), "First line\nSecond row");

    // A second column, read after the first, stays after it.
    let columns = [
        ("alpha", [0.0, 10.0, 40.0, 30.0]),
        ("beta", [0.0, 40.0, 40.0, 60.0]),
        ("RIGHT", [200.0, 10.0, 240.0, 30.0]),
        ("COL", [200.0, 40.0, 240.0, 60.0]),
    ];
    assert_eq!(text(&columns), "alpha\nbeta\nRIGHT\nCOL");

    // One tall word doesn't split the line it stands in, and neither does a
    // low comma after a high quote.
    let uneven = [
        ("a", [0.0, 20.0, 10.0, 30.0]),
        ("TALL", [20.0, 0.0, 60.0, 34.0]),
        ("'", [62.0, 10.0, 64.0, 14.0]),
        (",", [66.0, 28.0, 68.0, 33.0]),
        ("b", [70.0, 20.0, 80.0, 30.0]),
    ];
    assert_eq!(text(&uneven), "a TALL ' , b");

    // Boxes that make no sense don't panic or swallow their neighbours.
    let bad = [
        ("a", [0.0, 10.0, 10.0, 20.0]),
        ("nan", [f32::NAN; 4]),
        ("b", [0.0, 40.0, 10.0, 50.0]),
    ];
    assert_eq!(text(&bad), "a\nnan\nb");
    assert_eq!(text(&[]), "");
}

#[test]
fn px_to_pt_maps_edges_and_normalizes() {
    // 612x792 pt rendered to 2550x3301 px (height rounded up by 1 px).
    let map = PxToPt::new(612.0, 792.0, 2550, 3301);
    let full = map.rect(BBox::new(2550.0, 3301.0, 0.0, 0.0));
    assert!((full.x - 0.0).abs() < 1e-4);
    assert!((full.y - 0.0).abs() < 1e-4);
    assert!((full.right() - 612.0).abs() < 1e-3);
    assert!((full.bottom() - 792.0).abs() < 1e-3);
}

#[test]
fn words_from_line_handles_all_four_modes() {
    let line = BBox::new(0.0, 0.0, 100.0, 20.0);

    // 1. Per-word boxes.
    let wboxes = [
        BBox::new(0.0, 0.0, 40.0, 20.0),
        BBox::new(50.0, 0.0, 100.0, 20.0),
    ];
    let out = words_from_line("hello world", line, Some(&wboxes), 0.9);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].text, "hello");
    assert_eq!(out[0].bbox, wboxes[0]);
    assert_eq!(out[1].text, "world");
    assert_eq!(out[1].bbox, wboxes[1]);

    // 2. Per-char boxes including space ("ab cd" = 5 chars).
    let cboxes: Vec<BBox> = (0..5)
        .map(|i| BBox::new((i * 10) as f32, 0.0, ((i + 1) * 10) as f32, 10.0))
        .collect();
    let out = words_from_line("ab cd", line, Some(&cboxes), 0.8);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].text, "ab");
    assert_eq!(out[0].bbox, BBox::new(0.0, 0.0, 20.0, 10.0));
    assert_eq!(out[1].text, "cd");
    assert_eq!(out[1].bbox, BBox::new(30.0, 0.0, 50.0, 10.0));

    // 3. Per non-whitespace char boxes ("ab cd" = 4 non-space chars).
    let nsboxes: Vec<BBox> = (0..4)
        .map(|i| BBox::new((i * 10) as f32, 0.0, ((i + 1) * 10) as f32, 10.0))
        .collect();
    let out = words_from_line("ab cd", line, Some(&nsboxes), 0.7);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].bbox, BBox::new(0.0, 0.0, 20.0, 10.0));
    assert_eq!(out[1].bbox, BBox::new(20.0, 0.0, 40.0, 10.0));

    // 4. Fallback on missing or mismatched boxes.
    let out = words_from_line("  foo   bar  ", line, None, 0.6);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "foo bar");
    assert_eq!(out[0].bbox, line);

    let out = words_from_line("foo bar", line, Some(&[line; 3]), 0.6);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "foo bar");

    // Whitespace-only yields empty.
    assert!(words_from_line("   \t\n ", line, None, 1.0).is_empty());
}

#[test]
fn model_source_uri_parsing_and_rejection() {
    let s1 = ModelSource::parse_uri("hf://org/model-repo").unwrap();
    assert_eq!(
        s1.resolve_url("det.onnx").unwrap().as_deref(),
        Some("https://huggingface.co/org/model-repo/resolve/main/det.onnx")
    );

    let s2 = ModelSource::parse_uri("hf://org/model-repo@abc1234/onnx/v2").unwrap();
    assert_eq!(
        s2.resolve_url("rec.onnx").unwrap().as_deref(),
        Some("https://huggingface.co/org/model-repo/resolve/abc1234/onnx/v2/rec.onnx")
    );

    let s3 = ModelSource::parse_uri("https://models.example.com/ocr/").unwrap();
    assert_eq!(
        s3.resolve_url("v1/det.onnx").unwrap().as_deref(),
        Some("https://models.example.com/ocr/v1/det.onnx")
    );

    let s4 = ModelSource::parse_uri("file:///opt/ocr/models").unwrap();
    assert_eq!(s4.resolve_url("det.onnx").unwrap(), None);

    // Reject insecure or malformed URIs and path traversal.
    assert!(ModelSource::parse_uri("http://example.com/models").is_err());
    assert!(ModelSource::parse_uri("https://example.com/models?token=1").is_err());
    assert!(ModelSource::parse_uri("hf://only-owner").is_err());
    assert!(ModelSource::parse_uri("hf://../bad@main").is_err());
    assert!(ModelSource::parse_uri("hf://org/repo@../rev").is_err());
    assert!(ModelSource::parse_uri("ftp://example.com/a").is_err());
    assert!(s1.resolve_url("../escape.onnx").is_err());
    assert!(s1.resolve_url("/abs.onnx").is_err());
    assert!(s1.resolve_url("a\\b.onnx").is_err());
}

#[test]
fn presets_validate_and_roundtrip_json() {
    let reg = Registry::with_presets();
    let all = presets::all();
    assert!(!all.is_empty());

    for manifest in &all {
        manifest.validate().expect("preset must validate");
        assert!(
            manifest.license.permissive,
            "curated preset `{}` must carry a permissive license",
            manifest.id
        );
        let json = manifest.to_json_pretty().unwrap();
        let parsed = ModelManifest::from_json(&json).unwrap();
        assert_eq!(&parsed, manifest);
        assert_eq!(reg.get(&manifest.id), Some(manifest));
    }

    assert!(reg.by_pipeline(&PipelineKind::PpOcrV5).count() >= 2);
    assert!(reg.by_pipeline(&PipelineKind::Tesseract).count() >= 1);

    // Opt-in ocrs preset carries explicit CC-BY-SA-4.0 metadata and stays out
    // of the permissive-only default catalog.
    let ocrs = presets::ocrs_default();
    ocrs.validate().expect("ocrs_default preset must validate");
    assert_eq!(ocrs.pipeline, PipelineKind::Ocrs);
    assert!(!ocrs.license.permissive);
    assert_eq!(ocrs.license.id, "CC-BY-SA-4.0");
    assert!(reg.get(&ocrs.id).is_none());
    let ocrs_json = ocrs.to_json_pretty().unwrap();
    assert_eq!(ModelManifest::from_json(&ocrs_json).unwrap(), ocrs);
}

#[test]
fn manifest_validation_rejects_bad_inputs() {
    let base = presets::pp_lcnet_doc_ori();

    // Bad id.
    let mut m = base.clone();
    m.id = "../escape".into();
    assert!(matches!(m.validate(), Err(Error::InvalidManifest { .. })));

    // Empty files.
    let mut m = base.clone();
    m.files.clear();
    assert!(matches!(m.validate(), Err(Error::InvalidManifest { .. })));

    // Duplicate filename.
    let mut m = base.clone();
    m.files.push(m.files[0].clone());
    assert!(matches!(m.validate(), Err(Error::InvalidManifest { .. })));

    // Traversal in local filename.
    let mut m = base.clone();
    m.files[0].name = "../evil.onnx".into();
    assert!(matches!(m.validate(), Err(Error::InvalidManifest { .. })));

    // Bad SHA-256.
    let mut m = base.clone();
    m.files[0].sha256 = Some("not-a-valid-sha256".into());
    assert!(matches!(m.validate(), Err(Error::InvalidManifest { .. })));

    // Empty license id.
    let mut m = base;
    m.license = LicenseInfo::permissive("   ");
    assert!(matches!(m.validate(), Err(Error::InvalidManifest { .. })));
}

#[test]
fn model_store_local_resolution_digests_and_atomic_write() {
    let tmp = tempfile::tempdir().unwrap();
    let extra = tempfile::tempdir().unwrap();
    let store = ModelStore::new(tmp.path()).with_search_dir(extra.path());

    // Write atomic file and hash it.
    let payload = b"fake-onnx-weights-v1";
    let written =
        ModelStore::write_atomic(&extra.path().join("models"), "det.onnx", payload).unwrap();
    let digest = file_sha256(&written).unwrap();
    assert_eq!(digest.len(), 64);
    verify_file_sha256(&written, "det.onnx", &digest).unwrap();

    // Manifest with one required file in extra/models and one optional missing file.
    let manifest = ModelManifest {
        id: "test-model".into(),
        label: "Test Model".into(),
        version: "1".into(),
        pipeline: PipelineKind::PpOcrV5,
        languages: vec!["en".into()],
        source: ModelSource::Https {
            base_url: "https://models.example.com".into(),
        },
        license: LicenseInfo::permissive("Apache-2.0"),
        files: vec![
            ModelFile {
                role: FileRole::Detector,
                name: "det.onnx".into(),
                remote_path: None,
                sha256: Some(digest.clone()),
                size_bytes: Some(payload.len() as u64),
                optional: false,
            },
            ModelFile {
                role: FileRole::DocOrientation,
                name: "ori.onnx".into(),
                remote_path: None,
                sha256: None,
                size_bytes: None,
                optional: true,
            },
        ],
    };

    let resolved = store.resolve_local(&manifest, true).unwrap();
    assert_eq!(
        resolved.required_file(&FileRole::Detector).unwrap(),
        written.as_path()
    );
    assert!(resolved.file_for(&FileRole::DocOrientation).is_none());

    // Tampered digest fails verification.
    let mut bad = manifest.clone();
    bad.files[0].sha256 = Some("0".repeat(64));
    let err = store.resolve_local(&bad, true).unwrap_err();
    assert!(matches!(err, Error::DigestMismatch { .. }));

    // Missing required file reports searched dirs.
    let mut missing = manifest;
    missing.files[1].optional = false;
    let err = store.resolve_local(&missing, false).unwrap_err();
    match err {
        Error::MissingData { searched, .. } => assert!(!searched.is_empty()),
        other => panic!("expected MissingData, got {other:?}"),
    }

    // Tessdata language discovery.
    let tess = tmp.path().join("tessdata");
    fs::create_dir_all(&tess).unwrap();
    fs::write(tess.join("fra.traineddata"), b"").unwrap();
    fs::write(tess.join("eng.traineddata"), b"").unwrap();
    fs::write(tess.join("README.txt"), b"").unwrap();
    assert_eq!(ModelStore::tessdata_languages(&tess), vec!["eng", "fra"]);
}

#[test]
fn backend_kind_serde_and_compiled_list() {
    for &kind in BackendKind::ALL {
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(json, format!("\"{}\"", kind.id()));
        let back: BackendKind = serde_json::from_str(&json).unwrap();
        assert_eq!(back, kind);
        assert!(!kind.label().is_empty());
    }
    let compiled = compiled_backends();
    for kind in &compiled {
        assert!(kind.is_compiled());
    }
}

#[test]
fn readme_invariants_match_crate_docs() {
    let readme = include_str!("../README.md");
    let lib_rs = include_str!("lib.rs");

    // Extract first ```rust block from README.md.
    let readme_code = extract_first_fenced(readme, "```rust")
        .expect("README.md must contain a ```rust example block");

    // Extract first ``` block from //! doc comments in src/lib.rs.
    let doc_text: String = lib_rs
        .lines()
        .take_while(|l| l.starts_with("//!") || l.is_empty())
        .filter_map(|l| l.strip_prefix("//!"))
        .map(|l| l.strip_prefix(' ').unwrap_or(l))
        .collect::<Vec<_>>()
        .join("\n");
    let lib_code =
        extract_first_fenced(&doc_text, "```").expect("src/lib.rs must contain a doc example");

    assert_eq!(
        readme_code, lib_code,
        "README.md example block and src/lib.rs crate-level example must match line-for-line"
    );

    assert!(readme.contains("https://github.com/sheaf-pdf/ocr-engine/blob/main/LICENSE-APACHE"));
    assert!(readme.contains("https://github.com/sheaf-pdf/ocr-engine/blob/main/LICENSE-MIT"));
    assert!(
        !readme.contains("](../"),
        "README.md must not contain broken relative parent links"
    );
}

fn extract_first_fenced(src: &str, open: &str) -> Option<String> {
    let mut lines = src.lines();
    while let Some(line) = lines.next() {
        if line.trim() == open {
            let mut body = Vec::new();
            for code_line in lines {
                if code_line.trim() == "```" {
                    return Some(body.join("\n"));
                }
                body.push(code_line);
            }
            return None;
        }
    }
    None
}
