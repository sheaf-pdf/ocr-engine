# ocr-engine

Pluggable OCR engine abstraction, declarative model manifests (`hf://`, `https://`, local), opt-in dynamic model fetching, and document layout/orientation backends in Rust.

- **`#![forbid(unsafe_code)]`** — zero unsafe code in the crate.
- **Zero bundled weights** — models are declared via `ModelManifest` with explicit license metadata and optional SHA-256 pins, resolved locally through `ModelStore` or downloaded on demand behind `feature = "fetch"`.
- **Feature-gated backends (`default = []`)** — compile only the engines you need:
  - `ocrs`: Pure-Rust neural OCR on RTen (`ocrs` + `rten`, no external shared library or C/C++ toolchain; loads `.onnx` and `.rten` models).
  - `onnx`: Direct ONNX Runtime (`ort` `load-dynamic`) declarative multi-stage runner (DBNet detector, optional doc/line orientation & script router, CTC recognizers) configured via JSON pipeline specs.
  - `oar`: PaddleOCR (PP-OCRv5/v6), 4-way document orientation, and UVDoc page unwarping on dynamically loaded ONNX Runtime (`ort` `load-dynamic`).
  - `tesseract`: Tesseract 5 recognition and OSD (`tesseract-rs`).
  - `vlm-http`: OpenAI-compatible vision HTTP endpoints (Ollama, `llama.cpp`, vLLM, or cloud providers).
  - `cleanup`: Document image cleanup (page quad crop, perspective unwarp, edge clearing, shadow/lighting flattening, orientation, deskew, Sauvola binarization, despeckle), blank-page detection, and rigid inverse coordinate projection.
  - `fetch`: streaming downloads from Hugging Face Hub (`hf://`) and HTTPS URLs with SHA-256 verification, byte ceilings, cooperative cancellation (`in-progress`), and permissive-by-default license gating.

## Example

```rust
use ocr_engine::{ModelSource, Registry, presets};

// Parse a Hugging Face model source URI without performing network I/O.
let source = ModelSource::parse_uri("hf://monkt/paddleocr-onnx@main").unwrap();
let url = source.resolve_url("detection/v5/det.onnx").unwrap().unwrap();
assert_eq!(
    url,
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/detection/v5/det.onnx"
);

// Inspect curated permissive-license manifests in the default registry.
let registry = Registry::with_presets();
let en = registry.get("ppocr-v5-mobile-en").unwrap();
assert!(en.license.permissive);
assert_eq!(en.id, presets::ppocr_v5_mobile_en().id);
```

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/sheaf-pdf/ocr-engine/blob/main/LICENSE-APACHE))
- MIT license ([LICENSE-MIT](https://github.com/sheaf-pdf/ocr-engine/blob/main/LICENSE-MIT))

at your option.
