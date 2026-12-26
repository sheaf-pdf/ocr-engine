# Changelog

All notable changes to `ocr-engine` are documented in this file.

## 0.1.0-alpha.1 (unreleased)

- Initial `ocr-engine` API: engine-agnostic `OcrEngine` trait, structured `Page` / `Block` / `Line` / `Word` / `Table` / `Orientation` output types, `PageImage` conversion from RGBA/BGRA/RGB/Gray buffers, and `PxToPt` / `words_from_line` geometry helpers.
- Declarative `ModelManifest` format (`hf://org/repo[@rev]`, `https://`, and local paths), SHA-256 digest and path-traversal validation, curated permissive-license model presets, and local `ModelStore` caching with atomic writes.
- Opt-in `fetch` feature for dynamic model downloads from Hugging Face Hub and HTTPS URIs with SHA-256 verification, byte caps, cooperative progress/cancellation (`in-progress`), and explicit license gating (`LicensePolicy::PermissiveOnly` by default).
- Optional `cleanup` feature providing document image cleanup (`find_page`, perspective `unwarp`, `clear_edges`, `flatten_light`, `quarter_turns`, `skew_angle`/`rotate`, `sauvola`, `despeckle`, `u64` Otsu), `Photo`/`Scanner`/`Overlay` profiles, rigid inverse box projection (`Cleaned::project_page_to_source`), blank-page detection (`is_blank`, `judge_image`), and `oar` ML model adapters (`clean_with_oar`).
- `Page` size and boxes are always in the frame of the image given to `recognize`, and `Page::orientation` is the clockwise turn that makes its text upright: `onnx` turns its boxes back after orienting a page, `oar` reports the orientation it found, and `Cleaned::project_page_to_source` adds the cleanup turn to the backend's. `Orientation::then` composes two turns.
- `Page::from_words` groups flat words into lines, and `tesseract` reports its own text lines, instead of one line holding the whole page. `Page::located` is `false` for engines that give no positions (`vlm-http`).
- Optional backends behind Cargo features (`default = []`): `ocrs` (pure-Rust neural OCR on RTen supporting `.onnx` and `.rten` models with zero external shared libraries), `onnx` (direct `ort` `load-dynamic` declarative multi-stage runner supporting DBNet detection, optional doc/line orientation, script routing, and CTC recognition), `oar` (PaddleOCR PP-OCRv5/v6, 4-way document orientation, and UVDoc page unwarping over dynamically loaded ONNX Runtime), `tesseract` (Tesseract 5 + OSD), and `vlm-http` (OpenAI-compatible vision HTTP endpoints).
