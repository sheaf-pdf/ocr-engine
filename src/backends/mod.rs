//! Optional OCR engine backends, each behind its own Cargo feature.

#[cfg(any(feature = "oar", feature = "onnx"))]
pub(crate) mod ort_runtime;

#[cfg(feature = "oar")]
pub mod oar;

#[cfg(feature = "ocrs")]
pub mod ocrs;

#[cfg(feature = "onnx")]
pub mod onnx;

#[cfg(feature = "tesseract")]
pub mod tesseract;

#[cfg(feature = "vlm-http")]
pub mod vlm;
