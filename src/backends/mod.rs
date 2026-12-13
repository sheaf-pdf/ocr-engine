//! Optional OCR engine backends, each behind its own Cargo feature.

#[cfg(feature = "oar")]
pub mod oar;

#[cfg(feature = "ocrs")]
pub mod ocrs;

#[cfg(feature = "tesseract")]
pub mod tesseract;

#[cfg(feature = "vlm-http")]
pub mod vlm;
