//! Shared process-wide ONNX Runtime dynamic loader (`ort` `load-dynamic`).
//!
//! `ort` allows only a single active [`ort::environment::Environment`] per
//! process and retains only a weak handle internally. Holding the environment
//! here lets both the `oar` and direct `onnx` backends coexist in one binary.

use std::path::Path;
use std::sync::Mutex;

use crate::error::Error;

pub(crate) fn init_environment(
    library_path: &Path,
    backend: &'static str,
) -> Result<ort::environment::Environment, Error> {
    static ENV: Mutex<Option<ort::environment::Environment>> = Mutex::new(None);
    let mut guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let builder = ort::init_from(library_path).map_err(|e| Error::Init {
        backend,
        detail: format!("loading ONNX Runtime from {}: {e}", library_path.display()),
    })?;
    let env = builder
        .with_name("ocr-engine")
        .with_telemetry(false)
        .build()
        .map_err(|e| Error::Init {
            backend,
            detail: format!(
                "initializing ONNX Runtime environment from {}: {e}",
                library_path.display()
            ),
        })?;
    env.set_log_level(ort::logging::LogLevel::Error);
    #[cfg(feature = "oar")]
    let _ = oar_ocr::core::inference::set_ort_environment(env.clone());
    *guard = Some(env.clone());
    Ok(env)
}
