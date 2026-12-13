//! Document image cleanup, deskewing, binarization, and blank-page detection
//! (`feature = "cleanup"`).
//!
//! All pixel work here is independent of PDF structures and ML runtimes.
//! Callers can run purely algorithmic cleanup or pass optional ML callbacks
//! (such as `DocOrientationDetector` and `DocRectifier` from the `oar` backend)
//! via [`CleanupModels`].

pub mod blank;
pub mod clean;

pub use blank::{Sensitivity, Verdict, is_blank, judge_image};
pub use clean::{
    Cleaned, CleanupModels, CleanupParams, CleanupStage, Orienter, OutputMode, Quad, Unwarper,
    clean, clean_with, clear_edges, despeckle, edge_ink, find_page, flatten_light, otsu_level,
    quarter_turns, rotate, sauvola, skew_angle, turn, unwarp,
};

/// Convenience helper running [`clean`] with `oar` ML orientation and/or UVDoc
/// page-unwarping models wired into [`CleanupModels`].
#[cfg(feature = "oar")]
pub fn clean_with_oar(
    image: image::RgbImage,
    params: &CleanupParams,
    orient: Option<&crate::backends::oar::DocOrientationDetector>,
    unwarp: Option<&crate::backends::oar::DocRectifier>,
    progress: &dyn in_progress::Progress,
) -> Result<Cleaned, crate::Error> {
    let orient_fn = |img: &image::RgbImage| orient.and_then(|d| d.scores(img).ok());
    let unwarp_fn = |img: &image::RgbImage| unwarp.and_then(|r| r.unwarp(img).ok().flatten());
    let models = CleanupModels {
        orient: orient.map(|_| &orient_fn as Orienter<'_>),
        unwarp: unwarp.map(|_| &unwarp_fn as Unwarper<'_>),
    };
    clean(image, params, models, progress)
}
