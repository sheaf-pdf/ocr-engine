//! Cleaning up scans and photos of paper into upright, level, high-contrast
//! pages.
//!
//! [`clean`] runs the full pipeline; each step is also exported individually so
//! callers and UIs can preview or compose steps directly:
//!
//! 1. [`find_page`]: detect the four corners of a page in a photo.
//! 2. [`unwarp`]: perspective-rectify the quad into a rectangular page.
//! 3. [`clear_edges`]: paint leftover background touching cropped edges to the
//!    nearby paper color.
//! 4. [`flatten_light`]: remove shadows and color casts, whitening paper before
//!    rotation and orientation.
//! 5. [`quarter_turns`] (+ optional ML [`CleanupModels::orient`]): turn sideways
//!    or upside-down pages upright.
//! 6. [`skew_angle`] and [`rotate`]: make text lines level.
//! 7. [`sauvola`] and [`despeckle`]: binarize to clean black-and-white.
//!
//! Analysis runs on a downscaled copy (~1,000 px long side) for speed and noise
//! immunity, while pixel transforms run at full resolution.

use std::collections::{HashMap, HashSet};
use std::fmt;

use image::imageops::FilterType;
use image::{GrayImage, Luma, Rgb, RgbImage};
use imageproc::geometric_transformations::{Border, Interpolation, Projection};
use imageproc::point::Point;
use in_progress::{Progress, Unit};
use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::types::{BBox, InputKind, Orientation, Page, PageImage, rgb_to_luma};

/// Long-side length used during page/orientation/skew analysis.
const ANALYSIS: u32 = 1000;

/// Output color space produced by [`clean`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OutputMode {
    /// 8-bit RGB color.
    #[default]
    Color,
    /// 8-bit grayscale.
    Gray,
    /// Binary black-and-white (`0` ink / `255` paper via Sauvola thresholding
    /// and optional despeckle).
    Bw,
}

/// Parameters controlling [`clean`] and [`clean_with`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct CleanupParams {
    /// Detect the page quad in a photo and perspective-crop it out.
    pub crop: bool,
    /// Turn sideways or upside-down pages upright.
    pub orient: bool,
    /// Measure and remove fine skew (`-15°..=15°`).
    pub deskew: bool,
    /// Even out lighting, remove shadows/color casts, and whiten paper.
    pub flatten: bool,
    /// Flatten curled or bent pages using [`CleanupModels::unwarp`] when
    /// provided (off by default because neural unwarping can slightly wobble
    /// already-flat scans).
    pub flatten_curl: bool,
    /// Output color mode.
    pub mode: OutputMode,
    /// Sauvola's `k` parameter (higher values discard fainter strokes; default
    /// `0.25`).
    pub threshold_k: f32,
    /// Remove isolated black specks in [`OutputMode::Bw`] output.
    pub despeckle: bool,
    /// Optional target bounding dimensions `(width, height)` scaled to fit
    /// (matching longer side to longer side, up to 2× upscale) before final
    /// thresholding.
    pub fit: Option<(u32, u32)>,
}

impl Default for CleanupParams {
    fn default() -> Self {
        Self::photo()
    }
}

impl CleanupParams {
    /// Profile for phone/camera photos of paper (`crop`, `flatten`, `orient`,
    /// and `deskew` enabled).
    #[must_use]
    pub const fn photo() -> Self {
        Self {
            crop: true,
            orient: true,
            deskew: true,
            flatten: true,
            flatten_curl: false,
            mode: OutputMode::Color,
            threshold_k: 0.25,
            despeckle: true,
            fit: None,
        }
    }

    /// Profile for flatbed or feeder scanners (`crop` and `flatten` off;
    /// `orient` and `deskew` on).
    #[must_use]
    pub const fn scanner() -> Self {
        Self {
            crop: false,
            flatten: false,
            ..Self::photo()
        }
    }

    /// Profile safe for preprocessing an existing PDF page before overlaying a
    /// text layer onto the **unmodified** page: keeps geometry strictly rigid
    /// (`crop: false`, `flatten_curl: false`) so [`Cleaned::project_page_to_source`]
    /// maps recognized word boxes back to the source page accurately.
    #[must_use]
    pub const fn overlay() -> Self {
        Self {
            crop: false,
            flatten_curl: false,
            ..Self::photo()
        }
    }

    /// Returns `true` when every enabled geometric step is rigidly invertible
    /// back to source-image pixel coordinates (`!crop && !flatten_curl`).
    #[must_use]
    pub const fn is_geometry_invertible(&self) -> bool {
        !self.crop && !self.flatten_curl
    }
}

/// Four page corners in image pixels: `[top-left, top-right, bottom-right, bottom-left]`.
pub type Quad = [(f32, f32); 4];

/// Callback querying an ML model for whole-page orientation scores across
/// `0, 1, 2, 3` clockwise quarter turns (higher means more confident).
pub type Orienter<'a> = &'a dyn Fn(&RgbImage) -> Option<[f32; 4]>;

/// Callback querying an ML model to flatten a curled page, returning `None`
/// when unavailable or skipped.
pub type Unwarper<'a> = &'a dyn Fn(&RgbImage) -> Option<RgbImage>;

/// Optional ML callbacks used by [`clean`] when supplied by the caller.
/// Without them, cleanup falls back to purely algorithmic heuristics.
#[derive(Default, Clone, Copy)]
pub struct CleanupModels<'a> {
    /// Whole-page orientation classifier (distinguishes 0° vs 180° and 90° vs
    /// 270°).
    pub orient: Option<Orienter<'a>>,
    /// Neural page unwarper (used only when [`CleanupParams::flatten_curl`] is
    /// `true`).
    pub unwarp: Option<Unwarper<'a>>,
}

impl fmt::Debug for CleanupModels<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CleanupModels")
            .field("has_orient", &self.orient.is_some())
            .field("has_unwarp", &self.unwarp.is_some())
            .finish()
    }
}

/// Tiebreak prior added to the two quarter turns aligned with heuristic word
/// axis direction.
const AXIS_PRIOR: f32 = 0.15;

/// Result of [`clean`] / [`clean_with`], including geometric metadata needed
/// for previews or projecting OCR boxes back onto the source page.
///
/// `Debug` prints dimensions and geometric summary, never raw pixel buffers.
#[derive(Clone)]
pub struct Cleaned {
    /// Cleaned page image ready for OCR or encoding.
    pub image: PageImage,
    /// Original input width in pixels.
    pub source_width: u32,
    /// Original input height in pixels.
    pub source_height: u32,
    /// Detected page quad in source pixels when perspective cropping ran.
    pub quad: Option<Quad>,
    /// Clockwise quarter-turn orientation applied to stand the page upright.
    pub orientation: Orientation,
    /// Fine skew angle removed in degrees (clockwise positive).
    pub skew: f32,
    /// Whether nonlinear curl flattening (`models.unwarp`) was applied.
    pub uncurled: bool,
    /// Width after quarter-turn rotation and before optional `fit` resize.
    turned_width: u32,
    /// Height after quarter-turn rotation and before optional `fit` resize.
    turned_height: u32,
}

impl fmt::Debug for Cleaned {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cleaned")
            .field("image", &self.image)
            .field("source_width", &self.source_width)
            .field("source_height", &self.source_height)
            .field("quad", &self.quad)
            .field("orientation", &self.orientation)
            .field("skew", &self.skew)
            .field("uncurled", &self.uncurled)
            .finish()
    }
}

impl Cleaned {
    /// Clockwise quarter turns applied (`0..=3`).
    #[must_use]
    pub const fn turns(&self) -> u8 {
        self.orientation.quarter_turns_cw()
    }

    /// Returns `true` when no nonlinear crop or curl unwarp ran, meaning
    /// coordinates in [`Self::image`] map rigidly back to `(source_width, source_height)`.
    #[must_use]
    pub const fn is_rigid(&self) -> bool {
        self.quad.is_none() && !self.uncurled
    }

    /// Project a pixel coordinate `(x, y)` from [`Self::image`] back into the
    /// unmodified source image's pixel coordinate space.
    ///
    /// Returns `None` when nonlinear geometry (`crop` or `flatten_curl`) ran.
    #[must_use]
    pub fn project_point_to_source(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        if !self.is_rigid() {
            return None;
        }
        let cw = self.image.width().max(1) as f32;
        let ch = self.image.height().max(1) as f32;
        let tw = self.turned_width.max(1) as f32;
        let th = self.turned_height.max(1) as f32;

        // 1. Undo optional `fit` scaling back into rotated/turned pixel space.
        let mut px = x * (tw / cw);
        let mut py = y * (th / ch);

        // 2. Undo fine skew rotation (`rotate(&img, -skew)` -> inverse is `+skew`
        //    clockwise about `(tw/2, th/2)`).
        if self.skew.abs() >= 0.05 {
            let cx = tw * 0.5;
            let cy = th * 0.5;
            let (s, c) = self.skew.to_radians().sin_cos();
            let dx = px - cx;
            let dy = py - cy;
            px = cx + dx * c - dy * s;
            py = cy + dx * s + dy * c;
        }

        // 3. Undo clockwise quarter turns back into `(source_width, source_height)`.
        let sw = self.source_width as f32;
        let sh = self.source_height as f32;
        let (sx, sy) = match self.orientation {
            Orientation::Deg0 => (px, py),
            Orientation::Deg90 => (py, sh - px),
            Orientation::Deg180 => (sw - px, sh - py),
            Orientation::Deg270 => (sw - py, px),
        };
        Some((sx.clamp(0.0, sw), sy.clamp(0.0, sh)))
    }

    /// Project a bounding box from [`Self::image`] coordinates back into source
    /// image pixel coordinates, returning `None` if nonlinear geometry ran.
    #[must_use]
    pub fn project_bbox_to_source(&self, bbox: BBox) -> Option<BBox> {
        let corners = [
            self.project_point_to_source(bbox.left, bbox.top)?,
            self.project_point_to_source(bbox.right, bbox.top)?,
            self.project_point_to_source(bbox.right, bbox.bottom)?,
            self.project_point_to_source(bbox.left, bbox.bottom)?,
        ];
        let mut l = f32::INFINITY;
        let mut t = f32::INFINITY;
        let mut r = f32::NEG_INFINITY;
        let mut b = f32::NEG_INFINITY;
        for (x, y) in corners {
            l = l.min(x);
            t = t.min(y);
            r = r.max(x);
            b = b.max(y);
        }
        Some(BBox::new(l, t, r, b))
    }

    /// Project every bounding box in `page` (blocks, lines, words, tables, and
    /// table cells) from [`Self::image`] coordinates back to source image
    /// coordinates.
    ///
    /// Returns `false` and leaves `page` untouched when [`Self::is_rigid`] is
    /// `false`.
    pub fn project_page_to_source(&self, page: &mut Page) -> bool {
        if !self.is_rigid() {
            return false;
        }
        for block in &mut page.blocks {
            if let Some(b) = self.project_bbox_to_source(block.bbox) {
                block.bbox = b;
            }
            for line in &mut block.lines {
                if let Some(b) = self.project_bbox_to_source(line.bbox) {
                    line.bbox = b;
                }
                for word in &mut line.words {
                    if let Some(b) = self.project_bbox_to_source(word.bbox) {
                        word.bbox = b;
                    }
                }
            }
        }
        for table in &mut page.tables {
            if let Some(b) = self.project_bbox_to_source(table.bbox) {
                table.bbox = b;
            }
            for cell in &mut table.cells {
                if let Some(b) = self.project_bbox_to_source(cell.bbox) {
                    cell.bbox = b;
                }
            }
        }
        page.width = self.source_width;
        page.height = self.source_height;
        if page.orientation.is_none() {
            page.orientation = Some(self.orientation);
        }
        true
    }
}

/// Pipeline checkpoint reported to the preview callback in [`clean_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CleanupStage {
    /// Page cropped out of photo and border artifacts cleared.
    Cropped,
    /// Curled page flattened by an unwarping model.
    Uncurled,
    /// Lighting evened out and paper whitened.
    Flattened,
    /// Turned upright in 90° steps.
    Upright,
    /// Text lines leveled by fine skew rotation.
    Straightened,
}

/// Run the full cleanup pipeline configured by `params`.
pub fn clean(
    image: RgbImage,
    params: &CleanupParams,
    models: CleanupModels<'_>,
    progress: &dyn Progress,
) -> Result<Cleaned, Error> {
    clean_with(image, params, models, progress, &mut |_, _| {})
}

/// Run the cleanup pipeline, invoking `stage` after each active stage completes
/// so callers can render live previews.
pub fn clean_with(
    image: RgbImage,
    params: &CleanupParams,
    models: CleanupModels<'_>,
    progress: &dyn Progress,
    stage: &mut dyn FnMut(CleanupStage, &RgbImage),
) -> Result<Cleaned, Error> {
    let (source_width, source_height) = image.dimensions();
    if source_width == 0 || source_height == 0 {
        return Err(Error::InvalidImage {
            detail: "cannot clean an empty image".into(),
        });
    }

    progress.set_total(Some(6), Unit::ITEMS);
    let mut image = image;
    let mut quad = None;
    let mut uncurled = false;

    if params.crop
        && let Some(q) = find_page(&image)
    {
        image = inset(unwarp(&image, q), 0.0075);
        quad = Some(q);
    }
    progress.set(1);
    progress.check().map_err(|_| Error::Cancelled)?;

    if params.flatten_curl
        && let Some(model) = models.unwarp
        && let Some(flat) = model(&image)
    {
        image = flat;
        uncurled = true;
        stage(CleanupStage::Uncurled, &image);
    }
    if quad.is_some() {
        clear_edges(&mut image, params.threshold_k);
        stage(CleanupStage::Cropped, &image);
    }
    progress.set(2);
    progress.check().map_err(|_| Error::Cancelled)?;

    if params.flatten {
        image = flatten_light(&image);
        stage(CleanupStage::Flattened, &image);
    }

    let mut turns = 0u16;
    if params.orient {
        let axis = quarter_turns(&small_gray(&image));
        turns = match models.orient.and_then(|model| model(&image)) {
            Some(votes) => (0..4u16)
                .max_by(|&a, &b| {
                    let score =
                        |k: u16| votes[k as usize] + if k % 2 == axis { AXIS_PRIOR } else { 0.0 };
                    score(a).total_cmp(&score(b))
                })
                .unwrap_or(axis),
            None => axis,
        };
        image = turn(image, turns);
        stage(CleanupStage::Upright, &image);
    }
    let (turned_width, turned_height) = image.dimensions();
    progress.set(3);
    progress.check().map_err(|_| Error::Cancelled)?;

    let mut skew = 0.0;
    if params.deskew {
        skew = skew_angle(&small_gray(&image));
        if skew.abs() >= 0.05 {
            image = rotate(&image, -skew);
        }
        stage(CleanupStage::Straightened, &image);
    }
    progress.set(4);
    progress.check().map_err(|_| Error::Cancelled)?;

    if let Some(fit) = params.fit {
        image = fit_within(image, fit);
    }
    progress.set(5);
    progress.check().map_err(|_| Error::Cancelled)?;

    let output = match params.mode {
        OutputMode::Color => PageImage::Rgb(image),
        OutputMode::Gray => PageImage::Rgb(image).into_kind(InputKind::Gray),
        OutputMode::Bw => {
            let gray = rgb_to_gray(&image);
            let mut bw = sauvola(&gray, window_for(&gray), params.threshold_k);
            if params.despeckle {
                let speck = speck_area(&bw);
                despeckle(&mut bw, speck);
            }
            PageImage::Gray(bw)
        }
    };
    progress.set(6);

    Ok(Cleaned {
        image: output,
        source_width,
        source_height,
        quad,
        orientation: Orientation::from_quarter_turns((turns % 4) as u8),
        skew,
        uncurled,
        turned_width,
        turned_height,
    })
}

/// Compute Otsu's global threshold using `u64` bin counts and `f64` variance so
/// high-resolution scans (such as 600 DPI Legal pages with >40M pixels) never
/// overflow.
#[must_use]
pub fn otsu_level(gray: &GrayImage) -> u8 {
    let mut hist = [0u64; 256];
    for p in gray.pixels() {
        hist[p[0] as usize] += 1;
    }
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return 0;
    }
    let total_f = total as f64;
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| (i as f64) * (c as f64))
        .sum();

    let mut w_bg = 0.0f64;
    let mut sum_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_thresh = 0u8;

    for (t, &count) in hist.iter().enumerate() {
        w_bg += count as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total_f - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += (t as f64) * (count as f64);
        let mean_bg = sum_bg / w_bg;
        let mean_fg = (sum_all - sum_bg) / w_fg;
        let diff = mean_bg - mean_fg;
        let between = w_bg * w_fg * diff * diff;
        if between > best_var {
            best_var = between;
            best_thresh = t as u8;
        }
    }
    best_thresh
}

fn speck_area(img: &GrayImage) -> u32 {
    ((u64::from(img.width()) * u64::from(img.height())) / 200_000).max(4) as u32
}

fn scale_for(w: u32, h: u32) -> f32 {
    (ANALYSIS as f32 / w.max(h).max(1) as f32).min(1.0)
}

fn small_rgb(img: &RgbImage) -> RgbImage {
    let s = scale_for(img.width(), img.height());
    if s >= 1.0 {
        return img.clone();
    }
    let (w, h) = (
        (img.width() as f32 * s).round().max(1.0) as u32,
        (img.height() as f32 * s).round().max(1.0) as u32,
    );
    image::imageops::resize(img, w, h, FilterType::Triangle)
}

fn rgb_to_gray(img: &RgbImage) -> GrayImage {
    let (w, h) = img.dimensions();
    let mut buf = Vec::with_capacity((w as usize) * (h as usize));
    for &[r, g, b] in img.as_raw().as_chunks::<3>().0 {
        buf.push(rgb_to_luma(r, g, b));
    }
    GrayImage::from_raw(w, h, buf).expect("matching gray buffer length")
}

fn small_gray(img: &RgbImage) -> GrayImage {
    rgb_to_gray(&small_rgb(img))
}

// ----- 1. Page quad detection & unwarping -----------------------------------

/// Detect the four corners of a page covering at least 20% of `img`.
///
/// Returns `None` when no clear four-sided sheet is found or when the sheet
/// already hugs the full image frame.
#[must_use]
pub fn find_page(img: &RgbImage) -> Option<Quad> {
    if img.width() == 0 || img.height() == 0 {
        return None;
    }
    let s = scale_for(img.width(), img.height());
    let gray = small_gray(img);
    let frame = f64::from(gray.width()) * f64::from(gray.height());
    let blurred = imageproc::filter::gaussian_blur_f32(&gray, 2.0);
    let (w, h) = (gray.width() as f32, gray.height() as f32);
    let slack = 0.02 * w.max(h);
    let inside = |q: &Quad| {
        q.iter()
            .all(|&(x, y)| x > -slack && y > -slack && x < w + slack && y < h + slack)
    };
    let mut best: Option<(f64, Quad)> = None;
    let mut consider = |mask: &GrayImage, shrink: f32| {
        for (area, q) in quads_in(mask, frame, shrink) {
            if inside(&q) && best.as_ref().is_none_or(|(a, _)| area > *a) {
                best = Some((area, q));
            }
        }
    };

    let edges = imageproc::edges::canny(&blurred, 20.0, 60.0);
    let edges = imageproc::morphology::dilate(&edges, imageproc::distance_transform::Norm::LInf, 2);
    consider(&edges, 5.0);

    let level = otsu_level(&blurred);
    let mut bright =
        imageproc::contrast::threshold(&blurred, level, imageproc::contrast::ThresholdType::Binary);
    bright = imageproc::morphology::open(&bright, imageproc::distance_transform::Norm::LInf, 3);
    consider(&bright, 0.0);

    if best.is_none() {
        best = rect_fallback(&edges, frame)
            .or_else(|| rect_fallback(&bright, frame))
            .filter(|(_, q)| inside(q));
    }
    let (_, q) = best?;
    let margin = 0.01 * w.max(h);
    let hugs = q
        .iter()
        .all(|&(x, y)| (x < margin || x > w - margin) && (y < margin || y > h - margin));
    if hugs {
        return None;
    }
    Some(q.map(|(x, y)| (x / s, y / s)))
}

fn quads_in(mask: &GrayImage, frame: f64, shrink: f32) -> Vec<(f64, Quad)> {
    use imageproc::contours::{BorderType, find_contours};
    use imageproc::geometry::{approximate_polygon_dp, arc_length, contour_area, convex_hull};
    let mut out = Vec::new();
    for c in find_contours::<i32>(mask) {
        if c.border_type != BorderType::Outer || c.points.len() < 4 {
            continue;
        }
        let hull = convex_hull(c.points);
        let area = contour_area(&hull).abs();
        if area < 0.2 * frame || hull.len() < 4 {
            continue;
        }
        let poly = approximate_polygon_dp(&hull, 0.02 * arc_length(&hull, true), true);
        if poly.len() != 4 {
            continue;
        }
        let q = order_corners(&poly);
        out.push((area, pull_in(q, shrink)));
    }
    out
}

fn rect_fallback(mask: &GrayImage, frame: f64) -> Option<(f64, Quad)> {
    use imageproc::contours::{BorderType, find_contours};
    use imageproc::geometry::{contour_area, convex_hull, min_area_rect};
    find_contours::<i32>(mask)
        .into_iter()
        .filter(|c| c.border_type == BorderType::Outer && c.points.len() >= 4)
        .map(|c| convex_hull(c.points))
        .map(|hull| (contour_area(&hull).abs(), hull))
        .filter(|(area, _)| *area >= 0.2 * frame)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(area, hull)| (area, order_corners(&min_area_rect(&hull))))
}

fn order_corners(p: &[Point<i32>]) -> Quad {
    let pts: Vec<(f32, f32)> = p.iter().map(|pt| (pt.x as f32, pt.y as f32)).collect();
    let by = |f: &dyn Fn(&(f32, f32)) -> f32, max: bool| {
        *pts.iter()
            .max_by(|a, b| {
                let (fa, fb) = (f(a), f(b));
                if max {
                    fa.total_cmp(&fb)
                } else {
                    fb.total_cmp(&fa)
                }
            })
            .expect("non-empty polygon")
    };
    [
        by(&|pt| pt.0 + pt.1, false),
        by(&|pt| pt.0 - pt.1, true),
        by(&|pt| pt.0 + pt.1, true),
        by(&|pt| pt.0 - pt.1, false),
    ]
}

fn pull_in(q: Quad, by: f32) -> Quad {
    if by == 0.0 {
        return q;
    }
    let cx = q.iter().map(|pt| pt.0).sum::<f32>() / 4.0;
    let cy = q.iter().map(|pt| pt.1).sum::<f32>() / 4.0;
    q.map(|(x, y)| {
        let (dx, dy) = (cx - x, cy - y);
        let d = (dx * dx + dy * dy).sqrt().max(1.0);
        (x + dx / d * by, y + dy / d * by)
    })
}

/// Perspective-rectify the region inside `quad` into a rectangular RGB page.
#[must_use]
pub fn unwarp(img: &RgbImage, quad: Quad) -> RgbImage {
    let dist = |a: (f32, f32), b: (f32, f32)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let [tl, tr, br, bl] = quad;
    let w = ((dist(tl, tr) + dist(bl, br)) / 2.0).round().max(1.0);
    let h = ((dist(tl, bl) + dist(tr, br)) / 2.0).round().max(1.0);
    let Some(proj) =
        Projection::from_control_points(quad, [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    else {
        return img.clone();
    };
    let mut out = RgbImage::new(w as u32, h as u32);
    imageproc::geometric_transformations::warp_into(
        img,
        proj,
        Interpolation::Bilinear,
        Border::Constant(Rgb([255, 255, 255])),
        &mut out,
    );
    out
}

// ----- 2. Orientation -------------------------------------------------------

/// Detect whether text lines run horizontally (`0`) or vertically (`1`) from
/// dilated word-blob aspect ratios.
///
/// Distinguishing 0° vs 180° or 90° vs 270° requires a model via
/// [`CleanupModels::orient`].
#[must_use]
pub fn quarter_turns(gray: &GrayImage) -> u16 {
    let (wide, tall) = word_shapes(gray);
    if tall > wide * 3 / 2 && tall >= 5 {
        1
    } else {
        0
    }
}

fn word_shapes(gray: &GrayImage) -> (usize, usize) {
    use imageproc::region_labelling::{Connectivity, connected_components};
    if gray.width() == 0 || gray.height() == 0 {
        return (0, 0);
    }
    let ink = ink_mask(gray);
    let merged = imageproc::morphology::dilate(&ink, imageproc::distance_transform::Norm::LInf, 2);
    let labels = connected_components(&merged, Connectivity::Eight, Luma([0u8]));
    let mut boxes: Vec<[u32; 4]> = Vec::new();
    for (x, y, l) in labels.enumerate_pixels() {
        let l = l[0] as usize;
        if l == 0 {
            continue;
        }
        if l > boxes.len() {
            boxes.resize(l, [u32::MAX, u32::MAX, 0, 0]);
        }
        let b = &mut boxes[l - 1];
        *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
    }
    let limit = gray.width().max(gray.height()) / 3;
    let (mut wide, mut tall) = (0, 0);
    for [x0, y0, x1, y1] in boxes {
        let (w, h) = (x1 + 1 - x0, y1 + 1 - y0);
        if w.max(h) < 8 || w.max(h) > limit {
            continue;
        }
        if w * 2 > h * 3 {
            wide += 1;
        } else if h * 2 > w * 3 {
            tall += 1;
        }
    }
    (wide, tall)
}

fn ink_mask(gray: &GrayImage) -> GrayImage {
    let flat = flatten_gray(gray);
    let level = otsu_level(&flat).min(200);
    GrayImage::from_fn(flat.width(), flat.height(), |x, y| {
        Luma([if flat.get_pixel(x, y)[0] < level {
            255
        } else {
            0
        }])
    })
}

/// Rotate `img` clockwise by `turns` quarter turns (`turns % 4`).
#[must_use]
pub fn turn(img: RgbImage, turns: u16) -> RgbImage {
    match turns % 4 {
        1 => image::imageops::rotate90(&img),
        2 => image::imageops::rotate180(&img),
        3 => image::imageops::rotate270(&img),
        _ => img,
    }
}

// ----- 3. Skew --------------------------------------------------------------

/// Estimate clockwise text-line skew angle in degrees (`-15.0..=15.0`) by
/// maximizing horizontal projection variance.
#[must_use]
pub fn skew_angle(gray: &GrayImage) -> f32 {
    if gray.width() == 0 || gray.height() == 0 {
        return 0.0;
    }
    let ink = ink_mask(gray);
    let mut pts: Vec<(f32, f32)> = ink
        .enumerate_pixels()
        .filter(|(_, _, p)| p[0] != 0)
        .map(|(x, y, _)| (x as f32, y as f32))
        .collect();
    if pts.len() < 50 {
        return 0.0;
    }
    let step = pts.len().div_ceil(60_000);
    if step > 1 {
        pts = pts.into_iter().step_by(step).collect();
    }
    let diag = ((ink.width().pow(2) + ink.height().pow(2)) as f32).sqrt();
    let score = |deg: f32| -> f64 {
        let (s, c) = deg.to_radians().sin_cos();
        let mut bins = vec![0u32; (2.0 * diag) as usize + 2];
        for &(x, y) in &pts {
            let r = (y * c - x * s + diag).max(0.0) as usize;
            if let Some(slot) = bins.get_mut(r) {
                *slot += 1;
            }
        }
        bins.iter().map(|&n| f64::from(n).powi(2)).sum()
    };
    let best_in = |from: f32, to: f32, step_deg: f32| {
        let mut best = (f64::MIN, 0.0);
        let mut a = from;
        while a <= to + 1e-4 {
            let v = score(a);
            if v > best.0 {
                best = (v, a);
            }
            a += step_deg;
        }
        best.1
    };
    let coarse = best_in(-15.0, 15.0, 1.0);
    let fine = best_in(coarse - 1.0, coarse + 1.0, 0.1);
    (fine * 10.0).round() / 10.0
}

/// Rotate `img` clockwise by `degrees` about its center, filling exposed
/// corners with white.
#[must_use]
pub fn rotate(img: &RgbImage, degrees: f32) -> RgbImage {
    imageproc::geometric_transformations::rotate_about_center(
        img,
        degrees.to_radians(),
        Interpolation::Bilinear,
        Border::Constant(Rgb([255, 255, 255])),
    )
}

// ----- 4. Lighting & contrast -----------------------------------------------

/// Divide each RGB channel by its estimated background (paper without ink) to
/// eliminate shadows and color casts, then stretch contrast so ink stays black
/// and paper stays white.
#[must_use]
pub fn flatten_light(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return img.clone();
    }
    let small = small_rgb(img);
    let r = (small.width().max(small.height()) / 100).max(3);
    let mut bgs = Vec::with_capacity(3);
    for c in 0..3 {
        let ch = GrayImage::from_fn(small.width(), small.height(), |x, y| {
            Luma([small.get_pixel(x, y)[c]])
        });
        let bg = background(&ch, r);
        bgs.push(image::imageops::resize(&bg, w, h, FilterType::Triangle));
    }
    let mut out = RgbImage::new(w, h);
    for (x, y, p) in out.enumerate_pixels_mut() {
        let src = img.get_pixel(x, y);
        for c in 0..3 {
            let bg = u32::from(bgs[c].get_pixel(x, y)[0].max(1));
            p[c] = (u32::from(src[c]) * 255 / bg).min(255) as u8;
        }
    }
    stretch(&mut out);
    out
}

fn flatten_gray(gray: &GrayImage) -> GrayImage {
    let r = (gray.width().max(gray.height()) / 100).max(3);
    let bg = background(gray, r);
    GrayImage::from_fn(gray.width(), gray.height(), |x, y| {
        let b = u32::from(bg.get_pixel(x, y)[0].max(1));
        Luma([(u32::from(gray.get_pixel(x, y)[0]) * 255 / b).min(255) as u8])
    })
}

fn background(ch: &GrayImage, r: u32) -> GrayImage {
    let maxed = max_filter(ch, r);
    imageproc::filter::median_filter(&maxed, r * 2, r * 2)
}

fn max_filter(img: &GrayImage, r: u32) -> GrayImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return img.clone();
    }
    let r = i64::from(r);
    let mut rows = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..i64::from(w) {
            let (a, b) = ((x - r).max(0), (x + r).min(i64::from(w) - 1));
            let m = (a..=b)
                .map(|i| img.get_pixel(i as u32, y)[0])
                .max()
                .unwrap_or(0);
            rows.put_pixel(x as u32, y, Luma([m]));
        }
    }
    let mut out = GrayImage::new(w, h);
    for x in 0..w {
        for y in 0..i64::from(h) {
            let (a, b) = ((y - r).max(0), (y + r).min(i64::from(h) - 1));
            let m = (a..=b)
                .map(|i| rows.get_pixel(x, i as u32)[0])
                .max()
                .unwrap_or(0);
            out.put_pixel(x, y as u32, Luma([m]));
        }
    }
    out
}

fn stretch(img: &mut RgbImage) {
    let mut hist = [0u64; 256];
    for p in img.pixels() {
        let l = rgb_to_luma(p[0], p[1], p[2]);
        hist[l as usize] += 1;
    }
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return;
    }
    let at = |frac_x1000: u64| {
        let mut seen = 0u64;
        for (i, &n) in hist.iter().enumerate() {
            seen += n;
            if seen * 1000 >= total * frac_x1000 {
                return i as u32;
            }
        }
        255
    };
    let lo = at(5).min(128);
    let hi = at(500).clamp(200, 255);
    if lo == 0 && hi == 255 {
        return;
    }
    let span = (hi - lo).max(1);
    for p in img.pixels_mut() {
        for c in 0..3 {
            p[c] = (u32::from(p[c]).saturating_sub(lo) * 255 / span).min(255) as u8;
        }
    }
}

fn fit_within(img: RgbImage, (fw, fh): (u32, u32)) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || fw == 0 || fh == 0 {
        return img;
    }
    let (fw, fh) = if (w > h) == (fw > fh) {
        (fw, fh)
    } else {
        (fh, fw)
    };
    let s = (fw as f32 / w as f32).min(fh as f32 / h as f32).min(2.0);
    if (s - 1.0).abs() < 0.01 {
        return img;
    }
    let (nw, nh) = (
        (w as f32 * s).round().max(1.0) as u32,
        (h as f32 * s).round().max(1.0) as u32,
    );
    image::imageops::resize(&img, nw, nh, FilterType::CatmullRom)
}

// ----- 5. Binarization & edge cleanup ---------------------------------------

/// Sauvola local adaptive threshold over a `window`-pixel square using `u64`
/// integral images. Returns `0` for ink and `255` for paper.
#[must_use]
pub fn sauvola(gray: &GrayImage, window: u32, k: f32) -> GrayImage {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    if w == 0 || h == 0 {
        return gray.clone();
    }
    let stride = w + 1;
    let mut sum = vec![0u64; stride * (h + 1)];
    let mut sq = vec![0u64; stride * (h + 1)];
    for y in 0..h {
        let (mut rs, mut rq) = (0u64, 0u64);
        for x in 0..w {
            let v = u64::from(gray.get_pixel(x as u32, y as u32)[0]);
            rs += v;
            rq += v * v;
            sum[(y + 1) * stride + x + 1] = sum[y * stride + x + 1] + rs;
            sq[(y + 1) * stride + x + 1] = sq[y * stride + x + 1] + rq;
        }
    }
    let r = (window / 2) as usize;
    let k = f64::from(k);
    GrayImage::from_fn(w as u32, h as u32, |x, y| {
        let (x, y) = (x as usize, y as usize);
        let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        let n = ((x1 - x0) * (y1 - y0)) as f64;
        let area = |t: &[u64]| {
            (t[y1 * stride + x1] + t[y0 * stride + x0] - t[y0 * stride + x1] - t[y1 * stride + x0])
                as f64
        };
        let m = area(&sum) / n;
        let s = (area(&sq) / n - m * m).max(0.0).sqrt();
        let t = m * (1.0 + k * (s / 128.0 - 1.0));
        Luma([if f64::from(gray.get_pixel(x as u32, y as u32)[0]) <= t {
            0
        } else {
            255
        }])
    })
}

fn inset(img: RgbImage, frac: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let (dx, dy) = ((w as f32 * frac) as u32, (h as f32 * frac) as u32);
    if (dx == 0 && dy == 0) || w <= 2 * dx || h <= 2 * dy {
        return img;
    }
    image::imageops::crop_imm(&img, dx, dy, w - 2 * dx, h - 2 * dy).to_image()
}

const EDGE_BAND: f32 = 0.06;

fn window_for(gray: &GrayImage) -> u32 {
    (gray.width() / 50).max(15) | 1
}

/// Replace dark background strips touching the borders of a cropped page with
/// the nearby estimated paper color.
pub fn clear_edges(img: &mut RgbImage, k: f32) {
    if img.width() == 0 || img.height() == 0 {
        return;
    }
    let gray = rgb_to_gray(img);
    let mut bw = sauvola(&gray, window_for(&gray), k);
    let small = small_rgb(img);
    let r = (small.width().max(small.height()) / 25).max(3);
    let channels: Vec<GrayImage> = (0..3)
        .map(|c| {
            let ch = GrayImage::from_fn(small.width(), small.height(), |x, y| {
                Luma([small.get_pixel(x, y)[c]])
            });
            let bg = imageproc::filter::median_filter(&max_filter(&ch, r), r, r);
            image::imageops::resize(&bg, gray.width(), gray.height(), FilterType::Triangle)
        })
        .collect();
    let paper = |x: u32, y: u32| Rgb([0, 1, 2].map(|c| channels[c].get_pixel(x, y)[0]));
    for (x, y, p) in bw.enumerate_pixels_mut() {
        let pp = paper(x, y);
        let lum = u32::from(rgb_to_luma(pp[0], pp[1], pp[2]));
        if u32::from(gray.get_pixel(x, y)[0]) * 10 < lum * 6 {
            p[0] = 0;
        }
    }
    for (x, y) in edge_ink(&bw) {
        img.put_pixel(x, y, paper(x, y));
    }
}

/// Return pixel coordinates of dark (`0`) connected components in `bw` that
/// touch the image edge and lie almost entirely within the border band.
#[must_use]
pub fn edge_ink(bw: &GrayImage) -> Vec<(u32, u32)> {
    use imageproc::region_labelling::{Connectivity, connected_components};
    let (w, h) = bw.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let labels = connected_components(bw, Connectivity::Eight, Luma([255u8]));
    let mut touching = HashSet::new();
    for x in 0..w {
        touching.insert(labels.get_pixel(x, 0)[0]);
        touching.insert(labels.get_pixel(x, h - 1)[0]);
    }
    for y in 0..h {
        touching.insert(labels.get_pixel(0, y)[0]);
        touching.insert(labels.get_pixel(w - 1, y)[0]);
    }
    touching.remove(&0);
    if touching.is_empty() {
        return Vec::new();
    }
    let band = (w.min(h) as f32 * EDGE_BAND) as u32;
    let near = |x: u32, y: u32| x < band || y < band || x >= w - band || y >= h - band;
    let mut counts: HashMap<u32, (u64, u64)> = HashMap::new();
    for (x, y, l) in labels.enumerate_pixels() {
        if touching.contains(&l[0]) {
            let c = counts.entry(l[0]).or_default();
            c.0 += 1;
            if near(x, y) {
                c.1 += 1;
            }
        }
    }
    let background: HashSet<u32> = counts
        .into_iter()
        .filter(|(_, (all, inside))| *inside * 10 >= *all * 9)
        .map(|(l, _)| l)
        .collect();
    labels
        .enumerate_pixels()
        .filter(|(_, _, l)| background.contains(&l[0]))
        .map(|(x, y, _)| (x, y))
        .collect()
}

/// Whiten black connected components in `bw` smaller than `max_area` pixels.
pub fn despeckle(bw: &mut GrayImage, max_area: u32) {
    use imageproc::region_labelling::{Connectivity, connected_components};
    if bw.width() == 0 || bw.height() == 0 {
        return;
    }
    let labels = connected_components(bw, Connectivity::Eight, Luma([255u8]));
    let mut sizes: Vec<u32> = Vec::new();
    for p in labels.pixels() {
        let l = p[0] as usize;
        if l >= sizes.len() {
            sizes.resize(l + 1, 0);
        }
        sizes[l] += 1;
    }
    for (x, y, p) in labels.enumerate_pixels() {
        let l = p[0] as usize;
        if l != 0 && sizes[l] < max_area {
            bw.put_pixel(x, y, Luma([255]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Word;
    use in_progress::NoProgress;

    const PAGE: (u32, u32) = (850, 1100);

    fn synthetic_page() -> RgbImage {
        let (w, h) = PAGE;
        let mut img = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let mut seed = 7u32;
        let mut rand = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) % n
        };
        let mut y = 80;
        while y + 10 < h - 80 {
            let mut x = 70;
            while x < w - 120 {
                let len = 20 + rand(70);
                for yy in y..y + 9 {
                    for xx in x..(x + len).min(w - 70) {
                        img.put_pixel(xx, yy, Rgb([20, 20, 20]));
                    }
                }
                x += len + 12;
            }
            y += 26;
        }
        img
    }

    fn photo(page: &RgbImage, quad: Quad, size: (u32, u32), bg: [u8; 3]) -> RgbImage {
        let (w, h) = (page.width() as f32, page.height() as f32);
        let proj = Projection::from_control_points([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)], quad)
            .unwrap();
        let mut out = RgbImage::new(size.0, size.1);
        imageproc::geometric_transformations::warp_into(
            page,
            proj,
            Interpolation::Bilinear,
            Border::Constant(Rgb(bg)),
            &mut out,
        );
        out
    }

    fn shadow(img: &mut RgbImage, low: f32) {
        let w = img.width() as f32;
        for (x, _, p) in img.enumerate_pixels_mut() {
            let f = 1.0 - (1.0 - low) * (x as f32 / w);
            let tint = [1.0, 0.92, 0.78];
            for c in 0..3 {
                p[c] = (f32::from(p[c]) * f * tint[c]) as u8;
            }
        }
    }

    const ANGLED: Quad = [
        (350.0, 120.0),
        (1130.0, 160.0),
        (1180.0, 1170.0),
        (300.0, 1130.0),
    ];

    #[test]
    fn finds_page_shot_at_angle() {
        let img = photo(&synthetic_page(), ANGLED, (1600, 1300), [90, 80, 70]);
        let q = find_page(&img).expect("a page");
        for (got, want) in q.iter().zip(ANGLED.iter()) {
            let d = ((got.0 - want.0).powi(2) + (got.1 - want.1).powi(2)).sqrt();
            assert!(d < 16.0, "corner {got:?} vs {want:?}");
        }
        let flat = unwarp(&img, q);
        let aspect = flat.width() as f32 / flat.height() as f32;
        let want = PAGE.0 as f32 / PAGE.1 as f32;
        assert!((aspect - want).abs() < 0.06, "aspect {aspect} vs {want}");
    }

    #[test]
    fn photo_that_is_all_page_is_left_alone() {
        assert_eq!(find_page(&synthetic_page()), None);
    }

    #[test]
    fn measures_and_removes_skew() {
        let skewed = rotate(&synthetic_page(), 4.0);
        let a = skew_angle(&small_gray(&skewed));
        assert!((a - 4.0).abs() <= 0.3, "measured {a}");
        let level = rotate(&skewed, -a);
        let b = skew_angle(&small_gray(&level));
        assert!(b.abs() <= 0.3, "left {b}");
        assert_eq!(skew_angle(&small_gray(&synthetic_page())), 0.0);
    }

    #[test]
    fn notices_sideways_page() {
        assert_eq!(quarter_turns(&small_gray(&synthetic_page())), 0);
        assert_eq!(quarter_turns(&small_gray(&turn(synthetic_page(), 1))), 1);
        assert_eq!(quarter_turns(&small_gray(&turn(synthetic_page(), 3))), 1);
    }

    #[test]
    fn flattening_whitens_shadowed_paper() {
        let mut img = synthetic_page();
        shadow(&mut img, 0.45);
        assert!(img.get_pixel(800, 40)[2] < 120);
        let flat = flatten_light(&img);
        for &(x, y) in &[(20, 40), (800, 40), (800, 1060), (430, 1080)] {
            let p = flat.get_pixel(x, y);
            assert!(p.0.iter().all(|&v| v >= 235), "paper at {x},{y} is {p:?}");
        }
        let p = flat.get_pixel(75, 84);
        assert!(p.0.iter().all(|&v| v <= 90), "ink is {p:?}");
    }

    #[test]
    fn black_and_white_without_specks() {
        let mut gray = rgb_to_gray(&synthetic_page());
        for i in 0..40 {
            gray.put_pixel(10 + i * 3, 30, Luma([30]));
        }
        let mut bw = sauvola(&gray, 31, 0.25);
        assert_eq!(bw.get_pixel(13, 30)[0], 0);
        despeckle(&mut bw, 4);
        assert_eq!(bw.get_pixel(13, 30)[0], 255);
        assert_eq!(bw.get_pixel(75, 84)[0], 0);
        assert_eq!(bw.get_pixel(30, 600)[0], 255);
    }

    #[test]
    fn full_pipeline_on_angled_shadowed_skewed_photo() {
        let mut img = photo(
            &rotate(&synthetic_page(), 3.0),
            ANGLED,
            (1600, 1300),
            [90, 80, 70],
        );
        shadow(&mut img, 0.55);
        let params = CleanupParams {
            mode: OutputMode::Bw,
            fit: Some((850, 1100)),
            ..CleanupParams::photo()
        };
        let out = clean(img, &params, CleanupModels::default(), &NoProgress).unwrap();
        assert!(out.quad.is_some());
        assert!(!out.is_rigid());
        assert_eq!(out.orientation, Orientation::Deg0);
        assert!((out.skew - 3.0).abs() <= 0.5, "skew {}", out.skew);
        let PageImage::Gray(bw) = out.image else {
            panic!("expected Gray output for OutputMode::Bw");
        };
        let (w, h) = bw.dimensions();
        assert!(w <= 850 && h <= 1100 && (w == 850 || h == 1100), "{w}×{h}");
        let ink = bw.pixels().filter(|p| p[0] == 0).count() as f32 / (w * h) as f32;
        assert!((0.1..0.4).contains(&ink), "ink {ink}");
    }

    #[test]
    fn params_roundtrip_and_profiles() {
        let p: CleanupParams = serde_json::from_str(r#"{"mode":"bw","deskew":false}"#).unwrap();
        assert_eq!(p.mode, OutputMode::Bw);
        assert!(!p.deskew && p.crop && p.flatten);
        assert!(CleanupParams::overlay().is_geometry_invertible());
        assert!(CleanupParams::scanner().is_geometry_invertible());
        assert!(!CleanupParams::photo().is_geometry_invertible());
    }

    #[test]
    fn curled_page_cropped_and_edges_cleared() {
        let p = synthetic_page();
        let (w, h) = p.dimensions();
        let lift = 50;
        let mut img = RgbImage::from_pixel(w + 300, h + 2 * lift + 300, Rgb([80, 60, 45]));
        for x in 0..w {
            let dy = (lift as f32 * (std::f32::consts::PI * x as f32 / w as f32).sin()) as u32;
            for y in 0..h {
                img.put_pixel(x + 150, y + 150 + lift - dy, *p.get_pixel(x, y));
            }
        }
        assert!(find_page(&img).is_some());
        let params = CleanupParams {
            mode: OutputMode::Bw,
            deskew: false,
            ..CleanupParams::photo()
        };
        let PageImage::Gray(bw) = clean(img, &params, CleanupModels::default(), &NoProgress)
            .unwrap()
            .image
        else {
            panic!("expected Gray");
        };
        let (w, h) = bw.dimensions();
        let border = (0..w)
            .flat_map(|x| [(x, 0), (x, h - 1)])
            .chain((0..h).flat_map(|y| [(0, y), (w - 1, y)]));
        let dark = border.filter(|&(x, y)| bw.get_pixel(x, y)[0] == 0).count();
        assert_eq!(dark, 0);
    }

    #[test]
    fn clearing_edges_preserves_content_reaching_border() {
        let (w, h) = (800u32, 600u32);
        let mut img = RgbImage::from_pixel(w, h, Rgb([235, 230, 220]));
        for y in (40..h).step_by(60) {
            for x in 0..w {
                for t in 0..3 {
                    img.put_pixel(x, y + t, Rgb([20, 20, 20]));
                }
            }
        }
        for x in (50..w).step_by(120) {
            for y in 40..h {
                for t in 0..3 {
                    img.put_pixel(x + t, y, Rgb([20, 20, 20]));
                }
            }
        }
        for y in 0..14 {
            for x in 0..w {
                img.put_pixel(x, y, Rgb([70, 60, 50]));
            }
        }
        clear_edges(&mut img, 0.25);
        assert!(img.get_pixel(400, 101)[0] < 60);
        assert!(img.get_pixel(171, 300)[0] < 60);
        let strip = img.get_pixel(400, 5);
        assert!(strip[0] > 200 && strip[0] < 250);
    }

    #[test]
    fn otsu_u64_handles_large_histogram_without_overflow() {
        // Binarizable 100x100 image produces clean split between dark and light.
        let mut g = GrayImage::from_pixel(100, 100, Luma([240]));
        for y in 20..80 {
            for x in 20..80 {
                g.put_pixel(x, y, Luma([30]));
            }
        }
        let level = otsu_level(&g);
        assert!((30..240).contains(&level), "level {level}");
        // Uniform gray doesn't panic.
        let _ = otsu_level(&GrayImage::from_pixel(16, 16, Luma([255])));
    }

    #[test]
    fn rigid_inverse_projects_boxes_back_across_orientations_and_skew() {
        for ori in [
            Orientation::Deg0,
            Orientation::Deg90,
            Orientation::Deg180,
            Orientation::Deg270,
        ] {
            let sw = 800u32;
            let sh = 600u32;
            let (tw, th) = match ori {
                Orientation::Deg0 | Orientation::Deg180 => (sw, sh),
                Orientation::Deg90 | Orientation::Deg270 => (sh, sw),
            };
            let skew = 5.0f32;
            let cleaned = Cleaned {
                image: PageImage::Gray(GrayImage::new(tw / 2, th / 2)),
                source_width: sw,
                source_height: sh,
                quad: None,
                orientation: ori,
                skew,
                uncurled: false,
                turned_width: tw,
                turned_height: th,
            };

            // Start from a source point, apply forward turn -> rotate(-skew) -> scale(0.5),
            // then verify inverse recovers it accurately.
            let (sx, sy) = (220.0f32, 140.0f32);
            let (tx, ty) = match ori {
                Orientation::Deg0 => (sx, sy),
                Orientation::Deg90 => (sh as f32 - sy, sx),
                Orientation::Deg180 => (sw as f32 - sx, sh as f32 - sy),
                Orientation::Deg270 => (sy, sw as f32 - sx),
            };
            let (cx, cy) = (tw as f32 * 0.5, th as f32 * 0.5);
            let (s, c) = (-skew).to_radians().sin_cos();
            let rx = cx + (tx - cx) * c - (ty - cy) * s;
            let ry = cy + (tx - cx) * s + (ty - cy) * c;
            let (fx, fy) = (rx * 0.5, ry * 0.5);

            let (gx, gy) = cleaned.project_point_to_source(fx, fy).unwrap();
            assert!(
                (gx - sx).abs() < 1e-3 && (gy - sy).abs() < 1e-3,
                "{ori:?}: got ({gx}, {gy}), expected ({sx}, {sy})"
            );

            // Also verify Page::project_page_to_source updates dimensions & word boxes.
            let mut page = Page::from_words(
                tw / 2,
                th / 2,
                300,
                "test",
                vec![Word {
                    text: "Hello".into(),
                    bbox: BBox::new(fx - 5.0, fy - 3.0, fx + 5.0, fy + 3.0),
                    confidence: 0.99,
                }],
            );
            assert!(cleaned.project_page_to_source(&mut page));
            assert_eq!(page.width, sw);
            assert_eq!(page.height, sh);
            assert_eq!(page.orientation, Some(ori));
            let w = page.words().next().unwrap();
            assert!(w.bbox.left < sx && w.bbox.right > sx);
            assert!(w.bbox.top < sy && w.bbox.bottom > sy);
        }
    }
}
