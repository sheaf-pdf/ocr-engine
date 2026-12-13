//! Blank-page detection from page pixel content.
//!
//! Designed to avoid false blanks that would discard real content:
//! - A 4% border margin is ignored (scanner edge shadows, punch holes, staples).
//! - Paper brightness is estimated at the 90th percentile (handles off-white or
//!   toned paper).
//! - Only pixels substantially darker than paper count as ink (ignores faint
//!   back-side bleed-through).
//! - Ink counts only in 32×32 grid cells exceeding a density floor (ignores
//!   isolated dust specks).
//! - One short stroke (such as a signature) produces [`Verdict::NearlyBlank`]
//!   rather than [`Verdict::Blank`].

use image::GrayImage;
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};

use crate::types::{InputKind, PageImage};

/// Threshold profile for blank-page classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Sensitivity {
    /// Only pages with virtually zero ink are classified as blank.
    Strict,
    /// Balanced default for clean and moderately noisy scans.
    #[default]
    Normal,
    /// Tolerates heavier scanner noise when marking a page blank.
    Lenient,
}

/// Blank-page classification verdict with measured ink share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    /// Page contains negligible ink.
    Blank {
        /// Fraction of pixels (inside the margin) counted as ink.
        ink: f32,
    },
    /// Page contains sparse ink in a few cells (for example, a signature or
    /// stray mark).
    NearlyBlank {
        /// Fraction of pixels (inside the margin) counted as ink.
        ink: f32,
    },
    /// Page contains meaningful content.
    NotBlank {
        /// Fraction of pixels (inside the margin) counted as ink.
        ink: f32,
    },
}

impl Verdict {
    /// Fraction of the page (inside the ignored margin) counted as ink.
    #[must_use]
    pub const fn ink(self) -> f32 {
        match self {
            Self::Blank { ink } | Self::NearlyBlank { ink } | Self::NotBlank { ink } => ink,
        }
    }

    /// Returns `true` only for [`Self::Blank`].
    #[must_use]
    pub const fn is_blank(self) -> bool {
        matches!(self, Self::Blank { .. })
    }
}

/// Share of each side ignored as scanner margin.
const MARGIN: f32 = 0.04;
/// Grid cells across and down.
const GRID: u32 = 32;
/// Minimum share of ink inside a cell before the cell counts as inked.
const CELL_FLOOR: f32 = 0.01;
/// Ink is darker than this share of the estimated paper brightness.
const INK: f32 = 0.6;

struct Limits {
    blank_ink: f32,
    blank_cells: usize,
    nearly_ink: f32,
    nearly_cells: usize,
}

impl Sensitivity {
    const fn limits(self) -> Limits {
        match self {
            Self::Strict => Limits {
                blank_ink: 0.0002,
                blank_cells: 1,
                nearly_ink: 0.002,
                nearly_cells: 8,
            },
            Self::Normal => Limits {
                blank_ink: 0.0005,
                blank_cells: 2,
                nearly_ink: 0.003,
                nearly_cells: 16,
            },
            Self::Lenient => Limits {
                blank_ink: 0.0015,
                blank_cells: 6,
                nearly_ink: 0.006,
                nearly_cells: 28,
            },
        }
    }
}

/// Judge a grayscale page image at roughly 60 DPI (use [`judge_image`] for
/// images of arbitrary resolution).
#[must_use]
pub fn is_blank(gray: &GrayImage, sensitivity: Sensitivity) -> Verdict {
    let (w, h) = gray.dimensions();
    let (mx, my) = ((w as f32 * MARGIN) as u32, (h as f32 * MARGIN) as u32);
    let (x0, y0, x1, y1) = (mx, my, w.saturating_sub(mx), h.saturating_sub(my));
    if x1 <= x0 + GRID || y1 <= y0 + GRID {
        return Verdict::NotBlank { ink: 1.0 };
    }

    // Estimate paper brightness as the 90th percentile inside the margin.
    let mut hist = [0u64; 256];
    for y in y0..y1 {
        for x in x0..x1 {
            hist[gray.get_pixel(x, y)[0] as usize] += 1;
        }
    }
    let total: u64 = hist.iter().sum();
    let mut seen = 0u64;
    let mut paper = 255u32;
    for (v, &n) in hist.iter().enumerate() {
        seen += n;
        if seen * 10 >= total * 9 {
            paper = v as u32;
            break;
        }
    }
    // A dark page (photo or black separator sheet) is not blank paper.
    if paper < 90 {
        return Verdict::NotBlank { ink: 1.0 };
    }

    let cut = (paper as f32 * INK) as u8;
    let (iw, ih) = (x1 - x0, y1 - y0);
    let mut cells = vec![(0u32, 0u32); (GRID * GRID) as usize];
    for y in y0..y1 {
        let cy = ((y - y0) * GRID / ih).min(GRID - 1);
        for x in x0..x1 {
            let cx = ((x - x0) * GRID / iw).min(GRID - 1);
            let c = &mut cells[(cy * GRID + cx) as usize];
            c.1 += 1;
            if gray.get_pixel(x, y)[0] < cut {
                c.0 += 1;
            }
        }
    }

    let mut ink_px = 0u64;
    let mut inked = 0usize;
    for &(ink, n) in &cells {
        if n > 0 && (ink as f32) / (n as f32) > CELL_FLOOR {
            ink_px += u64::from(ink);
            inked += 1;
        }
    }
    let ink = (ink_px as f32) / (total.max(1) as f32);
    let l = sensitivity.limits();
    if ink <= l.blank_ink && inked <= l.blank_cells {
        Verdict::Blank { ink }
    } else if ink <= l.nearly_ink && inked <= l.nearly_cells {
        Verdict::NearlyBlank { ink }
    } else {
        Verdict::NotBlank { ink }
    }
}

/// Run [`is_blank`] on a [`PageImage`] of any resolution by downscaling the
/// long side to ~60 DPI (660 px) first so verdicts are resolution-independent.
#[must_use]
pub fn judge_image(image: &PageImage, sensitivity: Sensitivity) -> Verdict {
    const LONG: u32 = 660;
    let (w, h) = (image.width(), image.height());
    if w == 0 || h == 0 {
        return Verdict::NotBlank { ink: 1.0 };
    }

    let gray_buf = match image {
        PageImage::Gray(g) => {
            if w.max(h) > LONG {
                let s = (LONG as f32) / (w.max(h) as f32);
                let nw = ((w as f32 * s).round() as u32).max(1);
                let nh = ((h as f32 * s).round() as u32).max(1);
                image::imageops::resize(g, nw, nh, FilterType::Triangle)
            } else {
                return is_blank(g, sensitivity);
            }
        }
        PageImage::Rgb(r) => {
            if w.max(h) > LONG {
                let s = (LONG as f32) / (w.max(h) as f32);
                let nw = ((w as f32 * s).round() as u32).max(1);
                let nh = ((h as f32 * s).round() as u32).max(1);
                let small = image::imageops::resize(r, nw, nh, FilterType::Triangle);
                match PageImage::Rgb(small).into_kind(InputKind::Gray) {
                    PageImage::Gray(g) => g,
                    PageImage::Rgb(_) => unreachable!(),
                }
            } else {
                match PageImage::Rgb(r.clone()).into_kind(InputKind::Gray) {
                    PageImage::Gray(g) => g,
                    PageImage::Rgb(_) => unreachable!(),
                }
            }
        }
    };
    is_blank(&gray_buf, sensitivity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn paper(v: u8) -> GrayImage {
        GrayImage::from_pixel(510, 660, Luma([v]))
    }

    fn rect(g: &mut GrayImage, x: u32, y: u32, w: u32, h: u32, v: u8) {
        for yy in y..y + h {
            for xx in x..x + w {
                g.put_pixel(xx, yy, Luma([v]));
            }
        }
    }

    fn noise(g: &mut GrayImage, amp: i32) {
        let mut s = 9u32;
        for p in g.pixels_mut() {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let d = ((s >> 16) % (2 * amp as u32 + 1)) as i32 - amp;
            p[0] = (i32::from(p[0]) + d).clamp(0, 255) as u8;
        }
    }

    #[test]
    fn white_and_off_white_with_noise_are_blank() {
        assert!(is_blank(&paper(255), Sensitivity::Normal).is_blank());
        let mut g = paper(215);
        noise(&mut g, 8);
        assert!(is_blank(&g, Sensitivity::Normal).is_blank());
    }

    #[test]
    fn bleed_through_counts_as_paper() {
        let mut g = paper(230);
        for line in 0..30 {
            rect(&mut g, 60, 60 + line * 18, 380, 6, 196);
        }
        assert!(is_blank(&g, Sensitivity::Normal).is_blank());
    }

    #[test]
    fn dark_scanner_border_and_dust_are_ignored() {
        let mut g = paper(245);
        rect(&mut g, 0, 0, 12, 660, 10);
        rect(&mut g, 4, 100, 14, 14, 20);
        for (x, y) in [(100, 200), (300, 420), (250, 90), (400, 600)] {
            rect(&mut g, x, y, 1, 1, 30);
        }
        assert!(is_blank(&g, Sensitivity::Normal).is_blank());
    }

    #[test]
    fn signature_is_nearly_blank() {
        let mut g = paper(250);
        rect(&mut g, 300, 520, 120, 3, 20);
        assert!(matches!(
            is_blank(&g, Sensitivity::Normal),
            Verdict::NearlyBlank { .. }
        ));
    }

    #[test]
    fn text_and_dark_pages_are_not_blank() {
        let mut g = paper(250);
        for word in 0..8 {
            rect(&mut g, 60 + word * 48, 80, 38, 7, 30);
        }
        assert!(!is_blank(&g, Sensitivity::Normal).is_blank());

        let mut full = paper(250);
        for line in 0..35 {
            for word in 0..8 {
                rect(&mut full, 60 + word * 48, 60 + line * 16, 38, 7, 30);
            }
        }
        assert!(matches!(
            is_blank(&full, Sensitivity::Lenient),
            Verdict::NotBlank { .. }
        ));
        assert!(!is_blank(&paper(30), Sensitivity::Normal).is_blank());

        // High-res PageImage scales cleanly via judge_image.
        let high = PageImage::Gray(GrayImage::from_pixel(1700, 2200, Luma([250])));
        assert!(judge_image(&high, Sensitivity::Normal).is_blank());
    }
}
