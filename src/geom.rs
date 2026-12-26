//! Pixel-to-point coordinate mapping and line-to-word box splitting shared
//! across OCR backends.

use serde::{Deserialize, Serialize};

#[cfg(any(feature = "cleanup", feature = "onnx", test))]
use crate::types::Orientation;
use crate::types::{BBox, Word};

/// A rectangle in page-space points (top-left origin: `x`, `y`, `width`,
/// `height`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RectPt {
    /// Left edge in points.
    pub x: f32,
    /// Top edge in points.
    pub y: f32,
    /// Width in points (`>= 0`).
    pub width: f32,
    /// Height in points (`>= 0`).
    pub height: f32,
}

impl RectPt {
    /// Right edge in points (`x + width`).
    #[must_use]
    pub fn right(self) -> f32 {
        self.x + self.width
    }

    /// Bottom edge in points (`y + height`).
    #[must_use]
    pub fn bottom(self) -> f32 {
        self.y + self.height
    }
}

/// Linear scale from a raster's pixel coordinates to a page's point
/// coordinates.
///
/// Uses the actual raster dimensions rather than nominal DPI so rounding of
/// raster width or height maps page edges exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PxToPt {
    sx: f32,
    sy: f32,
}

impl PxToPt {
    /// Build a pixel-to-point mapper for a page of size
    /// `(page_width_pt, page_height_pt)` rendered at `(raster_w, raster_h)`.
    #[must_use]
    pub fn new(page_width_pt: f32, page_height_pt: f32, raster_w: u32, raster_h: u32) -> Self {
        Self {
            sx: page_width_pt / raster_w.max(1) as f32,
            sy: page_height_pt / raster_h.max(1) as f32,
        }
    }

    /// Map a pixel-space [`BBox`] to a point-space [`RectPt`].
    #[must_use]
    pub fn rect(&self, bbox: BBox) -> RectPt {
        let norm = BBox::new(bbox.left, bbox.top, bbox.right, bbox.bottom);
        RectPt {
            x: norm.left * self.sx,
            y: norm.top * self.sy,
            width: norm.width() * self.sx,
            height: norm.height() * self.sy,
        }
    }
}

/// Map a point of an image that was turned clockwise by `turn` back into the
/// image as it was before, whose size is `(width, height)`.
#[cfg(any(feature = "cleanup", feature = "onnx", test))]
pub(crate) fn unturn_point(
    (x, y): (f32, f32),
    turn: Orientation,
    (width, height): (f32, f32),
) -> (f32, f32) {
    match turn {
        Orientation::Deg0 => (x, y),
        Orientation::Deg90 => (y, height - x),
        Orientation::Deg180 => (width - x, height - y),
        Orientation::Deg270 => (width - y, x),
    }
}

/// Split a recognized line into [`Word`]s when a backend provides line text
/// plus optional character or token boxes.
///
/// Handles four box granularities automatically:
/// 1. One box per whitespace-separated token.
/// 2. One box per Unicode scalar value including spaces (as CTC recognizers emit).
/// 3. One box per non-whitespace scalar value.
/// 4. No boxes or mismatched box count — emits the whole trimmed line as one word.
#[must_use]
pub fn words_from_line(
    text: &str,
    line: BBox,
    boxes: Option<&[BBox]>,
    confidence: f32,
) -> Vec<Word> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let whole = || {
        vec![Word {
            text: tokens.join(" "),
            bbox: line,
            confidence,
        }]
    };
    let Some(boxes) = boxes else {
        return whole();
    };
    let make = |t: &str, bbox: BBox| Word {
        text: t.to_string(),
        bbox,
        confidence,
    };

    if boxes.len() == tokens.len() {
        return tokens.iter().zip(boxes).map(|(t, &b)| make(t, b)).collect();
    }

    let chars: Vec<char> = text.chars().collect();
    if boxes.len() == chars.len() {
        let mut out = Vec::with_capacity(tokens.len());
        let mut i = 0;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                i += 1;
                continue;
            }
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            let word_text: String = chars[start..i].iter().collect();
            if let Some(bbox) = BBox::union_all(&boxes[start..i]) {
                out.push(make(&word_text, bbox));
            }
        }
        return out;
    }

    let non_space: usize = tokens.iter().map(|t| t.chars().count()).sum();
    if boxes.len() == non_space {
        let mut out = Vec::with_capacity(tokens.len());
        let mut i = 0;
        for t in &tokens {
            let n = t.chars().count();
            if let Some(bbox) = BBox::union_all(&boxes[i..i + n]) {
                out.push(make(t, bbox));
            }
            i += n;
        }
        return out;
    }

    whole()
}
