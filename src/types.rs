//! Engine-agnostic image inputs and structured OCR page outputs.

use std::fmt;

use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};

use crate::error::Error;

/// Axis-aligned bounding box in pixel coordinates (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    /// Left edge in pixels.
    pub left: f32,
    /// Top edge in pixels.
    pub top: f32,
    /// Right edge in pixels.
    pub right: f32,
    /// Bottom edge in pixels.
    pub bottom: f32,
}

impl BBox {
    /// Construct a normalized bounding box ensuring `left <= right` and
    /// `top <= bottom`.
    #[must_use]
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self {
            left: x0.min(x1),
            top: y0.min(y1),
            right: x0.max(x1),
            bottom: y0.max(y1),
        }
    }

    /// Construct a bounding box from `[left, top, right, bottom]`.
    #[must_use]
    pub fn from_array(coords: [f32; 4]) -> Self {
        Self::new(coords[0], coords[1], coords[2], coords[3])
    }

    /// Return `[left, top, right, bottom]`.
    #[must_use]
    pub fn to_array(self) -> [f32; 4] {
        [self.left, self.top, self.right, self.bottom]
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(self) -> f32 {
        (self.right - self.left).max(0.0)
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(self) -> f32 {
        (self.bottom - self.top).max(0.0)
    }

    /// Returns `true` when all coordinates are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.left.is_finite()
            && self.top.is_finite()
            && self.right.is_finite()
            && self.bottom.is_finite()
    }

    /// Smallest box containing both `self` and `other`.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    /// Union of a non-empty slice of boxes.
    #[must_use]
    pub fn union_all(boxes: &[Self]) -> Option<Self> {
        let (&first, rest) = boxes.split_first()?;
        Some(rest.iter().copied().fold(first, Self::union))
    }
}

/// Raw pixel layout for constructing a [`PageImage`] from caller-owned bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// 1 byte per pixel grayscale.
    Gray8,
    /// 3 bytes per pixel RGB.
    Rgb8,
    /// 4 bytes per pixel RGBA (alpha ignored).
    Rgba8,
    /// 4 bytes per pixel BGRA (alpha ignored).
    Bgra8,
}

impl PixelFormat {
    /// Bytes per pixel for this format.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgb8 => 3,
            Self::Rgba8 | Self::Bgra8 => 4,
        }
    }
}

/// Image color space expected by an [`crate::OcrEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputKind {
    /// 8-bit grayscale.
    Gray,
    /// 8-bit 3-channel RGB.
    Rgb,
}

/// A page image ready to be passed to an [`crate::OcrEngine`].
///
/// `Debug` prints only the color space and dimensions, never raw pixel bytes.
#[derive(Clone)]
pub enum PageImage {
    /// 8-bit grayscale page image.
    Gray(GrayImage),
    /// 8-bit RGB page image.
    Rgb(RgbImage),
}

impl fmt::Debug for PageImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gray(img) => f
                .debug_struct("PageImage::Gray")
                .field("width", &img.width())
                .field("height", &img.height())
                .finish(),
            Self::Rgb(img) => f
                .debug_struct("PageImage::Rgb")
                .field("width", &img.width())
                .field("height", &img.height())
                .finish(),
        }
    }
}

impl PageImage {
    /// Convert a tightly packed pixel buffer into the color space requested by
    /// `target`.
    ///
    /// Converting 4-byte RGBA/BGRA buffers straight to [`InputKind::Gray`] or
    /// [`InputKind::Rgb`] lets callers drop the larger source buffer before
    /// queuing the image for recognition.
    pub fn from_pixels(
        width: u32,
        height: u32,
        format: PixelFormat,
        pixels: &[u8],
        target: InputKind,
    ) -> Result<Self, Error> {
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| Error::InvalidImage {
                detail: "image dimensions overflow usize".into(),
            })?;
        let expected =
            count
                .checked_mul(format.bytes_per_pixel())
                .ok_or_else(|| Error::InvalidImage {
                    detail: "image byte size overflows usize".into(),
                })?;
        if pixels.len() != expected {
            return Err(Error::InvalidImage {
                detail: format!(
                    "expected {expected} bytes for {width}x{height} {format:?}, got {}",
                    pixels.len()
                ),
            });
        }

        match (format, target) {
            (PixelFormat::Gray8, InputKind::Gray) => {
                GrayImage::from_raw(width, height, pixels.to_vec())
                    .map(Self::Gray)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct GrayImage".into(),
                    })
            }
            (PixelFormat::Gray8, InputKind::Rgb) => {
                let mut rgb = Vec::with_capacity(count * 3);
                for &g in pixels {
                    rgb.extend_from_slice(&[g, g, g]);
                }
                RgbImage::from_raw(width, height, rgb)
                    .map(Self::Rgb)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct RgbImage".into(),
                    })
            }
            (PixelFormat::Rgb8, InputKind::Rgb) => {
                RgbImage::from_raw(width, height, pixels.to_vec())
                    .map(Self::Rgb)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct RgbImage".into(),
                    })
            }
            (PixelFormat::Rgb8, InputKind::Gray) => {
                let mut gray = Vec::with_capacity(count);
                for &[r, g, b] in pixels.as_chunks::<3>().0 {
                    gray.push(rgb_to_luma(r, g, b));
                }
                GrayImage::from_raw(width, height, gray)
                    .map(Self::Gray)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct GrayImage".into(),
                    })
            }
            (PixelFormat::Rgba8, InputKind::Rgb) => {
                let mut rgb = Vec::with_capacity(count * 3);
                for &[r, g, b, _] in pixels.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&[r, g, b]);
                }
                RgbImage::from_raw(width, height, rgb)
                    .map(Self::Rgb)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct RgbImage".into(),
                    })
            }
            (PixelFormat::Rgba8, InputKind::Gray) => {
                let mut gray = Vec::with_capacity(count);
                for &[r, g, b, _] in pixels.as_chunks::<4>().0 {
                    gray.push(rgb_to_luma(r, g, b));
                }
                GrayImage::from_raw(width, height, gray)
                    .map(Self::Gray)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct GrayImage".into(),
                    })
            }
            (PixelFormat::Bgra8, InputKind::Rgb) => {
                let mut rgb = Vec::with_capacity(count * 3);
                for &[b, g, r, _] in pixels.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&[r, g, b]);
                }
                RgbImage::from_raw(width, height, rgb)
                    .map(Self::Rgb)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct RgbImage".into(),
                    })
            }
            (PixelFormat::Bgra8, InputKind::Gray) => {
                let mut gray = Vec::with_capacity(count);
                for &[b, g, r, _] in pixels.as_chunks::<4>().0 {
                    gray.push(rgb_to_luma(r, g, b));
                }
                GrayImage::from_raw(width, height, gray)
                    .map(Self::Gray)
                    .ok_or_else(|| Error::InvalidImage {
                        detail: "failed to construct GrayImage".into(),
                    })
            }
        }
    }

    /// Color space of this image.
    #[must_use]
    pub fn kind(&self) -> InputKind {
        match self {
            Self::Gray(_) => InputKind::Gray,
            Self::Rgb(_) => InputKind::Rgb,
        }
    }

    /// Image width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        match self {
            Self::Gray(img) => img.width(),
            Self::Rgb(img) => img.width(),
        }
    }

    /// Image height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        match self {
            Self::Gray(img) => img.height(),
            Self::Rgb(img) => img.height(),
        }
    }

    /// Convert this image into the requested [`InputKind`], cloning or
    /// converting channels only when needed.
    #[must_use]
    pub fn into_kind(self, target: InputKind) -> Self {
        match (self, target) {
            (img @ Self::Gray(_), InputKind::Gray) | (img @ Self::Rgb(_), InputKind::Rgb) => img,
            (Self::Gray(g), InputKind::Rgb) => {
                let (w, h) = g.dimensions();
                let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
                for &v in g.as_raw() {
                    rgb.extend_from_slice(&[v, v, v]);
                }
                Self::Rgb(RgbImage::from_raw(w, h, rgb).expect("matching buffer length"))
            }
            (Self::Rgb(r), InputKind::Gray) => {
                let (w, h) = r.dimensions();
                let mut gray = Vec::with_capacity((w as usize) * (h as usize));
                for &[r, g, b] in r.as_raw().as_chunks::<3>().0 {
                    gray.push(rgb_to_luma(r, g, b));
                }
                Self::Gray(GrayImage::from_raw(w, h, gray).expect("matching buffer length"))
            }
        }
    }
}

/// Integer Rec. 601 luminance (`(77*R + 150*G + 29*B) >> 8`).
#[inline]
pub(crate) fn rgb_to_luma(r: u8, g: u8, b: u8) -> u8 {
    (((77u32 * r as u32) + (150u32 * g as u32) + (29u32 * b as u32)) >> 8) as u8
}

/// Clockwise quarter-turn rotation needed to make a page upright.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Orientation {
    /// Already upright (0°).
    #[default]
    Deg0,
    /// Needs 90° clockwise rotation to be upright.
    Deg90,
    /// Upside down; needs 180° rotation to be upright.
    Deg180,
    /// Needs 270° clockwise (90° counter-clockwise) rotation to be upright.
    Deg270,
}

impl Orientation {
    /// Construct from clockwise quarter turns (`0..=3`, taken modulo 4).
    #[must_use]
    pub const fn from_quarter_turns(turns: u8) -> Self {
        match turns % 4 {
            0 => Self::Deg0,
            1 => Self::Deg90,
            2 => Self::Deg180,
            _ => Self::Deg270,
        }
    }

    /// Number of clockwise quarter turns (`0..=3`) needed to stand upright.
    #[must_use]
    pub const fn quarter_turns_cw(self) -> u8 {
        match self {
            Self::Deg0 => 0,
            Self::Deg90 => 1,
            Self::Deg180 => 2,
            Self::Deg270 => 3,
        }
    }

    /// The single turn equal to `self` followed by `next`.
    #[must_use]
    pub const fn then(self, next: Self) -> Self {
        Self::from_quarter_turns(self.quarter_turns_cw() + next.quarter_turns_cw())
    }

    /// Degrees clockwise (`0`, `90`, `180`, or `270`).
    #[must_use]
    pub const fn degrees(self) -> u16 {
        self.quarter_turns_cw() as u16 * 90
    }
}

/// One recognized word in pixel coordinates of the source [`PageImage`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    /// Recognized word text.
    pub text: String,
    /// Word bounding box in pixel coordinates.
    pub bbox: BBox,
    /// Recognition confidence in `0.0..=1.0`.
    pub confidence: f32,
}

/// One recognized text line, containing both line-level text/bounds and
/// constituent words.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Line {
    /// Full line text.
    pub text: String,
    /// Line bounding box in pixel coordinates.
    pub bbox: BBox,
    /// Line confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// Words belonging to this line, in reading order.
    pub words: Vec<Word>,
}

impl Line {
    /// The line made of `words` in the order given, or `None` when there are
    /// none.
    pub(crate) fn from_words(words: Vec<Word>) -> Option<Self> {
        let bbox = BBox::union_all(&words.iter().map(|w| w.bbox).collect::<Vec<_>>())?;
        let confidence = words.iter().map(|w| w.confidence).sum::<f32>() / (words.len() as f32);
        let text = words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Some(Self {
            text,
            bbox,
            confidence,
            words,
        })
    }
}

/// Whether two boxes overlap vertically by at least half the smaller height.
/// A box that is not finite is level with nothing.
fn level(a: BBox, b: BBox) -> bool {
    a.is_finite()
        && b.is_finite()
        && a.bottom.min(b.bottom) - a.top.max(b.top) >= 0.5 * a.height().min(b.height())
}

/// Semantic category of a layout [`Block`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BlockKind {
    /// Body text paragraph or unclassified text region.
    #[default]
    Text,
    /// Title or section heading.
    Heading,
    /// Bulleted or numbered list block.
    List,
    /// Tabular region.
    Table,
    /// Figure or illustration region.
    Figure,
    /// Running page header.
    Header,
    /// Running page footer.
    Footer,
    /// Figure or table caption.
    Caption,
    /// Mathematical expression or formula.
    Formula,
    /// Engine-specific category not listed above.
    Other(String),
}

/// A logical layout region on a recognized page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    /// Semantic kind of this block.
    pub kind: BlockKind,
    /// Bounding box in pixel coordinates.
    pub bbox: BBox,
    /// Lines within this block in reading order.
    pub lines: Vec<Line>,
    /// Block confidence in `0.0..=1.0`.
    pub confidence: f32,
}

/// A single cell within a recognized [`Table`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableCell {
    /// Zero-based starting row index.
    pub row: u32,
    /// Zero-based starting column index.
    pub col: u32,
    /// Number of rows spanned (`>= 1`).
    pub row_span: u32,
    /// Number of columns spanned (`>= 1`).
    pub col_span: u32,
    /// Cell bounding box in pixel coordinates.
    pub bbox: BBox,
    /// Text content of this cell.
    pub text: String,
}

/// A structured table detected by a layout-aware OCR backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Table {
    /// Outer bounding box in pixel coordinates.
    pub bbox: BBox,
    /// Total number of rows.
    pub rows: u32,
    /// Total number of columns.
    pub cols: u32,
    /// Cells belonging to this table.
    pub cells: Vec<TableCell>,
}

/// Full recognition output for one page image.
///
/// [`width`](Self::width), [`height`](Self::height) and every box are in the
/// frame of the image given to [`crate::OcrEngine::recognize`], even when the
/// engine turned it to read it. [`orientation`](Self::orientation) says which
/// way the text runs in that frame.
///
/// `Debug` prints dimensions, orientation, engine label, and element counts
/// rather than dumping full document text.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Page {
    /// Source image width in pixels.
    pub width: u32,
    /// Source image height in pixels.
    pub height: u32,
    /// Resolution in dots per inch passed to recognition.
    pub dpi: u32,
    /// Clockwise turn that would make the text of the image given to
    /// recognition upright. The boxes are not turned by it. `None` when the
    /// orientation was not looked for or not found.
    pub orientation: Option<Orientation>,
    /// Whether the boxes say where the text is. `false` for engines that
    /// return a transcript without positions, whose boxes are all the whole
    /// page.
    pub located: bool,
    /// Layout blocks in reading order.
    pub blocks: Vec<Block>,
    /// Structured tables, when reported by a layout-aware backend.
    pub tables: Vec<Table>,
    /// Human-readable engine and model identifier.
    pub engine: String,
}

impl fmt::Debug for Page {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let lines: usize = self.blocks.iter().map(|b| b.lines.len()).sum();
        let words: usize = self
            .blocks
            .iter()
            .flat_map(|b| b.lines.iter())
            .map(|l| l.words.len())
            .sum();
        f.debug_struct("Page")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("dpi", &self.dpi)
            .field("orientation", &self.orientation)
            .field("located", &self.located)
            .field("blocks", &self.blocks.len())
            .field("lines", &lines)
            .field("words", &words)
            .field("tables", &self.tables.len())
            .field("engine", &self.engine)
            .finish()
    }
}

impl Page {
    /// Build a [`Page`] from a flat list of [`Word`]s (used by word-oriented
    /// engines that do not report lines, paragraphs or layout blocks).
    ///
    /// Words stay in the order given. One starts a new line when it is not
    /// level with the line so far: when their vertical overlap is under half
    /// the smaller height. Text that runs sideways on the image has no level
    /// words, so an engine that reads it should use [`Self::from_lines`].
    #[must_use]
    pub fn from_words(
        width: u32,
        height: u32,
        dpi: u32,
        engine: impl Into<String>,
        words: Vec<Word>,
    ) -> Self {
        let mut lines: Vec<(BBox, Vec<Word>)> = Vec::new();
        for word in words {
            match lines.last_mut() {
                Some((bbox, line)) if level(*bbox, word.bbox) => {
                    *bbox = bbox.union(word.bbox);
                    line.push(word);
                }
                _ => lines.push((word.bbox, vec![word])),
            }
        }
        let lines = lines
            .into_iter()
            .filter_map(|(_, words)| Line::from_words(words))
            .collect();
        Self::from_lines(width, height, dpi, engine, lines)
    }

    /// Build a [`Page`] from a sequence of recognized [`Line`]s.
    #[must_use]
    pub fn from_lines(
        width: u32,
        height: u32,
        dpi: u32,
        engine: impl Into<String>,
        lines: Vec<Line>,
    ) -> Self {
        let blocks = if lines.is_empty() {
            Vec::new()
        } else {
            let bbox = BBox::union_all(&lines.iter().map(|l| l.bbox).collect::<Vec<_>>())
                .unwrap_or_else(|| BBox::new(0.0, 0.0, 0.0, 0.0));
            let confidence = lines.iter().map(|l| l.confidence).sum::<f32>() / (lines.len() as f32);
            vec![Block {
                kind: BlockKind::Text,
                bbox,
                confidence,
                lines,
            }]
        };
        Self {
            width,
            height,
            dpi,
            orientation: None,
            located: true,
            blocks,
            tables: Vec::new(),
            engine: engine.into(),
        }
    }

    /// Replace every box (blocks, lines, words, tables and table cells) with
    /// `f` of it.
    #[cfg(any(feature = "cleanup", feature = "onnx", test))]
    pub(crate) fn map_boxes(&mut self, f: impl Fn(BBox) -> BBox) {
        for block in &mut self.blocks {
            block.bbox = f(block.bbox);
            for line in &mut block.lines {
                line.bbox = f(line.bbox);
                for word in &mut line.words {
                    word.bbox = f(word.bbox);
                }
            }
        }
        for table in &mut self.tables {
            table.bbox = f(table.bbox);
            for cell in &mut table.cells {
                cell.bbox = f(cell.bbox);
            }
        }
    }

    /// Turn a page recognized on an image that had been turned clockwise by
    /// `turn` back into the frame of the image before that, and record `turn`
    /// as its [`orientation`](Self::orientation).
    #[cfg(any(feature = "onnx", test))]
    pub(crate) fn turn_back(&mut self, turn: Orientation) {
        if turn.quarter_turns_cw() % 2 == 1 {
            std::mem::swap(&mut self.width, &mut self.height);
        }
        let size = (self.width as f32, self.height as f32);
        self.map_boxes(|b| {
            let (x0, y0) = crate::geom::unturn_point((b.left, b.top), turn, size);
            let (x1, y1) = crate::geom::unturn_point((b.right, b.bottom), turn, size);
            BBox::new(x0, y0, x1, y1)
        });
        self.orientation = Some(turn);
    }

    /// Iterate over all recognized lines across all blocks in reading order.
    pub fn lines(&self) -> impl Iterator<Item = &Line> {
        self.blocks.iter().flat_map(|b| b.lines.iter())
    }

    /// Iterate over all recognized words across all blocks and lines in
    /// reading order.
    pub fn words(&self) -> impl Iterator<Item = &Word> {
        self.lines().flat_map(|l| l.words.iter())
    }

    /// Concatenate all line text separated by newlines.
    #[must_use]
    pub fn text(&self) -> String {
        self.lines()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}
