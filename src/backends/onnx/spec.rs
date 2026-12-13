//! Declarative JSON-serializable specifications for multi-stage ONNX OCR
//! pipelines.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::manifest::{FileRole, ResolvedModel, validate_local_filename};

/// RGB vs BGR channel ordering expected by an ONNX vision model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ChannelOrder {
    /// Red, Green, Blue (standard RGB).
    #[default]
    Rgb,
    /// Blue, Green, Red (OpenCV / many PaddleOCR exports).
    Bgr,
}

/// Memory layout of image input tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TensorLayout {
    /// `[1, 3, height, width]` (PyTorch / PaddleOCR / ONNX standard).
    #[default]
    Nchw,
    /// `[1, height, width, 3]` (TensorFlow / Keras exports).
    Nhwc,
}

/// Per-channel affine image normalization:
/// `out[c] = (pixel[c] * scale - mean[c]) / std[c]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImageNorm {
    /// Channel order fed into the tensor.
    #[serde(default)]
    pub channel_order: ChannelOrder,
    /// Tensor memory layout (`nchw` or `nhwc`).
    #[serde(default)]
    pub layout: TensorLayout,
    /// Multiplicative pre-scale applied to `u8` pixel values (typically `1/255`).
    #[serde(default = "default_pixel_scale")]
    pub scale: f32,
    /// Per-channel mean subtracted after scaling (in [`Self::channel_order`]).
    #[serde(default = "default_zero_mean")]
    pub mean: [f32; 3],
    /// Per-channel standard deviation dividing the centered value.
    #[serde(default = "default_unit_std")]
    pub std: [f32; 3],
}

impl ImageNorm {
    /// Standard ImageNet normalization in RGB NCHW order (`mean = [0.485, 0.456, 0.406]`,
    /// `std = [0.229, 0.224, 0.225]`).
    #[must_use]
    pub const fn imagenet_rgb() -> Self {
        Self {
            channel_order: ChannelOrder::Rgb,
            layout: TensorLayout::Nchw,
            scale: 1.0 / 255.0,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }

    /// Standard ImageNet normalization in BGR NCHW order.
    #[must_use]
    pub const fn imagenet_bgr() -> Self {
        Self {
            channel_order: ChannelOrder::Bgr,
            layout: TensorLayout::Nchw,
            scale: 1.0 / 255.0,
            mean: [0.406, 0.456, 0.485],
            std: [0.225, 0.224, 0.229],
        }
    }

    /// Centered `[-1.0, 1.0]` normalization in RGB NCHW order (`mean = 0.5`,
    /// `std = 0.5`).
    #[must_use]
    pub const fn centered_rgb() -> Self {
        Self {
            channel_order: ChannelOrder::Rgb,
            layout: TensorLayout::Nchw,
            scale: 1.0 / 255.0,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }

    /// Centered `[-1.0, 1.0]` normalization in BGR NCHW order (used by PaddleOCR
    /// recognizers).
    #[must_use]
    pub const fn centered_bgr() -> Self {
        Self {
            channel_order: ChannelOrder::Bgr,
            layout: TensorLayout::Nchw,
            scale: 1.0 / 255.0,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }

    pub(crate) fn validate(&self, label: &str) -> Result<(), Error> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(Error::InvalidManifest {
                detail: format!("{label}: scale must be positive and finite"),
            });
        }
        for (i, (&m, &s)) in self.mean.iter().zip(&self.std).enumerate() {
            if !m.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(Error::InvalidManifest {
                    detail: format!("{label}: invalid mean/std at channel {i}"),
                });
            }
        }
        Ok(())
    }
}

impl Default for ImageNorm {
    fn default() -> Self {
        Self::imagenet_rgb()
    }
}

/// Position of the CTC blank token in a recognizer's vocabulary axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BlankIndex {
    /// Index `0` is blank; tokens `1..` index dictionary entries `0..`
    /// (PaddleOCR / PyTorch CTC convention).
    #[default]
    First,
    /// Last index (`vocab - 1`) is blank; tokens `0..vocab-1` index dictionary
    /// entries `0..` (TensorFlow / Keras CTC convention).
    Last,
}

/// Configuration for a DBNet / probability-map text detector stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectorSpec {
    /// Local model filename inside the model directory (optional when resolving
    /// by [`FileRole::Detector`] from a [`ResolvedModel`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_file: Option<String>,
    /// Optional ONNX input tensor name (defaults to the model's first input).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_name: Option<String>,
    /// Optional ONNX output tensor name (defaults to the model's first output).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_name: Option<String>,
    /// Maximum side length in pixels after aspect-preserving resize (default `960`).
    #[serde(default = "default_det_max_side")]
    pub max_side_len: u32,
    /// Padding stride multiple required by the detector backbone (default `32`).
    #[serde(default = "default_det_stride")]
    pub stride: u32,
    /// Input image normalization.
    #[serde(default = "ImageNorm::imagenet_rgb")]
    pub norm: ImageNorm,
    /// Apply logistic sigmoid to detector output logits (set `false` when the
    /// ONNX graph already ends with sigmoid).
    #[serde(default)]
    pub apply_sigmoid: bool,
    /// Per-pixel foreground probability threshold (default `0.3`).
    #[serde(default = "default_pixel_thresh")]
    pub pixel_thresh: f32,
    /// Minimum mean foreground probability for a candidate box (default `0.5`).
    #[serde(default = "default_box_thresh")]
    pub box_thresh: f32,
    /// DBNet expansion factor (`area * unclip_ratio / perimeter`, default `1.5`).
    #[serde(default = "default_unclip_ratio")]
    pub unclip_ratio: f32,
    /// Minimum box width/height in detector map pixels (default `3.0`).
    #[serde(default = "default_min_box_size")]
    pub min_box_size: f32,
}

impl Default for DetectorSpec {
    fn default() -> Self {
        Self {
            model_file: None,
            input_name: None,
            output_name: None,
            max_side_len: default_det_max_side(),
            stride: default_det_stride(),
            norm: ImageNorm::imagenet_rgb(),
            apply_sigmoid: false,
            pixel_thresh: default_pixel_thresh(),
            box_thresh: default_box_thresh(),
            unclip_ratio: default_unclip_ratio(),
            min_box_size: default_min_box_size(),
        }
    }
}

/// Configuration for a fixed-size image classifier stage (document orientation
/// or text-line orientation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifierSpec {
    /// Local model filename inside the model directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_file: Option<String>,
    /// Optional ONNX input tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_name: Option<String>,
    /// Optional ONNX output tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_name: Option<String>,
    /// Classifier input width in pixels.
    pub width: u32,
    /// Classifier input height in pixels.
    pub height: u32,
    /// Input image normalization.
    #[serde(default = "ImageNorm::imagenet_rgb")]
    pub norm: ImageNorm,
    /// Class labels ordered by output logit index (e.g., `["0", "90", "180", "270"]`
    /// for document orientation or `["0", "180"]` for text-line orientation).
    pub labels: Vec<String>,
    /// Minimum softmax confidence to apply the predicted rotation (default `0.5`).
    #[serde(default = "default_cls_confidence")]
    pub min_confidence: f32,
}

/// Configuration for a script / language router stage that dispatches each
/// detected text crop to a specialized recognizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterSpec {
    /// Local model filename inside the model directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_file: Option<String>,
    /// Optional ONNX input tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_name: Option<String>,
    /// Optional ONNX output tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_name: Option<String>,
    /// Router input width in pixels.
    pub width: u32,
    /// Router input height in pixels.
    pub height: u32,
    /// Input image normalization.
    #[serde(default = "ImageNorm::centered_rgb")]
    pub norm: ImageNorm,
    /// Route names ordered by output class index; each name matches a key in
    /// [`OnnxPipelineSpec::routed_recognizers`] (unmatched routes fall back to
    /// [`OnnxPipelineSpec::recognizer`]).
    pub routes: Vec<String>,
}

/// Configuration for a CTC text recognizer stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecognizerSpec {
    /// Local model filename inside the model directory (optional for the
    /// default recognizer when resolving by [`FileRole::Recognizer`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_file: Option<String>,
    /// Local dictionary/charset filename (plain newline-delimited `.txt` or
    /// JSON array/object). Optional for the default recognizer when resolving
    /// by [`FileRole::Dictionary`] or [`FileRole::Charset`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dictionary_file: Option<String>,
    /// Optional ONNX input tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_name: Option<String>,
    /// Optional ONNX output tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_name: Option<String>,
    /// Fixed input crop height in pixels (e.g., `48` for PP-OCRv5, `32` for CRNN).
    #[serde(default = "default_rec_height")]
    pub height: u32,
    /// Maximum input crop width in pixels after aspect-preserving resize
    /// (default `640`).
    #[serde(default = "default_rec_max_width")]
    pub max_width: u32,
    /// Minimum padded width in pixels (default `32`).
    #[serde(default = "default_rec_min_width")]
    pub min_width: u32,
    /// Input image normalization.
    #[serde(default = "ImageNorm::centered_bgr")]
    pub norm: ImageNorm,
    /// Position of the CTC blank index.
    #[serde(default)]
    pub blank_index: BlankIndex,
    /// Append `" "` to the dictionary if not already present (matches PaddleOCR's
    /// `use_space_char` behavior; defaults to `true`).
    #[serde(default = "default_true")]
    pub append_space: bool,
    /// Normalized fill value written into right-padded pixels (default `0.0`).
    #[serde(default)]
    pub pad_value: f32,
}

impl Default for RecognizerSpec {
    fn default() -> Self {
        Self {
            model_file: None,
            dictionary_file: None,
            input_name: None,
            output_name: None,
            height: default_rec_height(),
            max_width: default_rec_max_width(),
            min_width: default_rec_min_width(),
            norm: ImageNorm::centered_bgr(),
            blank_index: BlankIndex::First,
            append_space: true,
            pad_value: 0.0,
        }
    }
}

/// Complete declarative specification for a direct-`ort` multi-stage OCR
/// pipeline.
///
/// Can be serialized as JSON (and shipped alongside ONNX weights as a
/// [`FileRole::Config`] artifact in a [`crate::ModelManifest`]) or constructed
/// programmatically via [`Self::ppocr_v5`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxPipelineSpec {
    /// Required text detector stage.
    pub detector: DetectorSpec,
    /// Optional whole-page document orientation classifier (`0°/90°/180°/270°`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_orientation: Option<ClassifierSpec>,
    /// Optional per-line orientation classifier (`0°/180°`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub textline_orientation: Option<ClassifierSpec>,
    /// Optional script/language router dispatching crops to
    /// [`Self::routed_recognizers`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router: Option<RouterSpec>,
    /// Default CTC text recognizer stage.
    pub recognizer: RecognizerSpec,
    /// Additional specialized recognizers keyed by route name (used when
    /// [`Self::router`] is present).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub routed_recognizers: BTreeMap<String, RecognizerSpec>,
}

impl OnnxPipelineSpec {
    /// Preset specification compatible with PaddleOCR PP-OCRv5 mobile/server
    /// ONNX bundles (including optional PP-LCNet doc and text-line orientation
    /// models when present).
    #[must_use]
    pub fn ppocr_v5() -> Self {
        Self {
            detector: DetectorSpec {
                max_side_len: 960,
                stride: 32,
                norm: ImageNorm::imagenet_rgb(),
                apply_sigmoid: false,
                pixel_thresh: 0.3,
                box_thresh: 0.5,
                unclip_ratio: 1.5,
                min_box_size: 3.0,
                ..DetectorSpec::default()
            },
            doc_orientation: Some(ClassifierSpec {
                model_file: None,
                input_name: None,
                output_name: None,
                width: 224,
                height: 224,
                norm: ImageNorm::imagenet_rgb(),
                labels: vec!["0".into(), "90".into(), "180".into(), "270".into()],
                min_confidence: 0.5,
            }),
            textline_orientation: Some(ClassifierSpec {
                model_file: None,
                input_name: None,
                output_name: None,
                width: 160,
                height: 80,
                norm: ImageNorm::imagenet_rgb(),
                labels: vec!["0".into(), "180".into()],
                min_confidence: 0.8,
            }),
            router: None,
            recognizer: RecognizerSpec {
                height: 48,
                max_width: 640,
                min_width: 32,
                norm: ImageNorm::centered_bgr(),
                blank_index: BlankIndex::First,
                append_space: true,
                pad_value: 0.0,
                ..RecognizerSpec::default()
            },
            routed_recognizers: BTreeMap::new(),
        }
    }

    /// Deserialize and validate a pipeline specification from JSON.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        let spec: Self = serde_json::from_str(json).map_err(|e| Error::InvalidManifest {
            detail: format!("invalid ONNX pipeline spec JSON: {e}"),
        })?;
        spec.validate()?;
        Ok(spec)
    }

    /// Serialize this pipeline specification as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, Error> {
        serde_json::to_string_pretty(self).map_err(|e| Error::InvalidManifest {
            detail: format!("serializing ONNX pipeline spec: {e}"),
        })
    }

    /// Validate all stage dimensions, thresholds, filenames, and normalizations.
    pub fn validate(&self) -> Result<(), Error> {
        if let Some(name) = &self.detector.model_file {
            validate_local_filename(name)?;
        }
        if self.detector.max_side_len == 0 || self.detector.stride == 0 {
            return Err(Error::InvalidManifest {
                detail: "detector max_side_len and stride must be non-zero".into(),
            });
        }
        if !self.detector.pixel_thresh.is_finite()
            || !self.detector.box_thresh.is_finite()
            || !self.detector.unclip_ratio.is_finite()
            || self.detector.unclip_ratio <= 0.0
            || !self.detector.min_box_size.is_finite()
            || self.detector.min_box_size < 0.0
        {
            return Err(Error::InvalidManifest {
                detail: "detector thresholds and unclip_ratio must be valid finite numbers".into(),
            });
        }
        self.detector.norm.validate("detector")?;

        if let Some(cls) = &self.doc_orientation {
            validate_classifier(cls, "doc_orientation")?;
        }
        if let Some(cls) = &self.textline_orientation {
            validate_classifier(cls, "textline_orientation")?;
        }
        if let Some(router) = &self.router {
            if let Some(name) = &router.model_file {
                validate_local_filename(name)?;
            }
            if router.width == 0 || router.height == 0 || router.routes.is_empty() {
                return Err(Error::InvalidManifest {
                    detail: "router requires non-zero dimensions and at least one route".into(),
                });
            }
            router.norm.validate("router")?;
        }

        validate_recognizer(&self.recognizer, "recognizer")?;
        for (route, rec) in &self.routed_recognizers {
            if route.trim().is_empty() {
                return Err(Error::InvalidManifest {
                    detail: "routed_recognizers contains an empty route key".into(),
                });
            }
            validate_recognizer(rec, &format!("routed_recognizers[{route}]"))?;
        }
        Ok(())
    }

    /// Load a pipeline spec for `model`: reads [`FileRole::Config`] when
    /// present, otherwise defaults to [`Self::ppocr_v5`] for PP-OCRv5/v6
    /// manifests.
    pub fn for_resolved(model: &ResolvedModel) -> Result<Self, Error> {
        if let Some(cfg_path) = model.file_for(&FileRole::Config) {
            let text = fs::read_to_string(cfg_path).map_err(|e| Error::io(cfg_path, e))?;
            return Self::from_json(&text);
        }
        match model.manifest.pipeline {
            crate::manifest::PipelineKind::PpOcrV5 | crate::manifest::PipelineKind::PpOcrV6 => {
                Ok(Self::ppocr_v5())
            }
            _ => Err(Error::InvalidManifest {
                detail: format!(
                    "model `{}` requires a Config file or an explicit OnnxPipelineSpec",
                    model.manifest.id
                ),
            }),
        }
    }
}

fn validate_classifier(cls: &ClassifierSpec, label: &str) -> Result<(), Error> {
    if let Some(name) = &cls.model_file {
        validate_local_filename(name)?;
    }
    if cls.width == 0 || cls.height == 0 || cls.labels.is_empty() {
        return Err(Error::InvalidManifest {
            detail: format!("{label}: requires non-zero dimensions and non-empty labels"),
        });
    }
    if !cls.min_confidence.is_finite() || !(0.0..=1.0).contains(&cls.min_confidence) {
        return Err(Error::InvalidManifest {
            detail: format!("{label}: min_confidence must be in 0.0..=1.0"),
        });
    }
    cls.norm.validate(label)
}

fn validate_recognizer(rec: &RecognizerSpec, label: &str) -> Result<(), Error> {
    if let Some(name) = &rec.model_file {
        validate_local_filename(name)?;
    }
    if let Some(name) = &rec.dictionary_file {
        validate_local_filename(name)?;
    }
    if rec.height == 0 || rec.max_width == 0 || rec.min_width == 0 || rec.min_width > rec.max_width
    {
        return Err(Error::InvalidManifest {
            detail: format!("{label}: invalid height/min_width/max_width"),
        });
    }
    if !rec.pad_value.is_finite() {
        return Err(Error::InvalidManifest {
            detail: format!("{label}: pad_value must be finite"),
        });
    }
    rec.norm.validate(label)
}

/// Load a recognizer character dictionary from disk.
pub(crate) fn load_dictionary(path: &Path, append_space: bool) -> Result<Vec<String>, Error> {
    let text = fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
    parse_dictionary(&text, append_space)
}

/// Parse a recognizer dictionary from either:
/// - JSON array of strings (`["a", "b", ...]`)
/// - JSON object containing `"chars"`, `"charset"`, `"alphabet"`, or `"vocab"`
///   (either an array of strings or a single string split by Unicode scalar)
/// - Plain text with one token per line (preserving single-space lines)
pub(crate) fn parse_dictionary(text: &str, append_space: bool) -> Result<Vec<String>, Error> {
    let trimmed_start = text.trim_start_matches('\u{feff}').trim_start();
    let mut dict = if trimmed_start.starts_with('[') || trimmed_start.starts_with('{') {
        let value: serde_json::Value =
            serde_json::from_str(trimmed_start).map_err(|e| Error::InvalidManifest {
                detail: format!("invalid JSON dictionary/charset: {e}"),
            })?;
        extract_json_vocab(&value)?
    } else {
        text.trim_start_matches('\u{feff}')
            .lines()
            .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
            .filter(|l| !l.is_empty())
            .collect()
    };

    if dict.is_empty() {
        return Err(Error::InvalidManifest {
            detail: "recognizer dictionary contains no tokens".into(),
        });
    }
    if append_space && !dict.iter().any(|t| t == " ") {
        dict.push(" ".into());
    }
    Ok(dict)
}

fn extract_json_vocab(value: &serde_json::Value) -> Result<Vec<String>, Error> {
    if let Some(arr) = value.as_array() {
        return arr
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| Error::InvalidManifest {
                        detail: "JSON dictionary array must contain strings".into(),
                    })
            })
            .collect();
    }
    if let Some(obj) = value.as_object() {
        for key in ["chars", "charset", "alphabet", "vocab"] {
            if let Some(field) = obj.get(key) {
                if let Some(s) = field.as_str() {
                    return Ok(s.chars().map(|c| c.to_string()).collect());
                }
                if field.is_array() {
                    return extract_json_vocab(field);
                }
            }
        }
    }
    Err(Error::InvalidManifest {
        detail: "JSON charset must be a string array or object with chars/charset/alphabet/vocab"
            .into(),
    })
}

const fn default_pixel_scale() -> f32 {
    1.0 / 255.0
}
const fn default_zero_mean() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}
const fn default_unit_std() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
const fn default_det_max_side() -> u32 {
    960
}
const fn default_det_stride() -> u32 {
    32
}
const fn default_pixel_thresh() -> f32 {
    0.3
}
const fn default_box_thresh() -> f32 {
    0.5
}
const fn default_unclip_ratio() -> f32 {
    1.5
}
const fn default_min_box_size() -> f32 {
    3.0
}
const fn default_cls_confidence() -> f32 {
    0.5
}
const fn default_rec_height() -> u32 {
    48
}
const fn default_rec_max_width() -> u32 {
    640
}
const fn default_rec_min_width() -> u32 {
    32
}
const fn default_true() -> bool {
    true
}
