//! Pure-Rust tensor preprocessing, DBNet box extraction, softmax
//! classification, and CTC greedy decoding for direct-`ort` OCR pipelines.

use std::collections::VecDeque;

use image::RgbImage;
use image::imageops::{FilterType, crop_imm, resize};

use super::spec::{
    BlankIndex, ChannelOrder, DetectorSpec, ImageNorm, RecognizerSpec, TensorLayout,
};
use crate::error::Error;
use crate::geom::words_from_line;
use crate::types::{BBox, Line};

/// Prepared input tensor for a text detector stage.
pub(crate) struct DetectorInput {
    pub(crate) shape: [usize; 4],
    pub(crate) data: Vec<f32>,
    /// Resized content width before stride padding.
    pub(crate) resized_w: u32,
    /// Resized content height before stride padding.
    pub(crate) resized_h: u32,
}

/// Prepared input tensor for a CTC text recognizer stage.
pub(crate) struct RecognizerInput {
    pub(crate) shape: [usize; 4],
    pub(crate) data: Vec<f32>,
    /// Fraction of the padded width occupied by real crop pixels (`(0, 1]`).
    pub(crate) active_width_frac: f32,
}

/// Resize `img` preserving aspect ratio under `spec.max_side_len`, pad bottom
/// and right to multiples of `spec.stride`, and normalize into an `f32` tensor.
pub(crate) fn prepare_detector_input(img: &RgbImage, spec: &DetectorSpec) -> DetectorInput {
    let (orig_w, orig_h) = img.dimensions();
    let max_side = orig_w.max(orig_h).max(1);
    let ratio = if max_side > spec.max_side_len {
        spec.max_side_len as f32 / max_side as f32
    } else {
        1.0
    };
    let resized_w = ((orig_w as f32 * ratio).round() as u32).max(1);
    let resized_h = ((orig_h as f32 * ratio).round() as u32).max(1);
    let stride = spec.stride.max(1);
    let padded_w = resized_w.div_ceil(stride) * stride;
    let padded_h = resized_h.div_ceil(stride) * stride;

    let resized = if resized_w == orig_w && resized_h == orig_h {
        img.clone()
    } else {
        resize(img, resized_w, resized_h, FilterType::Triangle)
    };
    let (shape, data) = encode_rgb_tensor(&resized, padded_w, padded_h, &spec.norm, 0.0);
    DetectorInput {
        shape,
        data,
        resized_w,
        resized_h,
    }
}

/// Resize a cropped text line to `spec.height`, clamp/pad width into
/// `[spec.min_width, spec.max_width]`, and normalize into an `f32` tensor.
pub(crate) fn prepare_recognizer_input(img: &RgbImage, spec: &RecognizerSpec) -> RecognizerInput {
    let (orig_w, orig_h) = img.dimensions();
    let target_h = spec.height.max(1);
    let aspect = (orig_w.max(1) as f32) / (orig_h.max(1) as f32);
    let resized_w = ((target_h as f32 * aspect).ceil() as u32)
        .max(1)
        .min(spec.max_width.max(1));
    let padded_w = resized_w.max(spec.min_width.max(1));

    let resized = resize(img, resized_w, target_h, FilterType::Triangle);
    let (shape, data) = encode_rgb_tensor(&resized, padded_w, target_h, &spec.norm, spec.pad_value);
    RecognizerInput {
        shape,
        data,
        active_width_frac: (resized_w as f32) / (padded_w as f32),
    }
}

/// Resize `img` directly to `(width, height)` and normalize for a classifier or
/// router stage.
pub(crate) fn prepare_classifier_input(
    img: &RgbImage,
    width: u32,
    height: u32,
    norm: &ImageNorm,
) -> ([usize; 4], Vec<f32>) {
    let w = width.max(1);
    let h = height.max(1);
    let resized = if img.width() == w && img.height() == h {
        img.clone()
    } else {
        resize(img, w, h, FilterType::Triangle)
    };
    encode_rgb_tensor(&resized, w, h, norm, 0.0)
}

fn encode_rgb_tensor(
    img: &RgbImage,
    padded_w: u32,
    padded_h: u32,
    norm: &ImageNorm,
    pad_value: f32,
) -> ([usize; 4], Vec<f32>) {
    let (w, h) = img.dimensions();
    let pw = padded_w as usize;
    let ph = padded_h as usize;
    let mut data = vec![pad_value; 3 * ph * pw];
    let raw = img.as_raw();

    match norm.layout {
        TensorLayout::Nchw => {
            let plane = ph * pw;
            for y in 0..(h as usize) {
                let row_src = y * (w as usize) * 3;
                let row_dst = y * pw;
                for x in 0..(w as usize) {
                    let s = row_src + x * 3;
                    let ordered = match norm.channel_order {
                        ChannelOrder::Rgb => [raw[s], raw[s + 1], raw[s + 2]],
                        ChannelOrder::Bgr => [raw[s + 2], raw[s + 1], raw[s]],
                    };
                    for c in 0..3 {
                        let v = (f32::from(ordered[c]) * norm.scale - norm.mean[c]) / norm.std[c];
                        data[c * plane + row_dst + x] = v;
                    }
                }
            }
            ([1, 3, ph, pw], data)
        }
        TensorLayout::Nhwc => {
            for y in 0..(h as usize) {
                let row_src = y * (w as usize) * 3;
                let row_dst = y * pw * 3;
                for x in 0..(w as usize) {
                    let s = row_src + x * 3;
                    let d = row_dst + x * 3;
                    let ordered = match norm.channel_order {
                        ChannelOrder::Rgb => [raw[s], raw[s + 1], raw[s + 2]],
                        ChannelOrder::Bgr => [raw[s + 2], raw[s + 1], raw[s]],
                    };
                    for c in 0..3 {
                        data[d + c] =
                            (f32::from(ordered[c]) * norm.scale - norm.mean[c]) / norm.std[c];
                    }
                }
            }
            ([1, ph, pw, 3], data)
        }
    }
}

/// Extract reading-order text line bounding boxes in original image pixel
/// coordinates from a DBNet probability map tensor.
pub(crate) fn extract_db_boxes(
    shape: &[usize],
    values: &[f32],
    spec: &DetectorSpec,
    orig_w: u32,
    orig_h: u32,
    resized_w: u32,
    resized_h: u32,
) -> Result<Vec<BBox>, Error> {
    let (map_h, map_w) = infer_prob_map_hw(shape)?;
    if map_h == 0 || map_w == 0 || values.len() < map_h * map_w {
        return Err(Error::Recognize {
            backend: "onnx",
            detail: format!(
                "detector output buffer too small for {map_w}x{map_h} map (got {} values)",
                values.len()
            ),
        });
    }

    // Build probability slice (applying optional sigmoid) limited to active map.
    let total = map_h * map_w;
    let mut probs = Vec::with_capacity(total);
    for &raw in &values[..total] {
        let p = if spec.apply_sigmoid {
            sigmoid(raw)
        } else {
            raw
        };
        probs.push(p);
    }

    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut boxes = Vec::new();

    // Limit scan to the active (unpadded) region when map dimensions match the
    // padded detector input; scale linearly if the model downsamples internally.
    let active_w = (resized_w as usize).min(map_w).max(1);
    let active_h = (resized_h as usize).min(map_h).max(1);
    let scale_x = (orig_w as f32) / (active_w as f32);
    let scale_y = (orig_h as f32) / (active_h as f32);

    for y in 0..active_h {
        for x in 0..active_w {
            let idx = y * map_w + x;
            if visited[idx] || probs[idx] < spec.pixel_thresh {
                continue;
            }
            visited[idx] = true;
            queue.push_back((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut count: u32 = 0;
            let mut sum: f32 = 0.0;

            while let Some((cx, cy)) = queue.pop_front() {
                let cidx = cy * map_w + cx;
                count += 1;
                sum += probs[cidx];
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let ny_start = cy.saturating_sub(1);
                let ny_end = (cy + 1).min(active_h - 1);
                let nx_start = cx.saturating_sub(1);
                let nx_end = (cx + 1).min(active_w - 1);
                for ny in ny_start..=ny_end {
                    for nx in nx_start..=nx_end {
                        let nidx = ny * map_w + nx;
                        if !visited[nidx] && probs[nidx] >= spec.pixel_thresh {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let mean_score = sum / (count as f32);
            if mean_score < spec.box_thresh {
                continue;
            }
            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            if bw.min(bh) < spec.min_box_size {
                continue;
            }

            // Classic DBNet offset expansion: distance = area * ratio / perimeter.
            let area = bw * bh;
            let perimeter = 2.0 * (bw + bh);
            let expand = (area * spec.unclip_ratio) / perimeter.max(1.0);

            let left = ((min_x as f32 - expand).max(0.0) * scale_x).clamp(0.0, orig_w as f32);
            let top = ((min_y as f32 - expand).max(0.0) * scale_y).clamp(0.0, orig_h as f32);
            let right = ((max_x as f32 + 1.0 + expand).min(active_w as f32) * scale_x)
                .clamp(0.0, orig_w as f32);
            let bottom = ((max_y as f32 + 1.0 + expand).min(active_h as f32) * scale_y)
                .clamp(0.0, orig_h as f32);
            if right > left + 1.0 && bottom > top + 1.0 {
                boxes.push(BBox::new(left, top, right, bottom));
            }
        }
    }

    sort_reading_order(&mut boxes);
    Ok(boxes)
}

fn infer_prob_map_hw(shape: &[usize]) -> Result<(usize, usize), Error> {
    match shape {
        [1, 1, h, w] | [1, h, w] | [1, h, w, 1] | [h, w] => Ok((*h, *w)),
        _ => Err(Error::Recognize {
            backend: "onnx",
            detail: format!("unsupported detector output tensor shape {shape:?}"),
        }),
    }
}

/// Group boxes into horizontal visual lines and sort top-to-bottom, then
/// left-to-right within each line.
pub(crate) fn sort_reading_order(boxes: &mut [BBox]) {
    boxes.sort_by(|a, b| {
        let cy_a = 0.5 * (a.top + a.bottom);
        let cy_b = 0.5 * (b.top + b.bottom);
        cy_a.total_cmp(&cy_b)
            .then_with(|| a.left.total_cmp(&b.left))
    });

    // Bubble/sweep within visually overlapping rows to guarantee strict
    // left-to-right order inside multi-column or fragmented lines.
    let mut i = 0;
    while i < boxes.len() {
        let mut j = i + 1;
        let mut row_top = boxes[i].top;
        let mut row_bottom = boxes[i].bottom;
        while j < boxes.len() {
            let cy = 0.5 * (boxes[j].top + boxes[j].bottom);
            let row_cy = 0.5 * (row_top + row_bottom);
            let tol = 0.5 * (row_bottom - row_top).min(boxes[j].height()).max(4.0);
            if (cy - row_cy).abs() <= tol {
                row_top = row_top.min(boxes[j].top);
                row_bottom = row_bottom.max(boxes[j].bottom);
                j += 1;
            } else {
                break;
            }
        }
        if j - i > 1 {
            boxes[i..j].sort_by(|a, b| a.left.total_cmp(&b.left));
        }
        i = j;
    }
}

/// Crop `bbox` out of `img`, clamping cleanly to image bounds.
pub(crate) fn crop_box(img: &RgbImage, bbox: BBox) -> Option<RgbImage> {
    let (w, h) = img.dimensions();
    let x0 = (bbox.left.floor().max(0.0) as u32).min(w);
    let y0 = (bbox.top.floor().max(0.0) as u32).min(h);
    let x1 = (bbox.right.ceil().max(0.0) as u32).min(w);
    let y1 = (bbox.bottom.ceil().max(0.0) as u32).min(h);
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw == 0 || ch == 0 {
        return None;
    }
    Some(crop_imm(img, x0, y0, cw, ch).to_image())
}

/// Return `(argmax_index, calibrated_probability)` from a 1-D class score/logit
/// slice. Automatically applies softmax when values are not already a
/// normalized probability distribution.
pub(crate) fn classify_scores(scores: &[f32]) -> Option<(usize, f32)> {
    if scores.is_empty() {
        return None;
    }
    let (best_idx, &best_val) = scores
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
    if !best_val.is_finite() {
        return None;
    }

    let prob = if looks_like_probabilities(scores) {
        best_val.clamp(0.0, 1.0)
    } else {
        let denom: f32 = scores.iter().map(|&v| (v - best_val).exp()).sum();
        if denom > 0.0 && denom.is_finite() {
            (1.0 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    Some((best_idx, prob))
}

/// Decode a CTC recognition tensor (`[1, T, V]`, `[T, 1, V]`, or `[T, V]`) into
/// a [`Line`] with word-level bounding boxes projected onto `line_bbox`.
pub(crate) fn decode_ctc(
    shape: &[usize],
    values: &[f32],
    dict: &[String],
    blank_index: BlankIndex,
    line_bbox: BBox,
    active_width_frac: f32,
) -> Result<Option<Line>, Error> {
    let (timesteps, vocab) = match shape {
        [1, t, v] | [t, 1, v] | [t, v] => (*t, *v),
        _ => {
            return Err(Error::Recognize {
                backend: "onnx",
                detail: format!("unsupported recognizer output tensor shape {shape:?}"),
            });
        }
    };
    if timesteps == 0 || vocab == 0 || values.len() < timesteps * vocab {
        return Err(Error::Recognize {
            backend: "onnx",
            detail: format!(
                "recognizer output buffer too small for {timesteps}x{vocab} (got {})",
                values.len()
            ),
        });
    }

    let blank = match blank_index {
        BlankIndex::First => 0,
        BlankIndex::Last => vocab - 1,
    };

    let mut text = String::new();
    let mut char_boxes = Vec::new();
    let mut conf_sum = 0.0f32;
    let mut conf_count = 0u32;
    let mut prev_idx: Option<usize> = None;
    let active_frac = active_width_frac.clamp(1e-4, 1.0);
    let line_w = line_bbox.width();

    for t in 0..timesteps {
        let row = &values[t * vocab..(t + 1) * vocab];
        let Some((idx, prob)) = classify_scores(row) else {
            prev_idx = None;
            continue;
        };
        if idx == blank {
            prev_idx = Some(idx);
            continue;
        }
        if prev_idx == Some(idx) {
            continue;
        }
        prev_idx = Some(idx);

        let dict_pos = match blank_index {
            BlankIndex::First => idx.checked_sub(1),
            BlankIndex::Last => Some(idx),
        };
        let Some(token) = dict_pos.and_then(|p| dict.get(p)) else {
            continue;
        };

        let u0 = ((t as f32 / timesteps as f32) / active_frac).clamp(0.0, 1.0);
        let u1 = (((t + 1) as f32 / timesteps as f32) / active_frac).clamp(u0, 1.0);
        let cbox = BBox::new(
            line_bbox.left + u0 * line_w,
            line_bbox.top,
            line_bbox.left + u1 * line_w,
            line_bbox.bottom,
        );
        for ch in token.chars() {
            text.push(ch);
            char_boxes.push(cbox);
        }
        conf_sum += prob;
        conf_count += 1;
    }

    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let confidence = if conf_count > 0 {
        (conf_sum / conf_count as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let words = words_from_line(&text, line_bbox, Some(&char_boxes), confidence);
    if words.is_empty() {
        return Ok(None);
    }
    Ok(Some(Line {
        text: trimmed.to_string(),
        bbox: line_bbox,
        confidence,
        words,
    }))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn looks_like_probabilities(values: &[f32]) -> bool {
    let mut sum = 0.0f32;
    for &v in values {
        if !v.is_finite() || !(-1e-4..=1.0001).contains(&v) {
            return false;
        }
        sum += v;
    }
    (0.95..=1.05).contains(&sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::onnx::spec::{OnnxPipelineSpec, parse_dictionary};
    use image::Rgb;

    #[test]
    fn encode_rgb_nchw_and_nhwc_respect_channel_order_and_padding() {
        let mut img = RgbImage::new(1, 1);
        img.put_pixel(0, 0, Rgb([255, 128, 0]));

        let nchw_norm = ImageNorm {
            channel_order: ChannelOrder::Bgr,
            layout: TensorLayout::Nchw,
            scale: 1.0,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
        };
        let (shape, data) = encode_rgb_tensor(&img, 2, 1, &nchw_norm, -1.0);
        assert_eq!(shape, [1, 3, 1, 2]);
        // BGR at x=0, pad=-1 at x=1 across each channel plane.
        assert_eq!(data, vec![0.0, -1.0, 128.0, -1.0, 255.0, -1.0]);

        let nhwc_norm = ImageNorm {
            channel_order: ChannelOrder::Rgb,
            layout: TensorLayout::Nhwc,
            scale: 1.0,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
        };
        let (shape, data) = encode_rgb_tensor(&img, 2, 1, &nhwc_norm, 0.0);
        assert_eq!(shape, [1, 1, 2, 3]);
        assert_eq!(data, vec![255.0, 128.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn extract_db_boxes_finds_unclips_and_sorts_reading_order() {
        let mut map = vec![0.0f32; 64 * 64];
        // Bottom-right box (y=40..46, x=30..50)
        for y in 40..46 {
            for x in 30..50 {
                map[y * 64 + x] = 0.9;
            }
        }
        // Top-right box (y=10..16, x=35..55)
        for y in 10..16 {
            for x in 35..55 {
                map[y * 64 + x] = 0.9;
            }
        }
        // Top-left box on same line as top-right (y=11..17, x=5..25)
        for y in 11..17 {
            for x in 5..25 {
                map[y * 64 + x] = 0.85;
            }
        }
        // Weak noise blob below box_thresh
        for y in 55..60 {
            for x in 5..15 {
                map[y * 64 + x] = 0.35;
            }
        }

        let spec = DetectorSpec::default();
        let boxes = extract_db_boxes(&[1, 1, 64, 64], &map, &spec, 128, 128, 64, 64).unwrap();
        assert_eq!(boxes.len(), 3);
        // Reading order: top-left, then top-right, then bottom-right.
        assert!(boxes[0].left < boxes[1].left);
        assert!(boxes[0].bottom < boxes[2].top);
        assert!(boxes[1].bottom < boxes[2].top);
    }

    #[test]
    fn decode_ctc_collapses_blanks_and_projects_word_boxes() {
        // Blank at 0, dict = ["a", "b", " ", "c"] -> vocab = 5.
        let dict = vec!["a".into(), "b".into(), " ".into(), "c".into()];
        // Sequence: [a, a, blank, b, space, c] -> "ab c"
        let seq = [1usize, 1, 0, 2, 3, 4];
        let mut logits = vec![-10.0f32; seq.len() * 5];
        for (t, &cls) in seq.iter().enumerate() {
            logits[t * 5 + cls] = 10.0;
        }
        let line_box = BBox::new(100.0, 20.0, 220.0, 40.0);
        let line = decode_ctc(
            &[1, seq.len(), 5],
            &logits,
            &dict,
            BlankIndex::First,
            line_box,
            1.0,
        )
        .unwrap()
        .expect("should decode a line");
        assert_eq!(line.text, "ab c");
        assert_eq!(line.words.len(), 2);
        assert_eq!(line.words[0].text, "ab");
        assert_eq!(line.words[1].text, "c");
        assert!(line.words[0].bbox.right <= line.words[1].bbox.left + 1e-3);
        assert!(line.confidence > 0.99);
    }

    #[test]
    fn decode_ctc_supports_last_blank_index() {
        // Dict = ["x", "y"], blank at index 2.
        let dict = vec!["x".into(), "y".into()];
        let seq = [0usize, 2, 1];
        let mut probs = vec![0.0f32; 3 * 3];
        for (t, &cls) in seq.iter().enumerate() {
            probs[t * 3 + cls] = 1.0;
        }
        let line = decode_ctc(
            &[3, 1, 3],
            &probs,
            &dict,
            BlankIndex::Last,
            BBox::new(0.0, 0.0, 90.0, 20.0),
            1.0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(line.text, "xy");
        assert!((line.confidence - 1.0).abs() < 1e-5);
    }

    #[test]
    fn dictionary_loader_handles_txt_and_json_formats() {
        let txt = "a\nb\nc\n";
        assert_eq!(
            parse_dictionary(txt, true).unwrap(),
            vec!["a", "b", "c", " "]
        );
        assert_eq!(parse_dictionary(txt, false).unwrap(), vec!["a", "b", "c"]);

        let json_arr = r#"["0", "1", " "]"#;
        assert_eq!(
            parse_dictionary(json_arr, true).unwrap(),
            vec!["0", "1", " "]
        );

        let json_obj = r#"{"charset": "abc"}"#;
        assert_eq!(
            parse_dictionary(json_obj, false).unwrap(),
            vec!["a", "b", "c"]
        );
    }

    #[test]
    fn pipeline_spec_ppocr_v5_validates_and_roundtrips() {
        let spec = OnnxPipelineSpec::ppocr_v5();
        spec.validate().unwrap();
        let json = spec.to_json_pretty().unwrap();
        let back = OnnxPipelineSpec::from_json(&json).unwrap();
        assert_eq!(back, spec);
    }
}
