//! Direct ONNX Runtime (`ort` `load-dynamic`) multi-stage OCR pipeline runner
//! (`feature = "onnx"`).
//!
//! Runs declarative multi-stage ONNX OCR pipelines directly over `ort` without
//! higher-level wrapper crates:
//!
//! 1. Optional whole-page document orientation classifier (`0°/90°/180°/270°`)
//! 2. DBNet / probability-map text detector
//! 3. Optional per-line orientation classifier (`0°/180°`)
//! 4. Optional script/language router dispatching each crop to a matching
//!    specialized recognizer
//! 5. One or more CTC text recognizers with character-to-word bounding box
//!    projection
//!
//! Works with PaddleOCR PP-OCRv5/v6 manifests out of the box via
//! [`OnnxPipelineSpec::ppocr_v5`], as well as custom Hugging Face multi-stage
//! pipelines described by a JSON [`OnnxPipelineSpec`].

mod ops;
pub mod spec;

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use image::RgbImage;
use image::imageops::{rotate90, rotate180, rotate270};
use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::TensorRef;

pub use spec::{
    BlankIndex, ChannelOrder, ClassifierSpec, DetectorSpec, ImageNorm, OnnxPipelineSpec,
    RecognizerSpec, RouterSpec, TensorLayout,
};

use self::ops::{
    classify_scores, crop_box, decode_ctc, extract_db_boxes, prepare_classifier_input,
    prepare_detector_input, prepare_recognizer_input,
};
use self::spec::load_dictionary;
use crate::engine::{BackendKind, EngineInfo, OcrEngine};
use crate::error::Error;
use crate::manifest::{FileRole, ResolvedModel};
use crate::types::{InputKind, Orientation, Page, PageImage};

/// Load Microsoft's ONNX Runtime shared library and initialize its process-wide
/// environment once per process (shared with the `oar` backend when both
/// features are enabled).
pub fn init_runtime(library_path: &Path) -> Result<(), Error> {
    let _ = crate::backends::ort_runtime::init_environment(library_path, BackendKind::Onnx.id())?;
    Ok(())
}

/// Configuration for [`OnnxEngine`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OnnxOptions {
    /// Intra-op CPU threads per ONNX Runtime session (defaults to `2`).
    pub intra_threads: usize,
    /// Inter-op CPU threads per ONNX Runtime session (defaults to `1`).
    pub inter_threads: usize,
    /// Optional explicit pipeline specification. When `None`,
    /// [`OnnxEngine::from_resolved`] reads a [`FileRole::Config`] file from the
    /// manifest or selects [`OnnxPipelineSpec::ppocr_v5`] for PP-OCRv5/v6
    /// manifests.
    pub pipeline: Option<OnnxPipelineSpec>,
}

impl Default for OnnxOptions {
    fn default() -> Self {
        Self {
            intra_threads: 2,
            inter_threads: 1,
            pipeline: None,
        }
    }
}

struct ClassifierStage {
    session: Session,
    spec: ClassifierSpec,
}

struct RouterStage {
    session: Session,
    spec: RouterSpec,
}

struct RecognizerStage {
    session: Session,
    spec: RecognizerSpec,
    dict: Vec<String>,
}

/// Direct-`ort` multi-stage ONNX OCR engine.
pub struct OnnxEngine {
    detector: Session,
    detector_spec: DetectorSpec,
    doc_orientation: Option<ClassifierStage>,
    textline_orientation: Option<ClassifierStage>,
    router: Option<RouterStage>,
    default_recognizer: RecognizerStage,
    routed_recognizers: BTreeMap<String, RecognizerStage>,
    info: EngineInfo,
}

impl fmt::Debug for OnnxEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnnxEngine")
            .field("info", &self.info)
            .field("has_doc_orientation", &self.doc_orientation.is_some())
            .field(
                "has_textline_orientation",
                &self.textline_orientation.is_some(),
            )
            .field("has_router", &self.router.is_some())
            .field("routed_recognizers", &self.routed_recognizers.len())
            .finish_non_exhaustive()
    }
}

impl OnnxEngine {
    /// Load a multi-stage ONNX pipeline from a [`ResolvedModel`] and ONNX
    /// Runtime shared library path.
    pub fn from_resolved(
        model: &ResolvedModel,
        runtime_lib: &Path,
        options: &OnnxOptions,
    ) -> Result<Self, Error> {
        let spec = match &options.pipeline {
            Some(s) => {
                s.validate()?;
                s.clone()
            }
            None => OnnxPipelineSpec::for_resolved(model)?,
        };
        let env =
            crate::backends::ort_runtime::init_environment(runtime_lib, BackendKind::Onnx.id())?;

        let det_path = resolve_stage_path(
            model,
            spec.detector.model_file.as_deref(),
            &FileRole::Detector,
        )?;
        let detector = build_session(&env, &det_path, options)?;

        let doc_orientation = match &spec.doc_orientation {
            Some(cls_spec) => {
                let path = resolve_optional_stage_path(
                    model,
                    cls_spec.model_file.as_deref(),
                    &FileRole::DocOrientation,
                );
                match path {
                    Some(p) => Some(ClassifierStage {
                        session: build_session(&env, &p, options)?,
                        spec: cls_spec.clone(),
                    }),
                    None => None,
                }
            }
            None => None,
        };

        let textline_orientation = match &spec.textline_orientation {
            Some(cls_spec) => {
                let path = resolve_optional_stage_path(
                    model,
                    cls_spec.model_file.as_deref(),
                    &FileRole::TextlineOrientation,
                );
                match path {
                    Some(p) => Some(ClassifierStage {
                        session: build_session(&env, &p, options)?,
                        spec: cls_spec.clone(),
                    }),
                    None => None,
                }
            }
            None => None,
        };

        let router = match &spec.router {
            Some(r_spec) => {
                let path =
                    resolve_stage_path(model, r_spec.model_file.as_deref(), &FileRole::Router)?;
                Some(RouterStage {
                    session: build_session(&env, &path, options)?,
                    spec: r_spec.clone(),
                })
            }
            None => None,
        };

        let default_rec_path = resolve_stage_path(
            model,
            spec.recognizer.model_file.as_deref(),
            &FileRole::Recognizer,
        )?;
        let default_dict_path =
            resolve_dictionary_path(model, spec.recognizer.dictionary_file.as_deref())?;
        let default_recognizer = RecognizerStage {
            session: build_session(&env, &default_rec_path, options)?,
            dict: load_dictionary(&default_dict_path, spec.recognizer.append_space)?,
            spec: spec.recognizer.clone(),
        };

        let mut routed_recognizers = BTreeMap::new();
        for (route, rec_spec) in &spec.routed_recognizers {
            let Some(model_file) = rec_spec.model_file.as_deref() else {
                return Err(Error::InvalidManifest {
                    detail: format!("routed recognizer `{route}` must specify `model_file`"),
                });
            };
            let Some(dict_file) = rec_spec.dictionary_file.as_deref() else {
                return Err(Error::InvalidManifest {
                    detail: format!("routed recognizer `{route}` must specify `dictionary_file`"),
                });
            };
            let model_path = resolve_named_file(model, model_file)?;
            let dict_path = resolve_named_file(model, dict_file)?;
            routed_recognizers.insert(
                route.clone(),
                RecognizerStage {
                    session: build_session(&env, &model_path, options)?,
                    dict: load_dictionary(&dict_path, rec_spec.append_space)?,
                    spec: rec_spec.clone(),
                },
            );
        }

        Ok(Self {
            detector,
            detector_spec: spec.detector,
            doc_orientation,
            textline_orientation,
            router,
            default_recognizer,
            routed_recognizers,
            info: EngineInfo {
                backend: BackendKind::Onnx,
                name: format!("onnx {}", model.manifest.label),
                model_id: Some(model.manifest.id.clone()),
                languages: model.manifest.languages.clone(),
            },
        })
    }

    /// Load a multi-stage ONNX pipeline directly from a directory `dir` and an
    /// explicit [`OnnxPipelineSpec`] (all stage `model_file` and
    /// `dictionary_file` fields must be populated).
    pub fn from_dir(
        dir: &Path,
        spec: &OnnxPipelineSpec,
        runtime_lib: &Path,
        options: &OnnxOptions,
    ) -> Result<Self, Error> {
        spec.validate()?;
        let env =
            crate::backends::ort_runtime::init_environment(runtime_lib, BackendKind::Onnx.id())?;

        let det_file =
            spec.detector
                .model_file
                .as_deref()
                .ok_or_else(|| Error::InvalidManifest {
                    detail: "detector.model_file is required for OnnxEngine::from_dir".into(),
                })?;
        let detector = build_session(&env, &dir_file(dir, det_file)?, options)?;

        let doc_orientation = match &spec.doc_orientation {
            Some(cls_spec) => match cls_spec.model_file.as_deref() {
                Some(name) if dir.join(name).is_file() => Some(ClassifierStage {
                    session: build_session(&env, &dir.join(name), options)?,
                    spec: cls_spec.clone(),
                }),
                _ => None,
            },
            None => None,
        };

        let textline_orientation = match &spec.textline_orientation {
            Some(cls_spec) => match cls_spec.model_file.as_deref() {
                Some(name) if dir.join(name).is_file() => Some(ClassifierStage {
                    session: build_session(&env, &dir.join(name), options)?,
                    spec: cls_spec.clone(),
                }),
                _ => None,
            },
            None => None,
        };

        let router = match &spec.router {
            Some(r_spec) => {
                let name = r_spec
                    .model_file
                    .as_deref()
                    .ok_or_else(|| Error::InvalidManifest {
                        detail: "router.model_file is required for OnnxEngine::from_dir".into(),
                    })?;
                Some(RouterStage {
                    session: build_session(&env, &dir_file(dir, name)?, options)?,
                    spec: r_spec.clone(),
                })
            }
            None => None,
        };

        let rec_file =
            spec.recognizer
                .model_file
                .as_deref()
                .ok_or_else(|| Error::InvalidManifest {
                    detail: "recognizer.model_file is required for OnnxEngine::from_dir".into(),
                })?;
        let dict_file =
            spec.recognizer
                .dictionary_file
                .as_deref()
                .ok_or_else(|| Error::InvalidManifest {
                    detail: "recognizer.dictionary_file is required for OnnxEngine::from_dir"
                        .into(),
                })?;
        let default_recognizer = RecognizerStage {
            session: build_session(&env, &dir_file(dir, rec_file)?, options)?,
            dict: load_dictionary(&dir_file(dir, dict_file)?, spec.recognizer.append_space)?,
            spec: spec.recognizer.clone(),
        };

        let mut routed_recognizers = BTreeMap::new();
        for (route, rec_spec) in &spec.routed_recognizers {
            let mf = rec_spec
                .model_file
                .as_deref()
                .ok_or_else(|| Error::InvalidManifest {
                    detail: format!("routed recognizer `{route}` requires `model_file`"),
                })?;
            let df = rec_spec
                .dictionary_file
                .as_deref()
                .ok_or_else(|| Error::InvalidManifest {
                    detail: format!("routed recognizer `{route}` requires `dictionary_file`"),
                })?;
            routed_recognizers.insert(
                route.clone(),
                RecognizerStage {
                    session: build_session(&env, &dir_file(dir, mf)?, options)?,
                    dict: load_dictionary(&dir_file(dir, df)?, rec_spec.append_space)?,
                    spec: rec_spec.clone(),
                },
            );
        }

        Ok(Self {
            detector,
            detector_spec: spec.detector.clone(),
            doc_orientation,
            textline_orientation,
            router,
            default_recognizer,
            routed_recognizers,
            info: EngineInfo {
                backend: BackendKind::Onnx,
                name: "onnx pipeline".into(),
                model_id: None,
                languages: Vec::new(),
            },
        })
    }
}

impl OcrEngine for OnnxEngine {
    fn input(&self) -> InputKind {
        InputKind::Rgb
    }

    fn recognize(&mut self, image: PageImage, dpi: u32) -> Result<Page, Error> {
        let PageImage::Rgb(mut rgb) = image else {
            return Err(Error::InputMismatch {
                expected: InputKind::Rgb,
                actual: image.kind(),
            });
        };

        // Stage 0: optional whole-page orientation.
        let mut detected_orientation = None;
        if let Some(doc_ori) = &mut self.doc_orientation
            && let Some(ori) = run_doc_orientation(doc_ori, &rgb)?
        {
            detected_orientation = Some(ori);
            rgb = apply_orientation(rgb, ori);
        }

        let (width, height) = rgb.dimensions();

        // Stage 1: text detection.
        let det_in = prepare_detector_input(&rgb, &self.detector_spec);
        let (det_shape, det_data) = run_tensor_f32(
            &mut self.detector,
            self.detector_spec.input_name.as_deref(),
            self.detector_spec.output_name.as_deref(),
            det_in.shape,
            &det_in.data,
        )?;
        let boxes = extract_db_boxes(
            &det_shape,
            &det_data,
            &self.detector_spec,
            width,
            height,
            det_in.resized_w,
            det_in.resized_h,
        )?;

        // Stages 2-4: crop -> optional line orientation -> optional script route -> CTC recognize.
        let mut lines = Vec::with_capacity(boxes.len());
        for bbox in boxes {
            let Some(mut crop) = crop_box(&rgb, bbox) else {
                continue;
            };

            if let Some(tl_ori) = &mut self.textline_orientation
                && is_upside_down(tl_ori, &crop)?
            {
                crop = rotate180(&crop);
            }

            let route = match &mut self.router {
                Some(router) => run_router(router, &crop)?,
                None => None,
            };

            let rec_stage = route
                .as_deref()
                .and_then(|key| self.routed_recognizers.get_mut(key))
                .unwrap_or(&mut self.default_recognizer);

            let rec_in = prepare_recognizer_input(&crop, &rec_stage.spec);
            let (rec_shape, rec_data) = run_tensor_f32(
                &mut rec_stage.session,
                rec_stage.spec.input_name.as_deref(),
                rec_stage.spec.output_name.as_deref(),
                rec_in.shape,
                &rec_in.data,
            )?;

            if let Some(line) = decode_ctc(
                &rec_shape,
                &rec_data,
                &rec_stage.dict,
                rec_stage.spec.blank_index,
                bbox,
                rec_in.active_width_frac,
            )? {
                lines.push(line);
            }
        }

        let mut page = Page::from_lines(width, height, dpi, &self.info.name, lines);
        // The boxes are of the image as turned in stage 0.
        if let Some(turn) = detected_orientation {
            page.turn_back(turn);
        }
        Ok(page)
    }

    fn describe(&self) -> EngineInfo {
        self.info.clone()
    }
}

fn build_session(
    env: &Environment,
    model_path: &Path,
    options: &OnnxOptions,
) -> Result<Session, Error> {
    let map_cfg = |e: ort::Error<_>| Error::Init {
        backend: BackendKind::Onnx.id(),
        detail: format!("configuring ONNX session for {}: {e}", model_path.display()),
    };
    let builder = Session::builder(env).map_err(|e| Error::Init {
        backend: BackendKind::Onnx.id(),
        detail: format!("configuring ONNX session for {}: {e}", model_path.display()),
    })?;
    let builder = builder
        .with_intra_threads(options.intra_threads.max(1))
        .map_err(map_cfg)?;
    let mut builder = builder
        .with_inter_threads(options.inter_threads.max(1))
        .map_err(map_cfg)?;
    builder
        .commit_from_file(model_path)
        .map_err(|e| Error::Init {
            backend: BackendKind::Onnx.id(),
            detail: format!("loading ONNX model {}: {e}", model_path.display()),
        })
}

fn run_tensor_f32(
    session: &mut Session,
    input_name: Option<&str>,
    output_name: Option<&str>,
    shape: [usize; 4],
    data: &[f32],
) -> Result<(Vec<usize>, Vec<f32>), Error> {
    let tensor = TensorRef::from_array_view((shape, data)).map_err(|e| Error::Recognize {
        backend: BackendKind::Onnx.id(),
        detail: format!("building input tensor {shape:?}: {e}"),
    })?;
    let outputs = match input_name {
        Some(name) => session.run(vec![(name, SessionInputValue::from(tensor))]),
        None => session.run([SessionInputValue::from(tensor)]),
    }
    .map_err(|e| Error::Recognize {
        backend: BackendKind::Onnx.id(),
        detail: format!("ONNX inference failed: {e}"),
    })?;

    let value = match output_name {
        Some(name) => outputs.get(name).ok_or_else(|| Error::Recognize {
            backend: BackendKind::Onnx.id(),
            detail: format!("ONNX output `{name}` not found"),
        })?,
        None => {
            if outputs.len() == 0 {
                return Err(Error::Recognize {
                    backend: BackendKind::Onnx.id(),
                    detail: "ONNX session returned zero outputs".into(),
                });
            }
            &outputs[0]
        }
    };

    let (out_shape, out_slice) =
        value
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Recognize {
                backend: BackendKind::Onnx.id(),
                detail: format!("extracting f32 output tensor: {e}"),
            })?;
    let dims: Result<Vec<usize>, _> = out_shape.iter().map(|&d| usize::try_from(d)).collect();
    let dims = dims.map_err(|_| Error::Recognize {
        backend: BackendKind::Onnx.id(),
        detail: format!("negative dimension in ONNX output shape {out_shape:?}"),
    })?;
    Ok((dims, out_slice.to_vec()))
}

fn run_doc_orientation(
    stage: &mut ClassifierStage,
    img: &RgbImage,
) -> Result<Option<Orientation>, Error> {
    let (shape, data) =
        prepare_classifier_input(img, stage.spec.width, stage.spec.height, &stage.spec.norm);
    let (_, scores) = run_tensor_f32(
        &mut stage.session,
        stage.spec.input_name.as_deref(),
        stage.spec.output_name.as_deref(),
        shape,
        &data,
    )?;
    let Some((idx, conf)) = classify_scores(&scores) else {
        return Ok(None);
    };
    if conf < stage.spec.min_confidence {
        return Ok(None);
    }
    let Some(label) = stage.spec.labels.get(idx) else {
        return Ok(None);
    };
    let Ok(deg) = label.trim().parse::<u16>() else {
        return Ok(None);
    };
    // Classifiers report the current clockwise rotation of the image; the
    // correction needed to stand it upright is `(4 - deg/90) % 4` turns.
    let turns = (4 - ((deg / 90) % 4)) % 4;
    Ok(Some(Orientation::from_quarter_turns(turns as u8)))
}

fn is_upside_down(stage: &mut ClassifierStage, crop: &RgbImage) -> Result<bool, Error> {
    let (shape, data) =
        prepare_classifier_input(crop, stage.spec.width, stage.spec.height, &stage.spec.norm);
    let (_, scores) = run_tensor_f32(
        &mut stage.session,
        stage.spec.input_name.as_deref(),
        stage.spec.output_name.as_deref(),
        shape,
        &data,
    )?;
    let Some((idx, conf)) = classify_scores(&scores) else {
        return Ok(false);
    };
    if conf < stage.spec.min_confidence {
        return Ok(false);
    }
    Ok(stage
        .spec
        .labels
        .get(idx)
        .is_some_and(|l| l.trim() == "180"))
}

fn run_router(stage: &mut RouterStage, crop: &RgbImage) -> Result<Option<String>, Error> {
    let (shape, data) =
        prepare_classifier_input(crop, stage.spec.width, stage.spec.height, &stage.spec.norm);
    let (_, scores) = run_tensor_f32(
        &mut stage.session,
        stage.spec.input_name.as_deref(),
        stage.spec.output_name.as_deref(),
        shape,
        &data,
    )?;
    let Some((idx, _)) = classify_scores(&scores) else {
        return Ok(None);
    };
    Ok(stage.spec.routes.get(idx).cloned())
}

fn apply_orientation(img: RgbImage, orientation: Orientation) -> RgbImage {
    match orientation {
        Orientation::Deg0 => img,
        Orientation::Deg90 => rotate90(&img),
        Orientation::Deg180 => rotate180(&img),
        Orientation::Deg270 => rotate270(&img),
    }
}

fn resolve_named_file(model: &ResolvedModel, filename: &str) -> Result<PathBuf, Error> {
    if let Some(p) = model.files.get(filename) {
        return Ok(p.clone());
    }
    let fallback = model.root.join(filename);
    if fallback.is_file() {
        return Ok(fallback);
    }
    Err(Error::MissingData {
        what: format!("model `{}` file `{filename}`", model.manifest.id),
        searched: vec![model.root.clone()],
    })
}

fn resolve_stage_path(
    model: &ResolvedModel,
    explicit_name: Option<&str>,
    role: &FileRole,
) -> Result<PathBuf, Error> {
    if let Some(name) = explicit_name {
        return resolve_named_file(model, name);
    }
    Ok(model.required_file(role)?.to_path_buf())
}

fn resolve_optional_stage_path(
    model: &ResolvedModel,
    explicit_name: Option<&str>,
    role: &FileRole,
) -> Option<PathBuf> {
    if let Some(name) = explicit_name {
        return resolve_named_file(model, name).ok();
    }
    model.file_for(role).map(Path::to_path_buf)
}

fn resolve_dictionary_path(
    model: &ResolvedModel,
    explicit_name: Option<&str>,
) -> Result<PathBuf, Error> {
    if let Some(name) = explicit_name {
        return resolve_named_file(model, name);
    }
    if let Some(p) = model.file_for(&FileRole::Dictionary) {
        return Ok(p.to_path_buf());
    }
    if let Some(p) = model.file_for(&FileRole::Charset) {
        return Ok(p.to_path_buf());
    }
    Err(Error::MissingData {
        what: format!("model `{}` dictionary or charset file", model.manifest.id),
        searched: vec![model.root.clone()],
    })
}

fn dir_file(dir: &Path, filename: &str) -> Result<PathBuf, Error> {
    let path = dir.join(filename);
    if !path.is_file() {
        return Err(Error::MissingData {
            what: format!("ONNX pipeline file `{filename}`"),
            searched: vec![dir.to_path_buf()],
        });
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{
        FileRole, LicenseInfo, ModelFile, ModelManifest, ModelSource, PipelineKind, presets,
    };

    #[test]
    fn multi_stage_routed_pipeline_spec_roundtrips_and_validates() {
        let mut routed = BTreeMap::new();
        routed.insert(
            "latin".into(),
            RecognizerSpec {
                model_file: Some("rec_latin.onnx".into()),
                dictionary_file: Some("latin_charset.json".into()),
                height: 32,
                max_width: 512,
                ..RecognizerSpec::default()
            },
        );
        routed.insert(
            "cjk".into(),
            RecognizerSpec {
                model_file: Some("rec_cjk.onnx".into()),
                dictionary_file: Some("cjk_dict.txt".into()),
                height: 48,
                max_width: 640,
                ..RecognizerSpec::default()
            },
        );
        let spec = OnnxPipelineSpec {
            detector: DetectorSpec {
                model_file: Some("det.onnx".into()),
                ..DetectorSpec::default()
            },
            doc_orientation: None,
            textline_orientation: None,
            router: Some(RouterSpec {
                model_file: Some("router.onnx".into()),
                input_name: None,
                output_name: None,
                width: 128,
                height: 32,
                norm: ImageNorm::centered_rgb(),
                routes: vec!["latin".into(), "cjk".into()],
            }),
            recognizer: RecognizerSpec {
                model_file: Some("rec_latin.onnx".into()),
                dictionary_file: Some("latin_charset.json".into()),
                ..RecognizerSpec::default()
            },
            routed_recognizers: routed,
        };
        spec.validate().unwrap();
        let json = spec.to_json_pretty().unwrap();
        assert_eq!(OnnxPipelineSpec::from_json(&json).unwrap(), spec);
    }

    #[test]
    fn spec_rejects_path_traversal_and_invalid_norm() {
        let mut bad = OnnxPipelineSpec::ppocr_v5();
        bad.detector.model_file = Some("../escape.onnx".into());
        assert!(matches!(bad.validate(), Err(Error::InvalidManifest { .. })));

        let mut bad_std = OnnxPipelineSpec::ppocr_v5();
        bad_std.recognizer.norm.std = [0.5, 0.0, 0.5];
        assert!(matches!(
            bad_std.validate(),
            Err(Error::InvalidManifest { .. })
        ));
    }

    #[test]
    fn for_resolved_loads_config_file_or_ppocr_default() {
        // PP-OCRv5 manifest falls back to ppocr_v5() without a Config file.
        let ppocr = ResolvedModel {
            manifest: presets::ppocr_v5_mobile_en(),
            root: PathBuf::from("/tmp"),
            files: BTreeMap::new(),
        };
        assert_eq!(
            OnnxPipelineSpec::for_resolved(&ppocr).unwrap(),
            OnnxPipelineSpec::ppocr_v5()
        );

        // OnnxMultiStage manifest with Config JSON loads custom spec.
        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join("pipeline.json");
        let custom = OnnxPipelineSpec::ppocr_v5();
        std::fs::write(&cfg_path, custom.to_json_pretty().unwrap()).unwrap();

        let manifest = ModelManifest {
            id: "custom-onnx".into(),
            label: "Custom ONNX".into(),
            version: "1".into(),
            pipeline: PipelineKind::OnnxMultiStage,
            languages: vec!["multi".into()],
            source: ModelSource::Local {
                dir: dir.path().to_path_buf(),
            },
            license: LicenseInfo::permissive("Apache-2.0"),
            files: vec![ModelFile {
                role: FileRole::Config,
                name: "pipeline.json".into(),
                remote_path: None,
                sha256: None,
                size_bytes: None,
                optional: false,
            }],
        };
        let mut files = BTreeMap::new();
        files.insert("pipeline.json".into(), cfg_path);
        let resolved = ResolvedModel {
            manifest,
            root: dir.path().to_path_buf(),
            files,
        };
        assert_eq!(OnnxPipelineSpec::for_resolved(&resolved).unwrap(), custom);
    }

    #[test]
    fn init_runtime_fails_cleanly_on_missing_library() {
        let err = init_runtime(Path::new("/nonexistent/libonnxruntime.so")).unwrap_err();
        assert!(matches!(
            err,
            Error::Init {
                backend: "onnx",
                ..
            }
        ));
    }
}
