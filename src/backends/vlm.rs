//! OpenAI-compatible vision HTTP backend (`feature = "vlm-http"`).
//!
//! Enables running rapidly evolving vision-language OCR models served locally
//! (Ollama, `llama.cpp` server, vLLM, LM Studio) or remotely without waiting
//! for model-specific ONNX pre/post-processing drivers.

use std::fmt;
use std::io::Cursor;
use std::time::Duration;

use base64::Engine as _;
use image::ImageFormat;
use serde::{Deserialize, Serialize};

use crate::engine::{BackendKind, EngineInfo, OcrEngine};
use crate::error::Error;
use crate::types::{BBox, Block, BlockKind, InputKind, Line, Page, PageImage, Word};

/// Default prompt instructing a VLM-OCR endpoint to return line text.
pub const DEFAULT_PROMPT: &str =
    "Transcribe all visible text in reading order, one line per line. Output only the text.";

/// Configuration for [`VlmHttpEngine`].
///
/// `Debug` redacts [`Self::api_key`].
#[derive(Clone)]
#[non_exhaustive]
pub struct VlmConfig {
    /// Chat completions endpoint URL (e.g.,
    /// `"http://127.0.0.1:11434/v1/chat/completions"`).
    pub endpoint_url: String,
    /// Model name sent in the request payload.
    pub model: String,
    /// Optional bearer token (redacted in `Debug`).
    pub api_key: Option<String>,
    /// System/user prompt guiding extraction.
    pub prompt: String,
    /// HTTP request timeout.
    pub timeout: Duration,
}

impl VlmConfig {
    /// Construct a new endpoint configuration targeting `endpoint_url` and
    /// `model`.
    #[must_use]
    pub fn new(endpoint_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            model: model.into(),
            api_key: None,
            prompt: DEFAULT_PROMPT.into(),
            timeout: Duration::from_secs(120),
        }
    }
}

impl fmt::Debug for VlmConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VlmConfig")
            .field("endpoint_url", &self.endpoint_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Vision-language OCR engine calling an OpenAI-compatible `/v1/chat/completions`
/// endpoint.
pub struct VlmHttpEngine {
    config: VlmConfig,
    agent: ureq::Agent,
    info: EngineInfo,
}

impl fmt::Debug for VlmHttpEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VlmHttpEngine")
            .field("config", &self.config)
            .field("info", &self.info)
            .finish()
    }
}

impl VlmHttpEngine {
    /// Build a new VLM HTTP engine from `config`.
    #[must_use]
    pub fn new(config: VlmConfig) -> Self {
        let agent_cfg = ureq::Agent::config_builder()
            .timeout_global(Some(config.timeout))
            .user_agent(concat!("ocr-engine/", env!("CARGO_PKG_VERSION")))
            .build();
        let info = EngineInfo {
            backend: BackendKind::VlmHttp,
            name: format!("vlm-http {}", config.model),
            model_id: Some(config.model.clone()),
            languages: vec!["multi".into()],
        };
        Self {
            config,
            agent: agent_cfg.into(),
            info,
        }
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    messages: [Message<'a>; 1],
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'static str,
    content: [ContentPart<'a>; 2],
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentPart<'a> {
    Text { text: &'a str },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Serialize)]
struct ImageUrl {
    url: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
}

#[derive(Deserialize)]
struct ResponseMessage {
    content: Option<String>,
}

impl OcrEngine for VlmHttpEngine {
    fn input(&self) -> InputKind {
        InputKind::Rgb
    }

    fn recognize(&mut self, image: PageImage, dpi: u32) -> Result<Page, Error> {
        let PageImage::Rgb(rgb) = image else {
            return Err(Error::InputMismatch {
                expected: InputKind::Rgb,
                actual: image.kind(),
            });
        };
        let (width, height) = rgb.dimensions();
        let mut png_bytes = Vec::new();
        rgb.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .map_err(|e| Error::Recognize {
                backend: BackendKind::VlmHttp.id(),
                detail: format!("PNG encoding failed: {e}"),
            })?;
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png_bytes)
        );

        let payload = ChatRequest {
            model: &self.config.model,
            temperature: 0.0,
            messages: [Message {
                role: "user",
                content: [
                    ContentPart::Text {
                        text: &self.config.prompt,
                    },
                    ContentPart::ImageUrl {
                        image_url: ImageUrl { url: data_url },
                    },
                ],
            }],
        };

        let mut req = self.agent.post(&self.config.endpoint_url);
        if let Some(key) = &self.config.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }

        let body_bytes = serde_json::to_vec(&payload).map_err(|e| Error::Recognize {
            backend: BackendKind::VlmHttp.id(),
            detail: e.to_string(),
        })?;
        let mut resp = req
            .header("Content-Type", "application/json")
            .send(body_bytes.as_slice())
            .map_err(|e| Error::Fetch {
                uri: self.config.endpoint_url.clone(),
                detail: e.to_string(),
            })?;
        let resp_text = resp.body_mut().read_to_string().map_err(|e| Error::Fetch {
            uri: self.config.endpoint_url.clone(),
            detail: e.to_string(),
        })?;
        let parsed: ChatResponse =
            serde_json::from_str(&resp_text).map_err(|e| Error::Recognize {
                backend: BackendKind::VlmHttp.id(),
                detail: format!("invalid JSON response: {e}"),
            })?;

        let raw_text = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default();

        Ok(page_from_transcript(
            width,
            height,
            dpi,
            &self.info.name,
            &raw_text,
        ))
    }

    fn describe(&self) -> EngineInfo {
        self.info.clone()
    }
}

fn page_from_transcript(width: u32, height: u32, dpi: u32, engine: &str, transcript: &str) -> Page {
    let full_box = BBox::new(0.0, 0.0, width as f32, height as f32);
    let lines: Vec<Line> = transcript
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|line_text| {
            let words = line_text
                .split_whitespace()
                .map(|w| Word {
                    text: w.to_string(),
                    bbox: full_box,
                    confidence: 1.0,
                })
                .collect();
            Line {
                text: line_text.to_string(),
                bbox: full_box,
                confidence: 1.0,
                words,
            }
        })
        .collect();

    let blocks = if lines.is_empty() {
        Vec::new()
    } else {
        vec![Block {
            kind: BlockKind::Text,
            bbox: full_box,
            lines,
            confidence: 1.0,
        }]
    };

    Page {
        width,
        height,
        dpi,
        orientation: None,
        located: false,
        blocks,
        tables: Vec::new(),
        engine: engine.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_api_key() {
        let mut cfg = VlmConfig::new("http://127.0.0.1:11434/v1/chat/completions", "qwen-vl");
        cfg.api_key = Some("sk-secret-key-9999".into());
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-secret"));
        assert!(dbg.contains("<redacted>"));
    }

    #[test]
    fn transcript_populates_lines_and_words() {
        let page = page_from_transcript(800, 600, 300, "vlm-http test", "Hello world\n\nLine 2");
        assert_eq!(page.lines().count(), 2);
        assert_eq!(page.words().count(), 4);
        assert_eq!(page.text(), "Hello world\nLine 2");
        assert!(!page.located);
    }
}
