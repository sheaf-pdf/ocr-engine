//! Local loopback HTTP integration test for `VlmHttpEngine` (runs offline,
//! no external server required).

#![cfg(feature = "vlm-http")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

use ocr_engine::backends::vlm::{VlmConfig, VlmHttpEngine};
use ocr_engine::{InputKind, OcrEngine, PageImage, PixelFormat};

#[test]
fn vlm_http_roundtrip_encodes_png_and_parses_transcript() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept connection");
        let mut req_buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut header_end = None;
        let mut content_len = 0usize;

        loop {
            let n = stream.read(&mut chunk).expect("read request");
            if n == 0 {
                break;
            }
            req_buf.extend_from_slice(&chunk[..n]);
            if header_end.is_none()
                && let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
            {
                header_end = Some(pos + 4);
                let headers = String::from_utf8_lossy(&req_buf[..pos]);
                for line in headers.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            if let Some(start) = header_end
                && req_buf.len() >= start + content_len
            {
                break;
            }
        }

        let start = header_end.expect("HTTP header terminator");
        let headers = String::from_utf8_lossy(&req_buf[..start]);
        assert!(headers.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(
            headers
                .lines()
                .any(|l| l.eq_ignore_ascii_case("authorization: bearer test-token-42")),
            "missing Authorization header in:\n{headers}"
        );

        let body: serde_json::Value =
            serde_json::from_slice(&req_buf[start..start + content_len]).expect("valid JSON body");
        assert_eq!(body["model"], "demo-vl");
        let url = body["messages"][0]["content"][1]["image_url"]["url"]
            .as_str()
            .expect("data URL");
        assert!(url.starts_with("data:image/png;base64,"));

        let resp_body = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "Invoice Number 2026\nTotal Amount Due 42.50"
                }
            }]
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            resp_body.len(),
            resp_body
        );
        stream.write_all(resp.as_bytes()).expect("write response");
    });

    let mut cfg = VlmConfig::new(format!("http://{addr}/v1/chat/completions"), "demo-vl");
    cfg.api_key = Some("test-token-42".into());
    let mut engine = VlmHttpEngine::new(cfg);

    let pixels = vec![255u8; 16 * 8 * 3];
    let img = PageImage::from_pixels(16, 8, PixelFormat::Rgb8, &pixels, InputKind::Rgb).unwrap();
    let page = engine.recognize(img, 300).expect("recognize via loopback");
    assert_eq!(page.width, 16);
    assert_eq!(page.height, 8);
    assert_eq!(page.lines().count(), 2);
    assert_eq!(page.text(), "Invoice Number 2026\nTotal Amount Due 42.50");
    server.join().expect("server thread");
}
