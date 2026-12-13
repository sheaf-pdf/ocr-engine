# ocr-engine development tasks

default:
    @just --list

fmt:
    cargo fmt --all -- --check

clippy:
    cargo clippy --all-targets -- -D warnings
    cargo clippy --features cleanup --all-targets -- -D warnings
    cargo clippy --features fetch --all-targets -- -D warnings
    cargo clippy --features ocrs --all-targets -- -D warnings
    cargo clippy --features onnx --all-targets -- -D warnings
    cargo clippy --features vlm-http --all-targets -- -D warnings
    cargo clippy --features cleanup,fetch,ocrs,onnx,vlm-http --all-targets -- -D warnings

test:
    cargo test
    cargo test --features cleanup
    cargo test --features fetch
    cargo test --features ocrs
    cargo test --features onnx
    cargo test --features vlm-http
    cargo test --features cleanup,fetch,ocrs,onnx,vlm-http

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features cleanup,fetch,ocrs,onnx,vlm-http

package:
    cargo publish --dry-run --allow-dirty

test-live:
    cargo test --release --features fetch,ocrs,onnx,oar --test live_models -- --ignored --nocapture

ci: fmt clippy test doc
