# ocr-engine development tasks

default:
    @just --list

fmt:
    cargo fmt --all -- --check

clippy:
    cargo clippy --all-targets -- -D warnings
    cargo clippy --features fetch --all-targets -- -D warnings
    cargo clippy --features vlm-http --all-targets -- -D warnings
    cargo clippy --features fetch,vlm-http --all-targets -- -D warnings

test:
    cargo test
    cargo test --features fetch
    cargo test --features vlm-http
    cargo test --features fetch,vlm-http

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features fetch,vlm-http

package:
    cargo publish --dry-run --allow-dirty

ci: fmt clippy test doc
