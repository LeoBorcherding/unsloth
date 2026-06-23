//! Test-only helpers shared by Cersei runtime crates and mimir-cli.
//!
//! This crate is **not** intended for production use. Everything is gated behind
//! the `test-support` cargo feature. Pulling it in without that feature yields
//! an empty crate, so consumers cannot accidentally use these helpers in
//! release builds.
//!
//! The crate provides helpers for assembling a test `ToolContext`.

#![cfg(feature = "test-support")]

pub mod context;

pub use context::{tool_context, tool_context_with_session};
