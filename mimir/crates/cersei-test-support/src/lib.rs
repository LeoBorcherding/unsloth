//! Test-only helpers shared by Cersei SDK, the agent runtime, and mimir-cli.
//!
//! This crate is **not** intended for production use. Everything is gated behind
//! the `test-support` cargo feature. Pulling it in without that feature yields
//! an empty crate, so consumers cannot accidentally use these helpers in
//! release builds.
//!
//! The crate provides two things:
//!
//! 1. [`provider::ScriptedProvider`] — a fake `Provider` implementation that
//!    drives the agent through a pre-written script of `ScriptedTurn`s
//!    (text, tool calls, structured plan submissions, stop reasons) and
//!    records every `CompletionRequest` it sees for later assertions.
//! 2. [`context`] — helpers for assembling a test `ToolContext`.

#![cfg(feature = "test-support")]

pub mod context;
pub mod provider;

pub use context::{tool_context, tool_context_with_session};
pub use provider::{
    RecordedRequest, ScriptedProvider, ScriptedTurn, ScriptedTurnBuilder, ScriptedTurnKind,
    ScriptedTurnStop,
};
