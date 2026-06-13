//! Test-only helpers shared by Cersei SDK, the agent runtime, and mimir-cli.
//!
//! This crate is **not** intended for production use. Everything is gated behind
//! the `test-support` cargo feature. Pulling it in without that feature yields
//! an empty crate, so consumers cannot accidentally use these helpers in
//! release builds.
//!
//! The crate provides three things:
//!
//! 1. [`provider::ScriptedProvider`] — a fake `Provider` implementation that
//!    drives the agent through a pre-written script of `ScriptedTurn`s
//!    (text, tool calls, structured plan submissions, stop reasons) and
//!    records every `CompletionRequest` it sees for later assertions.
//! 2. [`tools`] — fake `Tool` implementations covering every
//!    `PermissionLevel` / `ToolUseScope` combination used by the plan-mode
//!    contract, plus helpers for assembling a `ToolContext`.
//! 3. [`agent::build_plan_agent`] — a one-line builder that wires up
//!    `SubmitPlanTool`, sets `SessionMode::Plan`, and returns an
//!    `Agent` ready to drive against a `ScriptedProvider`.
//!
//! See the `README` of each submodule for examples.

#![cfg(feature = "test-support")]

pub mod agent;
pub mod context;
pub mod provider;
pub mod tools;

pub use agent::build_plan_agent;
pub use context::{tool_context, tool_context_with_session};
pub use provider::{
    RecordedRequest, ScriptedProvider, ScriptedTurn, ScriptedTurnBuilder, ScriptedTurnKind,
    ScriptedTurnStop,
};
pub use tools::{
    FakeBashTool, FakeEnterPlanModeTool, FakeExitPlanModeTool, FakePlanOnlyTool, FakeReadTool,
    FakeTodoWriteTool, FakeUnavailableTool, FakeWriteTool, RecordedToolCall,
};
