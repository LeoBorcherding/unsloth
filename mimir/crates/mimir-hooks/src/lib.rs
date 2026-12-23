//! Configured command-process transport for Agent Interception and Session Observation.
//!
//! Runtime mutation authority is owned by `mimir-agent`; this crate only
//! preserves the configured JSON/process protocol and its fail-open behavior.

mod command;

pub use command::*;
