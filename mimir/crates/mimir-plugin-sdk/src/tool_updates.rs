//! Invocation-bound progress, output and row style updates for tool callbacks.

use crate::{CallContext, raw::tool_invocation};

pub use crate::raw::presentation::{ToolRowGroup, ToolRowStyle};

/// Reports transient progress for the current host-assigned tool call.
///
/// # Errors
/// Returns an error if the context is invalid or not an admitted tool execution,
/// the call is cancelled or its deadline has expired.
pub fn progress(context: &CallContext, text: impl Into<String>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Progress(text.into()))
}

/// Reports a stdout byte chunk for the current host-assigned tool call.
///
/// # Errors
/// Returns an error if the context is invalid or not an admitted tool execution,
/// the call is cancelled or its deadline has expired.
pub fn stdout(context: &CallContext, bytes: impl Into<Vec<u8>>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Stdout(bytes.into()))
}

/// Reports a stderr byte chunk for the current host-assigned tool call.
///
/// # Errors
/// Returns an error if the context is invalid or not an admitted tool execution,
/// the call is cancelled or its deadline has expired.
pub fn stderr(context: &CallContext, bytes: impl Into<Vec<u8>>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Stderr(bytes.into()))
}

/// Sets how the current host-assigned tool call reads in the transcript: a
/// running title, whether it is quiet (shown only with details expanded unless
/// it fails), and the row group it joins. The latest style persists with the call.
///
/// # Errors
/// Returns an error if a text is blank, multi-line or over its limit, the
/// context is invalid or not an admitted tool execution, the call is cancelled
/// or its deadline has expired.
pub fn style_row(context: &CallContext, style: &ToolRowStyle) -> Result<(), String> {
    tool_invocation::style_row(context, style)
}
