//! Invocation-bound progress and output updates for tool callbacks.

use crate::{CallContext, raw::tool_invocation};

/// Reports transient progress for the current host-assigned tool call.
///
/// # Errors
/// Returns an error if the context is invalid or not an admitted tool execution,
/// the call is cancelled or its deadline has expired, or `text` exceeds 16 KiB.
pub fn progress(context: &CallContext, text: impl Into<String>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Progress(text.into()))
}

/// Reports a stdout byte chunk for the current host-assigned tool call.
///
/// # Errors
/// Returns an error if the context is invalid or not an admitted tool execution,
/// the call is cancelled or its deadline has expired, or `bytes` exceeds 64 KiB.
pub fn stdout(context: &CallContext, bytes: impl Into<Vec<u8>>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Stdout(bytes.into()))
}

/// Reports a stderr byte chunk for the current host-assigned tool call.
///
/// # Errors
/// Returns an error if the context is invalid or not an admitted tool execution,
/// the call is cancelled or its deadline has expired, or `bytes` exceeds 64 KiB.
pub fn stderr(context: &CallContext, bytes: impl Into<Vec<u8>>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Stderr(bytes.into()))
}
