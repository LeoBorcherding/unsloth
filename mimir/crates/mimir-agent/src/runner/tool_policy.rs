use mimir_tools::{Tool, ToolContext, ToolResult, ToolRetryPolicy};

use crate::plan_worker::PlanWorker;
use crate::turn_mode::{SelectedMode, tool_policy as turn_tool_policy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolInvocationOrigin {
    Model,
    User,

    Plugin,
}

/// Refuses a call the current policy or the tool's availability forbids.
pub(super) fn availability_denial(
    selection: SelectedMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
) -> Option<ToolResult> {
    if !tool.is_available() {
        return Some(unavailable(tool, ""));
    }
    match origin {
        ToolInvocationOrigin::Model | ToolInvocationOrigin::Plugin => {
            let has_existing_plan = ctx.tool_runtime.plan_file().is_some();
            (!turn_tool_policy::model_tool_invocation_allowed(
                &selection,
                tool,
                has_existing_plan,
                ctx.extensions.get::<mimir_types::GoalContext>().is_some(),
            ))
            .then(|| {
                ToolResult::error(format!(
                    "Tool '{}' is not visible in {} mode",
                    tool.name(),
                    selection.session_mode().as_str()
                ))
                .with_retry_policy(ToolRetryPolicy::PolicyDenied)
            })
        }
        ToolInvocationOrigin::User => None,
    }
}

/// A down provider is a temporary outage; any other unavailability, such as
/// an unsupported environment, is a policy denial.
fn unavailable(tool: &dyn Tool, prefix: &str) -> ToolResult {
    let name = tool.name();
    match tool.outage() {
        Some(outage) => {
            ToolResult::error(format!("{prefix}Tool '{name}' is unavailable: {outage}"))
                .with_retry_policy(ToolRetryPolicy::Unavailable)
        }
        None => ToolResult::error(format!("{prefix}Tool '{name}' is unavailable"))
            .with_retry_policy(ToolRetryPolicy::PolicyDenied),
    }
}

pub(super) fn model_plan_mode_denial(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool: &dyn Tool,
    tool_input: &serde_json::Value,
) -> Option<String> {
    if origin == ToolInvocationOrigin::User {
        return None;
    }
    PlanWorker::model_tool_denial(ctx, tool, tool_input)
}

/// Rechecks a call immediately before execution, after approval.
pub(super) fn model_execution_denial(
    selection: SelectedMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool_input: &serde_json::Value,
) -> Option<ToolResult> {
    const DENIED: &str = "Permission denied: ";
    if !tool.is_available() {
        return Some(unavailable(tool, DENIED));
    }
    if origin == ToolInvocationOrigin::User {
        return None;
    }

    let has_existing_plan = ctx.tool_runtime.plan_file().is_some();
    let reason = if turn_tool_policy::model_tool_invocation_allowed(
        &selection,
        tool,
        has_existing_plan,
        ctx.extensions.get::<mimir_types::GoalContext>().is_some(),
    ) {
        PlanWorker::model_tool_denial(ctx, tool, tool_input)?
    } else {
        format!(
            "Tool '{}' is not visible in {} mode",
            tool.name(),
            selection.session_mode().as_str()
        )
    };
    Some(
        ToolResult::error(format!("{DENIED}{reason}"))
            .with_retry_policy(ToolRetryPolicy::PolicyDenied),
    )
}

pub(super) fn model_plan_mode_input_error(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> Option<String> {
    if origin == ToolInvocationOrigin::User
        || ctx.session_mode != mimir_types::SessionMode::Plan
        || tool_name != mimir_tools::tool_names::EDIT_FILE
        || ctx.tool_runtime.plan_file().is_none()
    {
        return None;
    }

    mimir_tools::anchor_edit::input_error(tool_input)
}
