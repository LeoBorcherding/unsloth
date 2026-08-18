use cersei_tools::{Tool, ToolContext};

use crate::plan_worker::PlanWorker;

use crate::turn_mode::tool_policy::ModelRequestKind;
use crate::turn_mode::{SelectedMode, tool_policy as turn_tool_policy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolInvocationOrigin {
    Model,
    User,
}

pub(super) fn availability_denial(
    selection: SelectedMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    request_kind: ModelRequestKind,

    ctx: &ToolContext,
) -> Option<String> {
    match origin {
        ToolInvocationOrigin::Model => {
            let has_existing_plan = ctx.tool_runtime.plan_file().is_some();
            if turn_tool_policy::model_tool_invocation_allowed(
                &selection,
                tool,
                has_existing_plan,
                request_kind,
                ctx.extensions.get::<cersei_types::GoalTask>().is_some(),
            ) {
                None
            } else if !tool.is_available() {
                Some(format!("Tool '{}' is unavailable", tool.name()))
            } else {
                Some(format!(
                    "Tool '{}' is not visible in {} mode",
                    tool.name(),
                    selection.session_mode().as_str()
                ))
            }
        }
        ToolInvocationOrigin::User => {
            if tool.is_available() {
                None
            } else {
                Some(format!("Tool '{}' is unavailable", tool.name()))
            }
        }
    }
}

pub(super) fn model_plan_mode_denial(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool: &dyn Tool,
    tool_input: &serde_json::Value,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model {
        return None;
    }
    PlanWorker::model_tool_denial(ctx, tool, tool_input)
}
pub(super) fn model_execution_denial(
    selection: SelectedMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool_input: &serde_json::Value,
    request_kind: ModelRequestKind,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model {
        return None;
    }

    let has_existing_plan = ctx.tool_runtime.plan_file().is_some();
    if !turn_tool_policy::model_tool_invocation_allowed(
        &selection,
        tool,
        has_existing_plan,
        request_kind,
        ctx.extensions.get::<cersei_types::GoalTask>().is_some(),
    ) {
        return Some(format!(
            "Tool '{}' is not visible in {} mode",
            tool.name(),
            selection.session_mode().as_str()
        ));
    }

    PlanWorker::model_tool_denial(ctx, tool, tool_input)
}

pub(super) fn model_plan_mode_input_error(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model
        || ctx.session_mode != cersei_types::SessionMode::Plan
        || tool_name != cersei_tools::tool_names::EDIT_FILE
        || ctx.tool_runtime.plan_file().is_none()
    {
        return None;
    }

    cersei_tools::anchor_edit::input_error(tool_input)
}
