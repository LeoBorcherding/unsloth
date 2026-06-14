use std::{path::Path, time::Duration};

use cersei_tools::{ToolDisplayKind, ToolResult, ToolRetryPolicy};
use cersei_types::{Message, PlanProposal, ToolResultContent};
use tokio::sync::mpsc;

use crate::{Agent, SessionMode, ToolCallRecord, events::SessionEvent};

use super::{
    emit_agent_event, tool_invocation::ToolExecutionResult, tool_output, tools::ToolExecutionState,
};

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

pub(super) async fn record_tool_results(
    agent: &Agent,
    state: &mut ToolExecutionState,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_calls: &mut Vec<ToolCallRecord>,
    results: Vec<ToolExecutionResult>,
) {
    let mut result_blocks = Vec::new();
    for (tool_id, tool_name, tool_input, mut result, duration) in results {
        apply_read_before_edit_guard(state, &tool_name, &tool_input, &mut result);
        annotate_tool_error_counts(state, &tool_name, &tool_input, &mut result);
        let capped =
            tool_output::cap_tool_result(agent, &tool_id, &tool_name, &tool_input, &result);
        if let Some(compaction) = capped.compaction.clone() {
            emit_agent_event(
                agent,
                event_tx,
                SessionEvent::ToolResultCompacted(compaction),
            )
            .await;
        }
        let content = capped.content;
        let details = result.details();
        emit_tool_end(
            agent, event_tx, state, &tool_name, &tool_id, &content, &details, &result, duration,
        )
        .await;

        tool_calls.push(ToolCallRecord {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            result: content.clone(),
            is_error: result.is_error,
            details: details.clone(),
            presentation: result.presentation_or(ToolDisplayKind::Generic),
            duration,
        });
        result_blocks.push(Message::tool_result_with_details(
            tool_id,
            tool_name,
            ToolResultContent::Text(content),
            result.is_error,
            details,
        ));
    }

    agent.conversation.messages.lock().extend(result_blocks);
}

pub(super) fn apply_read_before_edit_guard(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    if result.is_error {
        return;
    }

    if tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::READ) {
        if let Some(path) = tool_input
            .get("file_path")
            .and_then(serde_json::Value::as_str)
        {
            state
                .files_read
                .insert(tool_path_key(path, &state.tool_ctx.working_dir));
        }
        return;
    }

    if !tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT) {
        return;
    }

    let Some(path) = tool_input
        .get("file_path")
        .and_then(serde_json::Value::as_str)
    else {
        return;
    };
    let path_key = tool_path_key(path, &state.tool_ctx.working_dir);
    if state.files_read.contains(&path_key) {
        return;
    }

    let resolved_path = cersei_tools::permissions::resolve_path(path, &state.tool_ctx.working_dir);
    let file_exists = resolved_path.exists();
    if file_exists {
        *result = ToolResult::error(format!(
            "You must Read '{path}' before editing it. Read the file first to understand its current contents."
        ));
    }
}

pub(super) fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    let key = tool_error_count_key(tool_name, tool_input, &state.tool_ctx.working_dir);
    if !result.is_error {
        state.tool_error_counts.remove(&key);
        return;
    }

    match result.retry_policy {
        ToolRetryPolicy::Retryable => {
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            let remaining = MAX_TOOL_ERRORS_PER_TOOL.saturating_sub(*count);
            result.content = format!(
                "{}\n\n[Tool '{}' failed {} time(s). {} attempts remaining. Analyze the error and try a different approach.]",
                result.content, tool_name, count, remaining
            );
        }
        ToolRetryPolicy::ContractRejected => {
            state.tool_error_counts.remove(&key);
            result.content = format!(
                "{}\n\n[Tool '{}' rejected the arguments. Change the input; do not retry the same call.]",
                result.content, tool_name
            );
        }
        ToolRetryPolicy::PolicyDenied => {
            state.tool_error_counts.remove(&key);
            result.content = format!(
                "{}\n\n[Tool '{}' is unavailable in the current mode or policy. Use a visible allowed tool instead.]",
                result.content, tool_name
            );
        }
    }
}

fn tool_error_count_key(
    tool_name: &str,
    tool_input: &serde_json::Value,
    working_dir: &Path,
) -> String {
    if let Some(path) = tool_input
        .get("file_path")
        .or_else(|| tool_input.get("path"))
        .and_then(serde_json::Value::as_str)
    {
        return format!("{tool_name}:path:{}", tool_path_key(path, working_dir));
    }

    let input = serde_json::to_string(tool_input).unwrap_or_else(|_| tool_input.to_string());
    format!("{tool_name}:input:{input}")
}

fn tool_path_key(path: &str, working_dir: &Path) -> String {
    let resolved = cersei_tools::permissions::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}

#[expect(
    clippy::too_many_arguments,
    reason = "event emission keeps the tool execution fields explicit at the call site"
)]
async fn emit_tool_end(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result_content: &str,
    details: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) {
    let event = SessionEvent::ToolFinished {
        name: tool_name.to_string(),
        id: tool_id.to_string(),
        result: result_content.to_string(),
        is_error: result.is_error,
        details: details.clone(),
        presentation: result.presentation_or(ToolDisplayKind::Generic),
        duration,
    };
    emit_agent_event(agent, event_tx, event).await;

    if let Some(event) = plan_event_after_tool_end(agent, state, tool_name, tool_id, result) {
        emit_agent_event(agent, event_tx, event).await;
    }
}

pub(super) fn plan_event_after_tool_end(
    agent: &Agent,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
) -> Option<SessionEvent> {
    if tool_name != cersei_tools::tool_names::SUBMIT_PLAN
        || result.is_error
        || agent.mode() != SessionMode::Plan
    {
        return None;
    }

    let plan = result.plan_submission()?.clone().normalized();
    if !plan.is_reviewable() {
        return None;
    }
    let id = tool_id.to_string();
    let session_id = state.tool_ctx.session_id.clone();
    let event = if state.plan_submitted {
        SessionEvent::PlanUpdated {
            id,
            session_id,
            plan,
        }
    } else {
        state.plan_submitted = true;
        SessionEvent::PlanSubmitted {
            id,
            session_id,
            plan,
        }
    };
    Some(event)
}

fn plan_from_tool_details(details: &serde_json::Value) -> Option<PlanProposal> {
    let plan = serde_json::from_value::<PlanProposal>(details.get("plan")?.clone())
        .ok()?
        .normalized();
    plan.is_reviewable().then_some(plan)
}

pub(super) fn has_prior_plan_submission(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .any(|result| {
            result.tool_name == cersei_tools::tool_names::SUBMIT_PLAN
                && !result.is_error
                && plan_from_tool_details(&result.details).is_some()
        })
}
