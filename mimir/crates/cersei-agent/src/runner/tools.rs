use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_tools::{
    PermissionLevel, ToolContext, ToolResult,
    permissions::{PermissionDecision, PermissionRequest},
};
use cersei_types::{ContentBlock, Message, ToolResultContent};
use tokio::sync::mpsc;

use crate::{Agent, ToolCallRecord, compact, events::AgentEvent};

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;
const MAX_HEAD_LINES: usize = 80;
const MAX_TAIL_LINES: usize = 80;
const MAX_SINGLE_RESULT_CHARS: usize = 20_000;

pub(super) struct ToolExecutionState {
    tool_ctx: ToolContext,
    files_read: HashSet<String>,
    tool_error_counts: HashMap<String, u32>,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent) -> Self {
        Self {
            tool_ctx: ToolContext {
                working_dir: agent.runtime.working_dir.clone(),
                session_id: agent
                    .conversation
                    .session_id
                    .clone()
                    .expect("agent session id is assigned during build"),
                permission_scope_id: agent.runtime.permission_scope_id.clone(),
                permissions: Arc::clone(&agent.runtime.permission_policy),
                permission_grants: agent.runtime.permission_grants.clone(),
                task_store: agent.runtime.task_store.clone(),
                tool_runtime: agent.runtime.tool_runtime.clone(),
                cost_tracker: Arc::clone(&agent.runtime.cost_tracker),
                mcp_manager: agent.integrations.mcp_manager.clone(),
                extensions: cersei_tools::Extensions::default(),
            },
            files_read: HashSet::new(),
            tool_error_counts: HashMap::new(),
        }
    }
}

pub fn apply_tool_result_budget(messages: &mut [Message], budget_chars: usize) {
    let total: usize = messages
        .iter()
        .map(|message| match message {
            Message::ToolResult(tool_result) => tool_result_content_len(&tool_result.content),
            Message::User(_) | Message::Assistant(_) | Message::System(_) => 0,
        })
        .sum();

    if total <= budget_chars {
        return;
    }

    let truncatable_end = compact::recent_messages_start(messages, 6);
    let mut freed = 0usize;
    let target_free = total - budget_chars;

    for message in &mut messages[..truncatable_end] {
        if freed >= target_free {
            break;
        }
        if let Message::ToolResult(tool_result) = message {
            let size = tool_result_content_len(&tool_result.content);
            if size > 200 {
                freed = freed.saturating_add(size);
                tool_result.content =
                    ToolResultContent::Text("[truncated — re-read file if needed]".to_string());
            }
        }
    }
}

pub(super) async fn execute_tool_calls(
    agent: &Agent,
    state: &mut ToolExecutionState,
    response_message: &Message,
    turn: u32,
    cumulative_cost_usd: f64,
    event_tx: &mpsc::Sender<AgentEvent>,
    tool_calls: &mut Vec<ToolCallRecord>,
) {
    let tool_use_blocks = tool_use_blocks(response_message);
    emit_tool_starts(agent, event_tx, &tool_use_blocks).await;

    let msg_count = agent.conversation.messages.lock().len();
    let results = run_tools_parallel(
        agent,
        &state.tool_ctx,
        &tool_use_blocks,
        turn,
        cumulative_cost_usd,
        msg_count,
        ToolInvocationOrigin::Model,
    )
    .await;

    let mut result_blocks = Vec::new();
    for (tool_id, tool_name, tool_input, mut result, duration) in results {
        apply_read_before_edit_guard(state, &tool_name, &tool_input, &mut result);
        annotate_tool_error_counts(state, &tool_name, &mut result);
        emit_tool_end(agent, event_tx, &tool_name, &tool_id, &result, duration).await;

        let capped_content = capped_tool_result(agent, &tool_name, &tool_input, &result);
        let details = result.metadata.clone().unwrap_or(serde_json::Value::Null);
        tool_calls.push(ToolCallRecord {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            result: result.content.clone(),
            is_error: result.is_error,
            duration,
        });
        result_blocks.push(Message::tool_result_with_details(
            tool_id,
            tool_name,
            ToolResultContent::Text(capped_content),
            result.is_error,
            details,
        ));
    }

    agent.conversation.messages.lock().extend(result_blocks);
}

fn tool_result_content_len(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } => text.len(),
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => 0,
            })
            .sum(),
    }
}

fn cap_tool_result(content: &str) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();

    if total_lines > MAX_HEAD_LINES + MAX_TAIL_LINES + 5 {
        let head = lines[..MAX_HEAD_LINES].join("\n");
        let tail = lines[total_lines.saturating_sub(MAX_TAIL_LINES)..].join("\n");
        let omitted = total_lines - MAX_HEAD_LINES - MAX_TAIL_LINES;
        return format!(
            "{head}\n\n[... {omitted} lines omitted ({total_lines} total). Pipe through `head` or `tail` for specific sections ...]\n\n{tail}"
        );
    }

    if content.len() > MAX_SINGLE_RESULT_CHARS {
        let head_chars = MAX_SINGLE_RESULT_CHARS * 70 / 100;
        let tail_chars = MAX_SINGLE_RESULT_CHARS * 20 / 100;
        let omitted = content.len().saturating_sub(head_chars + tail_chars);
        return format!(
            "{}\n\n[... {omitted} chars omitted ...]\n\n{}",
            &content[..head_chars],
            &content[content.len().saturating_sub(tail_chars)..]
        );
    }

    content.to_string()
}

type ToolUseBlock = (String, String, serde_json::Value);
type ToolExecutionResult = (String, String, serde_json::Value, ToolResult, Duration);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolInvocationOrigin {
    Model,
    User,
}

pub(super) async fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
) -> ToolCallRecord {
    let state = ToolExecutionState::new(agent);
    let blocks = vec![(
        format!("user-{}", uuid::Uuid::new_v4()),
        tool_name,
        tool_input,
    )];
    let message_count = agent.conversation.messages.lock().len();
    let cumulative_cost_usd = agent
        .conversation
        .cumulative_usage
        .lock()
        .cost_usd
        .unwrap_or(0.0);
    let mut results = run_tools_parallel(
        agent,
        &state.tool_ctx,
        &blocks,
        0,
        cumulative_cost_usd,
        message_count,
        ToolInvocationOrigin::User,
    )
    .await;

    let Some((tool_id, tool_name, tool_input, result, duration)) = results.pop() else {
        return ToolCallRecord {
            name: String::new(),
            id: String::new(),
            input: serde_json::Value::Null,
            result: "Tool execution did not produce a result".to_string(),
            is_error: true,
            duration: Duration::default(),
        };
    };

    ToolCallRecord {
        name: tool_name,
        id: tool_id,
        input: tool_input,
        result: result.content,
        is_error: result.is_error,
        duration,
    }
}

fn tool_use_blocks(message: &Message) -> Vec<ToolUseBlock> {
    message
        .content_blocks()
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => Some((id, name, arguments)),
            ContentBlock::Text { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Unknown { .. } => None,
        })
        .collect()
}

async fn emit_tool_starts(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    tool_use_blocks: &[ToolUseBlock],
) {
    for (tool_id, tool_name, tool_input) in tool_use_blocks {
        let event = AgentEvent::ToolStart {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
        };
        let _ = event_tx.send(event.clone()).await;
        agent.emit(&event);
    }
}

async fn run_tools_parallel(
    agent: &Agent,
    tool_ctx: &ToolContext,
    tool_use_blocks: &[ToolUseBlock],
    turn: u32,
    cumulative_cost_usd: f64,
    message_count: usize,
    origin: ToolInvocationOrigin,
) -> Vec<ToolExecutionResult> {
    let futures = tool_use_blocks
        .iter()
        .map(|(tool_id, tool_name, tool_input)| {
            let tool_name = tool_name.clone();
            let tool_id = tool_id.clone();
            let tool_input = tool_input.clone();
            let tool_ctx = tool_ctx.clone();
            let permission_policy = Arc::clone(&agent.runtime.permission_policy);
            let permission_grants = agent.runtime.permission_grants.clone();
            let hooks = agent.integrations.hooks.clone();
            let tool_idx = agent.tools.iter().position(|tool| tool.name() == tool_name);

            async move {
                let start = Instant::now();
                let mut executed_input = tool_input.clone();
                let result = if let Some(idx) = tool_idx {
                    let tool = &agent.tools[idx];
                    let hook_ctx = HookContext {
                        event: HookEvent::PreToolUse,
                        tool_name: Some(tool_name.clone()),
                        tool_input: Some(tool_input.clone()),
                        tool_result: None,
                        tool_is_error: None,
                        turn,
                        cumulative_cost_usd,
                        message_count,
                    };

                    match cersei_hooks::run_hooks(&hooks, &hook_ctx).await {
                        HookAction::Block(reason) => {
                            ToolResult::error(format!("Blocked by hook: {reason}"))
                        }
                        hook_action => {
                            let final_input = match hook_action {
                                HookAction::ModifyInput(new_input) => new_input,
                                HookAction::Continue | HookAction::InjectMessage(_) => {
                                    tool_input.clone()
                                }
                                HookAction::Block(_) => unreachable!(),
                            };
                            executed_input = final_input.clone();
                            let perm_req = PermissionRequest {
                                id: tool_id.clone(),
                                session_id: tool_ctx.session_id.clone(),
                                permission_scope_id: tool_ctx.permission_scope_id.clone(),
                                working_dir: tool_ctx.working_dir.clone(),
                                tool_name: tool_name.clone(),
                                tool_category: tool.category(),
                                permission_level: tool.permission_level(),
                                tool_input: final_input.clone(),
                                targets: tool.permission_targets(&final_input, &tool_ctx),
                                description: format!("Execute tool '{tool_name}'"),
                            }
                            .with_normalized_targets();

                            let decision = if origin == ToolInvocationOrigin::Model {
                                if let Some(reason) = plan_mode_denial(&tool_ctx, &perm_req) {
                                    PermissionDecision::Deny { reason }
                                } else if permission_grants.allows(&perm_req) {
                                    PermissionDecision::Allow
                                } else {
                                    permission_policy.check(&perm_req).await
                                }
                            } else if permission_grants.allows(&perm_req) {
                                PermissionDecision::Allow
                            } else {
                                permission_policy.check(&perm_req).await
                            };

                            match decision {
                                PermissionDecision::Allow => {
                                    tool.execute(final_input, &tool_ctx).await
                                }
                                PermissionDecision::AllowForSession => {
                                    permission_grants.grant(&perm_req);
                                    tool.execute(final_input, &tool_ctx).await
                                }
                                PermissionDecision::Deny { reason } => {
                                    ToolResult::error(format!("Permission denied: {reason}"))
                                }
                            }
                        }
                    }
                } else {
                    ToolResult::error(format!("Unknown tool: {tool_name}"))
                };

                (tool_id, tool_name, executed_input, result, start.elapsed())
            }
        })
        .collect::<Vec<_>>();

    futures::future::join_all(futures).await
}

fn plan_mode_denial(ctx: &ToolContext, request: &PermissionRequest) -> Option<String> {
    if !ctx.tool_runtime.is_plan_mode(&ctx.session_id) {
        return None;
    }

    if matches!(
        request.tool_name.as_str(),
        cersei_tools::tool_names::ENTER_PLAN_MODE
            | cersei_tools::tool_names::EXIT_PLAN_MODE
            | cersei_tools::tool_names::TODO_WRITE
            | cersei_tools::tool_names::SUBMIT_PLAN
    ) {
        return None;
    }

    match request.permission_level {
        PermissionLevel::None | PermissionLevel::ReadOnly => None,
        PermissionLevel::Write
        | PermissionLevel::Execute
        | PermissionLevel::Dangerous
        | PermissionLevel::Forbidden => Some(format!(
            "Tool '{}' requires {:?} permission while plan mode is active",
            request.tool_name, request.permission_level
        )),
    }
}

fn apply_read_before_edit_guard(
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
            state.files_read.insert(path.to_string());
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
    if state.files_read.contains(path) {
        return;
    }

    let file_exists =
        std::path::Path::new(path).exists() || state.tool_ctx.working_dir.join(path).exists();
    if file_exists {
        *result = ToolResult::error(format!(
            "You must Read '{path}' before editing it. Read the file first to understand its current contents."
        ));
    }
}

fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    result: &mut ToolResult,
) {
    if result.is_error {
        let count = state
            .tool_error_counts
            .entry(tool_name.to_string())
            .or_insert(0);
        *count = count.saturating_add(1);
        let remaining = MAX_TOOL_ERRORS_PER_TOOL.saturating_sub(*count);
        result.content = format!(
            "{}\n\n[Tool '{}' failed {} time(s). {} attempts remaining. Analyze the error and try a different approach.]",
            result.content, tool_name, count, remaining
        );
    } else {
        state.tool_error_counts.remove(tool_name);
    }
}

async fn emit_tool_end(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
    duration: Duration,
) {
    let event = AgentEvent::ToolEnd {
        name: tool_name.to_string(),
        id: tool_id.to_string(),
        result: result.content.clone(),
        is_error: result.is_error,
        details: result.metadata.clone().unwrap_or(serde_json::Value::Null),
        duration,
    };
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

fn capped_tool_result(
    _agent: &Agent,
    _tool_name: &str,
    _tool_input: &serde_json::Value,
    result: &ToolResult,
) -> String {
    if result.is_error {
        return result.content.clone();
    }

    cap_tool_result(&result.content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::{
        CostTracker, Extensions, ToolCategory,
        permissions::{AllowAll, PermissionGrantStore, PermissionTarget},
    };
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn tool_result_budget_preserves_trailing_tool_batch() {
        let mut messages = vec![Message::user("old results")];
        for i in 0..5 {
            messages.push(Message::tool_result(
                format!("old_{i}"),
                "Read",
                "old result ".repeat(150),
                false,
            ));
        }

        let tool_calls = (0..10)
            .map(|i| ContentBlock::ToolCall {
                id: format!("new_{i}"),
                name: "Read".to_string(),
                arguments: json!({ "file_path": format!("src/{i}.rs") }),
                provider_data: serde_json::Value::Null,
            })
            .collect();
        messages.push(Message::assistant_blocks(tool_calls));
        for i in 0..10 {
            messages.push(Message::tool_result(
                format!("new_{i}"),
                "Read",
                "new result ".repeat(150),
                false,
            ));
        }

        apply_tool_result_budget(&mut messages, 12_000);

        let old_truncated = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .filter(|result| result.tool_call_id.starts_with("old_"))
            .any(|result| {
                result.content
                    == ToolResultContent::Text("[truncated — re-read file if needed]".to_string())
            });
        let new_truncated = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .filter(|result| result.tool_call_id.starts_with("new_"))
            .any(|result| {
                result.content
                    == ToolResultContent::Text("[truncated — re-read file if needed]".to_string())
            });

        assert!(old_truncated);
        assert!(!new_truncated);
    }

    fn plan_mode_ctx() -> ToolContext {
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_plan_mode("plan-session", true);
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            permissions: Arc::new(AllowAll),
            permission_grants: PermissionGrantStore::new(),
            task_store: cersei_tools::tasks::TaskStore::new(),
            tool_runtime,
            cost_tracker: Arc::new(CostTracker::new()),
            mcp_manager: None,
            extensions: Extensions::default(),
        }
    }

    fn permission_request(tool_name: &str, level: PermissionLevel) -> PermissionRequest {
        PermissionRequest {
            id: format!("req-{tool_name}"),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            working_dir: std::env::temp_dir(),
            tool_name: tool_name.into(),
            tool_category: ToolCategory::Custom,
            permission_level: level,
            tool_input: serde_json::Value::Null,
            targets: vec![PermissionTarget::tool(tool_name)],
            description: tool_name.into(),
        }
    }

    #[test]
    fn plan_mode_allows_todo_but_blocks_cross_session_message() {
        let ctx = plan_mode_ctx();

        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request(
                    cersei_tools::tool_names::TODO_WRITE,
                    PermissionLevel::Execute,
                )
            )
            .is_none()
        );
        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request(
                    cersei_tools::tool_names::SUBMIT_PLAN,
                    PermissionLevel::Execute,
                )
            )
            .is_none()
        );
        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request(
                    cersei_tools::tool_names::SEND_MESSAGE,
                    PermissionLevel::Execute,
                )
            )
            .is_some()
        );
    }
}
