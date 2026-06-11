use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_tools::{ToolContext, ToolResult, permissions::PermissionDecision};
use cersei_types::{ContentBlock, Message, PlanProposal, ToolResultContent};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, SessionMode, ToolCallRecord, compact, events::AgentEvent};

use super::tool_policy::{self, ToolInvocationOrigin};

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;
const MAX_HEAD_LINES: usize = 80;
const MAX_TAIL_LINES: usize = 80;
const MAX_SINGLE_RESULT_CHARS: usize = 20_000;

pub(super) struct ToolExecutionState {
    tool_ctx: ToolContext,
    files_read: HashSet<String>,
    tool_error_counts: HashMap<String, u32>,
    plan_submitted: bool,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent, cancel_token: CancellationToken) -> Self {
        let plan_submitted = has_prior_plan_submission(&agent.conversation.messages.lock());
        Self {
            tool_ctx: ToolContext {
                working_dir: agent.runtime.working_dir.clone(),
                session_id: agent
                    .conversation
                    .session_id
                    .clone()
                    .expect("agent session id is assigned during build"),
                permission_scope_id: agent.runtime.permission_scope_id.clone(),
                cancel_token,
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
            plan_submitted,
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
        annotate_tool_error_counts(state, &tool_name, &tool_input, &mut result);
        emit_tool_end(
            agent, event_tx, state, &tool_name, &tool_id, &result, duration,
        )
        .await;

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
        let head_end = char_boundary_at_or_before(content, head_chars);
        let tail_start =
            char_boundary_at_or_after(content, content.len().saturating_sub(tail_chars));
        let omitted = tail_start.saturating_sub(head_end);
        return format!(
            "{}\n\n[... {omitted} chars omitted ...]\n\n{}",
            &content[..head_end],
            &content[tail_start..]
        );
    }

    content.to_string()
}

fn char_boundary_at_or_before(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index > 0 && !content.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn char_boundary_at_or_after(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index < content.len() && !content.is_char_boundary(index) {
        index += 1;
    }
    index
}

type ToolUseBlock = (String, String, serde_json::Value);
type ToolExecutionResult = (String, String, serde_json::Value, ToolResult, Duration);

pub(super) async fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
) -> ToolCallRecord {
    let state = ToolExecutionState::new(agent, agent.runtime.cancel_token.clone());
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
        emit_agent_event(agent, event_tx, event).await;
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
                    if let Some(reason) =
                        tool_policy::availability_denial(agent.mode(), tool.as_ref(), origin)
                    {
                        return (
                            tool_id,
                            tool_name,
                            executed_input,
                            ToolResult::error(reason),
                            start.elapsed(),
                        );
                    }

                    if tool_ctx.cancel_token.is_cancelled() {
                        return (
                            tool_id,
                            tool_name,
                            executed_input,
                            ToolResult::error("Tool execution cancelled"),
                            start.elapsed(),
                        );
                    }

                    let pre_hook_request = tool_policy::permission_request(
                        &tool_id,
                        tool.as_ref(),
                        &tool_name,
                        tool_input.clone(),
                        &tool_ctx,
                    );
                    if let Some(reason) =
                        tool_policy::model_plan_mode_denial(origin, &tool_ctx, &pre_hook_request)
                    {
                        return (
                            tool_id,
                            tool_name,
                            executed_input,
                            ToolResult::error(format!("Permission denied: {reason}")),
                            start.elapsed(),
                        );
                    }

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
                                HookAction::Continue => tool_input.clone(),
                                HookAction::Block(_) => unreachable!(),
                            };
                            executed_input = final_input.clone();
                            let perm_req = tool_policy::permission_request(
                                &tool_id,
                                tool.as_ref(),
                                &tool_name,
                                final_input.clone(),
                                &tool_ctx,
                            );

                            let decision = tool_policy::permission_decision(
                                &perm_req,
                                &permission_grants,
                                &permission_policy,
                            )
                            .await;

                            match decision {
                                PermissionDecision::Allow => {
                                    execute_with_cancel(tool.as_ref(), final_input, &tool_ctx).await
                                }
                                PermissionDecision::AllowForSession => {
                                    permission_grants.grant(&perm_req);
                                    execute_with_cancel(tool.as_ref(), final_input, &tool_ctx).await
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

async fn execute_with_cancel(
    tool: &dyn cersei_tools::Tool,
    input: serde_json::Value,
    ctx: &ToolContext,
) -> ToolResult {
    tokio::select! {
        result = tool.execute(input, ctx) => result,
        () = ctx.cancel_token.cancelled() => ToolResult::error("Tool execution cancelled"),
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

fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    let key = tool_error_count_key(tool_name, tool_input, &state.tool_ctx.working_dir);
    if result.is_error {
        let count = state.tool_error_counts.entry(key).or_insert(0);
        *count = count.saturating_add(1);
        let remaining = MAX_TOOL_ERRORS_PER_TOOL.saturating_sub(*count);
        result.content = format!(
            "{}\n\n[Tool '{}' failed {} time(s). {} attempts remaining. Analyze the error and try a different approach.]",
            result.content, tool_name, count, remaining
        );
    } else {
        state.tool_error_counts.remove(&key);
    }
}

fn tool_error_count_key(
    tool_name: &str,
    tool_input: &serde_json::Value,
    working_dir: &std::path::Path,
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

fn tool_path_key(path: &str, working_dir: &std::path::Path) -> String {
    let resolved = cersei_tools::permissions::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}

async fn emit_tool_end(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    state: &mut ToolExecutionState,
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
    emit_agent_event(agent, event_tx, event).await;

    if let Some(event) = plan_event_after_tool_end(agent, state, tool_name, tool_id, result) {
        emit_agent_event(agent, event_tx, event).await;
    }
}

async fn emit_agent_event(agent: &Agent, event_tx: &mpsc::Sender<AgentEvent>, event: AgentEvent) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

fn plan_event_after_tool_end(
    agent: &Agent,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
) -> Option<AgentEvent> {
    if tool_name != cersei_tools::tool_names::SUBMIT_PLAN
        || result.is_error
        || agent.mode() != SessionMode::Plan
    {
        return None;
    }

    let plan = plan_from_tool_metadata(result.metadata.as_ref()?)?;
    let id = tool_id.to_string();
    let session_id = state.tool_ctx.session_id.clone();
    let event = if state.plan_submitted {
        AgentEvent::PlanUpdated {
            id,
            session_id,
            plan,
        }
    } else {
        state.plan_submitted = true;
        AgentEvent::PlanSubmitted {
            id,
            session_id,
            plan,
        }
    };
    Some(event)
}

fn plan_from_tool_metadata(metadata: &serde_json::Value) -> Option<PlanProposal> {
    serde_json::from_value(metadata.get("plan")?.clone()).ok()
}

fn has_prior_plan_submission(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .any(|result| {
            result.tool_name == cersei_tools::tool_names::SUBMIT_PLAN
                && !result.is_error
                && plan_from_tool_metadata(&result.details).is_some()
        })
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
    use async_trait::async_trait;
    use cersei_hooks::{Hook, HookAction, HookContext, HookEvent};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{PermissionLevel, Tool, ToolContext};
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    const PRE_TOOL_EVENTS: &[HookEvent] = &[HookEvent::PreToolUse];

    struct NoopProvider;

    struct TestWriteTool;

    struct TestReadTool;

    #[derive(Clone)]
    struct CountingHook {
        calls: Arc<AtomicUsize>,
        action: HookAction,
    }

    fn tool_state(agent: &Agent) -> ToolExecutionState {
        ToolExecutionState::new(agent, CancellationToken::new())
    }

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            Err(cersei_types::CerseiError::Provider(
                "noop provider should not run".to_string(),
            ))
        }
    }

    #[async_trait]
    impl Tool for TestWriteTool {
        fn name(&self) -> &str {
            "TestWrite"
        }

        fn description(&self) -> &str {
            "Write test tool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("write executed")
        }
    }

    #[async_trait]
    impl Tool for TestReadTool {
        fn name(&self) -> &str {
            "TestRead"
        }

        fn description(&self) -> &str {
            "Read test tool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success(
                input
                    .get("value")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("missing"),
            )
        }
    }

    #[async_trait]
    impl Hook for CountingHook {
        fn events(&self) -> &[HookEvent] {
            PRE_TOOL_EVENTS
        }

        async fn on_event(&self, _ctx: &HookContext) -> HookAction {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.action.clone()
        }

        fn name(&self) -> &str {
            "counting-hook"
        }
    }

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

    #[test]
    fn tool_error_counts_are_scoped_to_input_path() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/missing.rs" }),
            &mut first_path,
        );

        let mut second_path = ToolResult::error("File not found: src/other.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/other.rs" }),
            &mut second_path,
        );

        let mut repeated_first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/missing.rs" }),
            &mut repeated_first_path,
        );

        assert!(first_path.content.contains("failed 1 time(s)"));
        assert!(second_path.content.contains("failed 1 time(s)"));
        assert!(repeated_first_path.content.contains("failed 2 time(s)"));
    }

    #[test]
    fn cap_tool_result_truncates_utf8_on_char_boundaries() {
        let content = "é".repeat(12_000);

        let capped = cap_tool_result(&content);

        assert!(capped.contains("chars omitted"));
        assert!(capped.is_char_boundary(capped.len()));
    }

    #[test]
    fn read_before_edit_guard_matches_absolute_and_relative_paths() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut read_result = ToolResult::success("file contents");
        apply_read_before_edit_guard(
            &mut state,
            "Read",
            &json!({ "file_path": file.display().to_string() }),
            &mut read_result,
        );

        let mut edit_result = ToolResult::success("edit ok");
        apply_read_before_edit_guard(
            &mut state,
            "Edit",
            &json!({ "file_path": "src/lib.rs" }),
            &mut edit_result,
        );

        assert!(!edit_result.is_error);
        assert_eq!(edit_result.content, "edit ok");
    }

    #[tokio::test]
    async fn model_plan_mode_denial_skips_pre_tool_hooks() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestWriteTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::Continue,
            })
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![("tool-1".to_string(), "TestWrite".to_string(), json!({}))];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            1,
            0.0,
            1,
            ToolInvocationOrigin::Model,
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(results.len(), 1);
        assert!(results[0].3.is_error);
        assert!(results[0].3.content.contains("not visible in Plan mode"));
    }

    #[tokio::test]
    async fn model_plan_mode_allowed_tools_still_run_hooks_and_execute() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestReadTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::ModifyInput(json!({ "value": "hooked" })),
            })
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            "TestRead".to_string(),
            json!({ "value": "original" }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            1,
            0.0,
            1,
            ToolInvocationOrigin::Model,
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(results.len(), 1);
        assert!(!results[0].3.is_error);
        assert_eq!(results[0].2, json!({ "value": "hooked" }));
        assert_eq!(results[0].3.content, "hooked");
    }

    #[tokio::test]
    async fn model_plan_mode_exit_plan_mode_is_denied_before_hooks() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::plan_mode::ExitPlanModeTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::Continue,
            })
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EXIT_PLAN_MODE.to_string(),
            json!({}),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            1,
            0.0,
            1,
            ToolInvocationOrigin::Model,
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(results.len(), 1);
        assert!(results[0].3.is_error);
        assert!(results[0].3.content.contains("not visible in Plan mode"));
        assert_eq!(agent.mode(), crate::SessionMode::Plan);
    }

    #[test]
    fn malformed_submit_plan_metadata_emits_no_plan_event() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let mut state = tool_state(&agent);
        let result = ToolResult::success("Plan submitted").with_metadata(json!({
            "tool": cersei_tools::tool_names::SUBMIT_PLAN,
            "plan": {
                "name": "Missing typed fields"
            }
        }));

        let event = plan_event_after_tool_end(
            &agent,
            &mut state,
            cersei_tools::tool_names::SUBMIT_PLAN,
            "plan-1",
            &result,
        );

        assert!(event.is_none());
    }

    #[test]
    fn submit_plan_tool_error_emits_no_plan_event() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let mut state = tool_state(&agent);
        let result = ToolResult::error("invalid plan").with_metadata(json!({
            "tool": cersei_tools::tool_names::SUBMIT_PLAN,
            "plan": {
                "name": "Ignored",
                "tabs": [],
                "delivery_steps": []
            }
        }));

        let event = plan_event_after_tool_end(
            &agent,
            &mut state,
            cersei_tools::tool_names::SUBMIT_PLAN,
            "plan-1",
            &result,
        );

        assert!(event.is_none());
    }
}
