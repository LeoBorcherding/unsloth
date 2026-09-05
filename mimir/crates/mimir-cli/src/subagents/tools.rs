//! Model-facing tools for launching and controlling Mimir subagents.

use mimir_tools::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolPreviewPolicy, ToolResult, ToolRetryPolicy, ToolUseScope,
    explicit_contract,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::definition::{
    AGENT_TOOL_NAME, GET_SUBAGENT_RESULT_TOOL_NAME, SEND_SUBAGENT_MESSAGE_TOOL_NAME,
};
use super::runs::{SubagentRequest, SubagentRuns, SubagentStatus};

use super::assignment::{DelegationOperation, DelegationRelations, MAX_DEPENDENCIES};

const SUBAGENT_HANDLE_PREFIX: &str = "agent-";
const SUBAGENT_HANDLE_PATTERN: &str = "^agent-.+$";

fn validate_subagent_handle(handle: &str) -> Result<&str, String> {
    let handle = handle.trim();
    if handle.starts_with(SUBAGENT_HANDLE_PREFIX) && handle.len() > SUBAGENT_HANDLE_PREFIX.len() {
        return Ok(handle);
    }
    if !handle.is_empty() && handle.chars().all(|character| character.is_ascii_digit()) {
        return Err(format!(
            "Expected a subagent handle such as `agent-…`; `{handle}` looks like a shell session ID. Use `shell` with action `inspect` and session_id {handle} instead."
        ));
    }
    Err(format!(
        "Expected a subagent handle beginning with `agent-`; received `{handle}`. Use the exact handle returned by the `agent` tool."
    ))
}
#[derive(Clone)]
pub(crate) struct AgentTool {
    runs: SubagentRuns,
}

#[derive(Clone)]
pub(crate) struct GetSubagentResultTool {
    runs: SubagentRuns,
}

#[derive(Clone)]
pub(crate) struct SendSubagentMessageTool {
    runs: SubagentRuns,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentInput {
    operation: AgentOperation,
    brief: mimir_types::SubagentBrief,
    description: String,
    #[serde(flatten)]
    relations: DelegationRelations,
    #[serde(default = "default_background")]
    run_in_background: bool,
    model: Option<String>,
    reasoning_level: Option<String>,
}

const fn default_background() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum AgentOperation {
    Launch { agent: String },
    Continue { handle: String },
    Replace { handle: String, agent: String },
}

impl AgentInput {
    fn launch_overrides(&self) -> Result<super::runs::SubagentLaunchOverrides, String> {
        if matches!(&self.operation, AgentOperation::Continue { .. })
            && (self.model.is_some() || self.reasoning_level.is_some())
        {
            return Err(
                "model and reasoning_level apply only to launch or replace; continue keeps the retained launch configuration"
                    .to_string(),
            );
        }
        let reasoning_level = self
            .reasoning_level
            .as_deref()
            .map(|value| {
                let value = value.trim().to_ascii_lowercase();
                if !REASONING_LEVELS.contains(&value.as_str()) {
                    return Err(format!(
                        "Unknown reasoning level '{}'; expected one of: {}",
                        value,
                        REASONING_LEVELS.join(", ")
                    ));
                }
                crate::session::ThinkingEffort::parse(&value)
                    .ok_or_else(|| format!("Unsupported reasoning level '{value}'"))
            })
            .transpose()?;
        Ok(super::runs::SubagentLaunchOverrides {
            model: self.model.clone(),
            reasoning_level,
        })
    }
}

enum SelectedOperation {
    Launch(String),
    Continue(String),
    Replace { handle: String, agent: String },
}

#[derive(Debug, Deserialize)]
struct ResultInput {
    agent_id: String,
    #[serde(default)]
    wait: bool,
}

#[derive(Debug, Deserialize)]
struct MessageInput {
    agent_id: String,
    message: String,
}

const CATALOG_MAX_DEFINITIONS: usize = 12;
const CATALOG_DESCRIPTION_CHARS: usize = 140;
const CATALOG_CHARS: usize = 2_500;
const CATALOG_OMITTED: &str =
    "- [additional definitions omitted; an explicit @agent mention remains authoritative]\n";

const REASONING_LEVELS: [&str; 7] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

impl AgentTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn execution_presentation(background: bool) -> ToolPresentation {
        let labels = if background {
            ToolDisplayLabels::new()
                .success("Agent started")
                .error("Agent failed to start")
        } else {
            ToolDisplayLabels::new()
                .success("Agent completed")
                .error("Agent failed")
        };
        ToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(labels)
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn capability_catalog(&self) -> String {
        let definitions = self.runs.types();
        let mut output = format!(
            "Current concurrency limit: {}. Launchable definitions:\n",
            self.runs.max_concurrent()
        );
        let row_limit = CATALOG_CHARS.saturating_sub(CATALOG_OMITTED.chars().count());
        let mut shown = 0usize;
        for definition in definitions.iter().take(CATALOG_MAX_DEFINITIONS) {
            let description = mimir_types::text::truncate_end_with_marker(
                &definition.description,
                CATALOG_DESCRIPTION_CHARS,
                "…",
            );
            let mut tags = vec![if definition.plan_eligible {
                "read-only"
            } else {
                "write/execute"
            }];
            if definition
                .effective_tools
                .iter()
                .any(|name| name == mimir_tools::tool_names::SHELL)
            {
                tags.push("shell");
            }
            if definition
                .effective_tools
                .iter()
                .any(|name| name == crate::mcp::TOOL_NAME)
            {
                tags.push("MCP");
            }
            let row = format!(
                "- {} [{}; Plan: {}]: {}\n",
                definition.name,
                tags.join(", "),
                if definition.plan_eligible {
                    "yes"
                } else {
                    "no"
                },
                description,
            );
            if output.chars().count() + row.chars().count() > row_limit {
                break;
            }
            output.push_str(&row);
            shown += 1;
        }
        if shown < definitions.len() {
            output.push_str(CATALOG_OMITTED);
        }
        debug_assert!(output.chars().count() <= CATALOG_CHARS);

        output.trim_end().to_string()
    }

    fn background_receipt(status: &str, run_id: &str) -> String {
        format!(
            "Background subagent is {status} with ID {run_id}. While queued or running, it owns its assignment; do not duplicate that work. Completion arrives automatically. Continue useful independent work when available; otherwise wait with get_subagent_result(wait=true) for the required result, even immediately after launch. Do not poll, sleep, or finish before integrating and verifying required results."
        )
    }
}

impl GetSubagentResultTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn result_presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Agent result")
                    .error("Agent result failed"),
            )
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn presentation_for_id(&self, agent_id: &str) -> ToolPresentation {
        let presentation = Self::result_presentation();
        self.runs
            .snapshot(agent_id)
            .map_or(presentation.clone(), |snapshot| {
                presentation
                    .with_summary(&snapshot.description)
                    .with_subagent(snapshot.presentation())
            })
    }

    fn status_presentation(snapshot: &super::runs::SubagentSnapshot) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Checking agent result")
                    .error("Agent result failed"),
            )
            .with_summary(&snapshot.description)
            .with_subagent(snapshot.presentation())
            .with_preview(ToolPreviewPolicy::Compact)
    }
}

fn subagent_handle_schema(description: &str) -> Value {
    json!({
        "type": "string",
        "pattern": SUBAGENT_HANDLE_PATTERN,
        "description": description
    })
}

impl SendSubagentMessageTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn message_presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Sent agent guidance")
                    .error("Agent guidance failed"),
            )
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn presentation_for_id(&self, agent_id: &str) -> ToolPresentation {
        let presentation = Self::message_presentation();
        self.runs
            .snapshot(agent_id)
            .map_or(presentation.clone(), |snapshot| {
                presentation
                    .with_summary(&snapshot.description)
                    .with_subagent(snapshot.presentation())
            })
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the component lifecycle keeps staged effects and their exact inverse recoveries in one activation operation"
)]
#[async_trait::async_trait]
impl Tool for AgentTool {
    fn name(&self) -> &str {
        AGENT_TOOL_NAME
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Agent
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let background = input
            .get("run_in_background")
            .and_then(Value::as_bool)
            .unwrap_or_else(default_background);
        let presentation = Self::execution_presentation(background);
        let is_continuation =
            input.pointer("/operation/kind").and_then(Value::as_str) == Some("continue");
        let Some(handle) = is_continuation
            .then(|| input.pointer("/operation/handle").and_then(Value::as_str))
            .flatten()
        else {
            return presentation;
        };
        self.runs
            .snapshot(handle)
            .map_or(presentation.clone(), |snapshot| {
                let mut run = snapshot.presentation();
                run.status = mimir_types::SubagentRunStatus::Queued;
                run.continued = true;
                run.background = background;
                if let Some(description) = input.get("description").and_then(Value::as_str) {
                    run.description = description.to_string();
                }
                presentation.with_subagent(run)
            })
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "operation": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "launch"},
                                "agent": {"type": "string"}
                            },
                            "required": ["kind", "agent"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "continue"},
                                "handle": {"type": "string", "pattern": SUBAGENT_HANDLE_PATTERN}
                            },
                            "required": ["kind", "handle"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "replace"},
                                "handle": {"type": "string", "pattern": SUBAGENT_HANDLE_PATTERN},
                                "agent": {"type": "string"}
                            },
                            "required": ["kind", "handle", "agent"],
                            "additionalProperties": false
                        }
                    ],
                    "description": "Launch a new assignment, continue the same retained worker, or replace a terminal worker with a fresh conversation on the same assignment."
                },
                "step": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer", "minimum": 1},
                        "title": {"type": "string"}
                    },
                    "required": ["index", "title"],
                    "additionalProperties": false,
                    "description": "Optional delivery-plan step owned by this attempt."
                },
                "depends_on": {
                    "type": "array",

                    "maxItems": MAX_DEPENDENCIES,

                    "uniqueItems": true,
                    "items": {"type": "string", "pattern": SUBAGENT_HANDLE_PATTERN},
                    "description": "Known prerequisite handles. Active prerequisites keep this attempt queued; it starts after all succeed and receives their completed results."
                },
                "reviews": {
                    "type": "string",
                    "pattern": SUBAGENT_HANDLE_PATTERN,
                    "description": "Completed worker handle whose implementation or plan this fresh independent review checks."
                },
                "brief": {
                    "type": "object",
                    "properties": {
                        "objective": {"type": "string"},
                        "scope": {"type": "string"},
                        "known_findings": {"type": "array", "items": {"type": "string"}},
                        "constraints": {"type": "array", "items": {"type": "string"}},
                        "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
                        "verification": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["objective"],
                    "additionalProperties": false
                },
                "description": {
                    "type": "string",
                    "description": "Short 3-5 word activity label shown in the TUI."
                },
                "model": {
                    "type": "string",
                    "description": "Optional configured model name, fuzzy selector, or provider/model selector for a fresh launch or replacement. Omit to use definition or parent defaults."
                },
                "reasoning_level": {
                    "type": "string",
                    "enum": REASONING_LEVELS,
                    "description": "Optional reasoning level for a fresh launch or replacement when the selected definition does not pin one."
                },
                "run_in_background": {
                    "type": "boolean",
                    "default": true,
                    "description": "Return immediately while the child continues (default true). Set false to wait for the child's result."
                }
            },
            "required": ["operation", "brief", "description"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn contract(&self) -> ToolContract {
        let capability = format!(
            "Capability: starts or continues a session-scoped child in the shared working tree. Honor explicit delegation requests early. Otherwise delegate substantial independent research, reviews, or implementation slices with clearly separate ownership. Keep small tasks and tightly coupled implementation decisions with one agent; prefer one or two useful children. Give each child a concrete objective, relevant context, scope, and expected result. Children run concurrently up to the limit and overflow queues. Queued/running work is exclusively child-owned: do not duplicate it. The parent must integrate required results and verify the combined outcome. run_in_background defaults to true; explicit false waits for the result. Fresh launch uses a fresh conversation. Continue reuses the terminal worker conversation, including persisted conversation restoration after reopening the same saved session when available. Reopening refreshes current runtime configuration; it does not preserve live processes or automatically resume interrupted work. Revalidate the current workspace. Replace uses a fresh conversation when the assignment needs a different approach. Background completion arrives automatically. Continue useful independent work when available; otherwise wait for the required result, including immediately after launching independent reviews. Do not poll, sleep, or finish before integrating required results. Model and reasoning_level are opt-in for a fresh launch or replacement only. A definition-pinned value wins; otherwise an omitted value inherits the parent. Model accepts configured names, fuzzy selectors, and provider/model selectors. reasoning_level accepts one of: {}; invalid values are rejected before launch.\n\n{}",
            REASONING_LEVELS.join(", "),
            self.capability_catalog()
        );
        explicit_contract(
            self,
            "Launch or continue a Mimir subagent.",
            &capability,
            &[
                r#"{"operation":{"kind":"launch","agent":"explore"},"brief":{"objective":"Trace authentication entry points","verification":["Cite concrete files and symbols"]},"description":"Trace auth flow"}"#,
                r#"{"operation":{"kind":"continue","handle":"agent-3f8b2c"},"brief":{"objective":"Complete the auth validation refactor","scope":"crates/auth/src/validation.rs","verification":["Add and run the focused regression"]},"description":"Correct auth tests","run_in_background":false}"#,
                r#"{"operation":{"kind":"launch","agent":"general-purpose"},"model":"chatgpt/gpt-5.6-terra","reasoning_level":"high","brief":{"objective":"Implement the isolated validation refactor","verification":["Run the focused regression"]},"description":"Refactor validation"}"#,
                r#"{"operation":{"kind":"launch","agent":"review"},"reviews":"agent-3f8b2c","brief":{"objective":"Review the completed target independently"},"description":"Review auth validation"}"#,
            ],
            "Use launch for new scope or independent review; continue the same terminal handle for related follow-ups where retained conversation and evidence remain useful, including after reopening the same saved session. Continue does not accept model or reasoning_level; it keeps the retained launch configuration, while a cold rebuild uses current definition and parent defaults. Replace a terminal assignment when its strategy or capability was wrong. Steer queued/running handles instead. Reviews are fresh launches against completed targets. depends_on accepts unique exact handles for fan-in. Unknown definitions and relation handles are rejected. If an explicit model cannot be resolved, use a configured suggestion or omit it to inherit. In Plan Mode choose a Plan-eligible definition.",
        )
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::AllModes
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: AgentInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid agent input: {error}")),
        };
        let presentation = Self::execution_presentation(input.run_in_background);
        if input.description.trim().is_empty() {
            return contract_error("description must not be empty").with_presentation(presentation);
        }

        let launch_overrides = match input.launch_overrides() {
            Ok(configuration) => configuration,
            Err(error) => return contract_error(error).with_presentation(presentation),
        };
        let operation = match input.operation {
            AgentOperation::Launch { agent } if !agent.trim().is_empty() => {
                SelectedOperation::Launch(agent.trim().to_string())
            }
            AgentOperation::Continue { handle } => match validate_subagent_handle(&handle) {
                Ok(handle) => SelectedOperation::Continue(handle.to_string()),
                Err(error) => return contract_error(error).with_presentation(presentation),
            },
            AgentOperation::Replace { handle, agent } if !agent.trim().is_empty() => {
                let handle = match validate_subagent_handle(&handle) {
                    Ok(handle) => handle.to_string(),
                    Err(error) => return contract_error(error).with_presentation(presentation),
                };
                SelectedOperation::Replace {
                    handle,
                    agent: agent.trim().to_string(),
                }
            }
            AgentOperation::Launch { .. } | AgentOperation::Replace { .. } => {
                return contract_error("operation.agent must be a non-empty string")
                    .with_presentation(presentation);
            }
        };

        let brief = match input.brief.normalize() {
            Ok(brief) => brief,
            Err(error) => return contract_error(error).with_presentation(presentation),
        };
        let Some(parent_context) = ctx
            .extensions
            .get::<mimir_agent::DelegationContextSnapshot>()
        else {
            return contract_error("The active parent request did not provide delegation context")
                .with_presentation(presentation);
        };
        let attempt = super::runs::SubagentAttemptRequest {
            brief,
            parent_context: (*parent_context).clone(),
            description: input.description,

            operation: match &operation {
                SelectedOperation::Launch(_) => DelegationOperation::Launch,
                SelectedOperation::Continue(handle) => DelegationOperation::Continue {
                    worker: handle.clone(),
                },
                SelectedOperation::Replace { handle, .. } => DelegationOperation::Replace {
                    worker: handle.clone(),
                },
            },
            relations: input.relations,
            run_in_background: input.run_in_background,
            parent_invocation_deadline: ctx.invocation_deadline,
            parent_tool_call_id: ctx.tool_call_id.clone(),
        };
        let run_id = match operation {
            SelectedOperation::Launch(agent) | SelectedOperation::Replace { agent, .. } => {
                let request = SubagentRequest {
                    agent,
                    launch_overrides,
                    attempt,
                    plan_mode: ctx.session_mode == mimir_types::SessionMode::Plan,
                };
                match self.runs.launch_request(request) {
                    Ok(run_id) => run_id,
                    Err(error) => return contract_error(error).with_presentation(presentation),
                }
            }
            SelectedOperation::Continue(handle) => {
                match self.runs.continue_handle(&handle, attempt) {
                    Ok(run_id) => run_id,
                    Err(error) => return contract_error(error).with_presentation(presentation),
                }
            }
        };
        let presentation = if let Some(snapshot) = self.runs.snapshot(&run_id) {
            presentation
                .with_summary(&snapshot.description)
                .with_subagent(snapshot.presentation())
        } else {
            presentation
        };
        if input.run_in_background {
            let status = self
                .runs
                .snapshot(&run_id)
                .map_or("queued", |snapshot| snapshot.status.label());
            return ToolResult::success(Self::background_receipt(status, &run_id))
                .with_presentation(presentation);
        }

        let mut cancellation_guard =
            ForegroundCancellationGuard::new(self.runs.clone(), run_id.clone());
        let outcome = tokio::select! {
            result = self.runs.wait(&run_id) => result,
            () = invocation_deadline(ctx.invocation_deadline) => {
                return ToolResult::error(format!("Subagent {run_id} did not finish before the parent invocation deadline"))
                    .with_presentation(presentation.clone());
            }
            () = ctx.cancel_token.cancelled() => {
                return ToolResult::error(format!("Subagent {run_id} was cancelled"))
                    .with_presentation(presentation.clone());
            }
        };

        cancellation_guard.disarm();
        let resolution_note = format!(
            "Subagent {run_id} completed. Reuse this exact terminal handle for continuation: {run_id}."
        );
        outcome_result(outcome, presentation, Some(&resolution_note), true)
    }
}

#[async_trait::async_trait]
impl Tool for GetSubagentResultTool {
    fn name(&self) -> &str {
        GET_SUBAGENT_RESULT_TOOL_NAME
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Agent
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        input
            .get("agent_id")
            .and_then(Value::as_str)
            .map_or_else(Self::result_presentation, |agent_id| {
                self.presentation_for_id(agent_id)
            })
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "agent_id": subagent_handle_schema("Subagent handle beginning with `agent-`, returned by the agent tool. Never use a shell session_id."),
                "wait": {"type": "boolean", "default": false, "description": "Wait until the agent reaches a terminal state."}
            },
            "required": ["agent_id"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn contract(&self) -> ToolContract {
        explicit_contract(
            self,
            "Retrieve a subagent's retained result.",
            "Capability: returns the full retained output for a session worker handle. With wait=false (the default), an active run returns one status snapshot without blocking. With wait=true, the call waits for terminal status; cancelling the wait leaves the child running. Foreground launches already return their result directly, and background completion is announced automatically. Retrieve after completion when the preview was truncated, or wait once when the next step requires the active child's result. Do not poll repeatedly or pair this tool with sleeps.",
            &[
                r#"{"agent_id":"agent-3f8b2c"}"#,
                r#"{"agent_id":"agent-3f8b2c","wait":true}"#,
            ],
            "Use the exact agent_id from the launch result or completion notification. A successful terminal retrieval consumes the redundant automatic follow-up while retaining the result for later recovery. Do not retrieve again unless prior output was compacted or unavailable. Completed, failed, deadline, stopped, and interrupted handles may be continued with the agent tool; queued or running handles must be steered instead.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: ResultInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid result input: {error}")),
        };

        let agent_id = match validate_subagent_handle(&input.agent_id) {
            Ok(agent_id) => agent_id.to_string(),
            Err(error) => {
                return contract_error(error).with_presentation(Self::result_presentation());
            }
        };
        if !input.wait {
            return match self.runs.outcome(&agent_id) {
                Ok(Some(outcome)) => {
                    let include_usage = self.runs.claim_completion(&agent_id);
                    outcome_result(
                        Ok(outcome),
                        Self::result_presentation(),
                        None,
                        include_usage,
                    )
                }
                Ok(None) => {
                    let snapshot = self.runs.snapshot(&agent_id);
                    match snapshot {
                        Some(snapshot) => {
                            let timing = snapshot.remaining.map_or_else(
                                || format!("{}s elapsed", snapshot.elapsed.as_secs()),
                                |remaining| format!("{}s remaining", remaining.as_secs()),
                            );
                            ToolResult::success(format!(
                                "Subagent {} is {}: {} ({timing}, phase {}, {} tool uses).",
                                agent_id,
                                snapshot.status.label(),
                                snapshot.activity,
                                snapshot.phase,
                                snapshot.tool_uses
                            ))
                        }
                        .with_presentation(Self::status_presentation(&snapshot)),
                        None => contract_error(format!("Unknown subagent '{agent_id}'"))
                            .with_presentation(Self::result_presentation()),
                    }
                }
                Err(error) => contract_error(error).with_presentation(Self::result_presentation()),
            };
        }
        tokio::select! {
            result = self.runs.wait(&agent_id) => {
                let include_usage = result.is_ok() && self.runs.claim_completion(&agent_id);
                outcome_result(
                    result,
                    self.presentation_for_id(&agent_id),
                    None,
                    include_usage,
                )
            }
            () = invocation_deadline(ctx.invocation_deadline) => {
                ToolResult::error("Stopped waiting at the parent invocation deadline; the background subagent is still running")
                    .with_presentation(self.presentation_for_id(&agent_id))
            }
            () = ctx.cancel_token.cancelled() => {
                ToolResult::error("Stopped waiting; the background subagent is still running")
                    .with_presentation(self.presentation_for_id(&agent_id))
            }
        }
    }
}

async fn invocation_deadline(deadline: Option<mimir_tools::InvocationDeadline>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.instant()).await,
        None => std::future::pending().await,
    }
}

#[async_trait::async_trait]
impl Tool for SendSubagentMessageTool {
    fn name(&self) -> &str {
        SEND_SUBAGENT_MESSAGE_TOOL_NAME
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Agent
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        input
            .get("agent_id")
            .and_then(Value::as_str)
            .map_or_else(Self::message_presentation, |agent_id| {
                self.presentation_for_id(agent_id)
            })
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "agent_id": subagent_handle_schema("Queued or running subagent handle beginning with `agent-`. Never use a shell session_id."),
                "message": {"type": "string", "description": "New facts, constraints, or corrected direction."}
            },
            "required": ["agent_id", "message"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn contract(&self) -> ToolContract {
        explicit_contract(
            self,
            "Steer a queued or running subagent at its next safe boundary.",
            "Capability: adds material facts, constraints, or corrected direction to one queued or running child. Queued guidance is retained and delivered before the child's first model request; running guidance enters its conversation after the current model or tool phase and does not cancel active work. Send a concise, self-contained message only when new information changes the task. This tool does not launch, stop, or resume a subagent, and terminal runs require an explicit continuation.",
            &[
                r#"{"agent_id":"agent-3f8b2c","message":"Keep the public API unchanged and run the auth integration test before returning."}"#,
            ],
            "Use the exact agent_id from the launch result. Empty messages, terminal runs, and runs already preparing their final response reject guidance; use an explicit continuation for a terminal worker instead of retrying indefinitely.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let input: MessageInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid message input: {error}")),
        };

        let agent_id = match validate_subagent_handle(&input.agent_id) {
            Ok(agent_id) => agent_id.to_string(),
            Err(error) => {
                return contract_error(error).with_presentation(Self::message_presentation());
            }
        };
        if input.message.trim().is_empty() {
            return contract_error("message must not be empty");
        }
        match self.runs.steer(&agent_id, input.message) {
            Ok(()) => ToolResult::success(format!("Guidance queued for subagent {agent_id}."))
                .with_presentation(self.presentation_for_id(&agent_id)),
            Err(error) => {
                contract_error(error).with_presentation(self.presentation_for_id(&agent_id))
            }
        }
    }
}

fn outcome_result(
    outcome: Result<super::runs::SubagentOutcome, String>,
    presentation: ToolPresentation,
    resolution_note: Option<&str>,
    include_usage: bool,
) -> ToolResult {
    match outcome {
        Ok(outcome) if outcome.snapshot.status == SubagentStatus::Completed => {
            let review_label = outcome
                .report
                .as_ref()
                .and_then(mimir_types::SubagentReport::review_label);
            let summary = review_label.as_ref().map_or_else(
                || outcome.snapshot.description.clone(),
                |label| format!("{} · {label}", outcome.snapshot.description),
            );
            let presentation = presentation
                .with_summary(summary)
                .with_subagent(outcome.snapshot.presentation());
            let report = outcome.report;
            let usage = outcome.usage;
            let result = render_latest_result(outcome.result.unwrap_or_default(), report.as_ref());
            let result = resolution_note.map_or(result.clone(), |note| {
                if result.is_empty() {
                    note.to_string()
                } else {
                    format!("{note}\n\n{result}")
                }
            });
            let mut metadata = serde_json::Map::new();
            if let Some(report) = report {
                metadata.insert("subagent_report".to_string(), serde_json::json!(report));
            }
            if include_usage {
                metadata.insert(
                    mimir_types::SUBAGENT_USAGE_METADATA_KEY.to_string(),
                    serde_json::json!(usage),
                );
            }
            let result = ToolResult::success(result).with_presentation(presentation);
            if metadata.is_empty() {
                result
            } else {
                result.with_metadata(serde_json::Value::Object(metadata))
            }
        }
        Ok(outcome) => {
            let presentation = presentation
                .with_summary(&outcome.snapshot.description)
                .with_subagent(outcome.snapshot.presentation());
            let usage = outcome.usage;
            let error = outcome
                .error
                .unwrap_or_else(|| "No additional error detail was returned.".to_string());
            let result = ToolResult::error(error).with_presentation(presentation);
            if include_usage {
                result.with_metadata(serde_json::json!({
                    mimir_types::SUBAGENT_USAGE_METADATA_KEY: usage,
                }))
            } else {
                result
            }
        }
        Err(error) => contract_error(error).with_presentation(presentation),
    }
}
fn render_latest_result(result: String, report: Option<&mimir_types::SubagentReport>) -> String {
    let Some(report) = report else {
        return result;
    };
    let rendered = report.render_xml();
    if result.trim().is_empty() || result.trim() == report.summary.trim() {
        rendered
    } else {
        format!("{result}\n\n{rendered}")
    }
}

fn contract_error(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

struct ForegroundCancellationGuard {
    runs: SubagentRuns,
    run_id: String,
    armed: bool,
}

impl ForegroundCancellationGuard {
    fn new(runs: SubagentRuns, run_id: String) -> Self {
        Self {
            runs,
            run_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ForegroundCancellationGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.runs.stop(&self.run_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subagent_handles_reject_numeric_shell_session_ids_with_recovery() {
        let error = validate_subagent_handle("88787").expect_err("shell IDs must be rejected");

        assert!(error.contains("looks like a shell session ID"), "{error}");
        assert!(error.contains("action `inspect`"), "{error}");
        assert!(error.contains("session_id 88787"), "{error}");
        assert_eq!(
            validate_subagent_handle(" agent-3f8b2c "),
            Ok("agent-3f8b2c")
        );
    }

    #[test]
    fn subagent_tool_schemas_require_agent_prefixed_handles() {
        let runs = SubagentRuns::new("schema-test", 1, |_| {});
        let launch = AgentTool::new(runs.clone()).input_schema();
        let result = GetSubagentResultTool::new(runs.clone()).input_schema();
        let steering = SendSubagentMessageTool::new(runs).input_schema();
        assert_eq!(
            launch.pointer("/properties/depends_on/maxItems"),
            Some(&json!(MAX_DEPENDENCIES))
        );
        assert_eq!(
            launch.pointer("/properties/operation/oneOf/1/properties/handle/pattern"),
            Some(&json!(SUBAGENT_HANDLE_PATTERN))
        );
        assert_eq!(
            result.pointer("/properties/agent_id/pattern"),
            Some(&json!(SUBAGENT_HANDLE_PATTERN))
        );
        assert_eq!(
            steering.pointer("/properties/agent_id/pattern"),
            Some(&json!(SUBAGENT_HANDLE_PATTERN))
        );
    }

    #[test]
    fn capability_catalog_is_bounded_coarse_and_omits_internal_metadata() {
        let runs = SubagentRuns::new("catalog-contract", 3, |_| {});
        runs.set_types(
            (0..14)
                .map(|index| super::super::runs::SubagentType {
                    name: format!("agent-{index}"),
                    description: if index == 0 {
                        "Read-only shell-backed evidence".to_string()
                    } else if index == 1 {
                        "Execute live validation".to_string()
                    } else {
                        format!("{} {index}", "bounded description".repeat(20))
                    },
                    plan_eligible: index == 0,
                    built_in: index < 4,
                    source: Some("internal source path".to_string()),
                    effective_tools: if index == 0 {
                        vec![mimir_tools::tool_names::SHELL.to_string()]
                    } else if index == 1 {
                        vec![
                            mimir_tools::tool_names::SHELL.to_string(),
                            crate::mcp::TOOL_NAME.to_string(),
                            "secret_full_tool_name".to_string(),
                        ]
                    } else {
                        Vec::new()
                    },
                    warning: Some("internal catalog warning".to_string()),
                })
                .collect(),
        );

        let catalog = AgentTool::new(runs).capability_catalog();

        assert!(catalog.contains("Current concurrency limit: 3"));
        assert!(catalog.contains("agent-0 [read-only, shell; Plan: yes]"));
        assert!(catalog.contains("agent-1 [write/execute, shell, MCP; Plan: no]"));
        assert!(catalog.contains("additional definitions omitted"));
        assert!(catalog.contains("explicit @agent mention remains authoritative"));
        assert!(!catalog.contains("agent-13"));
        assert!(!catalog.contains("secret_full_tool_name"));
        assert!(!catalog.contains("internal source path"));
        assert!(!catalog.contains("internal catalog warning"));
        assert!(catalog.chars().count() <= CATALOG_CHARS);
    }

    #[test]
    fn agent_input_accepts_optional_launch_configuration() {
        let without_overrides = json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Trace the runtime budget path."},
            "description": "Trace runtime budget",
            "run_in_background": false,
        });
        let parsed = serde_json::from_value::<AgentInput>(without_overrides)
            .expect("launch overrides should be optional");
        assert!(parsed.model.is_none());
        assert!(parsed.reasoning_level.is_none());

        let with_overrides = json!({
            "operation": {"kind": "replace", "handle": "agent-old", "agent": "general-purpose"},
            "brief": {"objective": "Retry the runtime budget path."},
            "description": "Retry runtime budget",
            "run_in_background": false,
            "model": "chatgpt/gpt-5.6-terra",
            "reasoning_level": "high",
        });
        let parsed = serde_json::from_value::<AgentInput>(with_overrides)
            .expect("fresh replacements should accept launch overrides");
        let overrides = parsed
            .launch_overrides()
            .expect("fresh replacements should validate launch overrides");
        assert_eq!(overrides.model.as_deref(), Some("chatgpt/gpt-5.6-terra"));
        assert_eq!(
            overrides.reasoning_level,
            Some(crate::session::ThinkingEffort::High)
        );

        let continued_with_override = json!({
            "operation": {"kind": "continue", "handle": "agent-old"},
            "brief": {"objective": "Continue the runtime budget path."},
            "description": "Continue runtime budget",
            "run_in_background": false,
            "model": "terra",
        });
        let parsed = serde_json::from_value::<AgentInput>(continued_with_override)
            .expect("operation-specific validation follows deserialization");
        assert!(parsed.launch_overrides().is_err());

        let invalid_reasoning = json!({
            "operation": {"kind": "launch", "agent": "general-purpose"},
            "brief": {"objective": "Retry the runtime budget path."},
            "description": "Retry runtime budget",
            "run_in_background": false,
            "reasoning_level": "ultra",
        });
        let parsed = serde_json::from_value::<AgentInput>(invalid_reasoning)
            .expect("reasoning validation follows deserialization");
        let error = parsed
            .launch_overrides()
            .expect_err("unknown reasoning should fail before launch");
        assert!(error.contains("expected one of: off, minimal, low, medium, high, xhigh, max"));

        let mut stale_timeout = json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Trace the runtime budget path."},
            "description": "Trace runtime budget",
            "run_in_background": false,
        });
        stale_timeout["timeout_seconds"] = json!(120);
        assert!(serde_json::from_value::<AgentInput>(stale_timeout).is_err());

        let schema = AgentTool::new(SubagentRuns::new("schema-test", 1, |_| {})).input_schema();
        for field in ["model", "reasoning_level"] {
            assert!(schema.pointer(&format!("/properties/{field}")).is_some());
            assert!(
                !schema["required"]
                    .as_array()
                    .expect("agent schema should declare required fields")
                    .contains(&json!(field))
            );
        }
        assert!(schema.pointer("/properties/timeout_seconds").is_none());
    }

    #[test]
    fn agent_input_defaults_to_background_and_honors_explicit_selection() {
        let input = json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Trace the runtime budget path."},
            "description": "Trace runtime budget",
        });
        let tool = AgentTool::new(SubagentRuns::new("schema-test", 1, |_| {}));
        let parsed = serde_json::from_value::<AgentInput>(input.clone()).unwrap();
        assert!(parsed.run_in_background);
        assert_eq!(
            tool.presentation(&input).labels.success.as_deref(),
            Some("Agent started")
        );
        for background in [false, true] {
            let mut explicit = input.clone();
            explicit["run_in_background"] = json!(background);
            let parsed = serde_json::from_value::<AgentInput>(explicit.clone()).unwrap();
            assert_eq!(parsed.run_in_background, background);
            assert_eq!(
                tool.presentation(&explicit).labels.success,
                AgentTool::execution_presentation(background).labels.success
            );
        }
        let schema = tool.input_schema();
        let required = schema["required"].as_array().unwrap();
        assert!(!required.contains(&json!("run_in_background")));
        assert_eq!(
            schema.pointer("/properties/run_in_background/default"),
            Some(&json!(true))
        );
    }

    #[test]
    fn native_subagent_tools_define_complete_harness_contracts() {
        let runs = SubagentRuns::new("contract-test", 1, |_| {});
        let tools = [
            Box::new(AgentTool::new(runs.clone())) as Box<dyn Tool>,
            Box::new(GetSubagentResultTool::new(runs.clone())),
            Box::new(SendSubagentMessageTool::new(runs)),
        ];
        let contracts = tools
            .iter()
            .map(|tool| (tool.name(), tool.contract()))
            .collect::<std::collections::HashMap<_, _>>();

        for contract in contracts.values() {
            assert!(contract.usage.starts_with("Capability:"));
            assert!(!contract.examples.is_empty());
            assert!(!contract.recovery.trim().is_empty());
            for example in &contract.examples {
                assert!(
                    serde_json::from_str::<Value>(example).is_ok_and(|value| value.is_object()),
                    "{} has an invalid contract example: {example}",
                    contract.name
                );
            }
            let provider_description = contract.to_definition().description;
            assert!(provider_description.starts_with("Description:\n"));
            assert!(provider_description.contains("\n\nUsage:\n"));
            assert!(provider_description.contains("\n\nExamples:\n"));
            assert!(provider_description.contains("\n\nRecovery:\n"));
        }
    }

    #[test]
    fn subagent_contracts_define_selective_delegation_and_lifecycle() {
        let runs = SubagentRuns::new("contract-test", 1, |_| {});
        let launch = AgentTool::new(runs.clone()).contract();
        let result = GetSubagentResultTool::new(runs.clone()).contract();
        let steering = SendSubagentMessageTool::new(runs).contract();

        let invariants: &[(&str, &str, &[&str])] = &[
            (
                "launch usage",
                &launch.usage,
                &[
                    "fresh conversation",
                    "shared working tree",
                    "Honor explicit delegation requests early",
                    "prefer one or two useful children",
                    "substantial independent research",
                    "concurrently up to the limit",
                    "exclusively child-owned",
                    "integrate required results",
                    "including immediately after launching independent reviews",
                    "run_in_background defaults to true",
                    "persisted conversation restoration",
                ],
            ),
            ("launch recovery", &launch.recovery, &["In Plan Mode"]),
            (
                "result usage",
                &result.usage,
                &[
                    "full retained output",
                    "cancelling the wait leaves the child running",
                    "background completion is announced automatically",
                    "Do not poll repeatedly",
                ],
            ),
            (
                "result recovery",
                &result.recovery,
                &[
                    "exact agent_id",
                    "Do not retrieve again unless prior output was compacted",
                ],
            ),
            (
                "steering usage",
                &steering.usage,
                &[
                    "does not cancel active work",
                    "Queued guidance is retained and delivered before the child's first model request",
                    "terminal runs require an explicit continuation",
                ],
            ),
        ];
        for (section, text, needles) in invariants {
            for needle in *needles {
                assert!(text.contains(needle), "{section} lacks {needle:?}");
            }
        }

        for obsolete in [
            "Delegation is an escalation",
            "clear leverage",
            "cold-start",
            "Being self-contained, multi-step",
            "Use foreground only",
            "Choose foreground only",
            "Use background only",
            "Choose background only",
        ] {
            assert!(
                !launch.usage.contains(obsolete),
                "obsolete launch heuristic {obsolete:?}"
            );
            assert!(
                !launch.recovery.contains(obsolete),
                "obsolete recovery heuristic {obsolete:?}"
            );
        }
    }

    #[test]
    fn agent_contract_defines_hybrid_recovery_with_the_existing_schema() {
        let tool = AgentTool::new(SubagentRuns::new("contract-test", 1, |_| {}));
        let contract = tool.contract();

        for required in [
            "Continue reuses the terminal worker conversation",
            "persisted conversation restoration after reopening the same saved session",
            "Reopening refreshes current runtime configuration",
            "does not preserve live processes or automatically resume interrupted work",
            "Revalidate the current workspace",
            "Replace uses a fresh conversation",
            "when the assignment needs a different approach",
            "reasoning_level accepts one of: off, minimal, low, medium, high, xhigh, max",
            "invalid values are rejected before launch",
        ] {
            assert!(
                contract.usage.contains(required),
                "usage lacks {required:?}"
            );
        }
        for required in [
            "continue the same terminal handle for related follow-ups",
            "retained conversation and evidence remain useful",
            "Replace a terminal assignment",
            "including after reopening the same saved session",
            "Reviews are fresh launches",
            "unique exact handles",
        ] {
            assert!(
                contract.recovery.contains(required),
                "recovery lacks {required:?}"
            );
        }

        let examples = contract
            .examples
            .iter()
            .map(|example| serde_json::from_str::<Value>(example).expect("valid example"))
            .collect::<Vec<_>>();

        assert!(examples[0].get("model").is_none());
        assert!(examples[0].get("reasoning_level").is_none());
        let configured = examples
            .iter()
            .find(|example| example.get("model").is_some())
            .expect("opt-in launch configuration example");
        assert_eq!(configured["model"], "chatgpt/gpt-5.6-terra");
        assert_eq!(configured["reasoning_level"], "high");
        let schema = tool.input_schema();
        let properties = schema["properties"]
            .as_object()
            .expect("agent schema properties");
        let required = schema["required"]
            .as_array()
            .expect("agent schema required fields");
        for example in &examples {
            let object = example.as_object().expect("contract example object");
            for field in required {
                let field = field.as_str().expect("required field name");
                assert!(object.contains_key(field), "example lacks required {field}");
            }
            for field in object.keys() {
                assert!(
                    properties.contains_key(field),
                    "schema rejects field {field}"
                );
            }
            if let Some(reasoning_level) = example.get("reasoning_level") {
                assert!(
                    schema["properties"]["reasoning_level"]["enum"]
                        .as_array()
                        .expect("reasoning enum")
                        .contains(reasoning_level),
                    "schema rejects reasoning_level {reasoning_level}"
                );
            }
            let input: AgentInput = serde_json::from_value(example.clone())
                .expect("contract example should match nested input types");
            input
                .launch_overrides()
                .expect("contract example should use valid launch configuration");
        }
        let continuation = examples
            .iter()
            .find(|example| example["operation"]["kind"] == "continue")
            .expect("continuation example");
        assert_eq!(continuation["operation"]["handle"], "agent-3f8b2c");
        let review = examples
            .iter()
            .find(|example| example["operation"]["agent"] == "review")
            .expect("independent review example");
        assert_eq!(review["reviews"], "agent-3f8b2c");

        assert!(schema.pointer("/properties/operation").is_some());
        assert!(schema.pointer("/properties/agent").is_none());
        assert!(schema.pointer("/properties/handle").is_none());
        assert_eq!(
            schema.pointer("/properties/depends_on/uniqueItems"),
            Some(&Value::Bool(true))
        );
    }

    #[test]
    fn scripted_parent_calls_cover_reuse_recovery_and_independence() {
        let research = json!({"operation":{"kind":"launch","agent":"explore"},"brief":{"objective":"Trace parser ownership"},"description":"Trace parser ownership","run_in_background":false});
        let research_follow_up = json!({"operation":{"kind":"continue","handle":"agent-research"},"brief":{"objective":"Trace parser ownership","known_findings":["The first pass found the parser entry point"]},"description":"Clarify parser ownership","run_in_background":false});
        let executor = json!({"operation":{"kind":"launch","agent":"general-purpose"},"brief":{"objective":"Fix parser ownership"},"description":"Fix parser ownership","run_in_background":false});
        let review = json!({"operation":{"kind":"launch","agent":"review"},"reviews":"agent-executor","brief":{"objective":"Review parser ownership fix"},"description":"Review parser fix","run_in_background":false});
        let narrow_correction = json!({"operation":{"kind":"continue","handle":"agent-executor"},"brief":{"objective":"Fix parser ownership","known_findings":["Review found one missing malformed-input test"],"verification":["Add and run the focused regression"]},"description":"Correct parser test","run_in_background":false});
        let fresh_recovery = json!({"operation":{"kind":"replace","handle":"agent-executor","agent":"general-purpose"},"brief":{"objective":"Replace the stalled parser strategy","known_findings":["The same malformed-input defect remained after two reviewed attempts"],"constraints":["Use the existing token scanner instead of delimiter splitting"],"verification":["Run malformed-input regressions"]},"description":"Recover parser fix","run_in_background":false});
        let independent = json!({"operation":{"kind":"launch","agent":"explore"},"brief":{"objective":"Trace serializer ownership"},"description":"Trace serializer ownership","run_in_background":true});

        for call in [
            &research,
            &research_follow_up,
            &executor,
            &review,
            &narrow_correction,
            &fresh_recovery,
            &independent,
        ] {
            serde_json::from_value::<AgentInput>(call.clone()).expect("scripted provider call");
        }
        assert_eq!(research_follow_up["operation"]["handle"], "agent-research");
        assert_eq!(narrow_correction["operation"]["handle"], "agent-executor");
        assert_eq!(review["reviews"], "agent-executor");
        assert_eq!(fresh_recovery["operation"]["kind"], "replace");
        assert_eq!(fresh_recovery["operation"]["agent"], "general-purpose");
        assert!(fresh_recovery["brief"]["known_findings"].is_array());
        assert!(fresh_recovery["brief"]["constraints"].is_array());
        assert!(fresh_recovery["brief"]["verification"].is_array());
        assert_eq!(independent["operation"]["agent"], "explore");
        assert!(independent["run_in_background"].as_bool().unwrap());
    }

    #[test]
    fn background_launch_receipt_states_only_active_run_lifecycle() {
        let receipt = AgentTool::background_receipt("queued", "agent-3f8b2c");

        assert!(receipt.contains("owns its assignment"));
        assert!(receipt.contains("do not duplicate that work"));
        assert!(receipt.contains("Completion arrives automatically"));
        assert!(receipt.contains("Do not poll, sleep"));
        assert!(receipt.contains("wait with get_subagent_result(wait=true)"));
        assert!(receipt.contains("even immediately after launch"));
        assert!(receipt.contains("Continue useful independent work"));
        assert!(receipt.contains("integrating and verifying required results"));
        assert!(!receipt.contains("end the turn"));
        assert!(!receipt.contains("background mode was the wrong choice"));
        assert!(!receipt.contains("clear leverage"));
    }

    #[test]
    fn launch_contract_rejects_unknown_types_without_a_fallback() {
        let contract = AgentTool::new(SubagentRuns::new("contract-test", 1, |_| {})).contract();

        assert!(
            contract
                .recovery
                .contains("Unknown definitions and relation handles are rejected")
        );
        assert!(!contract.recovery.contains("fallback"));
    }
    #[test]
    fn continuation_presentation_resets_retained_terminal_state() {
        let runs = SubagentRuns::new("presentation-test", 1, |_| {});
        runs.insert_snapshot_for_test(
            test_outcome(SubagentStatus::Completed, Some("old result"), None).snapshot,
        );
        let presentation = AgentTool::new(runs).presentation(&json!({
            "operation": {"kind": "continue", "handle": "agent-opaque"},
            "brief": {"objective": "Verify the latest renderer"},
            "description": "Verify latest renderer",
            "run_in_background": false
        }));
        let run = presentation
            .subagent
            .expect("continuation should project the retained run");

        assert_eq!(run.agent_id, "agent-opaque");
        assert_eq!(run.status, mimir_types::SubagentRunStatus::Queued);
        assert!(run.continued);
        assert!(!run.background);
        assert_eq!(run.description, "Verify latest renderer");
    }

    #[test]

    fn background_launch_has_distinct_lifecycle_labels() {
        let foreground = AgentTool::execution_presentation(false);
        let background = AgentTool::execution_presentation(true);

        assert_eq!(
            foreground.labels.success.as_deref(),
            Some("Agent completed")
        );
        assert_eq!(foreground.labels.error.as_deref(), Some("Agent failed"));
        assert_eq!(background.labels.success.as_deref(), Some("Agent started"));
        assert_eq!(
            background.labels.error.as_deref(),
            Some("Agent failed to start")
        );
        assert_eq!(background.preview, ToolPreviewPolicy::Compact);
    }

    #[test]
    fn foreground_completion_exposes_the_exact_continuation_handle() {
        let run_id = "agent-2026-test";
        let note = format!(
            "Subagent {run_id} completed. Reuse this exact terminal handle for continuation: {run_id}."
        );
        let result = outcome_result(
            Ok(test_outcome(
                SubagentStatus::Completed,
                Some("Complete child report"),
                None,
            )),
            AgentTool::execution_presentation(false),
            Some(&note),
            true,
        );

        assert!(
            result
                .content
                .starts_with(&format!("Subagent {run_id} completed."))
        );
        assert!(result.content.contains("Reuse this exact terminal handle"));
        assert!(result.content.ends_with("Complete child report"));
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get(mimir_types::SUBAGENT_USAGE_METADATA_KEY))
                .and_then(|usage| usage.get("input_tokens"))
                .and_then(serde_json::Value::as_u64),
            Some(20)
        );
    }

    #[test]
    fn terminal_outcomes_state_status_before_preserving_full_result() {
        let completed = outcome_result(
            Ok(test_outcome(
                SubagentStatus::Completed,
                Some("Complete child report\nwith evidence"),
                None,
            )),
            GetSubagentResultTool::result_presentation(),
            None,
            true,
        );
        let failed_outcome = test_outcome(
            SubagentStatus::Failed,
            None,
            Some("Provider protocol failed"),
        );
        let failed = outcome_result(
            Ok(failed_outcome),
            GetSubagentResultTool::result_presentation(),
            None,
            true,
        );

        assert_eq!(completed.content, "Complete child report\nwith evidence");
        assert!(!completed.is_error);
        assert_eq!(failed.content, "Provider protocol failed");
        assert!(failed.is_error);
    }

    #[test]
    fn completed_builtin_result_preserves_the_latest_typed_report() {
        let mut outcome = test_outcome(
            SubagentStatus::Completed,
            Some("Confirmed the runtime edge"),
            None,
        );
        let report: mimir_types::SubagentReport = serde_json::from_value(json!({
            "role": "explore",
            "summary": "Confirmed the runtime edge",
            "payload": {
                "kind": "investigation",
                "data": {
                    "findings": [{
                        "claim": "Queued continuations retain their handle",
                        "evidence": [{
                            "path": "crates/mimir-cli/src/subagents/runs.rs",
                            "symbol": "continue_handle",
                            "detail": "The retained child is reused"
                        }],
                        "confidence": "high"
                    }],
                    "uncertainties": [],
                    "recommended_next_steps": []
                }
            }
        }))
        .expect("typed report");
        outcome.report = Some(report.clone());

        let result = outcome_result(
            Ok(outcome),
            GetSubagentResultTool::result_presentation(),
            None,
            true,
        );

        assert!(
            result
                .content
                .contains("Queued continuations retain their handle")
        );
        assert!(result.content.contains("continue_handle"));
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|value| value.get("subagent_report")),
            Some(&serde_json::to_value(report).expect("report value"))
        );
    }

    #[test]
    fn foreground_review_presentation_includes_verdict_and_severity() {
        let mut outcome = test_outcome(SubagentStatus::Completed, Some("review complete"), None);
        outcome.report = Some(
            serde_json::from_value(json!({
                "role": "review",
                "summary": "one defect",
                "payload": {
                    "kind": "review",
                    "data": {
                        "verdict": "changes_requested",
                        "findings": [{
                            "severity": "high",
                            "title": "Broken continuation",
                            "path": "crates/mimir-cli/src/subagents/runs.rs",
                            "line_or_symbol": "continue_handle",
                            "impact": "Continuation fails",
                            "recommendation": "Preserve the handle"
                        }]
                    }
                }
            }))
            .expect("review report"),
        );

        let result = outcome_result(
            Ok(outcome),
            GetSubagentResultTool::result_presentation(),
            None,
            true,
        );
        let summary = result
            .presentation
            .and_then(|presentation| presentation.summary)
            .expect("presentation summary");

        assert!(summary.contains("changes requested"));
        assert!(summary.contains("highest high"));
    }

    fn test_outcome(
        status: SubagentStatus,
        result: Option<&str>,
        error: Option<&str>,
    ) -> super::super::runs::SubagentOutcome {
        super::super::runs::SubagentOutcome {
            snapshot: super::super::runs::SubagentSnapshot {
                id: "agent-opaque".to_string(),
                agent: "explore".to_string(),
                model: None,
                description: "Map runtime contracts".to_string(),

                continued: false,
                status,
                background: true,
                parent_tool_call_id: None,
                turns: 3,
                timeout: Some(std::time::Duration::from_mins(30)),
                remaining: Some(std::time::Duration::from_mins(15)),
                phase: "implement".to_string(),
                tool_uses: 4,
                tokens: 1_024,
                context_percent: 8.0,
                compactions: 0,
                elapsed: std::time::Duration::from_secs(2),
                activity: "reading".to_string(),
            },
            usage: mimir_types::Usage {
                input_tokens: 20,
                output_tokens: 5,
                total_tokens: 25,
                ..Default::default()
            },
            result: result.map(ToOwned::to_owned),
            error: error.map(ToOwned::to_owned),
            changed_files: Vec::new(),

            report: None,
        }
    }
}
